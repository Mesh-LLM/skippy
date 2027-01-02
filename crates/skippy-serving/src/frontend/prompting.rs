use crate::frontend::generation::ParsedChatMessage;
use crate::frontend::generation::PreparedGenerationPrompt;
use crate::frontend::generation::StageOpenAiBackend;
use crate::frontend::generation::chat_message_generation_value;
use crate::frontend::generation::hook_injected_text;
use crate::frontend::generation::mid_generation_window_should_fire;
use crate::frontend::generation::parsed_chat_message_from_json;
use crate::frontend::generation::request_allowed_tool_names;
use crate::frontend::generation::run_blocking_generation_worker;
use crate::frontend::generation::tool_calls_requested;
use crate::frontend::generation::tool_choice_is_none;
use crate::frontend::request::has_requested_tools;
use crate::frontend::tool_declaration;
use crate::frontend::tool_emulation;
use crate::frontend::util::{openai_backend_error, openai_text_error};
use crate::runtime_state::panic_recovery::lock_runtime;
use serde_json::Value;
use skippy_inference_api::ChatMessage;
use skippy_inference_api::GenerationHookSignals;
use skippy_inference_api::InferenceError;
use skippy_inference_api::InferenceErrorKind;
use skippy_inference_api::InferenceRequestContext;
use skippy_inference_api::InferenceResult;
use skippy_inference_api::PrefillHookSignals;
use skippy_inference_api::apply_chat_hook_outcome;
use skippy_inference_api::chat_skippy_hooks_enabled;
use skippy_inference_api::generation::GenerationRequest;
use skippy_inference_api::generation::MessageContent;
use skippy_runtime::ChatTemplateJsonOptions;
use skippy_runtime::ChatTemplateOptions;
use skippy_runtime::GenerationSignalWindow;
use skippy_runtime::MediaInput;
use skippy_runtime::TokenSignal;
use std::collections::BTreeMap;

/// Output of a single chat-template application, before it is folded into a
/// [`PreparedGenerationPrompt`].
struct RenderedChatPrompt {
    prompt: String,
    media: Vec<MediaInput>,
    metadata_json: String,
}

/// Serialized tool inputs shared across the main prompt and recurrent prefix renders.
struct RenderedToolInputs {
    tools_json: Option<String>,
    chat_template_kwargs: Option<String>,
    tool_choice_json: Option<String>,
}

impl RenderedToolInputs {
    fn for_request(
        request: &GenerationRequest,
        options: &ChatTemplateOptions,
    ) -> InferenceResult<Self> {
        let (tools_json, chat_template_kwargs) =
            tool_declaration::template_inputs(request, options)?;
        let tool_choice_json = request
            .tool_choice
            .as_ref()
            .map(serde_json::to_string)
            .transpose()
            .map_err(|error| {
                InferenceError::invalid_request(format!("serialize tool_choice: {error}"))
            })?;
        Ok(Self {
            tools_json,
            chat_template_kwargs,
            tool_choice_json,
        })
    }

    fn without_tools(options: &ChatTemplateOptions) -> Self {
        Self {
            tools_json: None,
            chat_template_kwargs: options.chat_template_kwargs.clone(),
            tool_choice_json: None,
        }
    }
}

impl StageOpenAiBackend {
    /// Offload [`Self::prepare_chat_prompt`] to a blocking thread.
    ///
    /// Template rendering takes the runtime mutex and runs the template
    /// engine synchronously (FFI). Under a connect burst (e.g. a c256
    /// benchmark wave) running that on tokio workers starves the accept
    /// task: every worker blocks on the mutex or renders while SYNs pile
    /// up behind the listen backlog. Moving it to the blocking pool keeps
    /// the async workers (and therefore the accept loop) responsive. This
    /// mirrors the `spawn_blocking` already used for prompt tokenization.
    pub(super) async fn prepare_chat_prompt_offloaded(
        &self,
        request: &GenerationRequest,
        options: ChatTemplateOptions,
        context: InferenceRequestContext,
    ) -> InferenceResult<PreparedGenerationPrompt> {
        let backend = self.clone();
        let request = request.clone();
        run_blocking_generation_worker((), context, move |_| {
            backend.prepare_chat_prompt(&request, options)
        })
        .await
        .map_err(|error| {
            InferenceError::backend(format!("chat prompt preparation task failed: {error}"))
        })?
    }

    pub(super) fn prepare_chat_prompt(
        &self,
        request: &GenerationRequest,
        options: ChatTemplateOptions,
    ) -> InferenceResult<PreparedGenerationPrompt> {
        // A prefilled assistant message is continued, not rendered as a turn:
        // templates close every assistant turn, so the model would see a
        // finished answer and stop. Render the history before it with the
        // generation prompt and append its text, as llama.cpp's server does.
        // The text is appended only where the template itself puts message
        // content: the whole conversation, rendered with the prefill as an
        // ordinary turn, must read as the generation prompt followed by that
        // text. Templates that add a channel or header first (Harmony), or
        // open a reasoning block, keep the ordinary rendering, as do the cases
        // `continued_prefill` excludes.
        if let Some(continued) = continued_prefill(request, &options) {
            let mut history = request.clone();
            history.messages.pop();
            history.extra.remove("prefill_assistant");
            let continuation_options = ChatTemplateOptions {
                add_assistant: true,
                ..options.clone()
            };
            let mut prepared = self.prepare_chat_prompt(&history, continuation_options)?;
            // Probe where the template puts content with a marker no template
            // writes, so a prefill that starts like a template tag can't pass.
            let mut probe = request.clone();
            probe.extra.remove("prefill_assistant");
            if let Some(last) = probe.messages.last_mut() {
                last.content = Some(MessageContent::Text(CONTENT_PROBE.to_string()));
            }
            let probe_options = ChatTemplateOptions {
                add_assistant: false,
                ..options.clone()
            };
            let probe = self.prepare_chat_prompt(&probe, probe_options)?;
            if prefill_at_content_boundary(&prepared.text, &probe.text)
                && !generation_prompt_opens_reasoning(prepared.chat_parse_metadata.as_deref())
            {
                prepared.text.push_str(&continued);
                return Ok(prepared);
            }
        }

        let marker = self.model.media_marker.clone();
        let native_tools = RenderedToolInputs::for_request(request, &options)?;

        // Native path: render with tools and use the template's own metadata.
        let native = self.render_chat_prompt(request, &options, &marker, None, &native_tools);
        let shape =
            crate::generation_stats::RequestShape::of_chat(request, tool_calls_requested(request));

        // If the conversation uses tools but the template does not support
        // native tool calling, re-render with server-side tool-call emulation:
        // strip tools, inject a text-convention instruction, and rewrite
        // history so the template never sees tool roles. Tool-capable
        // templates keep the native prompt unchanged.
        if let Some(instruction) =
            self.emulation_instruction(request, &options, &marker, &native, &native_tools)
        {
            let no_tools = RenderedToolInputs::without_tools(&options);
            let (rewritten, emulated) = match self.render_emulated_prompt(
                request,
                &options,
                &marker,
                &instruction,
                &no_tools,
            ) {
                Ok(rendered) => rendered,
                Err(error) => return Err(native.err().unwrap_or(error)),
            };
            let (recurrent_cache_prefix_text, recurrent_system_prefix_text) = if self
                .renders_recurrent_checkpoints(&options, &emulated)
            {
                (
                    self.render_chat_prefix(
                        request,
                        &options,
                        &marker,
                        Some(&rewritten),
                        &no_tools,
                    ),
                    self.render_system_prefix(request, &options, &marker, &rewritten, &no_tools),
                )
            } else {
                (None, None)
            };
            return Ok(PreparedGenerationPrompt {
                text: emulated.prompt,
                media: emulated.media,
                chat_parse_metadata: Some(emulated.metadata_json),
                recurrent_cache_prefix_text,
                recurrent_system_prefix_text,
                shape,
            });
        }

        let native = native?;
        let (recurrent_cache_prefix_text, recurrent_system_prefix_text) =
            if self.renders_recurrent_checkpoints(&options, &native) {
                (
                    self.render_chat_prefix(request, &options, &marker, None, &native_tools),
                    self.render_system_prefix(
                        request,
                        &options,
                        &marker,
                        &request.messages,
                        &native_tools,
                    ),
                )
            } else {
                (None, None)
            };
        Ok(PreparedGenerationPrompt {
            text: native.prompt,
            media: native.media,
            chat_parse_metadata: Some(native.metadata_json),
            recurrent_cache_prefix_text,
            recurrent_system_prefix_text,
            shape,
        })
    }

    /// The instruction for rendering `request` under tool-call emulation, or
    /// `None` to use the native rendering, or its error, as it is.
    ///
    /// A template without tool support may reject the `tool` messages of an
    /// earlier call instead of leaving them out, so the native rendering of a
    /// conversation that uses tools can fail where its first turn did not.
    fn emulation_instruction(
        &self,
        request: &GenerationRequest,
        options: &ChatTemplateOptions,
        marker: &str,
        native: &InferenceResult<RenderedChatPrompt>,
        native_tools: &RenderedToolInputs,
    ) -> Option<String> {
        let tools_requested = tool_calls_requested(request);
        let emulates = match native {
            Ok(native) => {
                tools_requested && tool_emulation::should_emulate_tool_calls(&native.metadata_json)
            }
            // Other kinds report the request itself, such as a rejected
            // attachment, and no rewriting of its messages answers them.
            Err(error) => {
                error.kind() == InferenceErrorKind::ServiceUnavailable
                    && (tools_requested || tool_emulation::has_tool_history(&request.messages))
                    && (tool_emulation::force_emulation_enabled()
                        || self.template_lacks_tool_support(request, options, marker, native_tools))
            }
        };
        if !emulates {
            return None;
        }
        if tools_requested {
            tool_emulation::build_emulation_instruction(request.tools.as_ref()?)
        } else {
            Some(tool_emulation::PAST_TOOL_CALLS_INSTRUCTION.to_string())
        }
    }

    /// Whether the template is known to lack tool support, read from one user
    /// message and the tools of the request when the conversation itself does
    /// not render. Otherwise the request keeps the error of the template, which
    /// names what it rejects. A template that rejects this rendering too says
    /// nothing about its tool support.
    fn template_lacks_tool_support(
        &self,
        request: &GenerationRequest,
        options: &ChatTemplateOptions,
        marker: &str,
        native_tools: &RenderedToolInputs,
    ) -> bool {
        let messages = [ChatMessage {
            role: "user".to_string(),
            content: Some(MessageContent::Text("hi".to_string())),
            extra: BTreeMap::new(),
        }];
        // The choice may be to call none, which hides the support. Any other
        // stays, so that an invalid one is still what the request reports.
        let tool_choice_json = native_tools.tool_choice_json.clone().filter(|_| {
            !request
                .tool_choice
                .as_ref()
                .is_some_and(tool_choice_is_none)
        });
        let tools = if request.tools.as_ref().is_some_and(has_requested_tools) {
            RenderedToolInputs {
                tools_json: native_tools.tools_json.clone(),
                chat_template_kwargs: native_tools.chat_template_kwargs.clone(),
                tool_choice_json,
            }
        } else {
            RenderedToolInputs {
                tools_json: Some(tool_emulation::SUPPORT_PROBE_TOOLS.to_string()),
                tool_choice_json,
                ..RenderedToolInputs::without_tools(options)
            }
        };
        self.render_chat_prompt(request, options, marker, Some(&messages), &tools)
            .is_ok_and(|rendered| {
                !tool_emulation::template_supports_native_tool_calls(&rendered.metadata_json)
            })
    }

    /// Renders the conversation with its tool calls and results as text, and
    /// returns the messages of that rendering with it. When the template
    /// rejects them, user messages that follow each other are joined and the
    /// rendering is tried once more.
    fn render_emulated_prompt(
        &self,
        request: &GenerationRequest,
        options: &ChatTemplateOptions,
        marker: &str,
        instruction: &str,
        no_tools: &RenderedToolInputs,
    ) -> InferenceResult<(Vec<ChatMessage>, RenderedChatPrompt)> {
        let mut messages =
            tool_emulation::rewrite_history_for_emulation(&request.messages, instruction);
        let first =
            match self.render_chat_prompt(request, options, marker, Some(&messages), no_tools) {
                Ok(rendered) => return Ok((messages, rendered)),
                Err(error) => error,
            };
        if !tool_emulation::join_consecutive_user_messages(&mut messages) {
            return Err(first);
        }
        match self.render_chat_prompt(request, options, marker, Some(&messages), no_tools) {
            Ok(rendered) => Ok((messages, rendered)),
            Err(_) => Err(first),
        }
    }

    /// Recurrent checkpoints resume at rendered message boundaries, so a
    /// text-only prompt that asks for an assistant turn renders its candidates.
    fn renders_recurrent_checkpoints(
        &self,
        options: &ChatTemplateOptions,
        rendered: &RenderedChatPrompt,
    ) -> bool {
        rendered.media.is_empty()
            && options.add_assistant
            && self
                .kv
                .as_ref()
                .is_some_and(|kv| kv.retains_recurrent_checkpoints())
    }

    /// The messages without the assistant-generation suffix.
    fn render_chat_prefix(
        &self,
        request: &GenerationRequest,
        options: &ChatTemplateOptions,
        marker: &str,
        messages: Option<&[ChatMessage]>,
        tool_inputs: &RenderedToolInputs,
    ) -> Option<String> {
        let mut prefix_options = options.clone();
        prefix_options.add_assistant = false;
        self.render_chat_prompt(request, &prefix_options, marker, messages, tool_inputs)
            .ok()
            .map(|rendered| rendered.prompt)
    }

    /// The leading system messages and an empty user turn, without the
    /// assistant-generation suffix.
    fn render_system_prefix(
        &self,
        request: &GenerationRequest,
        options: &ChatTemplateOptions,
        marker: &str,
        messages: &[ChatMessage],
        tool_inputs: &RenderedToolInputs,
    ) -> Option<String> {
        let prefix = system_prefix_messages(messages)?;
        self.render_chat_prefix(request, options, marker, Some(&prefix), tool_inputs)
    }

    /// Applies the chat template for the given messages. When `messages` is
    /// `None`, the request's own messages are used.
    fn render_chat_prompt(
        &self,
        request: &GenerationRequest,
        options: &ChatTemplateOptions,
        marker: &str,
        messages: Option<&[skippy_inference_api::generation::GenerationMessage]>,
        tool_inputs: &RenderedToolInputs,
    ) -> InferenceResult<RenderedChatPrompt> {
        let source_messages = messages.unwrap_or(&request.messages);
        let mut media = Vec::new();
        let template_messages = source_messages
            .iter()
            .map(|message| chat_message_generation_value(message, marker, &mut media))
            .collect::<InferenceResult<Vec<_>>>()?;
        // Short-lock reader pattern: clone the immutable reader and run the
        // template FFI on it, so template rendering never waits behind
        // decode's hold of the runtime mutex (and vice versa).
        let reader = self.model_reader();
        let result = render_with_null_content_retry(template_messages, |messages| {
            let messages_json = serde_json::to_string(messages).map_err(|error| {
                InferenceError::invalid_request(format!("serialize messages: {error}"))
            })?;
            reader
                .apply_chat_template_json(
                    &messages_json,
                    ChatTemplateJsonOptions {
                        add_assistant: options.add_assistant,
                        enable_thinking: options.enable_thinking,
                        reasoning_format: options.reasoning_format,
                        chat_template_kwargs: tool_inputs.chat_template_kwargs.clone(),
                        tools_json: tool_inputs.tools_json.clone(),
                        tool_choice_json: tool_inputs.tool_choice_json.clone(),
                        parallel_tool_calls: request.parallel_tool_calls.unwrap_or(true),
                        chat_template: options.chat_template.clone(),
                        use_jinja: options.use_jinja,
                        grammar: options.grammar.clone(),
                        json_schema: options.json_schema.clone(),
                        skip_chat_parsing: options.skip_chat_parsing,
                    },
                )
                .map_err(openai_backend_error)
        })?;
        crate::grammar_bounds::check_chat_metadata_grammar(&result.metadata_json)
            .map_err(InferenceError::invalid_request)?;
        Ok(RenderedChatPrompt {
            prompt: result.prompt,
            media,
            metadata_json: result.metadata_json,
        })
    }

    pub(super) fn parse_chat_output(
        &self,
        text: &str,
        request: &GenerationRequest,
        metadata: Option<&str>,
        is_partial: bool,
    ) -> InferenceResult<Option<ParsedChatMessage>> {
        let Some(metadata) = metadata else {
            return Ok(None);
        };
        let model = self.model_reader();
        self.parse_chat_output_with_reader(&model, text, request, metadata, is_partial)
    }

    pub(super) fn parse_chat_output_with_reader(
        &self,
        model: &skippy_runtime::StageModelReader,
        text: &str,
        request: &GenerationRequest,
        metadata: &str,
        is_partial: bool,
    ) -> InferenceResult<Option<ParsedChatMessage>> {
        if serde_json::from_str::<Value>(metadata)
            .ok()
            .and_then(|value| value.get("skip_chat_parsing").and_then(Value::as_bool))
            .unwrap_or(false)
        {
            return Ok(Some(ParsedChatMessage {
                content: Some(text.to_string()),
                reasoning_content: None,
                tool_calls: None,
            }));
        }

        // Emulation path: when tools were requested but the prompt was rendered
        // without native tool support, the model emitted TOOL_CALL text lines.
        // Parse those into OpenAI tool_calls instead of using the native parser.
        if tool_calls_requested(request)
            && !tool_emulation::template_supports_native_tool_calls(metadata)
        {
            return Ok(parse_emulated_chat_output(text, request, is_partial));
        }

        let parsed_json = model
            .parse_chat_response_json(text, metadata, is_partial)
            .map_err(openai_backend_error)?;
        Ok(parsed_chat_message_from_json(&parsed_json, request))
    }

    pub(super) fn tokenize(&self, prompt: &str) -> InferenceResult<Vec<i32>> {
        self.tokenize_with_options(prompt, true)
    }

    pub(super) fn tokenize_continuation(&self, text: &str) -> InferenceResult<Vec<i32>> {
        self.tokenize_with_options(text, false)
    }

    pub(super) fn tokenize_with_options(
        &self,
        text: &str,
        add_special: bool,
    ) -> InferenceResult<Vec<i32>> {
        // Hold the inference mutex only long enough to clone the immutable
        // reader; the tokenizer FFI runs on the reader, so decode can hold
        // the runtime lock concurrently without serializing tokenization
        // behind it (see render_chat_prompt for the same pattern).
        let reader = self.model_reader();
        reader
            .tokenize(text, add_special)
            .map_err(openai_text_error)
    }

    /// The immutable model: no runtime lock, so a request renders its template
    /// and tokenizes while a native batch runs.
    pub(in crate::frontend) fn model_reader(&self) -> skippy_runtime::StageModelReader {
        self.model.reader.clone()
    }

    pub(super) fn inject_hook_text_into_session(
        &self,
        session_id: &str,
        text: &str,
    ) -> InferenceResult<Option<i32>> {
        let token_ids = self.tokenize_continuation(text)?;
        if token_ids.is_empty() {
            return Ok(None);
        }
        if token_ids.len() > 1 {
            let mut runtime = lock_runtime(&self.runtime);
            runtime
                .prefill(session_id, &token_ids[..token_ids.len() - 1])
                .map_err(openai_backend_error)?;
        }
        Ok(token_ids.last().copied())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "generation hook runner threads session, hook request/runtime, counters, and signal state"
    )]
    pub(super) fn maybe_run_generation_hooks(
        &self,
        session_id: &str,
        hook_request: &mut Option<GenerationRequest>,
        hook_runtime: Option<&tokio::runtime::Handle>,
        decoded_tokens: usize,
        post_prefill_hook_checked: &mut bool,
        last_mid_generation_hook_at: &mut Option<usize>,
        token_signal: Option<TokenSignal>,
        signal_window: Option<GenerationSignalWindow>,
    ) -> InferenceResult<Option<i32>> {
        let Some(hooks) = self.hook_policy.as_ref() else {
            return Ok(None);
        };
        let Some(handle) = hook_runtime else {
            return Ok(None);
        };
        let Some(request) = hook_request.as_mut() else {
            return Ok(None);
        };
        if !chat_skippy_hooks_enabled(request) {
            return Ok(None);
        }

        if !*post_prefill_hook_checked {
            *post_prefill_hook_checked = true;
            if let Some(signal) = token_signal {
                let signals = PrefillHookSignals {
                    first_token_entropy: f64::from(signal.entropy),
                    first_token_margin: f64::from(signal.margin),
                };
                let outcome = handle.block_on(hooks.after_prefill(request, signals))?;
                apply_chat_hook_outcome(request, &outcome);
                if let Some(text) = hook_injected_text(&outcome) {
                    return self.inject_hook_text_into_session(session_id, &text);
                }
            }
        }

        let Some(window) = signal_window else {
            return Ok(None);
        };
        if !mid_generation_window_should_fire(decoded_tokens, last_mid_generation_hook_at, &window)
        {
            return Ok(None);
        }

        let signals = GenerationHookSignals {
            n_decoded: i64::try_from(decoded_tokens).unwrap_or(i64::MAX),
            window_tokens: window.token_count,
            mean_entropy: f64::from(window.mean_entropy),
            max_entropy: f64::from(window.max_entropy),
            mean_margin: f64::from(window.mean_margin),
            min_margin: f64::from(window.min_margin),
            high_entropy_count: window.high_entropy_count,
            repetition_count: window.repetition_count,
        };
        let outcome = handle.block_on(hooks.mid_generation(request, signals))?;
        *last_mid_generation_hook_at = Some(decoded_tokens);
        apply_chat_hook_outcome(request, &outcome);
        if let Some(text) = hook_injected_text(&outcome) {
            return self.inject_hook_text_into_session(session_id, &text);
        }
        Ok(None)
    }

    pub(super) fn generation_hooks_active(
        &self,
        hook_request: &Option<GenerationRequest>,
        hook_runtime: Option<&tokio::runtime::Handle>,
    ) -> bool {
        self.hook_policy.is_some()
            && hook_runtime.is_some()
            && hook_request.as_ref().is_some_and(chat_skippy_hooks_enabled)
    }
}

/// Parses generated text produced under tool-call emulation into a
/// [`ParsedChatMessage`]. During streaming (`is_partial`) the trailing
/// incomplete line is held back and tool calls are withheld, so a half-formed
/// `TOOL_CALL` marker is never streamed as content and calls are emitted once,
/// on finalization.
///
/// Unlike the native path, emulated tool calls are therefore *not* streamed
/// incrementally. The emulated parser only recognises a call once its JSON
/// object closes (`tool_emulation::parse_emulated_tool_calls`), so it has no
/// representation of a partially generated argument object to stream from;
/// streaming it needs a partial-JSON scanner, not a change to this gate.
pub(super) fn parse_emulated_chat_output(
    text: &str,
    request: &GenerationRequest,
    is_partial: bool,
) -> Option<ParsedChatMessage> {
    let allowed = request_allowed_tool_names(request);
    let partial_scan = is_partial.then(|| tool_emulation::partial_emulation_text(text));
    let scan_text = partial_scan.as_deref().unwrap_or(text);
    let parse = tool_emulation::parse_emulated_tool_calls(scan_text, &allowed);
    let tool_calls = if is_partial || parse.tool_calls.is_empty() {
        None
    } else {
        let mut calls = parse.tool_calls;
        if request.parallel_tool_calls == Some(false) {
            calls.truncate(1);
        }
        skippy_inference_api::ensure_tool_call_ids(&mut calls);
        Some(Value::Array(calls))
    };
    Some(ParsedChatMessage {
        content: parse.content,
        reasoning_content: None,
        tool_calls,
    })
}

/// Renders `messages`, and once more with `""` in place of each null `content`
/// when the first render fails. An assistant message that only calls tools has
/// a null `content`, and some templates read it as text. The others see it
/// unchanged, since a template may tell null from an empty string. When both
/// renders fail, the error is the one for the messages as sent.
pub(super) fn render_with_null_content_retry<T>(
    mut messages: Vec<Value>,
    mut render: impl FnMut(&[Value]) -> InferenceResult<T>,
) -> InferenceResult<T> {
    let first = match render(&messages) {
        Ok(rendered) => return Ok(rendered),
        Err(error) => error,
    };
    let mut replaced = false;
    for content in messages
        .iter_mut()
        .filter_map(|message| message.get_mut("content"))
        .filter(|content| content.is_null())
    {
        *content = Value::String(String::new());
        replaced = true;
    }
    if !replaced {
        return Err(first);
    }
    render(&messages).map_err(|_| first)
}

/// The text a `prefill_assistant` request asks the model to continue: the
/// last message, when the request set `prefill_assistant` and that message is
/// an assistant one with text-only content and no other field. `None` leaves
/// the request to the ordinary template rendering, which sees every field.
fn assistant_continuation(request: &GenerationRequest) -> Option<String> {
    request
        .extra
        .get("prefill_assistant")
        .filter(|value| !value.is_null())?;
    let last = request
        .messages
        .last()
        .filter(|message| message.role == "assistant" && message.extra.is_empty())?;
    let content = last.content.as_ref()?;
    let text_only = match content {
        MessageContent::Text(_) => true,
        MessageContent::Parts(parts) => parts.iter().all(|part| part.content_type == "text"),
        MessageContent::Other(_) => false,
    };
    if !text_only {
        return None;
    }
    // The same text the template would have rendered: parts joined by "\n".
    crate::frontend::message_content_to_generation_text(content, "", &mut Vec::new()).ok()
}

/// The prefill to continue, or `None` to keep the ordinary rendering: also
/// when a grammar or schema constrains the output or tools are requested
/// (neither the grammar nor the tool-call parser would see the text already
/// written), or nothing comes before the prefill.
fn continued_prefill(request: &GenerationRequest, options: &ChatTemplateOptions) -> Option<String> {
    if options.grammar.is_some()
        || options.json_schema.is_some()
        || tool_calls_requested(request)
        || request.messages.len() < 2
    {
        return None;
    }
    assistant_continuation(request)
}

/// Content for the probe turn: private-use characters, so it can't be read
/// as, or collide with, anything a template writes.
const CONTENT_PROBE: &str = "\u{E000}skippy-prefill-content-probe\u{E001}";

/// Whether the template puts message content right after the generation
/// prompt: the conversation rendered with [`CONTENT_PROBE`] as the last
/// assistant turn must read as the history's generation prompt followed by
/// the probe. Judged on the probe, never on the prefill's own bytes.
fn prefill_at_content_boundary(with_generation_prompt: &str, probe_render: &str) -> bool {
    probe_render
        .strip_prefix(with_generation_prompt)
        .is_some_and(|rest| rest.starts_with(CONTENT_PROBE))
}

/// Whether the rendered generation prompt ends inside a reasoning block: it
/// contains the template's thinking start tag and no end tag after it.
fn generation_prompt_opens_reasoning(metadata_json: Option<&str>) -> bool {
    let Some(metadata) = metadata_json.and_then(|json| serde_json::from_str::<Value>(json).ok())
    else {
        return false;
    };
    let prompt = metadata
        .get("generation_prompt")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let Some(start_tag) = metadata
        .get("thinking_start_tag")
        .and_then(Value::as_str)
        .filter(|tag| !tag.is_empty())
    else {
        return false;
    };
    let Some(opened) = prompt.rfind(start_tag) else {
        return false;
    };
    let after = &prompt[opened + start_tag.len()..];
    !metadata
        .get("thinking_end_tags")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|tag| !tag.is_empty())
        .any(|tag| after.contains(tag))
}

#[cfg(test)]
mod continuation_tests {
    use super::*;
    use skippy_inference_api::generation::GenerationMessage;

    fn request(messages: Vec<(&str, &str)>, prefill: bool) -> GenerationRequest {
        let mut request = GenerationRequest {
            messages: messages
                .into_iter()
                .map(|(role, content)| GenerationMessage {
                    role: role.into(),
                    content: Some(MessageContent::Text(content.into())),
                    extra: Default::default(),
                })
                .collect(),
            ..GenerationRequest::default()
        };
        if prefill {
            request
                .extra
                .insert("prefill_assistant".into(), Value::String("unused".into()));
        }
        request
    }

    #[test]
    fn a_prefilled_assistant_message_is_continued() {
        let request = request(vec![("user", "Count."), ("assistant", "1\n2\n")], true);
        assert_eq!(assistant_continuation(&request).as_deref(), Some("1\n2\n"));
    }

    #[test]
    fn without_prefill_or_an_assistant_tail_nothing_is_continued() {
        let history = request(vec![("user", "Hi."), ("assistant", "Hello.")], false);
        assert_eq!(assistant_continuation(&history), None);
        let user_last = request(vec![("user", "Hi.")], true);
        assert_eq!(assistant_continuation(&user_last), None);
    }

    #[test]
    fn text_parts_are_joined_as_the_template_would_and_other_parts_are_left_to_it() {
        let mut parts = request(vec![("user", "Count.")], true);
        parts.messages.push(GenerationMessage {
            role: "assistant".into(),
            content: Some(MessageContent::Parts(
                serde_json::from_value(serde_json::json!([
                    {"type": "text", "text": "first"},
                    {"type": "text", "text": "second"}
                ]))
                .unwrap(),
            )),
            extra: Default::default(),
        });
        assert_eq!(
            assistant_continuation(&parts).as_deref(),
            Some("first\nsecond")
        );
        if let Some(MessageContent::Parts(list)) = &mut parts.messages[1].content {
            list[1].content_type = "image_url".into();
        }
        assert_eq!(assistant_continuation(&parts), None);
    }

    #[test]
    fn a_constrained_output_or_an_empty_history_is_left_to_the_template() {
        let prefilled = request(vec![("user", "Give JSON."), ("assistant", "{")], true);
        let plain = ChatTemplateOptions::default();
        assert_eq!(continued_prefill(&prefilled, &plain).as_deref(), Some("{"));
        for options in [
            ChatTemplateOptions {
                json_schema: Some("{\"type\":\"object\"}".into()),
                ..ChatTemplateOptions::default()
            },
            ChatTemplateOptions {
                grammar: Some("root ::= \"x\"".into()),
                ..ChatTemplateOptions::default()
            },
        ] {
            assert_eq!(continued_prefill(&prefilled, &options), None);
        }
        let alone = request(vec![("assistant", "1\n")], true);
        assert_eq!(continued_prefill(&alone, &plain), None);
    }

    #[test]
    fn a_request_with_tools_is_left_to_the_template() {
        let mut with_tools = request(vec![("user", "Run it."), ("assistant", "TOOL_CALL ")], true);
        with_tools.tools = Some(serde_json::json!([
            {"type": "function", "function": {"name": "run", "parameters": {}}}
        ]));
        assert_eq!(
            continued_prefill(&with_tools, &ChatTemplateOptions::default()),
            None
        );
    }

    #[test]
    fn the_prefill_is_appended_only_where_the_template_puts_content() {
        // ChatML (Qwen): content follows the generation prompt directly.
        let chatml = "<|im_start|>user\nCount.<|im_end|>\n<|im_start|>assistant\n";
        assert!(prefill_at_content_boundary(
            chatml,
            &format!("{chatml}{CONTENT_PROBE}<|im_end|>\n")
        ));
        // Harmony (GPT-OSS): the generation prompt stops inside the header,
        // and the template writes a channel and a message tag before content.
        let harmony = "<|start|>user<|message|>Hi<|end|><|start|>assistant";
        assert!(!prefill_at_content_boundary(
            harmony,
            &format!("{harmony}<|channel|>final<|message|>{CONTENT_PROBE}<|end|>")
        ));
        // A template that writes anything else before the content.
        assert!(!prefill_at_content_boundary(
            chatml,
            &format!("{chatml}<think>\n\n</think>\n\n{CONTENT_PROBE}<|im_end|>\n")
        ));
        // History rendered differently once the probe is a turn.
        assert!(!prefill_at_content_boundary(
            chatml,
            &format!("<|im_start|>user\nCount!<|im_end|>\n<|im_start|>assistant\n{CONTENT_PROBE}")
        ));
    }

    #[test]
    fn a_short_prefill_that_starts_like_a_template_tag_is_not_taken_for_content() {
        // Judged on the prefill's bytes, "<" would match the start of
        // Harmony's `<|channel|>` and land inside the header. The probe can't.
        let harmony = "<|start|>user<|message|>Hi<|end|><|start|>assistant";
        let rendered_with_prefill = format!("{harmony}<|channel|>final<|message|><<|end|>");
        assert!(
            rendered_with_prefill
                .strip_prefix(harmony)
                .is_some_and(|rest| rest.starts_with('<')),
            "the collision this guards against"
        );
        assert!(!prefill_at_content_boundary(
            harmony,
            &format!("{harmony}<|channel|>final<|message|>{CONTENT_PROBE}<|end|>")
        ));
    }

    #[test]
    fn a_prefill_with_other_fields_is_left_to_the_template() {
        let mut with_tool_calls = request(vec![("user", "Run it."), ("assistant", "Sure.")], true);
        with_tool_calls.messages[1].extra.insert(
            "tool_calls".into(),
            serde_json::json!([{"id": "call_1", "type": "function"}]),
        );
        assert_eq!(assistant_continuation(&with_tool_calls), None);
    }

    fn metadata(generation_prompt: &str) -> String {
        serde_json::json!({
            "generation_prompt": generation_prompt,
            "thinking_start_tag": "<think>",
            "thinking_end_tags": ["</think>"],
        })
        .to_string()
    }

    #[test]
    fn an_open_reasoning_block_in_the_generation_prompt_is_detected() {
        assert!(generation_prompt_opens_reasoning(Some(&metadata(
            "<|im_start|>assistant\n<think>\n"
        ))));
        assert!(!generation_prompt_opens_reasoning(Some(&metadata(
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ))));
        assert!(!generation_prompt_opens_reasoning(Some(&metadata(
            "<|im_start|>assistant\n"
        ))));
        assert!(!generation_prompt_opens_reasoning(None));
    }
}

/// The leading system and developer messages and an empty user turn, when the
/// conversation has both. Every request with those system messages renders the
/// same tokens up to where the user's text begins.
fn system_prefix_messages(messages: &[ChatMessage]) -> Option<Vec<ChatMessage>> {
    let system = messages
        .iter()
        .take_while(|message| matches!(message.role.as_str(), "system" | "developer"))
        .count();
    (system > 0 && system < messages.len()).then(|| {
        let user = ChatMessage {
            role: "user".to_string(),
            content: Some(MessageContent::Text(String::new())),
            extra: BTreeMap::new(),
        };
        messages[..system]
            .iter()
            .cloned()
            .chain(std::iter::once(user))
            .collect()
    })
}

#[cfg(test)]
mod system_prefix_tests {
    use super::*;

    fn message(role: &str, text: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: Some(MessageContent::Text(text.to_string())),
            extra: BTreeMap::new(),
        }
    }

    #[test]
    fn system_messages_are_followed_by_an_empty_user_turn() {
        let conversation = [
            message("system", "rules"),
            message("developer", "tools"),
            message("user", "first question"),
            message("assistant", "answer"),
            message("user", "second question"),
        ];
        assert_eq!(
            system_prefix_messages(&conversation),
            Some(vec![
                message("system", "rules"),
                message("developer", "tools"),
                message("user", ""),
            ])
        );
    }

    #[test]
    fn conversations_without_both_parts_have_no_system_prefix() {
        assert_eq!(system_prefix_messages(&[message("user", "question")]), None);
        assert_eq!(system_prefix_messages(&[message("system", "rules")]), None);
        assert_eq!(system_prefix_messages(&[]), None);
    }
}
