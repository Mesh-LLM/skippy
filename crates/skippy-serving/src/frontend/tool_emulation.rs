//! Serving-side tool-call emulation for models whose chat template does not
//! support native tool calling.
//!
//! Small / non-tool-trained models handle the OpenAI `tools` field poorly: the
//! chat template either ignores the schemas or the model loops re-issuing the
//! same call. The serving node is the right place to fix this because it is the
//! only party that knows the actual **chat template capability** of the loaded
//! model — clients only know a model name.
//!
//! This module is a port of the approach proven in goose's local-inference
//! provider (text-convention emulation + tolerant parser). When a request
//! carries `tools` for a template that is not tool-capable, we:
//!
//! 1. **Adapt the request**: strip `tools`/`tool_choice` from the template
//!    input, inject a compact instruction (tool name + description + compact
//!    parameter schema) describing the `TOOL_CALL {json}` convention, and
//!    rewrite conversation history so the template never sees tool roles.
//! 2. **Parse the response**: scan output for `TOOL_CALL` lines and convert
//!    them into real OpenAI `tool_calls` with `finish_reason: "tool_calls"`.
//!    Parsing is tolerant of surrounding prose and `<think>` blocks.
//!
//! Detection is gated on template capability, not model size: a lean
//! tool-trained model (e.g. Qwen3-0.6B) keeps native tool calling and sees
//! **zero behavior change**.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};
use skippy_inference_api::{MessageContent, MessageContentPart, generation::GenerationMessage};

/// Marker a model is instructed to emit, on its own line, to request a tool
/// call. The remainder of the line is a JSON object `{"name", "arguments"}`.
pub(super) const TOOL_CALL_MARKER: &str = "TOOL_CALL";

/// The instruction for a conversation that holds tool calls while the request
/// lets the model call none.
pub(super) const PAST_TOOL_CALLS_INSTRUCTION: &str = "# Earlier tool calls\n\n\
     A line beginning with TOOL_CALL is a tool call that already ran, and a \
     message beginning with \"Tool result\" holds its output. No tool can be \
     called now: answer from what is there, in plain text.";

/// A `tools` value for asking a template whether it supports tool calling.
pub(super) const SUPPORT_PROBE_TOOLS: &str = r#"[{"type":"function","function":{"name":"probe","description":"Probe","parameters":{"type":"object","properties":{}}}}]"#;

/// Returns true when the loaded model's chat template natively supports tool
/// calling.
///
/// This is the standalone Skippy analogue of goose's
/// `template_result_supports_native_tool_calling`. goose reads llama.cpp's
/// `parse_tool_calls` + parser fields, but in Skippy's patched runtime
/// `parse_tool_calls` only reflects whether the request carried tools (it is
/// true for every tools request) and `chat_parser` is always a non-empty PEG
/// structure, so neither field distinguishes a tool-capable template.
///
/// Native tool templates expose either a sampling grammar trigger or semantic
/// `tool*` tags in the serialized PEG response parser. The latter matters for
/// formats such as Inkling: its PEG parser extracts tool calls, but it does not
/// install a lazy sampling grammar. A template with no native tool support (for
/// example SmolLM2-135M) exposes neither signal.
pub(super) fn template_supports_native_tool_calls(metadata_json: &str) -> bool {
    let Ok(metadata) = serde_json::from_str::<Value>(metadata_json) else {
        return false;
    };
    metadata
        .get("grammar_triggers")
        .and_then(Value::as_array)
        .is_some_and(|triggers| !triggers.is_empty())
        || chat_parser_has_tool_semantics(&metadata)
}

fn chat_parser_has_tool_semantics(metadata: &Value) -> bool {
    let Some(serialized_parser) = metadata.get("chat_parser").and_then(Value::as_str) else {
        return false;
    };
    let Ok(parser) = serde_json::from_str::<Value>(serialized_parser) else {
        return false;
    };
    parser
        .get("parsers")
        .and_then(Value::as_array)
        .is_some_and(|nodes| {
            nodes.iter().any(|node| {
                node.get("type").and_then(Value::as_str) == Some("tag")
                    && node
                        .get("tag")
                        .and_then(Value::as_str)
                        .is_some_and(|tag| tag == "tool" || tag.starts_with("tool-"))
            })
        })
}

/// Environment override, mirroring goose's `ToolCallingMode::ForceEmulated`.
/// When set to a truthy value, tool-call emulation is used even for templates
/// that natively support tool calling. Useful for testing the emulation path
/// against strong models and as an escape hatch when a native template
/// misbehaves.
const FORCE_EMULATION_ENV: &str = "SKIPPY_FORCE_TOOL_EMULATION";

/// Decides whether a tools request should be served via emulation rather than
/// the native template path. Emulation is used when the template does not
/// natively support tool calling, or when the force-emulation override is set.
pub(super) fn should_emulate_tool_calls(metadata_json: &str) -> bool {
    should_emulate_tool_calls_with_override(metadata_json, force_emulation_enabled())
}

fn should_emulate_tool_calls_with_override(metadata_json: &str, force_emulation: bool) -> bool {
    force_emulation || !template_supports_native_tool_calls(metadata_json)
}

#[expect(
    clippy::disallowed_methods,
    reason = "legacy env knob; migrate to RuntimeConfig/StageConfig"
)]
pub(super) fn force_emulation_enabled() -> bool {
    let value = std::env::var(FORCE_EMULATION_ENV).ok();
    force_emulation_value_enabled(value.as_deref())
}

fn force_emulation_value_enabled(value: Option<&str>) -> bool {
    value.is_some_and(|value| {
        let value = value.trim();
        !value.is_empty()
            && !value.eq_ignore_ascii_case("0")
            && !value.eq_ignore_ascii_case("false")
    })
}

/// Extracts the function objects from an OpenAI `tools` array value.
fn tool_functions(tools: &Value) -> Vec<&Map<String, Value>> {
    tools
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|tool| {
            tool.get("function")
                .and_then(Value::as_object)
                .or_else(|| tool.as_object())
        })
        .collect()
}

/// Renders a compact parameter schema (property name + type) for the emulation
/// instruction. Full JSON schemas overwhelm tiny models; name+type is the
/// signal that keeps them from hallucinating argument names.
fn compact_parameter_schema(function: &Map<String, Value>) -> Option<String> {
    let parameters = function
        .get("parameters")
        .or_else(|| function.get("input_schema"))?;
    let properties = parameters.get("properties").and_then(Value::as_object)?;
    let required: Vec<&str> = parameters
        .get("required")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    if properties.is_empty() {
        return Some("{}".to_string());
    }
    let mut rendered = Vec::new();
    for (name, schema) in properties {
        let ty = schema
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("string");
        let flag = if required.contains(&name.as_str()) {
            ""
        } else {
            "?"
        };
        rendered.push(format!("{name}{flag}: {ty}"));
    }
    Some(format!("{{{}}}", rendered.join(", ")))
}

/// Builds the emulation system instruction: the calling convention plus a
/// compact description of each available tool. Returns `None` when the tools
/// value carries no usable functions.
pub(super) fn build_emulation_instruction(tools: &Value) -> Option<String> {
    let functions = tool_functions(tools);
    if functions.is_empty() {
        return None;
    }
    let mut instruction = String::new();
    instruction.push_str(
        "# Tool calling\n\n\
         You can call tools. To call a tool, emit a single line beginning with ",
    );
    instruction.push_str(TOOL_CALL_MARKER);
    instruction.push_str(
        " followed by a JSON object with \"name\" and \"arguments\":\n\n\
         TOOL_CALL {\"name\": \"the_tool_name\", \"arguments\": {\"arg\": \"value\"}}\n\n\
         Emit the line exactly, on its own line, with valid JSON. Use the exact \
         argument names shown below. Call a tool only when it is needed; \
         otherwise answer normally.\n\n\
         ## Available tools\n\n",
    );
    for function in functions {
        let Some(name) = function.get("name").and_then(Value::as_str) else {
            continue;
        };
        let description = function
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        instruction.push_str("- ");
        instruction.push_str(name);
        if !description.is_empty() {
            instruction.push_str(": ");
            instruction.push_str(description);
        }
        if let Some(schema) = compact_parameter_schema(function) {
            instruction.push_str("\n  arguments: ");
            instruction.push_str(&schema);
        }
        instruction.push('\n');
    }
    Some(instruction)
}

/// Returns true once the generated text contains at least one complete emulated
/// tool call: a `TOOL_CALL` marker followed by a balanced JSON object. This
/// drives early generation stop (goose's `tool_call_emitted -> Stop`), so the
/// model does not ramble after emitting a call. `<think>` spans are ignored so
/// a marker inside reasoning does not stop generation prematurely.
pub(super) fn emulated_tool_call_complete(text: &str) -> bool {
    let scannable = strip_think_blocks(text);
    let mut search_from = 0;
    while let Some(marker_rel) = scannable[search_from..].find(TOOL_CALL_MARKER) {
        let after_marker = search_from + marker_rel + TOOL_CALL_MARKER.len();
        let rest = scannable[after_marker..]
            .trim_start()
            .trim_start_matches(':');
        if let Some(end) = balanced_json_object_end(rest) {
            // A complete JSON object with a name field is a complete call.
            if serde_json::from_str::<Value>(&rest[..end])
                .ok()
                .and_then(|value| {
                    value
                        .get("name")
                        .and_then(Value::as_str)
                        .map(|name| !name.trim().is_empty())
                })
                .unwrap_or(false)
            {
                return true;
            }
        }
        search_from = after_marker;
    }
    false
}

/// Returns the byte index just past the first balanced top-level `{...}` JSON
/// object at the start of `text` (after optional leading whitespace), or `None`
/// if the object is not yet complete. String contents and escapes are handled
/// so braces inside strings do not affect nesting.
fn balanced_json_object_end(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= bytes.len() || bytes[i] != b'{' {
        return None;
    }
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    while i < bytes.len() {
        let byte = bytes[i];
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
        } else {
            match byte {
                b'"' => in_string = true,
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(i + 1);
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

/// Flattens message content into plain text for history rewriting.
fn content_text(content: Option<&MessageContent>) -> String {
    content
        .and_then(skippy_inference_api::message_content_to_text)
        .unwrap_or_default()
}

/// Renders an assistant message's `tool_calls` (from history) back into the
/// `TOOL_CALL {json}` text convention so the template never sees tool roles.
/// A call whose id is in `named_ids` carries it.
fn assistant_tool_calls_as_text(
    extra: &BTreeMap<String, Value>,
    named_ids: &BTreeSet<&str>,
) -> Option<String> {
    let calls = extra.get("tool_calls").and_then(Value::as_array)?;
    let mut lines = Vec::new();
    for call in calls {
        let function = call.get("function").and_then(Value::as_object);
        let name = function
            .and_then(|function| function.get("name"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        if name.is_empty() {
            continue;
        }
        let arguments = function
            .and_then(|function| function.get("arguments"))
            .map(arguments_to_json_value)
            .unwrap_or(Value::Object(Map::new()));
        let mut payload = serde_json::json!({ "name": name, "arguments": arguments });
        if let Some(id) = call_id(call).filter(|id| named_ids.contains(id)) {
            payload["id"] = id.into();
        }
        lines.push(format!("{TOOL_CALL_MARKER} {payload}"));
    }
    if lines.is_empty() {
        None
    } else {
        Some(lines.join("\n"))
    }
}

fn call_id(call: &Value) -> Option<&str> {
    call.get("id").and_then(Value::as_str)
}

fn result_call_id(message: &GenerationMessage) -> Option<&str> {
    message.extra.get("tool_call_id").and_then(Value::as_str)
}

/// The ids of the calls that waited for their results together, as parallel
/// calls do. Their results can come in any order, so the text has to say which
/// call each one answers. The result of a lone call follows it and needs no id.
fn ids_of_concurrent_calls(messages: &[GenerationMessage]) -> BTreeSet<&str> {
    let mut waiting: Vec<Option<&str>> = Vec::new();
    let mut concurrent = BTreeSet::new();
    for message in messages {
        if message.role == "tool" {
            let id = result_call_id(message);
            if let Some(answered) = waiting.iter().position(|call| *call == id) {
                waiting.remove(answered);
            }
        } else if let Some(calls) = message.extra.get("tool_calls").and_then(Value::as_array) {
            waiting.extend(calls.iter().map(call_id));
            if waiting.len() > 1 {
                concurrent.extend(waiting.iter().flatten());
            }
        }
    }
    concurrent
}

/// Tool-call `arguments` on the wire may be a JSON string or an object. Return
/// a JSON value either way.
fn arguments_to_json_value(arguments: &Value) -> Value {
    match arguments {
        Value::String(text) => serde_json::from_str::<Value>(text).unwrap_or(Value::Object(
            std::iter::once(("_raw".to_string(), Value::String(text.clone()))).collect(),
        )),
        other => other.clone(),
    }
}

/// Rewrites conversation history so a non-tool-capable template never sees
/// `tool` roles or assistant `tool_calls`:
/// - assistant `tool_calls` become assistant text using the `TOOL_CALL`
///   convention (so the model sees its own prior calls in the same form),
/// - `role: "tool"` messages become `user` messages prefixed with
///   `Tool result:`, or `Tool result for "<id>":` when several calls waited for
///   their results together. Those calls then carry their id too.
///
/// The emulation instruction is prepended to (or merged into) the first system
/// message, or inserted as a new leading system message.
pub(super) fn rewrite_history_for_emulation(
    messages: &[GenerationMessage],
    instruction: &str,
) -> Vec<GenerationMessage> {
    let mut rewritten: Vec<GenerationMessage> = Vec::with_capacity(messages.len() + 1);
    let mut instruction_placed = false;
    let named_ids = ids_of_concurrent_calls(messages);

    for message in messages {
        match message.role.as_str() {
            "system" if !instruction_placed => {
                instruction_placed = true;
                let content = message.content.as_ref();
                let merged = if content_is_blank(content) {
                    MessageContent::Text(instruction.to_string())
                } else {
                    // Emulation frame takes the dominant leading position; the
                    // client's system content is preserved below it as context.
                    content_with_lead(&format!("{instruction}\n\n# Task context\n\n"), content)
                };
                rewritten.push(plain_message("system", merged));
            }
            "tool" => {
                let lead = match result_call_id(message).filter(|id| named_ids.contains(id)) {
                    Some(id) => format!("Tool result for {}: ", Value::from(id)),
                    None => "Tool result: ".to_string(),
                };
                let result = content_with_lead(&lead, message.content.as_ref());
                rewritten.push(plain_message("user", result));
            }
            "assistant" => {
                let content = message.content.as_ref();
                let content = match assistant_tool_calls_as_text(&message.extra, &named_ids) {
                    Some(tool_text) if content_is_blank(content) => MessageContent::Text(tool_text),
                    Some(tool_text) => content_with_tail(content, tool_text),
                    None => content_with_lead("", content),
                };
                rewritten.push(plain_message("assistant", content));
            }
            role => {
                rewritten.push(plain_message(
                    role,
                    content_with_lead("", message.content.as_ref()),
                ));
            }
        }
    }

    if !instruction_placed {
        let instruction = MessageContent::Text(instruction.to_string());
        rewritten.insert(0, plain_message("system", instruction));
    }

    rewritten
}

/// Whether the conversation already holds tool calls or their results.
pub(super) fn has_tool_history(messages: &[GenerationMessage]) -> bool {
    messages.iter().any(|message| {
        message.role == "tool"
            || message
                .extra
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|calls| !calls.is_empty())
    })
}

/// Joins messages of the user that follow each other, and returns whether there
/// were any. The results of parallel calls become such messages, and some
/// templates require user and assistant turns to alternate.
pub(super) fn join_consecutive_user_messages(messages: &mut Vec<GenerationMessage>) -> bool {
    let before = messages.len();
    messages.dedup_by(|next, kept| {
        if next.role != "user" || kept.role != "user" {
            return false;
        }
        kept.content = Some(joined_content(kept.content.as_ref(), next.content.as_ref()));
        true
    });
    messages.len() < before
}

/// `first` followed by `second`, keeping parts as [`content_with_lead`] does.
fn joined_content(
    first: Option<&MessageContent>,
    second: Option<&MessageContent>,
) -> MessageContent {
    match (content_with_lead("", first), content_with_lead("", second)) {
        (MessageContent::Text(first), MessageContent::Text(second)) => {
            MessageContent::Text(format!("{first}\n\n{second}"))
        }
        (first, second) => {
            MessageContent::Parts([content_parts(first), content_parts(second)].concat())
        }
    }
}

fn content_parts(content: MessageContent) -> Vec<MessageContentPart> {
    match content {
        MessageContent::Parts(parts) => parts,
        content => vec![text_part(content_text(Some(&content)))],
    }
}

/// Builds a minimal `GenerationMessage` with no extra fields, so the downstream
/// template sees only `role` + `content`.
fn plain_message(role: &str, content: MessageContent) -> GenerationMessage {
    GenerationMessage {
        role: role.to_string(),
        content: Some(content),
        extra: BTreeMap::new(),
    }
}

/// Whether the content has neither text nor any other part.
fn content_is_blank(content: Option<&MessageContent>) -> bool {
    let only_text = match content {
        Some(MessageContent::Parts(parts)) => parts.iter().all(is_text_part),
        _ => true,
    };
    only_text && content_text(content).trim().is_empty()
}

/// `content` with `lead` in front of it. Parts are kept in order, so an image
/// still reaches the model where the client placed it.
fn content_with_lead(lead: &str, content: Option<&MessageContent>) -> MessageContent {
    let mut parts = match content {
        Some(MessageContent::Parts(parts)) if !parts.iter().all(is_text_part) => parts.clone(),
        _ => return MessageContent::Text(format!("{lead}{}", content_text(content))),
    };
    if !lead.is_empty() {
        // Rendering joins the parts with a newline, which replaces the
        // separator that ends `lead`.
        let lead = lead.strip_suffix(['\n', ' ']).unwrap_or(lead);
        parts.insert(0, text_part(lead.to_string()));
    }
    MessageContent::Parts(parts)
}

/// `content` followed by `text`, keeping parts as [`content_with_lead`] does.
fn content_with_tail(content: Option<&MessageContent>, text: String) -> MessageContent {
    match content_with_lead("", content) {
        MessageContent::Parts(mut parts) => {
            parts.push(text_part(text));
            MessageContent::Parts(parts)
        }
        _ => MessageContent::Text(format!("{}\n{text}", content_text(content))),
    }
}

fn is_text_part(part: &MessageContentPart) -> bool {
    part.content_type == "text"
}

fn text_part(text: String) -> MessageContentPart {
    MessageContentPart {
        content_type: "text".to_string(),
        text: Some(text),
        extra: BTreeMap::new(),
    }
}

/// Result of parsing an emulated response: any prose content plus the parsed
/// tool calls (already in OpenAI wire shape, arguments as a JSON string).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct EmulatedParse {
    pub content: Option<String>,
    pub tool_calls: Vec<Value>,
}

/// Scans generated text for `TOOL_CALL {json}` lines and converts them to
/// OpenAI tool-call objects, tolerant of surrounding prose and `<think>`
/// blocks. Text that is not part of a recognized tool call is preserved as
/// `content`. Only calls whose name is in `allowed_names` are kept (empty means
/// allow all).
pub(super) fn parse_emulated_tool_calls(text: &str, allowed_names: &[String]) -> EmulatedParse {
    let scannable = strip_think_blocks(text);
    let mut tool_calls: Vec<Value> = Vec::new();
    // Content is whatever remains after removing each TOOL_CALL marker + its
    // JSON object. The marker can appear anywhere (line start, or right after a
    // reasoning marker like `<|channel>...channel|>`), so scan the whole text
    // rather than requiring the marker at the start of a line.
    let mut content = String::new();
    let mut cursor = 0;
    while let Some(marker_rel) = scannable[cursor..].find(TOOL_CALL_MARKER) {
        let marker_start = cursor + marker_rel;
        let after_marker = marker_start + TOOL_CALL_MARKER.len();
        let rest = &scannable[after_marker..];
        let json_start_trimmed = rest.trim_start().trim_start_matches(':');
        if let Some(end) = balanced_json_object_end(json_start_trimmed)
            && let Some(call) = parse_tool_call_json(&json_start_trimmed[..end], allowed_names)
        {
            content.push_str(&scannable[cursor..marker_start]);
            // Advance cursor past the consumed JSON object.
            let consumed = json_start_trimmed.as_ptr() as usize - scannable.as_ptr() as usize + end;
            cursor = consumed;
            tool_calls.push(call);
        } else {
            // Not a complete/valid call: keep the marker text as content and
            // move past it to avoid an infinite loop.
            content.push_str(&scannable[cursor..after_marker]);
            cursor = after_marker;
        }
    }
    content.push_str(&scannable[cursor..]);

    let content = {
        let trimmed = content.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    };

    EmulatedParse {
        content,
        tool_calls,
    }
}

/// Return generated text that is safe to expose during partial emulated
/// tool-call parsing.
///
/// Completed reasoning blocks are removed before marker detection. Once a
/// marker is visible, its payload remains private until final parsing emits a
/// structured call. Without a complete marker, only a trailing prefix that
/// could still grow into `TOOL_CALL` is retained.
pub(super) fn partial_emulation_text(text: &str) -> String {
    let mut scannable = strip_think_blocks(text);
    if let Some(marker_start) = scannable.find(TOOL_CALL_MARKER) {
        return scannable[..marker_start].to_string();
    }

    let max_prefix_len = TOOL_CALL_MARKER.len().min(scannable.len());
    for prefix_len in (1..=max_prefix_len).rev() {
        let Some(suffix) = scannable.get(scannable.len() - prefix_len..) else {
            continue;
        };
        if TOOL_CALL_MARKER.starts_with(suffix) {
            scannable.truncate(scannable.len() - prefix_len);
            return scannable;
        }
    }
    scannable
}

/// Removes `<think>...</think>` spans so a reasoning model's scratchpad never
/// triggers or hides a tool call. An unterminated `<think>` drops the rest.
fn strip_think_blocks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        let after = &rest[start + "<think>".len()..];
        match after.find("</think>") {
            Some(end) => rest = &after[end + "</think>".len()..],
            None => return out,
        }
    }
    out.push_str(rest);
    out
}

/// Parses a JSON object string into an OpenAI tool-call object if it carries a
/// non-empty `name` (and, when `allowed_names` is non-empty, an allowed one).
/// Returns the tool-call object without an id; downstream assembly assigns
/// `call_mesh_*` ids.
fn parse_tool_call_json(json_part: &str, allowed_names: &[String]) -> Option<Value> {
    let payload = serde_json::from_str::<Value>(json_part).ok()?;
    let name = payload.get("name").and_then(Value::as_str)?.trim();
    if name.is_empty() {
        return None;
    }
    if !allowed_names.is_empty() && !allowed_names.iter().any(|allowed| allowed == name) {
        return None;
    }
    let arguments = payload
        .get("arguments")
        .cloned()
        .unwrap_or(Value::Object(Map::new()));
    let arguments_string = match &arguments {
        Value::String(text) => text.clone(),
        other => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
    };
    Some(serde_json::json!({
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments_string,
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> GenerationMessage {
        GenerationMessage {
            role: role.to_string(),
            content: Some(MessageContent::Text(content.to_string())),
            extra: BTreeMap::new(),
        }
    }

    fn tools_value() -> Value {
        serde_json::json!([
            {
                "type": "function",
                "function": {
                    "name": "shell",
                    "description": "Run a shell command",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string"},
                            "timeout": {"type": "integer"}
                        },
                        "required": ["command"]
                    }
                }
            }
        ])
    }

    #[test]
    fn native_detection_uses_grammar_triggers_or_parser_semantics() {
        // Tool-capable template: applying it yields a tool-call grammar trigger.
        assert!(template_supports_native_tool_calls(
            r#"{"chat_format": 2, "grammar_triggers": [{"type": 1, "value": "<tool_call>"}]}"#
        ));
        let inkling_parser = serde_json::json!({
            "parsers": [
                {"type": "literal", "literal": "<|content_invoke_tool_json|>"},
                {"type": "tag", "child": 0, "tag": "tool-name"},
                {"type": "tag", "child": 0, "tag": "tool-args"}
            ],
            "rules": {},
            "root": 0
        });
        let inkling_metadata = serde_json::json!({
            "chat_format": 2,
            "grammar_triggers": [],
            "chat_parser": inkling_parser.to_string()
        });
        assert!(template_supports_native_tool_calls(
            &inkling_metadata.to_string()
        ));
        // Non-tool-capable template (e.g. SmolLM2-135M): empty grammar triggers.
        assert!(!template_supports_native_tool_calls(
            r#"{"chat_format": 2, "grammar_triggers": []}"#
        ));
        assert!(!template_supports_native_tool_calls(
            r#"{"grammar_triggers": [], "chat_parser": "{\"parsers\":[{\"type\":\"tag\",\"tag\":\"content\",\"child\":0}]}"}"#
        ));
        // Missing field or non-array is treated as non-native.
        assert!(!template_supports_native_tool_calls(
            r#"{"chat_format": 2}"#
        ));
        assert!(!template_supports_native_tool_calls("not json"));
    }

    #[test]
    fn should_emulate_follows_native_support_and_force_override() {
        let native = r#"{"grammar_triggers": [{"type": 1, "value": "<tool_call>"}]}"#;
        let non_native = r#"{"grammar_triggers": []}"#;
        // Default: emulate iff the template lacks native support.
        assert!(!should_emulate_tool_calls_with_override(native, false));
        assert!(should_emulate_tool_calls_with_override(non_native, false));
        // Force override makes even a native template emulate.
        assert!(should_emulate_tool_calls_with_override(native, true));
        // Falsey values do not force emulation.
        assert!(!force_emulation_value_enabled(None));
        assert!(!force_emulation_value_enabled(Some("")));
        assert!(!force_emulation_value_enabled(Some("0")));
        assert!(!force_emulation_value_enabled(Some("false")));
        assert!(force_emulation_value_enabled(Some("1")));
    }

    #[test]
    fn instruction_includes_compact_schema_with_required_flags() {
        let instruction = build_emulation_instruction(&tools_value()).unwrap();
        assert!(instruction.contains("TOOL_CALL"));
        assert!(instruction.contains("- shell: Run a shell command"));
        // Required arg has no marker; optional arg is flagged with `?`.
        assert!(instruction.contains("command: string"));
        assert!(instruction.contains("timeout?: integer"));
    }

    #[test]
    fn instruction_none_without_functions() {
        assert!(build_emulation_instruction(&serde_json::json!([])).is_none());
    }

    #[test]
    fn parse_single_tool_call() {
        let parse = parse_emulated_tool_calls(
            "Let me check.\nTOOL_CALL {\"name\": \"shell\", \"arguments\": {\"command\": \"ls\"}}",
            &[],
        );
        assert_eq!(parse.content.as_deref(), Some("Let me check."));
        assert_eq!(parse.tool_calls.len(), 1);
        let call = &parse.tool_calls[0];
        assert_eq!(call["function"]["name"], "shell");
        // arguments are serialized as a JSON string per OpenAI wire shape.
        let args: Value =
            serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["command"], "ls");
    }

    #[test]
    fn parse_ignores_marker_inside_think_block() {
        let parse = parse_emulated_tool_calls(
            "<think>\nTOOL_CALL {\"name\": \"shell\", \"arguments\": {}}\n</think>\nHello",
            &[],
        );
        assert!(parse.tool_calls.is_empty());
        assert_eq!(parse.content.as_deref(), Some("Hello"));
    }

    #[test]
    fn parse_tolerates_colon_after_marker() {
        let parse = parse_emulated_tool_calls(
            "TOOL_CALL: {\"name\": \"shell\", \"arguments\": {\"command\": \"pwd\"}}",
            &[],
        );
        assert_eq!(parse.tool_calls.len(), 1);
        assert_eq!(parse.tool_calls[0]["function"]["name"], "shell");
    }

    #[test]
    fn parse_filters_disallowed_names() {
        let parse = parse_emulated_tool_calls(
            "TOOL_CALL {\"name\": \"evil\", \"arguments\": {}}",
            &["shell".to_string()],
        );
        assert!(parse.tool_calls.is_empty());
        // Disallowed call falls back to content rather than vanishing.
        assert!(parse.content.is_some());
    }

    #[test]
    fn tool_call_complete_detects_balanced_json() {
        assert!(emulated_tool_call_complete(
            "TOOL_CALL {\"name\": \"shell\", \"arguments\": {\"command\": \"ls\"}}"
        ));
        // Incomplete JSON: not yet complete.
        assert!(!emulated_tool_call_complete(
            "TOOL_CALL {\"name\": \"shell\", \"arguments\": {\"command\": \"l"
        ));
        // Marker but no object yet.
        assert!(!emulated_tool_call_complete("Let me think. TOOL_CALL "));
        // Braces inside a string do not prematurely balance.
        assert!(emulated_tool_call_complete(
            "TOOL_CALL {\"name\": \"echo\", \"arguments\": {\"text\": \"a}b{c\"}}"
        ));
        // No marker at all.
        assert!(!emulated_tool_call_complete("just prose here"));
    }

    #[test]
    fn tool_call_complete_ignores_marker_in_think_block() {
        assert!(!emulated_tool_call_complete(
            "<think>TOOL_CALL {\"name\": \"shell\", \"arguments\": {}}</think>"
        ));
    }

    #[test]
    fn parse_plain_prose_has_no_tool_calls() {
        let parse = parse_emulated_tool_calls("Just a normal answer.", &[]);
        assert!(parse.tool_calls.is_empty());
        assert_eq!(parse.content.as_deref(), Some("Just a normal answer."));
    }

    #[test]
    fn parse_multiple_tool_calls() {
        let parse = parse_emulated_tool_calls(
            "TOOL_CALL {\"name\": \"shell\", \"arguments\": {\"command\": \"ls\"}}\n\
             TOOL_CALL {\"name\": \"shell\", \"arguments\": {\"command\": \"pwd\"}}",
            &[],
        );
        assert_eq!(parse.tool_calls.len(), 2);
        assert!(parse.content.is_none());
    }

    #[test]
    fn parse_malformed_json_is_treated_as_prose() {
        let parse = parse_emulated_tool_calls("TOOL_CALL {not valid json}", &[]);
        assert!(parse.tool_calls.is_empty());
        assert!(parse.content.is_some());
    }

    #[test]
    fn history_rewrite_merges_instruction_into_system() {
        let messages = vec![msg("system", "You are helpful."), msg("user", "hi")];
        let rewritten = rewrite_history_for_emulation(&messages, "INSTRUCTION");
        assert_eq!(rewritten.len(), 2);
        let system =
            skippy_inference_api::message_content_to_text(rewritten[0].content.as_ref().unwrap())
                .unwrap();
        assert!(system.contains("You are helpful."));
        assert!(system.contains("INSTRUCTION"));
        // Emulation frame leads; client system content is preserved below it.
        assert!(system.find("INSTRUCTION").unwrap() < system.find("You are helpful.").unwrap());
    }

    #[test]
    fn history_rewrite_inserts_system_when_absent() {
        let messages = vec![msg("user", "hi")];
        let rewritten = rewrite_history_for_emulation(&messages, "INSTRUCTION");
        assert_eq!(rewritten.len(), 2);
        assert_eq!(rewritten[0].role, "system");
        assert_eq!(rewritten[1].role, "user");
    }

    #[test]
    fn history_rewrite_converts_tool_role_to_user() {
        let messages = vec![msg("tool", "exit 0")];
        let rewritten = rewrite_history_for_emulation(&messages, "I");
        // system instruction + rewritten tool message
        let tool_msg = rewritten.iter().find(|m| m.role == "user").unwrap();
        let text =
            skippy_inference_api::message_content_to_text(tool_msg.content.as_ref().unwrap())
                .unwrap();
        assert!(text.starts_with("Tool result: exit 0"));
    }

    #[test]
    fn tool_history_is_a_call_or_a_result() {
        let assistant = |tool_calls: Value| GenerationMessage {
            extra: BTreeMap::from([("tool_calls".to_string(), tool_calls)]),
            ..msg("assistant", "")
        };
        assert!(has_tool_history(&[msg("user", "hi"), msg("tool", "ok")]));
        assert!(has_tool_history(&[assistant(serde_json::json!([{
            "type": "function",
            "function": {"name": "shell", "arguments": "{}"}
        }]))]));
        assert!(!has_tool_history(&[
            msg("user", "hi"),
            assistant(Value::Null),
            assistant(serde_json::json!([])),
        ]));
    }

    #[test]
    fn consecutive_user_messages_join_into_one_turn() {
        let mut messages = vec![
            msg("system", "I"),
            msg("user", "read both"),
            msg("assistant", "TOOL_CALL"),
            msg("user", "Tool result: a"),
            msg("user", "Tool result: b"),
            msg("user", "go on"),
        ];
        assert!(join_consecutive_user_messages(&mut messages));
        assert_eq!(
            messages,
            [
                msg("system", "I"),
                msg("user", "read both"),
                msg("assistant", "TOOL_CALL"),
                msg("user", "Tool result: a\n\nTool result: b\n\ngo on"),
            ]
        );
        assert!(!join_consecutive_user_messages(&mut messages));
    }

    #[test]
    fn joined_user_messages_keep_their_images_in_order() {
        let image = |name: &str| MessageContentPart {
            content_type: "image_url".to_string(),
            text: None,
            extra: BTreeMap::from([("image_url".to_string(), serde_json::json!({"url": name}))]),
        };
        let user = |parts: Vec<MessageContentPart>| GenerationMessage {
            content: Some(MessageContent::Parts(parts)),
            ..msg("user", "")
        };
        let mut messages = vec![
            msg("assistant", "TOOL_CALL"),
            msg("user", "Tool result: a"),
            user(vec![text_part("Tool result:".to_string()), image("b")]),
            user(vec![image("c")]),
            msg("user", "compare them"),
        ];
        assert!(join_consecutive_user_messages(&mut messages));
        assert_eq!(
            messages,
            [
                msg("assistant", "TOOL_CALL"),
                user(vec![
                    text_part("Tool result: a".to_string()),
                    text_part("Tool result:".to_string()),
                    image("b"),
                    image("c"),
                    text_part("compare them".to_string()),
                ]),
            ]
        );
    }

    fn calls(ids: &[&str]) -> GenerationMessage {
        let calls: Vec<Value> = ids
            .iter()
            .map(|id| {
                serde_json::json!({
                    "id": id,
                    "type": "function",
                    "function": {"name": "lookup", "arguments": {"path": format!("{id}.txt")}}
                })
            })
            .collect();
        GenerationMessage {
            content: None,
            extra: [("tool_calls".to_string(), Value::from(calls))].into(),
            ..msg("assistant", "")
        }
    }

    fn result(id: &str, content: &str) -> GenerationMessage {
        GenerationMessage {
            extra: [("tool_call_id".to_string(), Value::from(id))].into(),
            ..msg("tool", content)
        }
    }

    fn rewritten_texts(messages: &[GenerationMessage]) -> Vec<String> {
        rewrite_history_for_emulation(messages, "I")[1..]
            .iter()
            .map(|message| content_text(message.content.as_ref()))
            .collect()
    }

    #[test]
    fn results_of_parallel_calls_name_the_call_they_answer() {
        let in_order = [calls(&["a", "b"]), result("a", "7341"), result("b", "3")];
        let reversed = [calls(&["a", "b"]), result("b", "3"), result("a", "7341")];
        let swapped = [calls(&["a", "b"]), result("b", "7341"), result("a", "3")];

        let texts = rewritten_texts(&in_order);
        for (line, id) in texts[0].lines().zip(["a", "b"]) {
            let call: Value =
                serde_json::from_str(line.strip_prefix(TOOL_CALL_MARKER).unwrap()).unwrap();
            assert_eq!(call["id"], id);
            assert_eq!(call["arguments"]["path"], format!("{id}.txt"));
        }
        assert_eq!(
            texts[1..],
            ["Tool result for \"a\": 7341", "Tool result for \"b\": 3"]
        );
        assert_eq!(
            rewritten_texts(&reversed)[1..],
            ["Tool result for \"b\": 3", "Tool result for \"a\": 7341"]
        );
        assert_ne!(rewritten_texts(&swapped), texts);
    }

    #[test]
    fn calls_made_one_at_a_time_carry_no_id() {
        let texts = rewritten_texts(&[
            calls(&["a"]),
            result("a", "7341"),
            calls(&["b"]),
            result("b", "3"),
        ]);
        assert!(!texts[0].contains("\"id\""), "{texts:?}");
        assert!(!texts[2].contains("\"id\""), "{texts:?}");
        assert_eq!(texts[1], "Tool result: 7341");
        assert_eq!(texts[3], "Tool result: 3");
    }

    #[test]
    fn history_rewrite_converts_assistant_tool_calls_to_text() {
        let mut extra = BTreeMap::new();
        extra.insert(
            "tool_calls".to_string(),
            serde_json::json!([{
                "type": "function",
                "function": {"name": "shell", "arguments": "{\"command\": \"ls\"}"}
            }]),
        );
        let assistant = GenerationMessage {
            role: "assistant".to_string(),
            content: None,
            extra,
        };
        let rewritten = rewrite_history_for_emulation(&[assistant], "I");
        let asst = rewritten.iter().find(|m| m.role == "assistant").unwrap();
        let text =
            skippy_inference_api::message_content_to_text(asst.content.as_ref().unwrap()).unwrap();
        assert!(text.contains("TOOL_CALL"));
        assert!(text.contains("\"name\":\"shell\""));
        assert!(text.contains("\"command\":\"ls\""));
        // Rewritten message must not leak the raw tool_calls field to the template.
        assert!(!asst.extra.contains_key("tool_calls"));
    }
}
