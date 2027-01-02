//! Rendering a conversation that already holds tool calls and their results.

use super::*;
use crate::frontend::prompting::render_with_null_content_retry;
use skippy_inference_api::chat::ChatCompletionRequest;

/// The tool declaration and message loop of the chat template in the official
/// Qwen3 GGUF files. It looks for `</think>` in every assistant `content`.
const QWEN3_TEMPLATE: &str = r##"{%- if tools %}
    {{- "<|im_start|>system\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n" }}
{%- endif %}
{%- for message in messages %}
    {%- if message.role == "user" %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {%- set content = message.content %}
        {%- if '</think>' in message.content %}
            {%- set content = message.content.split('</think>')[-1].lstrip('\n') %}
        {%- endif %}
        {{- '<|im_start|>' + message.role + '\n' + content }}
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {%- if (loop.first and content) or (not loop.first) %}
                    {{- '\n' }}
                {%- endif %}
                {%- if tool_call.function %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {{- '<tool_call>\n{"name": "' }}
                {{- tool_call.name }}
                {{- '", "arguments": ' }}
                {%- if tool_call.arguments is string %}
                    {{- tool_call.arguments }}
                {%- else %}
                    {{- tool_call.arguments | tojson }}
                {%- endif %}
                {{- '}\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {{- '<|im_start|>user\n<tool_response>\n' + message.content + '\n</tool_response><|im_end|>\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}"##;

/// The message loop of the Gemma 3 chat template: no tool support, and user and
/// assistant turns must alternate.
const GEMMA3_TEMPLATE: &str = r##"{{ bos_token }}
{%- if messages[0]['role'] == 'system' -%}
    {%- set first_user_prefix = messages[0]['content'] + '\n\n' -%}
    {%- set loop_messages = messages[1:] -%}
{%- else -%}
    {%- set first_user_prefix = "" -%}
    {%- set loop_messages = messages -%}
{%- endif -%}
{%- for message in loop_messages -%}
    {%- if (message['role'] == 'user') != (loop.index0 % 2 == 0) -%}
        {{ raise_exception("Conversation roles must alternate user/assistant/user/assistant/...") }}
    {%- endif -%}
    {%- if (message['role'] == 'assistant') -%}
        {%- set role = "model" -%}
    {%- else -%}
        {%- set role = message['role'] -%}
    {%- endif -%}
    {{ '<start_of_turn>' + role + '\n' + (first_user_prefix if loop.first else "") }}
    {%- if message['content'] is string -%}
        {{ message['content'] | trim }}
    {%- else -%}
        {{ raise_exception("Invalid content type") }}
    {%- endif -%}
    {{ '<end_of_turn>\n' }}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{'<start_of_turn>model\n'}}
{%- endif -%}"##;

/// Stands for a template that reads every `content` as text.
fn rejects_null(messages: &[Value]) -> InferenceResult<String> {
    if messages.iter().any(|message| message["content"].is_null()) {
        return Err(InferenceError::backend("null content"));
    }
    Ok(serde_json::to_string(messages).unwrap())
}

fn tool_call_messages() -> Vec<Value> {
    vec![
        json!({"role": "user", "content": "What is the door code?"}),
        json!({"role": "assistant", "content": null, "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "lookup", "arguments": "{\"path\": \"notes.txt\"}"}
        }]}),
        json!({"role": "tool", "tool_call_id": "call_1", "content": "door code: 7341"}),
    ]
}

#[test]
fn null_content_is_rendered_as_empty_once_the_template_rejects_it() {
    let rendered = render_with_null_content_retry(tool_call_messages(), rejects_null).unwrap();
    let rendered: Vec<Value> = serde_json::from_str(&rendered).unwrap();
    let mut expected = tool_call_messages();
    expected[1]["content"] = json!("");
    assert_eq!(rendered, expected);
}

#[test]
fn a_template_that_takes_null_content_still_sees_it() {
    let mut seen = Vec::new();
    render_with_null_content_retry(tool_call_messages(), |messages| {
        seen.push(messages.to_vec());
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, [tool_call_messages()]);
}

#[test]
fn a_template_that_rejects_both_renders_reports_the_first_error() {
    let without_null = vec![json!({"role": "user", "content": "hi"})];
    for (messages, expected_renders) in [(tool_call_messages(), 2), (without_null, 1)] {
        let mut renders = 0;
        let error = render_with_null_content_retry::<()>(messages, |_| {
            renders += 1;
            Err(InferenceError::backend(format!("render {renders}")))
        })
        .unwrap_err();
        assert_eq!((error.message(), renders), ("render 1", expected_renders));
    }
}

/// The prompt for `messages` with one declared tool, through the renderer that
/// chat requests and token counts share.
fn prompt_text(
    backend: &StageOpenAiBackend,
    template: &str,
    messages: &[Value],
) -> InferenceResult<String> {
    prompt_text_with_tool_choice(backend, template, messages, json!("auto"))
}

fn prompt_text_with_tool_choice(
    backend: &StageOpenAiBackend,
    template: &str,
    messages: &[Value],
    tool_choice: Value,
) -> InferenceResult<String> {
    prompt_text_with(
        backend,
        template,
        messages,
        tool_choice,
        &json!([lookup_tool()]),
    )
}

fn lookup_tool() -> Value {
    json!({"type": "function", "function": {
        "name": "lookup",
        "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
    }})
}

fn prompt_text_with(
    backend: &StageOpenAiBackend,
    template: &str,
    messages: &[Value],
    tool_choice: Value,
    tools: &Value,
) -> InferenceResult<String> {
    let request: GenerationRequest = serde_json::from_value::<ChatCompletionRequest>(json!({
        "model": "test",
        "messages": messages,
        "tool_choice": tool_choice,
        "tools": tools
    }))
    .unwrap()
    .into();
    let options = ChatTemplateOptions {
        chat_template: Some(template.to_string()),
        ..ChatTemplateOptions::default()
    };
    backend
        .prepare_chat_prompt(&request, options)
        .map(|prompt| prompt.text)
}

/// The second turn of a tool conversation, with the assistant message exactly
/// as a tool-call response carries it.
#[test]
#[ignore = "requires SKIPPY_DECISION_MODEL: a real causal GGUF"]
fn the_qwen3_template_renders_a_tool_call_with_null_content() -> Result<()> {
    let backend = causal_decisions::backend()?;
    let prompt = prompt_text(&backend, QWEN3_TEMPLATE, &tool_call_messages())?;
    assert!(
        prompt.contains("<|im_start|>assistant\n<tool_call>\n{\"name\": \"lookup\""),
        "{prompt}"
    );
    assert!(
        prompt.contains("<tool_response>\ndoor code: 7341\n</tool_response>"),
        "{prompt}"
    );
    Ok(())
}

/// Two calls in one assistant message and both results, which Gemma 3 has no
/// role for.
#[test]
#[ignore = "requires SKIPPY_DECISION_MODEL: a real causal GGUF"]
fn a_template_without_tool_support_renders_the_turn_after_tool_calls() -> Result<()> {
    let backend = causal_decisions::backend()?;
    let one_result = tool_call_messages();
    let mut two_results = one_result.clone();
    two_results[1]["tool_calls"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "call_2",
            "type": "function",
            "function": {"name": "lookup", "arguments": "{\"path\": \"floor.txt\"}"}
        }));
    two_results.push(json!({"role": "tool", "tool_call_id": "call_2", "content": "floor: 3"}));

    let prompt = prompt_text(&backend, GEMMA3_TEMPLATE, &one_result)?;
    assert!(prompt.contains("- lookup: Read a file"), "{prompt}");
    assert!(
        prompt.contains("<start_of_turn>model\nTOOL_CALL {"),
        "{prompt}"
    );
    assert!(
        prompt.contains(
            "<start_of_turn>user\nTool result: door code: 7341<end_of_turn>\n<start_of_turn>model"
        ),
        "{prompt}"
    );

    let prompt = prompt_text(&backend, GEMMA3_TEMPLATE, &two_results)?;
    assert!(
        prompt.contains(
            "Tool result for \"call_1\": door code: 7341\n\n\
             Tool result for \"call_2\": floor: 3<end_of_turn>"
        ),
        "{prompt}"
    );

    for none in [json!("none"), json!({"type": "none"})] {
        let prompt = prompt_text_with_tool_choice(&backend, GEMMA3_TEMPLATE, &one_result, none)?;
        assert!(prompt.contains("# Earlier tool calls"), "{prompt}");
        assert!(!prompt.contains("- lookup: Read a file"), "{prompt}");
    }
    for call in [
        json!("required"),
        json!({"type": "function", "function": {"name": "lookup"}}),
    ] {
        let prompt = prompt_text_with_tool_choice(&backend, GEMMA3_TEMPLATE, &one_result, call)?;
        assert!(prompt.contains("- lookup: Read a file"), "{prompt}");
    }
    Ok(())
}

/// A conversation that cannot be rendered either way reports what the template
/// said about the messages as sent.
#[test]
#[ignore = "requires SKIPPY_DECISION_MODEL: a real causal GGUF"]
fn a_conversation_no_rendering_accepts_reports_the_native_error() -> Result<()> {
    let backend = causal_decisions::backend()?;
    // Two assistant messages in a row, which no rewriting joins.
    let mut messages = tool_call_messages();
    messages.insert(1, json!({"role": "assistant", "content": "Let me look."}));
    let error = prompt_text(&backend, GEMMA3_TEMPLATE, &messages).unwrap_err();
    assert!(error.message().contains("must alternate"), "{error}");

    // An invalid choice stays an error, with and without declared tools.
    for tools in [json!([lookup_tool()]), Value::Null] {
        for choice in [json!(7), json!("sometimes"), json!({"type": "sometimes"})] {
            let error = prompt_text_with(
                &backend,
                GEMMA3_TEMPLATE,
                &tool_call_messages(),
                choice,
                &tools,
            )
            .unwrap_err();
            assert!(error.message().contains("Invalid tool_choice"), "{error}");
        }
    }

    // Qwen3 has tool support: its error about the arguments is not hidden by a
    // rendering that would carry them as text.
    let mut messages = tool_call_messages();
    messages[1]["tool_calls"][0]["function"]["arguments"] = json!("[1");
    let strict_template = QWEN3_TEMPLATE.replace(
        "{%- for tool in tools %}",
        "{%- for tool in tools %}
        {%- if not tool.function.parameters.properties %}
            {{- raise_exception('a tool needs properties') }}
        {%- endif %}",
    );
    assert_ne!(strict_template, QWEN3_TEMPLATE);
    for template in [QWEN3_TEMPLATE, &strict_template] {
        let error = prompt_text(&backend, template, &messages).unwrap_err();
        assert!(error.message().contains("tool call arguments"), "{error}");
    }
    Ok(())
}
