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
    let request: GenerationRequest = serde_json::from_value::<ChatCompletionRequest>(json!({
        "model": "test",
        "messages": messages,
        "tools": [{"type": "function", "function": {
            "name": "lookup",
            "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
        }}]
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
