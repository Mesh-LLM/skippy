//! Shared wire adapter for OpenAI upstreams (local, mesh, plugin and MoA).
use super::protocol::AnthropicMessagesStreamEvent;
use super::translate::{
    MessagesStreamAssembler, message_start_event, messages_response_from_generation,
    translate_stream_error_body,
};
use crate::{
    ChatCompletionChunk, ChatCompletionChunkChoice, ChatCompletionDelta, ChatCompletionResponse,
    FinishReason, InferenceError, Usage,
};
use serde_json::{Value, json};

fn usage(value: &Value) -> Usage {
    let count = |key| value[key].as_u64().unwrap_or(0).min(u64::from(u32::MAX)) as u32;
    let mut usage = Usage::new(count("prompt_tokens"), count("completion_tokens"));
    if let Some(cached) = value["prompt_tokens_details"]["cached_tokens"].as_u64() {
        usage = usage.with_cached_tokens(cached.min(u64::from(u32::MAX)) as u32);
    }
    usage
}

/// `"error": null` means the same as no `error` field.
fn has_error(value: &Value) -> bool {
    !value["error"].is_null()
}

pub fn translate_chat_value(value: &Value) -> Result<Value, InferenceError> {
    // An `error` field without an answer reports a failure, even when it is null.
    if has_error(value) || (value.get("error").is_some() && value["choices"][0].is_null()) {
        let event = translate_stream_error_body(value);
        return serde_json::to_value(event)
            .map_err(|error| InferenceError::internal(error.to_string()));
    }
    let choice = value["choices"]
        .as_array()
        .and_then(|choices| choices.first())
        .ok_or_else(|| InferenceError::internal("upstream completion has no choices"))?;
    let finish: Option<FinishReason> = serde_json::from_value(choice["finish_reason"].clone())
        .map_err(|error| InferenceError::internal(error.to_string()))?;
    let mut response = ChatCompletionResponse::new(
        value["model"].as_str().unwrap_or_default(),
        choice["message"]["content"].as_str().unwrap_or_default(),
        usage(&value["usage"]),
    );
    response.id = value["id"].as_str().unwrap_or("upstream").into();
    response.choices[0].finish_reason = finish;
    response.choices[0].message.tool_calls = choice["message"].get("tool_calls").cloned();
    serde_json::to_value(messages_response_from_generation(&response.into())?)
        .map_err(|error| InferenceError::internal(error.to_string()))
}

#[derive(Default)]
pub struct MessagesWireStream {
    assembler: MessagesStreamAssembler,
    started: bool,
    ended: bool,
}

impl MessagesWireStream {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn push(
        &mut self,
        data: &str,
    ) -> Result<Vec<AnthropicMessagesStreamEvent>, InferenceError> {
        if self.ended {
            return Ok(Vec::new());
        }
        if data == "[DONE]" {
            self.ended = true;
            let mut events = Vec::new();
            if !self.started {
                events.push(message_start_event("upstream", ""));
                self.started = true;
            }
            events.extend(self.assembler.finish(None));
            return Ok(events);
        }
        let value: Value = serde_json::from_str(data)
            .map_err(|error| InferenceError::internal(error.to_string()))?;
        if has_error(&value) {
            self.assembler.fail();
            self.ended = true;
            return Ok(vec![translate_stream_error_body(&value)]);
        }
        let mut events = Vec::new();
        let model = value["model"].as_str().unwrap_or_default();
        if !self.started {
            events.push(message_start_event(
                value["id"].as_str().unwrap_or("upstream"),
                model,
            ));
            self.started = true;
        }
        let mut chunk = ChatCompletionChunk::delta(model, "");
        chunk.choices.clear();
        if let Some(choices) = value["choices"].as_array() {
            for choice in choices {
                chunk.choices.push(ChatCompletionChunkChoice {
                    index: choice["index"].as_u64().unwrap_or(0) as u32,
                    delta: ChatCompletionDelta {
                        role: choice["delta"]["role"].as_str().map(|_| "assistant"),
                        content: choice["delta"]["content"].as_str().map(str::to_owned),
                        refusal: choice["delta"].get("refusal").cloned(),
                        reasoning_content: None,
                        tool_calls: choice["delta"].get("tool_calls").cloned(),
                    },
                    finish_reason: serde_json::from_value(choice["finish_reason"].clone())
                        .map_err(|error| InferenceError::internal(error.to_string()))?,
                    logprobs: None,
                });
            }
        }
        if value["usage"].is_object() {
            chunk.usage = Some(usage(&value["usage"]));
        }
        events.extend(self.assembler.absorb(&chunk.into()));
        Ok(events)
    }
    pub fn truncated(&mut self) -> Vec<AnthropicMessagesStreamEvent> {
        if self.ended {
            return Vec::new();
        }
        self.ended = true;
        self.assembler.fail();
        vec![translate_stream_error_body(
            &json!({"error":{"message":"upstream stream ended before completion"}}),
        )]
    }
}

/// Adapt a completed chat response using the same stream state as live chunks.
pub fn completion_events(
    value: &Value,
) -> Result<Vec<AnthropicMessagesStreamEvent>, InferenceError> {
    let choice = &value["choices"][0];
    // Without a choice there is no answer, so the stream must not end like a finished message.
    if has_error(value) || choice.is_null() {
        return Ok(vec![translate_stream_error_body(value)]);
    }
    let mut stream = MessagesWireStream::new();
    let mut delta = choice["message"].clone();
    if let Some(calls) = delta.get_mut("tool_calls").and_then(Value::as_array_mut) {
        for (index, call) in calls.iter_mut().enumerate() {
            call["index"] = json!(index);
        }
    }
    let chunk = json!({"id":value["id"], "model":value["model"], "usage":value["usage"],
        "choices":[{"index":0,"delta":delta,"finish_reason":choice["finish_reason"]}]});
    let mut events = stream.push(&chunk.to_string())?;
    events.extend(stream.push("[DONE]")?);
    Ok(events)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bare_done_still_emits_a_complete_anthropic_stream() {
        let events = MessagesWireStream::new().push("[DONE]").unwrap();
        assert!(matches!(
            events.first(),
            Some(AnthropicMessagesStreamEvent::MessageStart { .. })
        ));
        assert!(matches!(
            events.last(),
            Some(AnthropicMessagesStreamEvent::MessageStop {})
        ));
    }

    /// A good completion. `part` is `message` in an answer, `delta` in a chunk.
    fn completion(part: &str) -> Value {
        json!({
            "id": "chatcmpl-1",
            "model": "m",
            "choices": [{
                "index": 0,
                part: {"role": "assistant", "content": "hi"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1}
        })
    }

    fn with_error(part: &str, error: Value) -> Value {
        let mut value = completion(part);
        value["error"] = error;
        value
    }

    fn streamed(chunk: &Value) -> Vec<AnthropicMessagesStreamEvent> {
        let mut stream = MessagesWireStream::new();
        let mut events = stream.push(&chunk.to_string()).unwrap();
        events.extend(stream.push("[DONE]").unwrap());
        events
    }

    #[test]
    fn a_null_error_leaves_an_answer_unchanged() {
        let message = translate_chat_value(&with_error("message", Value::Null)).unwrap();
        assert_eq!(message["content"][0]["text"], "hi");
        assert_eq!(
            message,
            translate_chat_value(&completion("message")).unwrap()
        );
    }

    #[test]
    fn a_null_error_leaves_a_stream_chunk_unchanged() {
        assert_eq!(
            streamed(&with_error("delta", Value::Null)),
            streamed(&completion("delta"))
        );
    }

    #[test]
    fn a_null_error_leaves_a_replayed_answer_unchanged() {
        assert_eq!(
            completion_events(&with_error("message", Value::Null)).unwrap(),
            completion_events(&completion("message")).unwrap()
        );
    }

    #[test]
    fn a_null_error_without_a_choice_is_an_error_message() {
        for body in [
            json!({"error": null}),
            json!({"error": null, "choices": []}),
        ] {
            assert_eq!(
                translate_chat_value(&body).unwrap(),
                json!(translate_stream_error_body(&body)),
                "{body}"
            );
        }
        assert!(translate_chat_value(&json!({})).is_err());
    }

    #[test]
    fn a_replayed_body_without_a_choice_is_an_error() {
        for body in [
            json!({"error": null}),
            json!({"error": null, "choices": []}),
            json!({"choices": []}),
            json!({}),
        ] {
            assert_eq!(
                completion_events(&body).unwrap(),
                [translate_stream_error_body(&json!({}))],
                "{body}"
            );
        }
    }

    #[test]
    fn any_other_error_value_fails_the_answer() {
        for error in [
            json!({"type": "overloaded_error", "message": "busy"}),
            json!("text"),
            json!({}),
        ] {
            let expected = [translate_stream_error_body(&json!({"error": error}))];
            let answer = with_error("message", error.clone());
            assert_eq!(translate_chat_value(&answer).unwrap(), json!(expected[0]));
            assert_eq!(completion_events(&answer).unwrap(), expected);
            assert_eq!(streamed(&with_error("delta", error)), expected);
        }
    }
}
