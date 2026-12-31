use std::num::NonZeroU32;

use futures_util::StreamExt;
use serde_json::json;
use skippy_inference_api::generation::GenerationRequest;
use skippy_inference_api::{
    ChatCompletionRequest, CompletionRequest, FinishReason, InferenceBackend, InferenceErrorKind,
    InferenceRequestContext,
};

use super::TableBackend;
use crate::table::Table;

const MODEL: &str = "table-example";

fn backend(context: u32) -> TableBackend {
    let table = Table::parse(include_bytes!("../../fixtures/english.sktbl")).unwrap();
    TableBackend::new(
        MODEL.to_owned(),
        table,
        NonZeroU32::new(context).unwrap(),
        NonZeroU32::new(512).unwrap(),
    )
}

fn chat(body: serde_json::Value) -> GenerationRequest {
    let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
    GenerationRequest::from(request)
}

fn completion(body: serde_json::Value) -> CompletionRequest {
    serde_json::from_value(body).unwrap()
}

/// Collects a completion stream into its text, finish reason and usage.
async fn run_completion(
    backend: &TableBackend,
    request: CompletionRequest,
) -> (Vec<String>, Option<FinishReason>, (u32, u32, u32)) {
    let mut stream = backend
        .completion_stream(request, InferenceRequestContext::new())
        .await
        .unwrap();
    let (mut pieces, mut finish, mut usage) = (Vec::new(), None, (0, 0, 0));
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.unwrap();
        if let Some(choice) = chunk.choices.first() {
            if !choice.text.is_empty() {
                pieces.push(choice.text.clone());
            }
            finish = finish.or(choice.finish_reason);
        }
        if let Some(u) = chunk.usage {
            usage = (u.prompt_tokens, u.completion_tokens, u.total_tokens);
        }
    }
    (pieces, finish, usage)
}

#[tokio::test]
async fn completion_streams_one_scalar_per_delta() {
    let request = completion(json!({"model": MODEL, "prompt": "hello"}));
    let (pieces, finish, usage) = run_completion(&backend(4096), request).await;
    assert_eq!(pieces, ["w", "o", "r", "l", "d"]);
    assert_eq!(finish, Some(FinishReason::Stop));
    assert_eq!(usage, (5, 5, 10));
}

#[tokio::test]
async fn output_limit_finishes_with_length() {
    let request = completion(json!({"model": MODEL, "prompt": "hello", "max_tokens": 2}));
    let (pieces, finish, usage) = run_completion(&backend(4096), request).await;
    assert_eq!(pieces, ["w", "o"]);
    assert_eq!(finish, Some(FinishReason::Length));
    assert_eq!(usage, (5, 2, 7));
}

#[tokio::test]
async fn context_room_finishes_with_length() {
    let request = completion(json!({"model": MODEL, "prompt": "hello"}));
    let (pieces, finish, usage) = run_completion(&backend(8), request).await;
    assert_eq!(pieces.concat(), "wor");
    assert_eq!(finish, Some(FinishReason::Length));
    assert_eq!(usage, (5, 3, 8));
}

#[tokio::test]
async fn prompt_without_room_for_output_is_refused_and_not_counted() {
    let body = json!({"model": MODEL, "messages": [{"role": "user", "content": "hello"}]});
    for context in [4, 5] {
        let backend = backend(context);
        let request = completion(json!({"model": MODEL, "prompt": "hello"}));
        let refused = backend
            .completion_stream(request, InferenceRequestContext::new())
            .await
            .err()
            .unwrap();
        let uncounted = backend
            .count_chat_tokens(chat(body.clone()))
            .await
            .unwrap_err();
        for error in [refused, uncounted] {
            assert_eq!(error.kind(), InferenceErrorKind::ContextLengthExceeded);
        }
    }
}

#[tokio::test]
async fn chat_counts_and_streams_the_user_message() {
    let backend = backend(4096);
    let body = json!({"model": MODEL, "messages": [{"role": "user", "content": "hello"}]});
    assert_eq!(
        backend.count_chat_tokens(chat(body.clone())).await.unwrap(),
        5
    );
    let mut stream = backend
        .chat_completion_stream(chat(body), InferenceRequestContext::new())
        .await
        .unwrap();
    let mut text = String::new();
    let mut usage = None;
    while let Some(event) = stream.next().await {
        let event = event.unwrap();
        if let Some(content) = event.choices.first().and_then(|c| c.delta.content.clone()) {
            text.push_str(&content);
        }
        usage = usage.or(event.usage);
    }
    assert_eq!(text, "world");
    assert_eq!(usage.unwrap().total_tokens, 10);
}

#[tokio::test]
async fn cancellation_ends_the_stream_with_an_error() {
    let context = InferenceRequestContext::new();
    let request = completion(json!({"model": MODEL, "prompt": "test"}));
    let mut stream = backend(4096)
        .completion_stream(request, context.clone())
        .await
        .unwrap();
    assert!(stream.next().await.unwrap().is_ok());
    context.cancellation_token().cancel();
    let error = stream.next().await.unwrap().err().unwrap();
    assert_eq!(error.kind(), InferenceErrorKind::Cancelled);
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn unknown_prompt_is_an_explicit_error() {
    let request = completion(json!({"model": MODEL, "prompt": "unknown"}));
    let error = backend(4096)
        .completion_stream(request, InferenceRequestContext::new())
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind(), InferenceErrorKind::InvalidRequest);
}

#[tokio::test]
async fn unsupported_chat_shapes_are_refused() {
    let backend = backend(4096);
    let bodies = [
        json!({"model": MODEL, "messages": [{"role": "system", "content": "hello"}]}),
        json!({"model": MODEL, "messages": [
            {"role": "user", "content": "hello"}, {"role": "user", "content": "bye"}]}),
        json!({"model": MODEL, "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hello"}]}]}),
        json!({"model": MODEL, "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0.7}),
        json!({"model": MODEL, "messages": [{"role": "user", "content": "hello"}],
            "tools": []}),
        json!({"model": MODEL, "messages": [{"role": "user", "content": "hello"}],
            "stop": "x"}),
    ];
    for body in bodies {
        let error = backend.count_chat_tokens(chat(body.clone())).await.err();
        assert_eq!(
            error.map(|e| e.kind()),
            Some(InferenceErrorKind::UnsupportedFeature),
            "{body}"
        );
    }
}

#[test]
fn unsupported_completion_shapes_are_refused() {
    let backend = backend(4096);
    let unsupported = InferenceErrorKind::UnsupportedFeature;
    let cases = [
        (
            json!({"model": MODEL, "prompt": ["hello", "bye"]}),
            unsupported,
        ),
        (json!({"model": MODEL, "prompt": [1, 2]}), unsupported),
        (
            json!({"model": MODEL, "prompt": "hello", "top_p": 0.5}),
            unsupported,
        ),
        (
            json!({"model": MODEL, "prompt": "hello", "seed": 1}),
            unsupported,
        ),
        (
            json!({"model": MODEL, "prompt": "hello", "n": 2}),
            unsupported,
        ),
        (
            json!({"model": MODEL, "prompt": "hello", "extra": true}),
            unsupported,
        ),
        (
            json!({"model": MODEL, "prompt": "hello", "max_tokens": 0}),
            InferenceErrorKind::InvalidRequest,
        ),
        (
            json!({"model": "other", "prompt": "hello"}),
            InferenceErrorKind::NotFound,
        ),
    ];
    for (body, kind) in cases {
        let error = backend.validate_completion(&completion(body.clone())).err();
        assert_eq!(error.map(|e| e.kind()), Some(kind), "{body}");
    }
}
