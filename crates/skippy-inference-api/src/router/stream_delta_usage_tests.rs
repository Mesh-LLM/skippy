use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use axum::{body::Body, http::Request};
use futures_util::stream;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use super::*;
use crate::{
    FinishReason, ModelObject,
    generation::{GenerationEvent, GenerationEventStream, GenerationRequest, GenerationResponse},
};

/// Streams two content deltas, and states usage on them when the request
/// context asks for it.
#[derive(Default)]
struct CountingBackend {
    /// End the stream after the content deltas, without a finish or a usage
    /// event.
    truncated: bool,
}

#[async_trait]
impl InferenceBackend for CountingBackend {
    async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
        Ok(vec![ModelObject::new("counting")])
    }

    async fn chat_completion(
        &self,
        request: GenerationRequest,
    ) -> InferenceResult<GenerationResponse> {
        Ok(GenerationResponse::new(
            request.model,
            "one two",
            Usage::new(3, 5),
        ))
    }

    async fn chat_completion_stream(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        let model = request.model;
        let delta = |text: &str, tokens: u32| {
            if context.wants_stream_delta_usage() {
                GenerationEvent::delta_with_usage(model.clone(), text, Usage::new(3, tokens))
            } else {
                GenerationEvent::delta(model.clone(), text)
            }
        };
        let mut events = vec![
            Ok(delta("one", 2)),
            Ok(delta(" two", 5)),
            Ok(GenerationEvent::done_with_reason(
                model.clone(),
                FinishReason::Stop,
            )),
            Ok(GenerationEvent::usage(model.clone(), Usage::new(3, 5))),
        ];
        if self.truncated {
            events.truncate(2);
        }
        Ok(Box::pin(stream::iter(events)))
    }
}

/// The usage of every completed response the frontend reports.
#[derive(Default)]
struct CompletedUsage(Mutex<Vec<crate::InferenceUsage>>);

impl InferenceLifecycleObserver for CompletedUsage {
    fn observe(&self, event: &InferenceLifecycleEvent) {
        if let InferenceLifecycleEvent::ResponseCompleted { usage, .. } = event {
            self.0.lock().unwrap().push(*usage);
        }
    }
}

/// The chunks of a streamed chat answer to `body`, sent with
/// `x-stream-delta-usage: {header}` when there is one.
async fn chunks(header: Option<&str>, extra: Value) -> Vec<Value> {
    chunks_from(
        router_for(Arc::new(CountingBackend::default())),
        header,
        extra,
    )
    .await
}

async fn chunks_from(app: Router, header: Option<&str>, extra: Value) -> Vec<Value> {
    let mut body = json!({
        "model": "counting",
        "messages": [{"role": "user", "content": "count"}],
        "stream": true,
    });
    for (key, value) in extra.as_object().unwrap() {
        body[key.as_str()] = value.clone();
    }
    let mut request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json");
    if let Some(value) = header {
        request = request.header("x-stream-delta-usage", value);
    }
    let response = app
        .oneshot(request.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8(bytes.to_vec())
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).unwrap())
        .collect()
}

/// `(content, completion_tokens)` of every chunk that carries text.
fn counted(chunks: &[Value]) -> Vec<(&str, Option<u64>)> {
    chunks
        .iter()
        .filter_map(|chunk| {
            let content = chunk["choices"][0]["delta"]["content"].as_str()?;
            (!content.is_empty()).then(|| (content, chunk["usage"]["completion_tokens"].as_u64()))
        })
        .collect()
}

#[tokio::test]
async fn content_chunks_state_usage_when_the_header_asks() {
    let chunks = chunks(Some("1"), json!({})).await;
    assert_eq!(
        counted(&chunks),
        vec![("one", Some(2)), (" two", Some(5))],
        "the count travels with the text it covers"
    );
    // The caller did not set include_usage: no other chunk has the key.
    for chunk in &chunks {
        let has_text = chunk["choices"][0]["delta"]["content"]
            .as_str()
            .is_some_and(|content| !content.is_empty());
        assert_eq!(chunk.get("usage").is_some(), has_text, "{chunk}");
        // The cached prompt tokens are not known here, so none are claimed.
        assert!(chunk["usage"].get("prompt_tokens_details").is_none());
    }
}

#[tokio::test]
async fn content_chunks_state_no_usage_unless_asked() {
    for header in [None, Some("0"), Some("yes")] {
        let chunks = chunks(header, json!({})).await;
        assert_eq!(counted(&chunks), vec![("one", None), (" two", None)]);
        assert!(chunks.iter().all(|chunk| chunk.get("usage").is_none()));
    }
}

#[tokio::test]
async fn include_usage_keeps_its_final_chunk_beside_the_counts() {
    let chunks = chunks(
        Some("1"),
        json!({"stream_options": {"include_usage": true}}),
    )
    .await;
    assert_eq!(counted(&chunks), vec![("one", Some(2)), (" two", Some(5))]);
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"], json!([]));
    assert_eq!(last["usage"]["completion_tokens"], 5);
}

/// A count on a content chunk covers part of the answer, so only the final
/// usage event is reported as the usage of the response.
#[tokio::test]
async fn observers_get_only_the_final_usage() {
    for (truncated, expected) in [(false, vec![5]), (true, vec![])] {
        let observer = Arc::new(CompletedUsage::default());
        let app = router_for_with_config(
            Arc::new(CountingBackend { truncated }),
            InferenceFrontendConfig::default().with_lifecycle_observer(observer.clone()),
        );
        let chunks = chunks_from(app, Some("1"), json!({})).await;
        assert_eq!(counted(&chunks), vec![("one", Some(2)), (" two", Some(5))]);
        let completed: Vec<u32> = observer
            .0
            .lock()
            .unwrap()
            .iter()
            .map(|usage| usage.completion_tokens)
            .collect();
        assert_eq!(completed, expected, "truncated: {truncated}");
    }
}

/// Several choices share one stream, so one count cannot say which choice's
/// text it covers. The header changes nothing there, and no text is lost.
#[tokio::test]
async fn several_choices_state_no_counts() {
    let chunks = chunks(Some("1"), json!({"n": 2})).await;
    assert_eq!(
        counted(&chunks),
        vec![("one", None), (" two", None), ("one", None), (" two", None)]
    );
}
