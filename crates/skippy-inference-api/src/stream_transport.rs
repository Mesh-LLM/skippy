//! Minimal local streaming mode and session-stream seam.
//!
//! Used behind `--experimental-streaming` to move in-process local inference
//! and pressure telemetry off loopback HTTP/1.1 + SSE onto Tokio streams.

use async_trait::async_trait;

use crate::{
    InferenceBackend, InferenceRequestContext, InferenceResult,
    generation::{GenerationEventStream, GenerationRequest, GenerationResponse},
};

/// Whether local in-process serving uses the legacy loopback HTTP/1.1 + SSE
/// hop or the experimental direct Tokio stream path.
#[derive(
    Clone, Copy, Debug, Default, Eq, Hash, PartialEq, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum LocalStreamMode {
    #[default]
    Legacy,
    ExperimentalStreaming,
}

impl LocalStreamMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::ExperimentalStreaming => "experimental_streaming",
        }
    }

    pub const fn is_experimental_streaming(self) -> bool {
        matches!(self, Self::ExperimentalStreaming)
    }
}

impl std::fmt::Display for LocalStreamMode {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Purely observational runtime load snapshot pushed over [`tokio::sync::watch`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LocalPressureSnapshot {
    pub generation: u64,
    pub active_lanes: u32,
    pub queued_requests: u32,
    pub captured_at_unix_nanos: u64,
}

/// Transport-agnostic local chat streaming seam wrapping [`InferenceBackend`].
#[async_trait]
pub trait InferenceSessionStream: Send + Sync {
    async fn open_chat_stream(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream>;

    async fn complete_chat(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationResponse>;
}

#[async_trait]
impl<T> InferenceSessionStream for T
where
    T: InferenceBackend + ?Sized,
{
    async fn open_chat_stream(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        self.chat_completion_stream(request, context).await
    }

    async fn complete_chat(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationResponse> {
        self.chat_completion_with_context(request, context).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        InferenceRequestClass, InferenceRequestTier, RequestId, Usage,
        generation::{GenerationEvent, GenerationMessage, MessageContent},
        models::ModelObject,
    };
    use futures_util::{StreamExt, stream};
    use std::{
        collections::BTreeMap,
        sync::{Arc, Mutex},
    };

    struct ContextCaptureBackend {
        seen_context: Mutex<Option<InferenceRequestContext>>,
    }

    impl ContextCaptureBackend {
        fn new() -> Self {
            Self {
                seen_context: Mutex::new(None),
            }
        }
    }

    #[async_trait]
    impl InferenceBackend for ContextCaptureBackend {
        async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
            Ok(Vec::new())
        }

        async fn chat_completion(
            &self,
            request: GenerationRequest,
        ) -> InferenceResult<GenerationResponse> {
            Ok(GenerationResponse::new(
                request.model,
                "ok",
                Usage::default(),
            ))
        }

        async fn chat_completion_with_context(
            &self,
            request: GenerationRequest,
            context: InferenceRequestContext,
        ) -> InferenceResult<GenerationResponse> {
            *self.seen_context.lock().expect("lock") = Some(context);
            self.chat_completion(request).await
        }

        async fn chat_completion_stream(
            &self,
            request: GenerationRequest,
            context: InferenceRequestContext,
        ) -> InferenceResult<GenerationEventStream> {
            *self.seen_context.lock().expect("lock") = Some(context);
            let model = request.model;
            Ok(Box::pin(stream::iter(vec![
                Ok(GenerationEvent::delta(model.clone(), "hi")),
                Ok(GenerationEvent::done(model)),
            ])))
        }
    }

    #[test]
    fn local_stream_mode_defaults_to_legacy_and_round_trips_serde() {
        assert_eq!(LocalStreamMode::default(), LocalStreamMode::Legacy);
        assert!(!LocalStreamMode::Legacy.is_experimental_streaming());
        assert!(LocalStreamMode::ExperimentalStreaming.is_experimental_streaming());

        for mode in [
            LocalStreamMode::Legacy,
            LocalStreamMode::ExperimentalStreaming,
        ] {
            let json = serde_json::to_string(&mode).expect("serialize");
            let parsed: LocalStreamMode = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(parsed, mode);
        }
    }

    #[tokio::test]
    async fn session_stream_delegation_preserves_request_context() {
        let backend = Arc::new(ContextCaptureBackend::new());
        let session: Arc<dyn InferenceSessionStream> = backend.clone();
        let req_id = RequestId::new();
        let class = InferenceRequestClass::new(InferenceRequestTier::Trusted, true);
        let ctx = InferenceRequestContext::with_request_id(req_id).with_request_class(class);

        let request = GenerationRequest {
            model: "test-model".to_owned(),
            messages: vec![GenerationMessage {
                role: "user".to_owned(),
                content: Some(MessageContent::Text("hello".to_owned())),
                extra: BTreeMap::new(),
            }],
            stream: true,
            ..GenerationRequest::default()
        };

        let mut stream = session
            .open_chat_stream(request.clone(), ctx.clone())
            .await
            .expect("open stream");
        let first = stream.next().await.expect("first").expect("ok");
        assert_eq!(first.choices[0].delta.content.as_deref(), Some("hi"));

        let captured = backend
            .seen_context
            .lock()
            .expect("lock")
            .take()
            .expect("captured context");
        assert_eq!(captured.request_id(), Some(req_id));
        assert_eq!(captured.request_class(), class);

        ctx.cancel();
        let _ = session
            .complete_chat(request, ctx)
            .await
            .expect("complete chat");
        let captured = backend
            .seen_context
            .lock()
            .expect("lock")
            .take()
            .expect("captured complete context");
        assert!(captured.is_cancelled());
        assert_eq!(captured.request_id(), Some(req_id));
        assert_eq!(captured.request_class(), class);
    }
}
