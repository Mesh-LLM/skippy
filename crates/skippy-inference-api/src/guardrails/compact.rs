use crate::generation::GenerationEventStream;
use std::sync::Arc;

use async_trait::async_trait;
use skippy_events::diagnostics::{ServingDiagnostic, emit};
use skippy_guardrails::{
    CompactionConfig, CompactionDecision, CompactionOverride, CompactionReport, CompactionRequest,
    MESH_COMPACT_FIELD, compact_messages,
};

use crate::{
    audio::{
        AudioResponse, AudioSpeechRequest, AudioTranscriptionRequest, AudioTranscriptionResponse,
    },
    backend::{CompletionStream, InferenceBackend, InferenceRequestContext, InferenceResult},
    completions::{CompletionRequest, CompletionResponse},
    embeddings::{EmbeddingResponse, EmbeddingsRequest},
    errors::InferenceError,
    generation::{GenerationRequest, GenerationResponse},
    models::ModelObject,
    rerank::{RerankRequest, RerankResponse},
    system_one::{SystemOneRequest, SystemOneResponse},
};

pub struct CompactingInferenceBackend {
    backend: Arc<dyn InferenceBackend>,
    config: CompactionConfig,
}

impl CompactingInferenceBackend {
    pub fn new(backend: Arc<dyn InferenceBackend>, config: CompactionConfig) -> Self {
        Self { backend, config }
    }

    fn compact_request(
        &self,
        mut request: GenerationRequest,
    ) -> InferenceResult<GenerationRequest> {
        let messages = request
            .messages
            .iter()
            .map(serde_json::to_value)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| {
                InferenceError::internal(format!("serialize chat messages: {error}"))
            })?;
        let override_value = CompactionOverride::from_value(request.extra.get(MESH_COMPACT_FIELD));
        let (messages, report) = compact_messages(
            CompactionRequest {
                messages,
                override_value,
            },
            self.config,
        );
        if let Some(message) = compaction_notice(&report) {
            // A closed output must not fail the request.
            let _ = emit(ServingDiagnostic::Info {
                message,
                context: None,
            });
        }
        request.messages = messages
            .into_iter()
            .map(serde_json::from_value)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| {
                InferenceError::internal(format!("deserialize compacted messages: {error}"))
            })?;
        Ok(request)
    }
}

/// What compaction removed from a request, for the server's output. The client
/// gets no sign of it, and the answer may miss what the messages said.
fn compaction_notice(report: &CompactionReport) -> Option<String> {
    (report.decision == CompactionDecision::Compacted).then(|| {
        format!(
            "Compacted a chat request near the context limit, from about {} to {} tokens: removed {} old tool results, {} retry messages and the reasoning of {} messages. \"{MESH_COMPACT_FIELD}\": false in the request keeps them.",
            report.estimated_tokens_before,
            report.estimated_tokens_after,
            report.dropped_tool_results,
            report.dropped_nudges,
            report.dropped_reasoning,
        )
    })
}

#[async_trait]
impl InferenceBackend for CompactingInferenceBackend {
    fn http_exchange_policy(&self) -> Option<Arc<dyn crate::http_exchange::HttpExchangePolicy>> {
        self.backend.http_exchange_policy()
    }
    fn served_model_id(&self) -> Option<&str> {
        self.backend.served_model_id()
    }
    async fn count_chat_tokens(&self, request: GenerationRequest) -> InferenceResult<u32> {
        self.backend.count_chat_tokens(request).await
    }

    async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
        self.backend.models().await
    }

    fn context_window_tokens(&self) -> Option<std::num::NonZeroUsize> {
        self.backend.context_window_tokens()
    }

    async fn system_one(&self, request: SystemOneRequest) -> InferenceResult<SystemOneResponse> {
        self.backend.system_one(request).await
    }

    async fn system_one_with_context(
        &self,
        request: SystemOneRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<SystemOneResponse> {
        self.backend.system_one_with_context(request, context).await
    }

    async fn chat_completion(
        &self,
        request: GenerationRequest,
    ) -> InferenceResult<GenerationResponse> {
        self.chat_completion_with_context(request, InferenceRequestContext::new())
            .await
    }

    async fn chat_completion_with_context(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationResponse> {
        self.backend
            .chat_completion_with_context(self.compact_request(request)?, context)
            .await
    }

    async fn chat_completion_stream(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        self.backend
            .chat_completion_stream(self.compact_request(request)?, context)
            .await
    }

    async fn completion(&self, request: CompletionRequest) -> InferenceResult<CompletionResponse> {
        self.completion_with_context(request, InferenceRequestContext::new())
            .await
    }

    async fn completion_with_context(
        &self,
        request: CompletionRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<CompletionResponse> {
        self.backend.completion_with_context(request, context).await
    }

    async fn completion_stream(
        &self,
        request: CompletionRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<CompletionStream> {
        self.backend.completion_stream(request, context).await
    }

    /// Forward embeddings and request context without chat processing.
    async fn embeddings(
        &self,
        request: EmbeddingsRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<EmbeddingResponse> {
        self.backend.embeddings(request, context).await
    }

    /// Forward reranking and request context without chat processing.
    async fn rerank(
        &self,
        request: RerankRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<RerankResponse> {
        self.backend.rerank(request, context).await
    }

    /// Forward speech generation and request context unchanged.
    async fn audio_speech(
        &self,
        request: AudioSpeechRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<AudioResponse> {
        self.backend.audio_speech(request, context).await
    }

    /// Forward multipart transcription and request context unchanged.
    async fn audio_transcription(
        &self,
        request: AudioTranscriptionRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<AudioTranscriptionResponse> {
        self.backend.audio_transcription(request, context).await
    }

    /// Forward multipart translation and request context unchanged.
    async fn audio_translation(
        &self,
        request: AudioTranscriptionRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<AudioTranscriptionResponse> {
        self.backend.audio_translation(request, context).await
    }

    /// Forward live transcription unchanged.
    async fn realtime_transcription(
        &self,
        config: crate::realtime::RealtimeTranscriptionConfig,
        context: InferenceRequestContext,
    ) -> InferenceResult<crate::realtime::RealtimeTranscriptionSession> {
        self.backend.realtime_transcription(config, context).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_compacted_request_is_reported_and_others_are_not() {
        let report = |override_value| {
            compact_messages(
                CompactionRequest {
                    messages: vec![
                        json!({"role": "tool", "content": "x".repeat(400)}),
                        json!({"role": "user", "content": "continue"}),
                    ],
                    override_value,
                },
                CompactionConfig::default(),
            )
            .1
        };
        assert_eq!(compaction_notice(&report(CompactionOverride::Unset)), None);
        let compacted = report(CompactionOverride::Enabled);
        let notice = compaction_notice(&compacted).unwrap();
        assert!(notice.contains("removed 1 old tool results"), "{notice}");
        assert!(
            notice.contains(&format!(
                "from about {} to {} tokens",
                compacted.estimated_tokens_before, compacted.estimated_tokens_after
            )),
            "{notice}"
        );
    }
}
