//! The inference backend: looks the prompt up and streams the response one
//! token, that is one Unicode scalar, at a time.

use std::num::{NonZeroU32, NonZeroUsize};

use async_trait::async_trait;
use futures_util::stream::{self, Stream, StreamExt};
use skippy_inference_api::generation::{
    GenerationEvent, GenerationEventStream, GenerationRequest, GenerationResponse,
};
use skippy_inference_api::{
    CancellationToken, CompletionChunk, CompletionRequest, CompletionStream, FinishReason,
    InferenceBackend, InferenceError, InferenceRequestContext, InferenceResult, ModelObject, Usage,
};

use crate::request::{self, Prompt};
use crate::table::Table;

pub struct TableBackend {
    model_id: String,
    table: Table,
    context: NonZeroU32,
    max_output_tokens: NonZeroU32,
}

/// What one generation emits, decided before streaming starts.
struct Plan {
    pieces: Vec<String>,
    finish: FinishReason,
    usage: Usage,
}

impl TableBackend {
    #[must_use]
    pub fn new(
        model_id: String,
        table: Table,
        context: NonZeroU32,
        max_output_tokens: NonZeroU32,
    ) -> Self {
        Self {
            model_id,
            table,
            context,
            max_output_tokens: max_output_tokens.min(context),
        }
    }

    /// Refuses a prompt that leaves no room for one output token.
    fn check_context(&self, prompt_tokens: u32) -> InferenceResult<()> {
        if prompt_tokens >= self.context.get() {
            return Err(InferenceError::context_length_exceeded(
                "prompt leaves no room in the context",
            ));
        }
        Ok(())
    }

    /// Truncates the response to the output limit and the room left in the
    /// context, reporting `length` when it had to.
    fn plan(&self, prompt: &Prompt) -> InferenceResult<Plan> {
        self.check_context(prompt.tokens)?;
        let response = self
            .table
            .lookup(&prompt.text)
            .ok_or_else(|| InferenceError::invalid_request("prompt is not in the table"))?;
        let requested = prompt.max_tokens.unwrap_or(self.max_output_tokens);
        if requested > self.max_output_tokens {
            return Err(InferenceError::payload_too_large(
                "output limit exceeds the engine maximum",
            ));
        }
        let room = self.context.get() - prompt.tokens;
        let budget = requested.get().min(room);
        let pieces: Vec<String> = response
            .chars()
            .take(budget as usize)
            .map(String::from)
            .collect();
        let emitted = u32::try_from(pieces.len())
            .map_err(|_| InferenceError::internal("response token count overflowed"))?;
        let finish = if pieces.len() == response.chars().count() {
            FinishReason::Stop
        } else {
            FinishReason::Length
        };
        Ok(Plan {
            pieces,
            finish,
            usage: Usage::new(prompt.tokens, emitted),
        })
    }
}

/// Yields the planned items in order and ends with a `cancelled` error as
/// soon as the request is cancelled.
fn cancellable<T: Send + 'static>(
    items: Vec<T>,
    cancellation: CancellationToken,
) -> impl Stream<Item = InferenceResult<T>> + Send + 'static {
    stream::iter(items)
        .map(move |item| {
            if cancellation.is_cancelled() {
                Err(InferenceError::cancelled("request was cancelled"))
            } else {
                Ok(item)
            }
        })
        .scan(false, |failed, item| {
            if *failed {
                return std::future::ready(None);
            }
            *failed = item.is_err();
            std::future::ready(Some(item))
        })
}

#[async_trait]
impl InferenceBackend for TableBackend {
    fn served_model_id(&self) -> Option<&str> {
        Some(&self.model_id)
    }

    async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
        let context = NonZeroUsize::try_from(self.context).ok();
        Ok(vec![
            ModelObject::new(self.model_id.clone()).with_context_window_tokens(context),
        ])
    }

    fn context_window_tokens(&self) -> Option<NonZeroUsize> {
        NonZeroUsize::try_from(self.context).ok()
    }

    async fn count_chat_tokens(&self, request: GenerationRequest) -> InferenceResult<u32> {
        let prompt = request::chat(&request, &self.model_id)?;
        self.check_context(prompt.tokens)?;
        Ok(prompt.tokens)
    }

    async fn chat_completion(
        &self,
        _request: GenerationRequest,
    ) -> InferenceResult<GenerationResponse> {
        Err(InferenceError::unsupported(
            "the table engine serves streamed chat only",
        ))
    }

    async fn chat_completion_stream(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        let plan = self.plan(&request::chat(&request, &self.model_id)?)?;
        let model = &self.model_id;
        let mut events: Vec<GenerationEvent> = plan
            .pieces
            .into_iter()
            .map(|piece| GenerationEvent::delta(model, piece))
            .collect();
        events.push(GenerationEvent::done_with_reason(model, plan.finish));
        events.push(GenerationEvent::usage(model, plan.usage));
        Ok(Box::pin(cancellable(events, context.cancellation_token())))
    }

    fn validate_completion(&self, request: &CompletionRequest) -> InferenceResult<()> {
        request::completion(request, &self.model_id).map(|_| ())
    }

    async fn completion_stream(
        &self,
        request: CompletionRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<CompletionStream> {
        let plan = self.plan(&request::completion(&request, &self.model_id)?)?;
        let model = &self.model_id;
        let mut chunks: Vec<CompletionChunk> = plan
            .pieces
            .into_iter()
            .map(|piece| CompletionChunk::delta(model, piece))
            .collect();
        chunks.push(CompletionChunk::done_with_reason(model, plan.finish));
        chunks.push(CompletionChunk::usage(model, plan.usage));
        Ok(Box::pin(cancellable(chunks, context.cancellation_token())))
    }
}

#[cfg(test)]
mod tests;
