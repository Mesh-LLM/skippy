use super::{
    MODEL_ID,
    request::{self, ContextWindow, Plan},
    tokenizer::BundleTokenizer,
    transport::{Event, Terminal, closed},
    worker::Mailbox,
};
use futures_util::{StreamExt, stream};
use skippy_inference_api::{
    CompletionChunk, CompletionRequest, CompletionResponse, CompletionStream, InferenceBackend,
    InferenceError, InferenceRequestContext, InferenceResult, ModelObject, completion_id,
    generation::{GenerationEvent, GenerationEventStream, GenerationRequest, GenerationResponse},
    now_unix_secs,
};
use std::{num::NonZeroUsize, sync::Arc};

pub(super) struct Backend {
    pub mailbox: Mailbox,
    pub tokenizer: Arc<BundleTokenizer>,
    pub window: ContextWindow,
    pub qualification: bool,
}

impl Backend {
    async fn collect(
        &self,
        plan: Plan,
        context: InferenceRequestContext,
    ) -> InferenceResult<(String, Terminal)> {
        let events = self.mailbox.submit(plan, context)?;
        futures_util::pin_mut!(events);
        let mut text = String::new();
        while let Some(event) = events.next().await {
            match event? {
                Event::Delta(delta) => text.push_str(&delta),
                Event::Terminal(terminal) => return Ok((text, terminal)),
            }
        }
        Err(closed())
    }
}

#[async_trait::async_trait]
impl InferenceBackend for Backend {
    async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
        if self.mailbox.closed() {
            return Err(closed());
        }
        Ok(vec![ModelObject::new(MODEL_ID)])
    }

    async fn count_chat_tokens(&self, request: GenerationRequest) -> InferenceResult<u32> {
        if self.mailbox.closed() {
            return Err(closed());
        }
        let tokenizer = self.tokenizer.clone();
        let ids = offload(move || request::chat_ids(&request, &tokenizer)).await?;
        // A count that succeeds promises that some output limit can be served.
        self.window.check(ids.len(), NonZeroUsize::MIN)?;
        u32::try_from(ids.len())
            .map_err(|_| InferenceError::internal("NInfer prompt count overflow"))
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
        let plan = self.chat_plan(request).await?;
        let (text, terminal) = self.collect(plan, context).await?;
        Ok(GenerationResponse::new_with_reason(
            MODEL_ID,
            text,
            terminal.usage,
            terminal.finish,
        ))
    }

    async fn chat_completion_stream(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        let usage = request.include_usage() || context.observes_stream_usage();
        let plan = self.chat_plan(request).await?;
        let events = self.mailbox.submit(plan, context)?;
        let (id, time) = (completion_id("chatcmpl"), now_unix_secs());
        Ok(Box::pin(events.flat_map(move |event| {
            let items = match event {
                Ok(Event::Delta(text)) => [Some(Ok(GenerationEvent::delta(MODEL_ID, text))), None],
                Ok(Event::Terminal(terminal)) => [
                    Some(Ok(GenerationEvent::done_with_reason(
                        MODEL_ID,
                        terminal.finish,
                    ))),
                    usage.then(|| Ok(GenerationEvent::usage(MODEL_ID, terminal.usage))),
                ],
                Err(error) => [Some(Err(error)), None],
            };
            stream::iter(
                items
                    .map(|item| {
                        item.map(|item| {
                            item.map(|mut event| {
                                event.id.clone_from(&id);
                                event.created = time;
                                event
                            })
                        })
                    })
                    .into_iter()
                    .flatten(),
            )
        })))
    }

    fn validate_completion(&self, request: &CompletionRequest) -> InferenceResult<()> {
        if self.qualification {
            Plan::qualification_shape(request)?;
        }
        Ok(())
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
        let plan = self.completion_plan(request, &context).await?;
        let (text, terminal) = self.collect(plan, context).await?;
        Ok(CompletionResponse::new_with_reason(
            MODEL_ID,
            text,
            terminal.usage,
            terminal.finish,
        ))
    }

    async fn completion_stream(
        &self,
        request: CompletionRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<CompletionStream> {
        let usage = request.include_usage() || context.observes_stream_usage();
        let plan = self.completion_plan(request, &context).await?;
        let events = self.mailbox.submit(plan, context)?;
        let (id, time) = (completion_id("cmpl"), now_unix_secs());
        Ok(Box::pin(events.flat_map(move |event| {
            let items = match event {
                Ok(Event::Delta(text)) => [Some(Ok(CompletionChunk::delta(MODEL_ID, text))), None],
                Ok(Event::Terminal(terminal)) => [
                    Some(Ok(CompletionChunk::done_with_reason(
                        MODEL_ID,
                        terminal.finish,
                    ))),
                    usage.then(|| Ok(CompletionChunk::usage(MODEL_ID, terminal.usage))),
                ],
                Err(error) => [Some(Err(error)), None],
            };
            stream::iter(
                items
                    .map(|item| {
                        item.map(|item| {
                            item.map(|mut chunk| {
                                chunk.id.clone_from(&id);
                                chunk.created = time;
                                chunk
                            })
                        })
                    })
                    .into_iter()
                    .flatten(),
            )
        })))
    }
}

impl Backend {
    async fn chat_plan(&self, request: GenerationRequest) -> InferenceResult<Plan> {
        let tokenizer = self.tokenizer.clone();
        let window = self.window;
        offload(move || Plan::chat(request, &tokenizer, window)).await
    }

    async fn completion_plan(
        &self,
        request: CompletionRequest,
        context: &InferenceRequestContext,
    ) -> InferenceResult<Plan> {
        let tokenizer = self.tokenizer.clone();
        let window = self.window;
        let qualification = self.qualification;
        let context = context.clone();
        offload(move || Plan::completion(request, &tokenizer, window, qualification, &context))
            .await
    }
}

async fn offload<T: Send + 'static>(
    work: impl FnOnce() -> InferenceResult<T> + Send + 'static,
) -> InferenceResult<T> {
    tokio::task::spawn_blocking(work)
        .await
        // A panic message can quote the prompt.
        .map_err(|_| InferenceError::backend("NInfer prompt task failed"))?
}
