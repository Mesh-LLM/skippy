use super::{
    CAPACITY, ControlFlow, FinishReason, InferenceErrorKind, InferenceRequestContext, MODEL_ID,
    NonZeroUsize, Running, request::ContextWindow, spawn, state, worker::State,
};
use futures_util::StreamExt;
use serde_json::{Value, json};
use skippy_inference_api::{ChatCompletionRequest, InferenceError, InferenceResult};
use skippy_specialize::packages::qwen3_8_27b::MAX_PROMPT_TOKENS;
use skippy_tokenizer::MAX_TOKENIZE_INPUT_BYTES;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

/// An engine that counts the requests it is given and ends each one at once.
struct Engine {
    running: Running,
    served: Arc<AtomicUsize>,
}

impl Engine {
    fn new(capacity: NonZeroUsize) -> Self {
        let served = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&served);
        let running = spawn(move |worker, startup| {
            let state = State {
                window: ContextWindow(capacity),
                ..state(None)
            };
            worker.serve(startup, state, &mut |_, _, _, _| {
                seen.fetch_add(1, Ordering::SeqCst);
                ControlFlow::Continue(Ok(FinishReason::Length))
            })
        })
        .unwrap();
        Self { running, served }
    }

    /// Submits a completion. An error is the refusal that comes before the job is admitted.
    async fn complete(&self, body: Value) -> InferenceResult<()> {
        let request = serde_json::from_value(body).unwrap();
        let mut stream = self
            .running
            .backend()
            .completion_stream(request, InferenceRequestContext::new())
            .await?;
        while let Some(chunk) = stream.next().await {
            chunk.expect("an admitted request is served");
        }
        Ok(())
    }

    async fn chat(&self, content: &str, output: u32) -> InferenceResult<()> {
        let mut request = chat(content);
        request.max_tokens = Some(output);
        let mut stream = self
            .running
            .backend()
            .chat_completion_stream(request.into(), InferenceRequestContext::new())
            .await?;
        while let Some(event) = stream.next().await {
            event.expect("an admitted request is served");
        }
        Ok(())
    }

    async fn count(&self, content: &str) -> InferenceResult<u32> {
        let request = chat(content).into();
        self.running.backend().count_chat_tokens(request).await
    }

    fn served(&self) -> usize {
        self.served.load(Ordering::SeqCst)
    }
}

fn chat(content: &str) -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": MODEL_ID, "messages": [{"role": "user", "content": content}],
    }))
    .unwrap()
}

fn raw(tokens: usize, output: Option<u32>) -> Value {
    json!({"model": MODEL_ID, "prompt": vec![9419; tokens], "max_tokens": output})
}

fn kind<T: std::fmt::Debug>(result: Result<T, InferenceError>) -> InferenceErrorKind {
    result.unwrap_err().kind()
}

const TOO_LONG: InferenceErrorKind = InferenceErrorKind::ContextLengthExceeded;

#[tokio::test]
async fn a_request_over_the_context_is_refused_before_admission() {
    let engine = Engine::new(NonZeroUsize::new(128).unwrap());
    engine.complete(raw(120, Some(8))).await.unwrap();
    assert_eq!(kind(engine.complete(raw(120, Some(9))).await), TOO_LONG);
    // Without a limit the engine generates up to 64 tokens.
    engine.complete(raw(64, None)).await.unwrap();
    assert_eq!(kind(engine.complete(raw(65, None)).await), TOO_LONG);
    assert_eq!(engine.served(), 2);
}

#[tokio::test]
async fn a_prompt_over_the_engine_limit_is_refused_although_the_context_has_room() {
    let engine = Engine::new(CAPACITY);
    assert!(MAX_PROMPT_TOKENS + 1 < CAPACITY.get());
    engine
        .complete(raw(MAX_PROMPT_TOKENS, Some(513)))
        .await
        .unwrap();
    let longer = raw(MAX_PROMPT_TOKENS + 1, Some(1));
    assert_eq!(kind(engine.complete(longer).await), TOO_LONG);

    let long_chat = "Hello!".repeat(MAX_PROMPT_TOKENS / 2);
    assert_eq!(kind(engine.count(&long_chat).await), TOO_LONG);
    assert_eq!(kind(engine.chat(&long_chat, 1).await), TOO_LONG);
    assert_eq!(engine.served(), 1);
}

#[tokio::test]
async fn text_over_the_tokenizer_limit_is_too_long_as_well() {
    let engine = Engine::new(CAPACITY);
    let text = "a".repeat(MAX_TOKENIZE_INPUT_BYTES + 1);
    assert_eq!(kind(engine.count(&text).await), TOO_LONG);
    assert_eq!(kind(engine.chat(&text, 1).await), TOO_LONG);
    let body = json!({"model": MODEL_ID, "prompt": text, "max_tokens": 1});
    assert_eq!(kind(engine.complete(body).await), TOO_LONG);
    assert_eq!(engine.served(), 0);
}

#[tokio::test]
async fn a_chat_that_can_be_counted_can_be_served() {
    let tokens = Engine::new(CAPACITY).count("Hello!").await.unwrap();
    let exact = NonZeroUsize::new(tokens as usize).unwrap();
    for (capacity, fits) in [(exact, false), (exact.checked_add(1).unwrap(), true)] {
        let engine = Engine::new(capacity);
        let counted = engine.count("Hello!").await;
        let served = engine.chat("Hello!", 1).await;
        if fits {
            assert_eq!(counted.unwrap(), tokens);
            served.unwrap();
        } else {
            assert_eq!(kind(counted), TOO_LONG);
            assert_eq!(kind(served), TOO_LONG);
        }
        assert_eq!(engine.served(), usize::from(fits));
    }
}

#[tokio::test]
async fn an_empty_prompt_is_refused_before_admission() {
    let engine = Engine::new(CAPACITY);
    for prompt in [json!([]), json!("")] {
        let body = json!({"model": MODEL_ID, "prompt": prompt, "max_tokens": 1});
        assert_eq!(
            kind(engine.complete(body).await),
            InferenceErrorKind::InvalidRequest
        );
    }
    assert_eq!(engine.served(), 0);
}
