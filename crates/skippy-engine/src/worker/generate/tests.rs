use futures_util::stream;
use skippy_inference_api::CompletionChunk;
use tokio::sync::mpsc;

use super::*;
use crate::JobId;

const MODEL: &str = "fake:text";
const LIMITS: Limits = Limits {
    max_output: 8,
    context: 64,
};

async fn run(chunks: Vec<CompletionChunk>) -> Result<Outcome, JobFailure> {
    let (sender, _receiver) = mpsc::channel(16);
    let emitter = Emitter::new(JobId::new(1).unwrap(), sender);
    relay(
        stream::iter(chunks),
        &emitter,
        MODEL,
        LIMITS,
        completion_piece,
    )
    .await
}

fn usage(prompt: u32, completion: u32) -> CompletionChunk {
    CompletionChunk::usage(MODEL, skippy_inference_api::Usage::new(prompt, completion))
}

fn done() -> CompletionChunk {
    CompletionChunk::done_with_reason(MODEL, skippy_inference_api::FinishReason::Stop)
}

#[tokio::test]
async fn completed_stream_reports_finish_and_usage() {
    let outcome = run(vec![
        CompletionChunk::delta(MODEL, "hi"),
        done(),
        usage(3, 1),
    ])
    .await;
    assert_eq!(
        outcome,
        Ok(Outcome::Finished {
            finish_reason: FinishReason::Stop,
            usage: Usage {
                prompt_tokens: 3,
                completion_tokens: 1,
                total_tokens: 4,
            },
        })
    );
}

#[tokio::test]
async fn stream_shape_violations_are_internal() {
    let cases = vec![
        vec![done(), usage(3, 1), CompletionChunk::delta(MODEL, "")],
        vec![CompletionChunk::delta("other", "hi"), done(), usage(3, 1)],
        vec![done(), usage(3, 9)],
        vec![done(), usage(60, 5)],
        vec![done()],
        vec![usage(3, 1)],
    ];
    for chunks in cases {
        let failure = run(chunks).await.unwrap_err();
        assert_eq!(failure.kind, ErrorKind::Internal);
    }
}
