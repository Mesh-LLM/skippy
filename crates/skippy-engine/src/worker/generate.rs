//! Serves an admitted job against the loaded backend and checks what the
//! backend streams back before reporting it.

use futures_util::{Stream, StreamExt};
use skippy_inference_api::generation::GenerationEvent;
use skippy_inference_api::{CompletionChunk, InferenceResult};

use super::admission::{self, from_inference};
use super::job::{Disconnected, Emitter, JobFailure, JobFuture, JobInput, JobKind, Outcome};
use crate::{ErrorKind, FinishReason, Usage};

/// One streamed item reduced to what the protocol carries.
struct Piece {
    model: String,
    text: Option<String>,
    finish: Option<skippy_inference_api::FinishReason>,
    usage: Option<skippy_inference_api::Usage>,
}

/// Bounds a completed stream must respect.
#[derive(Clone, Copy)]
struct Limits {
    max_output: u32,
    context: u32,
}

fn internal(message: &str) -> JobFailure {
    JobFailure::new(ErrorKind::Internal, message)
}

fn disconnected(_: Disconnected) -> JobFailure {
    JobFailure::new(ErrorKind::Cancelled, "request was cancelled")
}

fn chat_piece(event: GenerationEvent) -> Result<Piece, JobFailure> {
    let (model, usage) = (event.model, event.usage);
    let mut choices = event.choices.into_iter();
    let Some(choice) = choices.next() else {
        return Ok(Piece {
            model,
            text: None,
            finish: None,
            usage,
        });
    };
    if choice.index != 0 || choices.next().is_some() {
        return Err(internal("engine produced more than one choice"));
    }
    let delta = choice.delta;
    if delta.role.is_some_and(|role| role != "assistant") {
        return Err(internal("engine produced an unexpected role"));
    }
    if delta.tool_calls.is_some() || delta.reasoning_content.is_some() || choice.logprobs.is_some()
    {
        return Err(internal("engine produced unsupported output"));
    }
    Ok(Piece {
        model,
        text: delta.content,
        finish: choice.finish_reason,
        usage,
    })
}

fn completion_piece(chunk: CompletionChunk) -> Result<Piece, JobFailure> {
    let (model, usage) = (chunk.model, chunk.usage);
    let mut choices = chunk.choices.into_iter();
    let Some(choice) = choices.next() else {
        return Ok(Piece {
            model,
            text: None,
            finish: None,
            usage,
        });
    };
    if choice.index != 0 || choices.next().is_some() {
        return Err(internal("engine produced more than one choice"));
    }
    if choice.logprobs.is_some() {
        return Err(internal("engine produced unsupported output"));
    }
    Ok(Piece {
        model,
        text: Some(choice.text).filter(|text| !text.is_empty()),
        finish: choice.finish_reason,
        usage,
    })
}

fn finish_reason(reason: skippy_inference_api::FinishReason) -> Result<FinishReason, JobFailure> {
    match reason {
        skippy_inference_api::FinishReason::Stop => Ok(FinishReason::Stop),
        skippy_inference_api::FinishReason::Length => Ok(FinishReason::Length),
        skippy_inference_api::FinishReason::ToolCalls
        | skippy_inference_api::FinishReason::ContentFilter => {
            Err(internal("engine produced an unsupported finish reason"))
        }
    }
}

fn usage(reported: &skippy_inference_api::Usage, limits: Limits) -> Result<Usage, JobFailure> {
    let usage = Usage {
        prompt_tokens: reported.prompt_tokens,
        completion_tokens: reported.completion_tokens,
        total_tokens: reported.total_tokens,
    };
    // `check` confirms the total is the non-overflowing sum of its parts.
    if usage.check().is_err()
        || usage.completion_tokens > limits.max_output
        || usage.total_tokens > limits.context
    {
        return Err(internal("engine reported inconsistent usage"));
    }
    Ok(usage)
}

/// Forwards text and checks that the stream ends with exactly one finish
/// reason and one usage, in that order, with nothing after the usage.
async fn relay<S>(
    mut stream: S,
    emitter: &Emitter,
    model: &str,
    limits: Limits,
    piece: impl Fn(S::Item) -> Result<Piece, JobFailure>,
) -> Result<Outcome, JobFailure>
where
    S: Stream + Unpin,
{
    let mut finish = None;
    let mut reported = None;
    while let Some(item) = stream.next().await {
        if reported.is_some() {
            return Err(internal("engine produced output after usage"));
        }
        let Piece {
            model: item_model,
            text,
            finish: item_finish,
            usage: item_usage,
        } = piece(item)?;
        if item_model != model {
            return Err(internal("engine produced output for another model"));
        }
        if let Some(text) = text.filter(|text| !text.is_empty()) {
            if finish.is_some() {
                return Err(internal("engine produced text after finishing"));
            }
            emitter.delta(text).await.map_err(disconnected)?;
        }
        if let Some(reason) = item_finish {
            if finish.is_some() || reported.is_some() {
                return Err(internal("engine finished more than once"));
            }
            finish = Some(finish_reason(reason)?);
        }
        if let Some(item_usage) = item_usage {
            if finish.is_none() || reported.is_some() {
                return Err(internal("engine reported usage out of order"));
            }
            reported = Some(usage(&item_usage, limits)?);
        }
    }
    match (finish, reported) {
        (Some(finish_reason), Some(usage)) => Ok(Outcome::Finished {
            finish_reason,
            usage,
        }),
        _ => Err(internal("engine stream ended early")),
    }
}

fn unwrap_item<T>(item: InferenceResult<T>) -> Result<T, JobFailure> {
    item.map_err(|error| from_inference(&error))
}

async fn serve(input: JobInput) -> Result<Outcome, JobFailure> {
    let JobInput {
        kind,
        job,
        backend,
        context,
        emitter,
        policy,
    } = input;
    let limits = |max_output| Limits {
        max_output,
        context: policy.context.get(),
    };
    match kind {
        JobKind::Count => {
            let admitted = admission::chat(job.request, &policy)?;
            let tokens = backend
                .count_chat_tokens(admitted.request)
                .await
                .map_err(|error| from_inference(&error))?;
            if tokens > policy.context.get() {
                return Err(JobFailure::new(
                    ErrorKind::ContextLength,
                    admission::generic_message(ErrorKind::ContextLength),
                ));
            }
            Ok(Outcome::Counted(tokens))
        }
        JobKind::Chat => {
            let admitted = admission::chat(job.request, &policy)?;
            let model = admitted.request.model.clone();
            let stream = backend
                .chat_completion_stream(admitted.request, context)
                .await
                .map_err(|error| from_inference(&error))?;
            emitter.started().await.map_err(disconnected)?;
            relay(
                stream,
                &emitter,
                &model,
                limits(admitted.max_output),
                |item| chat_piece(unwrap_item(item)?),
            )
            .await
        }
        JobKind::Completion => {
            let admitted = admission::completion(job.request, &policy)?;
            let model = admitted.request.model.clone();
            backend
                .validate_completion(&admitted.request)
                .map_err(|error| from_inference(&error))?;
            let stream = backend
                .completion_stream(admitted.request, context)
                .await
                .map_err(|error| from_inference(&error))?;
            emitter.started().await.map_err(disconnected)?;
            relay(
                stream,
                &emitter,
                &model,
                limits(admitted.max_output),
                |item| completion_piece(unwrap_item(item)?),
            )
            .await
        }
    }
}

#[cfg(test)]
mod tests;

/// Translates a job into backend calls. Dropping the returned future drops
/// the backend stream, and the session cancels the job's context.
pub(crate) fn translate(input: JobInput) -> JobFuture {
    Box::pin(serve(input))
}
