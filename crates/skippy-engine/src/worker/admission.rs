//! Turns a job body into a backend request, or refuses it before admission.
//!
//! Only what a version 1 engine serves is accepted: one text choice, one
//! prompt, greedy decoding unless the engine declares sampling, and output
//! within the declared limits. Refusals use fixed messages so that nothing
//! from the body is reflected back.

use serde_json::Value;
use skippy_inference_api::generation::{
    GenerationMessage, GenerationRequest, MessageContent, MessageContentPart,
};
use skippy_inference_api::{
    ChatCompletionRequest, CompletionPrompt, CompletionRequest, InferenceError, InferenceErrorKind,
    StopSequence,
};

use super::job::{JobFailure, JobPolicy};
use crate::ErrorKind;

const CHAT_ROLES: [&str; 4] = ["system", "developer", "user", "assistant"];

fn invalid(message: &str) -> JobFailure {
    JobFailure::new(ErrorKind::InvalidRequest, message)
}

fn unsupported(message: &str) -> JobFailure {
    JobFailure::new(ErrorKind::Unsupported, message)
}

/// Maps a backend or validation error to its wire kind with a fixed message.
///
/// The cause is kept for a failure of the engine only. The other kinds answer
/// the request, and their messages can quote it.
pub(super) fn from_inference(error: &InferenceError) -> JobFailure {
    let kind = match error.kind() {
        InferenceErrorKind::InvalidRequest => ErrorKind::InvalidRequest,
        InferenceErrorKind::NotFound => ErrorKind::NotFound,
        InferenceErrorKind::PayloadTooLarge => ErrorKind::TooLarge,
        InferenceErrorKind::ContextLengthExceeded => ErrorKind::ContextLength,
        InferenceErrorKind::UnsupportedFeature => ErrorKind::Unsupported,
        InferenceErrorKind::RateLimit => ErrorKind::Busy,
        InferenceErrorKind::Cancelled => ErrorKind::Cancelled,
        InferenceErrorKind::Timeout => ErrorKind::Timeout,
        InferenceErrorKind::ServiceUnavailable
        | InferenceErrorKind::Authentication
        | InferenceErrorKind::Permission => ErrorKind::Unavailable,
        InferenceErrorKind::Internal => ErrorKind::Internal,
    };
    let failure = JobFailure::new(kind, generic_message(kind));
    match error.kind() {
        InferenceErrorKind::Internal
        | InferenceErrorKind::ServiceUnavailable
        | InferenceErrorKind::Timeout => failure.with_cause(error.message()),
        _ => failure,
    }
}

pub(super) fn generic_message(kind: ErrorKind) -> &'static str {
    match kind {
        ErrorKind::InvalidRequest => "request is invalid",
        ErrorKind::Unsupported => "request uses an unsupported feature",
        ErrorKind::NotFound => "requested item was not found",
        ErrorKind::TooLarge => "request is too large",
        ErrorKind::ContextLength => "request exceeds the context length",
        ErrorKind::Busy => "engine is busy",
        ErrorKind::Cancelled => "request was cancelled",
        ErrorKind::Timeout => "request timed out",
        ErrorKind::Unavailable => "engine is unavailable",
        ErrorKind::Internal => "engine failed",
    }
}

fn is_text_part(part: &MessageContentPart) -> bool {
    part.content_type == "text" && part.text.is_some() && part.extra.is_empty()
}

fn check_message(message: &GenerationMessage) -> Result<(), JobFailure> {
    if !CHAT_ROLES.contains(&message.role.as_str()) {
        return Err(unsupported("message role is not supported"));
    }
    if !message.extra.is_empty() {
        return Err(unsupported("message fields are not supported"));
    }
    match &message.content {
        Some(MessageContent::Text(_)) => Ok(()),
        Some(MessageContent::Parts(parts)) if parts.iter().all(is_text_part) => Ok(()),
        Some(MessageContent::Parts(_)) => Err(unsupported("only text content is supported")),
        Some(MessageContent::Other(_)) | None => Err(invalid("message content must be text")),
    }
}

/// Decoding controls shared by chat and completion bodies.
struct Controls<'a> {
    temperature: Option<f32>,
    top_p: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    seed: bool,
    stop: Option<&'a StopSequence>,
    max_tokens: Option<u32>,
}

fn is_unset_or(value: Option<f32>, neutral: f32) -> bool {
    value.is_none_or(|value| value == neutral)
}

/// Checks decoding controls and returns the most output tokens a completed
/// stream may report: the requested limit, or the engine maximum when the
/// request leaves the default to the engine. The request itself is not
/// changed.
fn check_controls(controls: &Controls<'_>, policy: &JobPolicy) -> Result<u32, JobFailure> {
    let greedy = is_unset_or(controls.temperature, 0.0)
        && is_unset_or(controls.top_p, 1.0)
        && is_unset_or(controls.presence_penalty, 0.0)
        && is_unset_or(controls.frequency_penalty, 0.0)
        && !controls.seed;
    if !greedy && !policy.sampling {
        return Err(unsupported("engine supports greedy decoding only"));
    }
    if let Some(stop) = controls.stop {
        if !policy.stop {
            return Err(unsupported("stop sequences are not supported"));
        }
        stop.validate_limits()
            .map_err(|error| from_inference(&error))?;
    }
    let limit = policy.max_output_tokens.get();
    match controls.max_tokens {
        Some(0) => Err(invalid("output limit must be positive")),
        Some(requested) if requested > limit => Err(JobFailure::new(
            ErrorKind::TooLarge,
            "output limit exceeds the engine maximum",
        )),
        Some(requested) => Ok(requested),
        None => Ok(limit),
    }
}

/// A request ready for the backend, with the bound its completed stream
/// must respect.
pub(super) struct Admitted<T> {
    pub(super) request: T,
    pub(super) max_output: u32,
}

fn single_choice(n: Option<u32>) -> Result<(), JobFailure> {
    match n {
        None | Some(1) => Ok(()),
        Some(_) => Err(unsupported("only one choice is supported")),
    }
}

fn parse<T: serde::de::DeserializeOwned>(body: Value) -> Result<T, JobFailure> {
    serde_json::from_value(body).map_err(|_| invalid("request body is malformed"))
}

/// Admits a chat body, for generation or for counting. The body is passed
/// on as written; a missing output limit stays missing so the engine applies
/// its own default.
pub(super) fn chat(
    body: Value,
    policy: &JobPolicy,
) -> Result<Admitted<GenerationRequest>, JobFailure> {
    let request: ChatCompletionRequest = parse(body)?;
    request.validate().map_err(|error| from_inference(&error))?;
    if !request.extra.is_empty() {
        return Err(unsupported("request fields are not supported"));
    }
    single_choice(request.n)?;
    let unsupported_control = request.logprobs.unwrap_or(false)
        || request.top_logprobs.is_some()
        || request.logit_bias.is_some()
        || request.response_format.is_some()
        || request.tools.is_some()
        || request.tool_choice.is_some()
        || request.parallel_tool_calls.is_some()
        || request.user.is_some()
        || request.reasoning.is_some()
        || request.reasoning_effort.is_some()
        || request.prompt_cache_key.is_some()
        || request.prompt_cache_retention.is_some();
    if unsupported_control {
        return Err(unsupported("request control is not supported"));
    }
    let messages = request
        .messages
        .as_deref()
        .ok_or_else(|| invalid("messages are required"))?;
    if messages.is_empty() {
        return Err(invalid("messages are required"));
    }
    messages.iter().try_for_each(check_message)?;
    let max_output = check_controls(
        &Controls {
            temperature: request.temperature,
            top_p: request.top_p,
            presence_penalty: request.presence_penalty,
            frequency_penalty: request.frequency_penalty,
            seed: request.seed.is_some(),
            stop: request.stop.as_ref(),
            max_tokens: request.effective_max_tokens(),
        },
        policy,
    )?;
    Ok(Admitted {
        request: GenerationRequest::from(request),
        max_output,
    })
}

/// Checks the prompt shape. A token prompt must hold valid IDs and, with an
/// explicit output limit, fit the loaded context together with it.
fn check_prompt(
    prompt: &CompletionPrompt,
    max_tokens: Option<u32>,
    policy: &JobPolicy,
) -> Result<(), JobFailure> {
    match prompt {
        CompletionPrompt::Text(_) => Ok(()),
        CompletionPrompt::Tokens(_) if !policy.raw_tokens => {
            Err(unsupported("token prompts are not supported"))
        }
        CompletionPrompt::Tokens(ids) => {
            if ids.iter().any(|&id| id < 0) {
                return Err(invalid("token IDs must not be negative"));
            }
            let needed = u32::try_from(ids.len())
                .ok()
                .and_then(|len| len.checked_add(max_tokens.unwrap_or(0)));
            match needed {
                Some(needed) if needed <= policy.context.get() => Ok(()),
                _ => Err(JobFailure::new(
                    ErrorKind::ContextLength,
                    generic_message(ErrorKind::ContextLength),
                )),
            }
        }
        CompletionPrompt::ManyText(_) | CompletionPrompt::ManyTokens(_) => {
            Err(unsupported("only one prompt is supported"))
        }
        CompletionPrompt::Other(_) => Err(invalid("prompt must be text")),
    }
}

/// Admits a completion body, passed on as written.
pub(super) fn completion(
    body: Value,
    policy: &JobPolicy,
) -> Result<Admitted<CompletionRequest>, JobFailure> {
    let request: CompletionRequest = parse(body)?;
    request.validate().map_err(|error| from_inference(&error))?;
    if !request.extra.is_empty() {
        return Err(unsupported("request fields are not supported"));
    }
    single_choice(request.n)?;
    single_choice(request.best_of)?;
    let unsupported_control = request.logprobs.is_some()
        || request.logit_bias.is_some()
        || request.user.is_some()
        || request.reasoning.is_some()
        || request.reasoning_effort.is_some()
        || request.prompt_cache_key.is_some()
        || request.prompt_cache_retention.is_some();
    if unsupported_control {
        return Err(unsupported("request control is not supported"));
    }
    let max_output = check_controls(
        &Controls {
            temperature: request.temperature,
            top_p: request.top_p,
            presence_penalty: request.presence_penalty,
            frequency_penalty: request.frequency_penalty,
            seed: request.seed.is_some(),
            stop: request.stop.as_ref(),
            max_tokens: request.max_tokens,
        },
        policy,
    )?;
    check_prompt(&request.prompt, request.max_tokens, policy)?;
    Ok(Admitted {
        request,
        max_output,
    })
}

#[cfg(test)]
mod tests;
