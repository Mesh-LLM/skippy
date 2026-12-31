//! Reduces a chat or completion body to the one text prompt the table serves,
//! refusing every option it cannot honor.
//!
//! The worker SDK already refuses most of these before calling the backend;
//! the backend checks again because it must be correct on its own.

use std::num::NonZeroU32;

use skippy_inference_api::generation::{GenerationRequest, MessageContent};
use skippy_inference_api::{CompletionPrompt, CompletionRequest, InferenceError, StopSequence};

/// Each Unicode scalar value is one token.
pub(crate) fn token_count(text: &str) -> Result<u32, InferenceError> {
    u32::try_from(text.chars().count())
        .map_err(|_| InferenceError::context_length_exceeded("prompt is too long"))
}

/// A prompt in tokens and the output budget the request allows.
pub(crate) struct Prompt {
    pub(crate) text: String,
    pub(crate) tokens: u32,
    /// The requested output limit, or `None` to use the engine maximum.
    pub(crate) max_tokens: Option<NonZeroU32>,
}

/// Decoding controls shared by chat and completion bodies.
struct Controls<'a> {
    temperature: Option<f32>,
    top_p: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    seed: Option<u64>,
    stop: Option<&'a StopSequence>,
    max_tokens: Option<u32>,
}

fn unset_or(value: Option<f32>, neutral: f32) -> bool {
    value.is_none_or(|value| value == neutral)
}

fn check_controls(controls: &Controls<'_>) -> Result<Option<NonZeroU32>, InferenceError> {
    let greedy = unset_or(controls.temperature, 0.0)
        && unset_or(controls.top_p, 1.0)
        && unset_or(controls.presence_penalty, 0.0)
        && unset_or(controls.frequency_penalty, 0.0)
        && controls.seed.is_none();
    if !greedy {
        return Err(InferenceError::unsupported(
            "the table engine supports greedy decoding only",
        ));
    }
    if controls.stop.is_some() {
        return Err(InferenceError::unsupported(
            "stop sequences are not supported",
        ));
    }
    match controls.max_tokens {
        None => Ok(None),
        Some(limit) => NonZeroU32::new(limit)
            .map(Some)
            .ok_or_else(|| InferenceError::invalid_request("output limit must be positive")),
    }
}

fn check_model(requested: &str, served: &str) -> Result<(), InferenceError> {
    if requested == served {
        Ok(())
    } else {
        Err(InferenceError::model_not_found(requested))
    }
}

fn single_choice(n: Option<u32>) -> Result<(), InferenceError> {
    match n {
        None | Some(1) => Ok(()),
        Some(_) => Err(InferenceError::unsupported("only one choice is supported")),
    }
}

/// Accepts exactly one plain-text user message.
fn user_text(request: &GenerationRequest) -> Result<String, InferenceError> {
    let [message] = request.messages.as_slice() else {
        return Err(InferenceError::unsupported(
            "the table engine takes exactly one user message",
        ));
    };
    if message.role != "user" || !message.extra.is_empty() {
        return Err(InferenceError::unsupported(
            "the table engine takes exactly one user message",
        ));
    }
    match &message.content {
        Some(MessageContent::Text(text)) => Ok(text.clone()),
        _ => Err(InferenceError::unsupported(
            "only plain text content is supported",
        )),
    }
}

/// The prompt of a chat body.
pub(crate) fn chat(request: &GenerationRequest, served: &str) -> Result<Prompt, InferenceError> {
    check_model(&request.model, served)?;
    single_choice(request.n)?;
    let unsupported = !request.extra.is_empty()
        || request.logprobs.unwrap_or(false)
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
    if unsupported {
        return Err(InferenceError::unsupported(
            "request control is not supported",
        ));
    }
    let max_tokens = check_controls(&Controls {
        temperature: request.temperature,
        top_p: request.top_p,
        presence_penalty: request.presence_penalty,
        frequency_penalty: request.frequency_penalty,
        seed: request.seed,
        stop: request.stop.as_ref(),
        max_tokens: request.effective_max_tokens(),
    })?;
    let text = user_text(request)?;
    let tokens = token_count(&text)?;
    Ok(Prompt {
        text,
        tokens,
        max_tokens,
    })
}

/// The prompt of a completion body.
pub(crate) fn completion(
    request: &CompletionRequest,
    served: &str,
) -> Result<Prompt, InferenceError> {
    check_model(&request.model, served)?;
    single_choice(request.n)?;
    single_choice(request.best_of)?;
    let unsupported = !request.extra.is_empty()
        || request.suffix.is_some()
        || request.echo.unwrap_or(false)
        || request.logprobs.is_some()
        || request.logit_bias.is_some()
        || request.user.is_some()
        || request.reasoning.is_some()
        || request.reasoning_effort.is_some()
        || request.prompt_cache_key.is_some()
        || request.prompt_cache_retention.is_some();
    if unsupported {
        return Err(InferenceError::unsupported(
            "request control is not supported",
        ));
    }
    let max_tokens = check_controls(&Controls {
        temperature: request.temperature,
        top_p: request.top_p,
        presence_penalty: request.presence_penalty,
        frequency_penalty: request.frequency_penalty,
        seed: request.seed,
        stop: request.stop.as_ref(),
        max_tokens: request.max_tokens,
    })?;
    let text = match &request.prompt {
        CompletionPrompt::Text(text) => text.clone(),
        CompletionPrompt::ManyText(_) | CompletionPrompt::ManyTokens(_) => {
            return Err(InferenceError::unsupported("only one prompt is supported"));
        }
        CompletionPrompt::Tokens(_) => {
            return Err(InferenceError::unsupported(
                "token prompts are not supported",
            ));
        }
        CompletionPrompt::Other(_) => {
            return Err(InferenceError::invalid_request("prompt must be text"));
        }
    };
    let tokens = token_count(&text)?;
    Ok(Prompt {
        text,
        tokens,
        max_tokens,
    })
}
