use super::{MODEL_ID, tokenizer::BundleTokenizer};
use skippy_inference_api::{
    CompletionPrompt, CompletionRequest, InferenceError, InferenceRequestContext, InferenceResult,
    RequestId, StopSequence, generation::GenerationRequest,
};
use skippy_specialize::packages::qwen3_8_27b::{MAX_PROMPT_TOKENS, VOCABULARY_SIZE};
use std::num::NonZeroUsize;

/// The loaded context: tokens of one request's prompt and output together.
#[derive(Clone, Copy, Debug)]
pub(super) struct ContextWindow(pub NonZeroUsize);

impl ContextWindow {
    /// Refuses a prompt that the engine cannot read or that leaves no room for `output`
    /// tokens. A host shortens the prompt or picks another node on `context_length`, so it
    /// needs that kind before the job is admitted.
    pub fn check(self, prompt: usize, output: NonZeroUsize) -> InferenceResult<()> {
        if prompt == 0 {
            return Err(InferenceError::invalid_request(
                "NInfer requires at least one prompt token",
            ));
        }
        let fits = prompt <= MAX_PROMPT_TOKENS
            && prompt
                .checked_add(output.get())
                .is_some_and(|total| total <= self.0.get());
        if fits {
            Ok(())
        } else {
            Err(InferenceError::context_length_exceeded(format!(
                "NInfer cannot serve {prompt} prompt tokens with {output} output tokens: \
                 a prompt holds up to {MAX_PROMPT_TOKENS} tokens and the context holds {}",
                self.0
            )))
        }
    }
}

pub(super) enum Termination {
    Normal(Vec<String>),
    FixedCount(RequestId),
}

pub(super) struct Plan {
    pub ids: Vec<u32>,
    pub limit: NonZeroUsize,
    pub termination: Termination,
}

impl Plan {
    pub fn chat(
        request: GenerationRequest,
        tokenizer: &BundleTokenizer,
        window: ContextWindow,
    ) -> InferenceResult<Self> {
        let ids = chat_ids(&request, tokenizer)?;
        let limit = request.effective_max_tokens();
        Self::normal(ids, limit, request.stop, window)
    }

    pub fn completion(
        request: CompletionRequest,
        tokenizer: &BundleTokenizer,
        window: ContextWindow,
        qualification: bool,
        context: &InferenceRequestContext,
    ) -> InferenceResult<Self> {
        exact_model(&request.model)?;
        request.validate()?;
        greedy_controls(
            request.temperature,
            request.top_p,
            request.presence_penalty,
            request.frequency_penalty,
        )?;
        request_extras(&request.extra, context.has_trusted_agent_session())?;
        if qualification {
            Self::qualification_shape(&request)?;
        }
        if request.logprobs.is_some()
            || request.logit_bias.is_some()
            || request.seed.is_some()
            || request.reasoning.is_some()
            || request.reasoning_effort.is_some()
            || request.prompt_cache_key.is_some()
            || request.prompt_cache_retention.is_some()
        {
            return Err(InferenceError::unsupported(
                "NInfer does not support completion logit, reasoning, or cache controls",
            ));
        }
        match request.prompt {
            CompletionPrompt::Text(text) => Self::normal(
                tokenizer.text_ids(text)?,
                request.max_tokens,
                request.stop,
                window,
            ),
            CompletionPrompt::Tokens(ids) => {
                let ids = ids
                    .into_iter()
                    .map(|id| {
                        u32::try_from(id)
                            .ok()
                            .filter(|&id| (id as usize) < VOCABULARY_SIZE)
                            .ok_or_else(|| {
                                InferenceError::invalid_request(
                                    "token outside NInfer embedding vocabulary",
                                )
                            })
                    })
                    .collect::<InferenceResult<Vec<_>>>()?;
                if qualification {
                    if request.stop.is_some()
                        || request.max_tokens.is_none()
                        || context.receipt().is_some()
                    {
                        return Err(InferenceError::unsupported(
                            "NInfer qualification requires explicit max_tokens, no stop, and no signed receipt",
                        ));
                    }
                    let id = context.request_id().ok_or_else(|| {
                        InferenceError::invalid_request(
                            "NInfer qualification requires a frontend request ID",
                        )
                    })?;
                    let limit = output_limit(request.max_tokens)?;
                    window.check(ids.len(), limit)?;
                    Ok(Self {
                        ids,
                        limit,
                        termination: Termination::FixedCount(id),
                    })
                } else {
                    Self::normal(ids, request.max_tokens, request.stop, window)
                }
            }
            CompletionPrompt::ManyText(_)
            | CompletionPrompt::ManyTokens(_)
            | CompletionPrompt::Other(_) => Err(InferenceError::unsupported(
                "NInfer requires one text prompt or one raw token array",
            )),
        }
    }

    /// A private qualification request owns exactly one receipt, so raw token
    /// prompts there admit one prompt and one choice.
    pub fn qualification_shape(request: &CompletionRequest) -> InferenceResult<()> {
        let raw = match &request.prompt {
            CompletionPrompt::Tokens(_) => request.n.is_some_and(|n| n > 1),
            CompletionPrompt::ManyTokens(_) => true,
            _ => false,
        };
        if raw {
            return Err(InferenceError::unsupported(
                "NInfer qualification requires one raw token array and one choice",
            ));
        }
        Ok(())
    }

    fn normal(
        ids: Vec<u32>,
        limit: Option<u32>,
        stop: Option<StopSequence>,
        window: ContextWindow,
    ) -> InferenceResult<Self> {
        if let Some(stop) = &stop {
            stop.validate_limits()?;
        }
        let stops = match stop {
            Some(StopSequence::One(stop)) => vec![stop],
            Some(StopSequence::Many(stops)) => stops,
            None => Vec::new(),
        };
        let stops = stops.into_iter().filter(|stop| !stop.is_empty()).collect();
        let limit = output_limit(limit)?;
        window.check(ids.len(), limit)?;
        Ok(Self {
            ids,
            limit,
            termination: Termination::Normal(stops),
        })
    }
}

pub(super) fn chat_ids(
    request: &GenerationRequest,
    tokenizer: &BundleTokenizer,
) -> InferenceResult<Vec<u32>> {
    exact_model(&request.model)?;
    request.validate()?;
    greedy_controls(
        request.temperature,
        request.top_p,
        request.presence_penalty,
        request.frequency_penalty,
    )?;
    if request.tools.is_some()
        || request.tool_choice.is_some()
        || request.parallel_tool_calls.is_some()
        || request.response_format.is_some()
        || request.logprobs == Some(true)
        || request.top_logprobs.is_some()
        || request.logit_bias.is_some()
        || request.seed.is_some()
        || request.reasoning.is_some()
        || request.reasoning_effort.is_some()
        || request.prompt_cache_key.is_some()
        || request.prompt_cache_retention.is_some()
    {
        return Err(InferenceError::unsupported(
            "NInfer does not support chat tools, response format, logit, reasoning, or cache controls",
        ));
    }
    // Agent session metadata is sanitized by the typed ingress. It has no
    // effect on rendering or token selection, even for direct trait callers.
    request_extras(&request.extra, request.agent_session_source().is_some())?;
    tokenizer.text_ids(tokenizer.render(&request.messages)?)
}

fn exact_model(model: &str) -> InferenceResult<()> {
    if model == MODEL_ID {
        Ok(())
    } else {
        Err(InferenceError::model_not_found(model))
    }
}

fn request_extras(
    extra: &std::collections::BTreeMap<String, serde_json::Value>,
    has_session: bool,
) -> InferenceResult<()> {
    if let Some(key) = extra.keys().find(|key| {
        !(has_session
            && matches!(
                key.as_str(),
                "mesh_internal_agent_session_id" | "mesh_internal_agent_session_source"
            ))
    }) {
        return Err(InferenceError::unsupported(format!(
            "NInfer does not support request option {key}"
        )));
    }
    Ok(())
}

fn greedy_controls(
    temperature: Option<f32>,
    top_p: Option<f32>,
    presence: Option<f32>,
    frequency: Option<f32>,
) -> InferenceResult<()> {
    if temperature.is_some_and(|value| value != 0.0)
        || top_p.is_some_and(|value| value != 1.0)
        || presence.is_some_and(|value| value != 0.0)
        || frequency.is_some_and(|value| value != 0.0)
    {
        return Err(InferenceError::unsupported(
            "NInfer serving currently supports greedy generation only",
        ));
    }
    Ok(())
}

fn output_limit(max: Option<u32>) -> InferenceResult<NonZeroUsize> {
    let limit = max.unwrap_or(64);
    if !(1..=super::MAX_OUTPUT_TOKENS).contains(&limit) {
        return Err(InferenceError::invalid_request(
            "NInfer max_tokens must be in 1..=513",
        ));
    }
    NonZeroUsize::new(limit as usize)
        .ok_or_else(|| InferenceError::internal("zero NInfer output limit"))
}
