//! One generation request: what its caller asks for, and the loop that serves it.
use super::{layout::VOCAB, state::MAX_CAPACITY};
use crate::packages::qwen3_8_27b::MAX_PROMPT_TOKENS;
use anyhow::{Context, Result, ensure};
use std::num::NonZeroUsize;

const MAX_OUTPUT: usize = 513;

#[derive(Clone, Copy, Debug)]
pub enum Termination<'a> {
    FixedCount,
    /// Stop after one of these tokens, which ends the output. Like the last token of a full
    /// output it is not fed back.
    StopTokens {
        eos: &'a [u32],
        stop: &'a [u32],
    },
}

/// A checked request.
#[derive(Clone, Copy, Debug)]
pub struct Request<'a> {
    prompt: &'a [u32],
    output_limit: NonZeroUsize,
    capacity: NonZeroUsize,
    termination: Termination<'a>,
}

impl<'a> Request<'a> {
    /// `capacity` is the number of rows to reserve, by default those that a full output feeds.
    pub fn new(
        prompt: &'a [u32],
        output_limit: usize,
        capacity: Option<NonZeroUsize>,
        termination: Termination<'a>,
    ) -> Result<Self> {
        ensure!(
            (1..=MAX_PROMPT_TOKENS).contains(&prompt.len()),
            "a prompt holds 1..={MAX_PROMPT_TOKENS} tokens"
        );
        ensure!(
            (1..=MAX_OUTPUT).contains(&output_limit),
            "output limit must be in 1..={MAX_OUTPUT}"
        );
        check_ids(prompt)?;
        if let Termination::StopTokens { eos, stop } = termination {
            check_ids(eos)?;
            check_ids(stop)?;
        }
        let output_limit = NonZeroUsize::try_from(output_limit)?;
        let fed = prompt
            .len()
            .checked_add(output_limit.get() - 1)
            .context("request cursor overflow")?;
        let capacity = match capacity {
            Some(capacity) => capacity,
            None => NonZeroUsize::try_from(fed)?,
        };
        ensure!(
            (fed..=MAX_CAPACITY).contains(&capacity.get()),
            "request capacity must be in {fed}..={MAX_CAPACITY}"
        );
        Ok(Self {
            prompt,
            output_limit,
            capacity,
            termination,
        })
    }

    pub const fn prompt(self) -> &'a [u32] {
        self.prompt
    }

    pub const fn capacity(self) -> NonZeroUsize {
        self.capacity
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    Length,
    Eos,
    Stop,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Outcome {
    pub ids: Vec<u32>,
    /// Rows that were fed: the prompt and every output token but the last.
    pub past: usize,
    pub finish: Finish,
}

/// The state that serves one request.
pub(in crate::kernels) trait RequestSession {
    /// Feed `input` and select one to `remaining` tokens. `index` counts the tokens that
    /// were selected before.
    fn select(&mut self, index: usize, input: &[u32], remaining: usize) -> Result<Vec<u32>>;
    /// Show a token to the caller, who can end the output with it.
    fn selected(&mut self, id: u32) -> Result<bool>;
    /// Runs once, after the caller has seen the first token, also when it is the last one.
    fn first_published(&mut self, prompt: &[u32], id: u32) -> Result<()>;
    /// Runs between two tokens of one selection.
    fn between_ids(&self) -> Result<()>;
    /// Drop the rows after the first `kept` tokens of the latest selection.
    fn keep_prefix(&mut self, kept: usize) -> Result<()>;
    /// Release the session once the device is done with it.
    fn retire(self, outcome: Option<&Outcome>) -> Result<()>;
}

/// Serve a request. Its outcome counts only once the session has retired.
pub(in crate::kernels) fn run<S: RequestSession>(
    request: Request<'_>,
    mut session: S,
) -> Result<Outcome> {
    let result = generate(request, &mut session);
    let retired = session.retire(result.as_ref().ok());
    merge(result, retired)
}

/// The result of an operation whose clean-up can fail as well.
pub(in crate::kernels) fn merge<T>(result: Result<T>, retired: Result<()>) -> Result<T> {
    match (result, retired) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
        (Err(error), Err(retire)) => {
            let site = error.to_string();
            Err(error.context(format!(
                "{site}; request retirement also failed: {retire:#}"
            )))
        }
    }
}

fn generate(request: Request<'_>, session: &mut impl RequestSession) -> Result<Outcome> {
    let limit = request.output_limit.get();
    let mut ids = Vec::with_capacity(limit);
    loop {
        let index = ids.len();
        let input = ids.last().map_or(request.prompt, std::slice::from_ref);
        let selected = session.select(index, input, limit - index)?;
        ensure!(
            (1..=limit - index).contains(&selected.len()),
            "a selection returned an invalid token count"
        );
        let count = selected.len();
        for (offset, id) in selected.into_iter().enumerate() {
            ids.push(id);
            let last_selected = offset + 1 == count;
            let publication = session.selected(id).and_then(|caller_stop| {
                let finish = request
                    .termination
                    .finish(id)
                    .or(caller_stop.then_some(Finish::Stop))
                    .or((ids.len() == limit).then_some(Finish::Length));
                if !last_selected && finish.is_none() {
                    session.between_ids()?;
                }
                Ok(finish)
            });
            let finish = if !last_selected && !matches!(publication, Ok(None)) {
                merge(publication, session.keep_prefix(offset + 1))?
            } else {
                publication?
            };
            if ids.len() == 1 {
                session.first_published(request.prompt, id)?;
            }
            if let Some(finish) = finish {
                return Ok(Outcome {
                    past: request.prompt.len() + ids.len() - 1,
                    ids,
                    finish,
                });
            }
        }
    }
}

impl Termination<'_> {
    fn finish(self, id: u32) -> Option<Finish> {
        match self {
            Self::StopTokens { eos, .. } if eos.contains(&id) => Some(Finish::Eos),
            Self::StopTokens { stop, .. } if stop.contains(&id) => Some(Finish::Stop),
            Self::StopTokens { .. } | Self::FixedCount => None,
        }
    }
}

fn check_ids(ids: &[u32]) -> Result<()> {
    ensure!(
        ids.iter().all(|&id| (id as usize) < VOCAB),
        "token outside native embedding vocabulary"
    );
    Ok(())
}

#[cfg(test)]
#[path = "request/lifecycle_tests.rs"]
mod lifecycle_tests;

#[cfg(test)]
#[path = "request/first_published_tests.rs"]
mod first_published_tests;
