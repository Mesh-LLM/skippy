//! Proposals that the request's own committed output predicts.
//!
//! When the latest tokens occurred before and every earlier occurrence had the same
//! successor, that successor replaces the draft's choice. Proposals can extend the tokens
//! that are looked up, but only committed output supplies a prediction.
use super::{Coverage, LOOKBACK};
use crate::kernels::resident::speculation::{DEPTH, Round};
use anyhow::{Result, ensure};

/// Tokens that must recur before their successor is trusted.
const SPAN: usize = 16;
/// The same for a successor that the draft's head cannot name.
const UNCOVERED_SPAN: usize = 4;

/// The committed output of one request, up to the pending token.
pub(in crate::kernels) struct History {
    tokens: Vec<u32>,
    /// The target position that the pending token will take.
    next: usize,
}

impl History {
    /// The history after the prompt's rows and the `first` output token.
    pub(in crate::kernels) fn new(prompt: usize, first: u32) -> Self {
        Self {
            tokens: vec![first],
            next: prompt,
        }
    }

    /// Start a round at `base`. The previous round is remembered only now, so tokens that
    /// a stop kept from being published never reach a proposal.
    pub(in crate::kernels) fn begin(
        &mut self,
        base: usize,
        pending: u32,
        previous: Option<&Round>,
    ) -> Result<()> {
        if let Some(round) = previous {
            ensure!(
                round.base_past == self.next
                    && round.base_past.checked_add(round.emitted.len()) == Some(base),
                "the proposal history does not follow the committed cursor"
            );
            self.tokens.extend_from_slice(&round.emitted);
            self.tokens
                .drain(..self.tokens.len().saturating_sub(LOOKBACK));
            self.next = base;
        }
        ensure!(
            self.next == base && self.tokens.last() == Some(&pending),
            "the proposal history does not end in the pending token"
        );
        Ok(())
    }

    pub(in crate::kernels) fn committed(&self) -> &[u32] {
        &self.tokens
    }

    /// The token to propose after `prefix` in place of the choice of the draft's `head`.
    pub(in crate::kernels) fn replacement(&self, prefix: &[u32], head: &Coverage) -> Option<u32> {
        successor::<SPAN>(&self.tokens, prefix).or_else(|| {
            successor::<UNCOVERED_SPAN>(&self.tokens, prefix).filter(|&token| head.misses(token))
        })
    }

    /// Extend `proposals` to `count` if the history predicts every missing one, which
    /// needs no draft forward. Otherwise leave them as they are.
    pub(in crate::kernels) fn complete(&self, proposals: &mut Vec<u32>, count: usize) -> bool {
        match continuation(&self.tokens, proposals, count) {
            Some(rest) => {
                proposals.extend(rest);
                true
            }
            None => false,
        }
    }

    /// Whether the history will predict all of the next round's `count` proposals once
    /// `round` is remembered.
    pub(in crate::kernels) fn will_predict(&self, round: &Round, count: usize) -> bool {
        let tokens = [self.tokens.as_slice(), &round.emitted].concat();
        self.next == round.base_past && continuation(&tokens, &[], count).is_some()
    }
}

/// The predicted tokens after `prefix`, up to `count` proposals in all.
fn continuation(history: &[u32], prefix: &[u32], count: usize) -> Option<Vec<u32>> {
    if prefix.len() >= count || count > DEPTH.get() {
        return None;
    }
    let mut tokens = prefix.to_vec();
    while tokens.len() < count {
        tokens.push(successor::<SPAN>(history, &tokens)?);
    }
    Some(tokens.split_off(prefix.len()))
}

/// The token after every earlier occurrence of the last `N` tokens of `history` and
/// `prefix`, if they all agree. The last occurrence has no successor yet.
fn successor<const N: usize>(history: &[u32], prefix: &[u32]) -> Option<u32> {
    const { assert!(N >= DEPTH.get()) };
    let history = &history[history.len().saturating_sub(LOOKBACK)..];
    if history.len() <= N || prefix.len() >= DEPTH.get() {
        return None;
    }
    let mut key = [0; N];
    let (committed, proposed) = key.split_at_mut(N - prefix.len());
    committed.copy_from_slice(&history[history.len() - committed.len()..]);
    proposed.copy_from_slice(prefix);
    let mut successors = history
        .windows(N + 1)
        .filter(|row| row[..N] == key)
        .map(|row| row[N]);
    let token = successors.next()?;
    successors.all(|other| other == token).then_some(token)
}

#[cfg(test)]
mod tests;
