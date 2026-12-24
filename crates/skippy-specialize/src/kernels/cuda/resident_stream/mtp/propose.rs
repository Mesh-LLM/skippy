//! The proposals of a round.
use super::{Choices, Forward, Speculative};
use crate::kernels::{
    cuda::{native_draft::Input, resident::launch::Chunk},
    proposals::HeadRole,
    resident::retirement,
};
use anyhow::{Context as _, Result, ensure};

impl<'ctx> Forward<'_, 'ctx> {
    /// Choose `count` proposals to follow `pending`.
    pub(super) fn propose(
        &self,
        spec: &mut Speculative<'ctx>,
        pending: u32,
        count: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<u32>> {
        let base = spec.past;
        if let Some(choices) = &mut spec.choices {
            choices.history.begin(base, pending, spec.last.as_ref())?;
        }
        let choices = spec
            .choices
            .as_ref()
            .context("the draft has not read the prompt")?;
        let mut proposals = Vec::with_capacity(count);
        if count == 0 {
            return Ok(proposals);
        }
        if let Some(first) = choices.first {
            proposals.push(self.choose(choices, &[], first)?);
        } else {
            retirement::check(cancelled)?;
            ensure!(
                choices.history.complete(&mut proposals, count),
                "the draft made no first proposal"
            );
        }
        while proposals.len() < count {
            retirement::check(cancelled)?;
            // The draft runs once per proposal, and only its own proposals need it.
            if choices.history.complete(&mut proposals, count) {
                break;
            }
            let previous = *proposals.last().context("no proposal to continue")?;
            let past = base + proposals.len() - 1;
            let next = self.propose_after(spec, &[previous], Input::Cache, past)?;
            proposals.push(self.choose(choices, &proposals, next)?);
        }
        Ok(proposals)
    }

    /// The proposal after `prefix` in place of the draft's `choice`: what the history
    /// predicts, or else the best of a shortlist on the target's own head.
    fn choose(&self, choices: &Choices, prefix: &[u32], choice: u32) -> Result<u32> {
        let mtp = self.mtp()?;
        let role = HeadRole::after(prefix);
        let history = &choices.history;
        if let Some(token) = history.replacement(prefix, mtp.heads.of(role)) {
            return Ok(token);
        }
        let shortlist =
            choices
                .rescorer
                .shortlist(choice, history.committed(), &mtp.heads, role)?;
        let Some(shortlist) = shortlist else {
            return Ok(choice);
        };
        mtp.draft.upload_shortlist(&shortlist)?;
        // The upload used the default stream, for which a nonblocking one does not wait.
        self.context.retire()?;
        let e = self.launcher(1, Chunk::Step);
        self.drain(mtp.draft.score_shortlist(&e, &shortlist))?;
        shortlist.best(&mtp.draft.shortlist_scores(&shortlist)?)
    }
}
