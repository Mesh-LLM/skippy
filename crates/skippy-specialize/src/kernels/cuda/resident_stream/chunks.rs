//! Chunks of rows: the prompt, a decoded token, or a verify.
use super::{Forward, RowPosition, session::Session};
use crate::kernels::{cuda::resident::scratch::Slot, resident::retirement};
use anyhow::{Context as _, Result};
use std::num::NonZeroUsize;

/// What a chunk holds, and the tokens it selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Pass {
    /// Prompt rows that more prompt rows follow. Selects nothing.
    PromptStart,
    /// The last prompt rows. Selects the token after them.
    PromptEnd,
    /// One decoded row. Selects the token after it.
    Step,
    /// The pending token and its proposals. Selects the token after each.
    Verify,
}

impl<'ctx> Forward<'_, 'ctx> {
    /// Feed the prompt and select the first output token.
    pub(super) fn prompt(
        &self,
        session: &mut Session<'ctx>,
        tokens: &[u32],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<u32> {
        session
            .cursor
            .check_rows(NonZeroUsize::try_from(tokens.len())?)?;
        let mut chunks = tokens.chunks(self.max_rows);
        let last = chunks.next_back().context("empty prompt")?;
        for chunk in chunks {
            self.chunk(session, chunk, Pass::PromptStart, cancelled, || Ok(()))?;
        }
        self.chunk(session, last, Pass::PromptEnd, cancelled, || {
            self.read_selection()
        })
    }

    /// Feed one token and select the next.
    pub(super) fn step(
        &self,
        session: &mut Session<'ctx>,
        token: u32,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<u32> {
        self.chunk(session, &[token], Pass::Step, cancelled, || {
            self.read_selection()
        })
    }

    /// Feed a pending token and its proposals, and select the token after each.
    pub(super) fn verify(
        &self,
        session: &mut Session<'ctx>,
        tokens: &[u32],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<u32>> {
        self.chunk(session, tokens, Pass::Verify, cancelled, || {
            self.mtp()?.read_verify(tokens.len())
        })
    }

    /// Run one chunk, wait for it and `read` what it selected. The rows count as fed only
    /// once all of that has succeeded.
    fn chunk<T>(
        &self,
        session: &mut Session<'ctx>,
        tokens: &[u32],
        pass: Pass,
        cancelled: &dyn Fn() -> bool,
        read: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let check = || retirement::check(cancelled);
        check()?;
        let rows = NonZeroUsize::try_from(tokens.len())?;
        let position = RowPosition {
            past: session.cursor.past()?,
            capacity: session.capacity,
        };
        session.cursor.check_rows(rows)?;
        self.scratch.upload(Slot::Token, tokens)?;
        // The upload used the default stream, for which a nonblocking one does not wait.
        self.context.retire()?;
        let step = session.cursor.begin(rows)?;
        let work = match pass {
            Pass::Verify => self.enqueue_verify(
                rows.get(),
                &session.state,
                &mut session.round,
                position,
                check,
            ),
            _ => self.enqueue(rows.get(), &session.state, position, pass, check),
        };
        self.drain(work.and_then(|()| check()))?;
        check()?;
        let selected = read()?;
        step.commit();
        Ok(selected)
    }
}
