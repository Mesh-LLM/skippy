//! One request on the device: its state, its selections and its retirement.
use super::{Forward, elapsed_ns, mtp::Speculative, session::Session};
use crate::{
    drafting::FirstToken,
    kernels::resident::{
        request::{Outcome, Request, RequestSession, merge, run},
        retirement::{self, Drain, Lease},
    },
    trace::{EarlyDraftTrace, GenerationTrace},
};
use anyhow::{Context as _, Result, ensure};
use std::time::Instant;

/// What the caller of a request sees of it.
pub(super) struct Observer<'a> {
    pub(super) cancelled: &'a dyn Fn() -> bool,
    /// Gets each output token, and can end the output with it.
    pub(super) selected: &'a mut dyn FnMut(u32) -> Result<bool>,
    pub(super) trace: &'a mut GenerationTrace,
}

impl Forward<'_, '_> {
    /// Serve `request`. Every result, errors included, comes after the device is done.
    pub(super) fn execute(&self, request: Request<'_>, observer: Observer<'_>) -> Result<Outcome> {
        let cancelled = observer.cancelled;
        let lease = self.lane.enter(cancelled)?;
        ensure!(
            self.context.can_release_children(),
            "request worker has an uncertain CUDA context"
        );
        let capacity = request.capacity();
        let speculative = match self.mtp {
            Some(_) => Some(Speculative::new(self.context, capacity)?),
            None => None,
        };
        let active = Active {
            session: Session::allocate(self.context, capacity)?,
            drain: Drain::new(&self.lane, || {
                self.context.retire().inspect_err(|error| {
                    tracing::error!(%error, "request drain failed; worker stopped");
                })
            }),
            forward: self,
            speculative,
            observer,
            decode_start: None,
            _lease: lease,
        };
        if let Err(error) = active.session.state.buffer.zero() {
            let error = error.context("zero request state");
            return merge(Err(error), active.retire(None));
        }
        let outcome = run(request, active)?;
        retirement::check(cancelled)?;
        Ok(outcome)
    }
}

/// A request that holds the lane.
struct Active<'f, 'm, 'ctx, 'o, D: FnOnce() -> Result<()>> {
    // Dropped in this order: wait for the device, release the state, reopen the lane.
    drain: Drain<'f, D>,
    forward: &'f Forward<'m, 'ctx>,
    session: Session<'ctx>,
    /// `None` when the engine does not draft.
    speculative: Option<Speculative<'ctx>>,
    observer: Observer<'o>,
    /// `None` until the first token is selected.
    decode_start: Option<Instant>,
    _lease: Lease<'f>,
}

impl<D: FnOnce() -> Result<()>> Active<'_, '_, '_, '_, D> {
    /// Feed the prompt and select the first token.
    fn start(&mut self, prompt: &[u32]) -> Result<u32> {
        let start = Instant::now();
        let cancelled = self.observer.cancelled;
        let first = self.forward.prompt(&mut self.session, prompt, cancelled)?;
        if let Some(spec) = &mut self.speculative
            && self.forward.mtp()?.first_token == FirstToken::AfterDraft
        {
            self.forward.draft_prompt(spec, prompt, first, cancelled)?;
        }
        let prefill_ns = elapsed_ns(start);
        retirement::check(cancelled)?;
        self.observer.trace.prefill_ns = Some(prefill_ns);
        self.decode_start = Some(Instant::now());
        Ok(first)
    }
}

impl<D: FnOnce() -> Result<()>> RequestSession for Active<'_, '_, '_, '_, D> {
    fn select(&mut self, index: usize, input: &[u32], remaining: usize) -> Result<Vec<u32>> {
        if index == 0 {
            return Ok(vec![self.start(input)?]);
        }
        let &pending = input.last().context("no token to feed")?;
        let (forward, cancelled) = (self.forward, self.observer.cancelled);
        let ids = match &mut self.speculative {
            Some(spec) => forward.round(&mut self.session, spec, pending, remaining, cancelled)?,
            None => vec![forward.step(&mut self.session, pending, cancelled)?],
        };
        if let Err(error) = retirement::check(cancelled) {
            let kept = if ids.len() > 1 {
                self.keep_prefix(1)
            } else {
                Ok(())
            };
            return merge(Err(error), kept);
        }
        Ok(ids)
    }

    fn selected(&mut self, id: u32) -> Result<bool> {
        (self.observer.selected)(id)
    }

    fn first_published(&mut self, prompt: &[u32], id: u32) -> Result<()> {
        let published = Instant::now();
        let Some(spec) = self.speculative.as_mut().filter(|spec| !spec.has_prompt()) else {
            return Ok(());
        };
        let cancelled = self.observer.cancelled;
        retirement::check(cancelled)?;
        let callback_to_start_ns = elapsed_ns(published);
        self.forward.draft_prompt(spec, prompt, id, cancelled)?;
        self.observer.trace.early_draft = Some(EarlyDraftTrace {
            callback_to_start_ns,
            callback_to_end_ns: elapsed_ns(published),
        });
        Ok(())
    }

    fn between_ids(&self) -> Result<()> {
        retirement::check(self.observer.cancelled)
    }

    fn keep_prefix(&mut self, kept: usize) -> Result<()> {
        let spec = self
            .speculative
            .as_mut()
            .context("the engine does not draft")?;
        self.forward.keep_prefix(&mut self.session, spec, kept)
    }

    fn retire(mut self, outcome: Option<&Outcome>) -> Result<()> {
        let Forward { context, lane, .. } = self.forward;
        let start = Instant::now();
        let drained = self.drain.finish();
        let trace = self.observer.trace;
        trace.final_cursor = self.session.cursor.past().ok();
        trace.decode_ns = self
            .decode_start
            .map(|decode| elapsed_ns(decode).saturating_sub(elapsed_ns(start)));
        trace.drain_ns = Some(elapsed_ns(start));
        drained?;
        if let Some(outcome) = outcome {
            let past = self.session.cursor.past()?;
            ensure!(
                past == outcome.past,
                "the request fed {past} rows, not {}",
                outcome.past
            );
        }
        let graphs = self.session.round.trace;
        drop(self.session);
        let released = context.retire();
        // Dropping the session can itself leave the context uncertain.
        if released.is_err() || !context.can_release_children() {
            lane.stop();
            released?;
            anyhow::bail!("the request state could not be released");
        }
        trace.drain_ns = Some(elapsed_ns(start));
        trace.drained = true;
        let graphed = self
            .forward
            .mtp
            .as_ref()
            .is_some_and(|mtp| mtp.graphs.is_some());
        trace.round_graph = graphed.then_some(graphs);
        Ok(())
    }
}
