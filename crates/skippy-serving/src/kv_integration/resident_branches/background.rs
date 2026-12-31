//! Admission for caller-driven work on a parked resident continuation.
//! A decision covers one quantum, never the backlog behind it.
use super::*;
use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

/// Refresh this view before each poll. A queued request always wins.
#[derive(Clone, Copy, Debug)]
pub enum Foreground {
    Ready,
    Due(Instant),
    Idle,
}

#[derive(Debug, PartialEq, Eq)]
#[must_use]
pub enum PrefillProgress {
    Empty,
    Deferred,
    /// Greedy prediction after the oldest queued chunk.
    Committed(i32),
}

/// A FIFO of independent, caller-supplied token chunks. Dropping the queue
/// cancels unsent work and drops its lease. It never runs autonomously.
pub struct BackgroundPrefill {
    branch: FrozenBranch,
    chunks: VecDeque<Vec<i32>>,
    pending: usize,
    quantum: NonZeroUsize,
    last_cost: Option<Duration>,
}

#[derive(Debug, PartialEq, Eq)]
enum Admission {
    Yield,
    Run,
}

#[must_use]
fn admit(foreground: Foreground, now: Instant, cost: Option<Duration>) -> Admission {
    match foreground {
        Foreground::Ready => Admission::Yield,
        Foreground::Due(at) if at.saturating_duration_since(now) <= cost.unwrap_or_default() => {
            Admission::Yield
        }
        Foreground::Due(_) | Foreground::Idle => Admission::Run,
    }
}

impl BackgroundPrefill {
    #[must_use]
    pub fn new(branch: FrozenBranch, quantum: NonZeroUsize) -> Self {
        Self {
            branch,
            chunks: VecDeque::new(),
            pending: 0,
            quantum,
            last_cost: None,
        }
    }

    #[must_use]
    pub fn pending_tokens(&self) -> usize {
        self.pending
    }

    /// Stop scheduling and keep only the last committed boundary.
    #[must_use]
    pub fn into_branch(self) -> FrozenBranch {
        self.branch
    }

    /// The context cap bounds queued inputs even when the foreground never idles.
    pub fn enqueue(&mut self, lane: &ResidentLane, chunk: &[i32]) -> Result<()> {
        ensure!(
            lane.tier(&self.branch)? == BranchTier::Resident,
            "background branch must be resident"
        );
        ensure!(
            chunk.len() <= self.quantum.get(),
            "background quantum exceeded"
        );
        lane.validate_suffix(chunk)?;
        ensure!(
            self.branch
                .0
                .tokens
                .len()
                .saturating_add(self.pending)
                .saturating_add(chunk.len())
                <= lane.context,
            "background context exhausted"
        );
        self.chunks.push_back(chunk.to_vec());
        self.pending += chunk.len();
        Ok(())
    }

    /// Poll once between foreground requests or while idle. The first chunk
    /// probes the cost when there is slack. Later polls budget both switches
    /// and the forward pass. An in-flight quantum cannot be preempted.
    pub fn poll(
        &mut self,
        lane: &mut ResidentLane,
        foreground: Foreground,
    ) -> Result<PrefillProgress> {
        let Some(chunk) = self.chunks.front() else {
            return Ok(PrefillProgress::Empty);
        };
        if admit(foreground, Instant::now(), self.last_cost) == Admission::Yield {
            return Ok(PrefillProgress::Deferred);
        }
        let started = Instant::now();
        let next = lane.background_step(&mut self.branch, chunk)?;
        self.last_cost = Some(started.elapsed());
        self.pending -= chunk.len();
        self.chunks.pop_front();
        Ok(PrefillProgress::Committed(next))
    }
}

impl ResidentLane {
    fn background_step(&mut self, branch: &mut FrozenBranch, chunk: &[i32]) -> Result<i32> {
        self.collect()?;
        ensure!(
            self.tier(branch)? == BranchTier::Resident,
            "background branch must be resident"
        );
        // A second owner of the old background keeps it pinned across
        // both switches. Refuse before leaving the foreground if the new
        // boundary would have nowhere to go on the return trip.
        let shared = Arc::strong_count(&branch.0) > 1;
        let resident = self.resident_count();
        let limit = self.cache.resident_config.max_entries;
        ensure!(
            resident < limit && (!shared || (resident < PARKED && resident + 1 < limit)),
            "insufficient slots for background exchange"
        );
        // A stored outgoing boundary would turn rollback into synchronous I/O.
        if let Some(current) = self.current.upgrade() {
            ensure!(
                self.tier(&FrozenBranch(current))? == BranchTier::Resident,
                "foreground branch must be resident"
            );
        }
        ensure!(
            self.runtime.used()?.saturating_add(chunk.len() as u64) <= self.pool_tokens,
            "insufficient background capacity"
        );
        self.switch(branch)?;
        let result = self.append(chunk);
        // A failed native forward poisons the lane. For a recoverable refusal
        // still return to the foreground before exposing the error.
        if !self.failed
            && let Err(error) = self.switch(branch)
        {
            self.failed = true;
            return Err(error.context("foreground restore failed, discard lane"));
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ready_or_due_work_preempts_even_the_first_probe() {
        let now = Instant::now();
        assert_eq!(admit(Foreground::Ready, now, None), Admission::Yield);
        assert_eq!(admit(Foreground::Due(now), now, None), Admission::Yield);
        let cost = Duration::from_millis(3);
        let due = Foreground::Due(now + cost);
        assert_eq!(admit(due, now, None), Admission::Run);
        assert_eq!(admit(due, now, Some(cost)), Admission::Yield);
        assert_eq!(admit(due, now, Some(cost / 2)), Admission::Run);
        assert_eq!(admit(Foreground::Idle, now, Some(cost)), Admission::Run);
    }
}
