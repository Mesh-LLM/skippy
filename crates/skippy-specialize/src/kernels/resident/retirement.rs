use anyhow::{Result, ensure};
use std::cell::Cell;

/// Fail with [`Cancelled`] once `cancelled` reports it.
pub(in crate::kernels) fn check(cancelled: &dyn Fn() -> bool) -> Result<()> {
    if cancelled() {
        return Err(Cancelled.into());
    }
    Ok(())
}

/// The error of a request that its caller cancelled.
#[derive(Debug)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("request cancelled")
    }
}

impl std::error::Error for Cancelled {}

#[derive(Default, Clone, Copy)]
enum State {
    #[default]
    Idle,
    Busy,
    Stopped,
}

/// Thread-local lane. A failed physical drain permanently closes admission.
#[derive(Default)]
pub(in crate::kernels) struct Lane(Cell<State>);

impl Lane {
    pub(in crate::kernels) fn enter(&self, cancelled: &dyn Fn() -> bool) -> Result<Lease<'_>> {
        check(cancelled)?;
        match self.0.get() {
            State::Idle => {
                self.0.set(State::Busy);
                Ok(Lease(self))
            }
            State::Busy => anyhow::bail!("request lane busy until retirement"),
            State::Stopped => anyhow::bail!("request lane stopped after failed drain"),
        }
    }

    pub(in crate::kernels) fn stop(&self) {
        self.0.set(State::Stopped);
    }

    pub(in crate::kernels) fn available(&self) -> bool {
        matches!(self.0.get(), State::Idle)
    }
}

pub(in crate::kernels) struct Lease<'a>(&'a Lane);

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        if matches!(self.0.0.get(), State::Busy) {
            self.0.0.set(State::Idle);
        }
    }
}

/// Declare before device owners and the lease, so unwind drains before either drops.
pub(in crate::kernels) struct Drain<'a, F: FnOnce() -> Result<()>> {
    lane: &'a Lane,
    pending: Option<F>,
}

impl<'a, F: FnOnce() -> Result<()>> Drain<'a, F> {
    pub(in crate::kernels) const fn new(lane: &'a Lane, drain: F) -> Self {
        Self {
            lane,
            pending: Some(drain),
        }
    }

    pub(in crate::kernels) fn finish(&mut self) -> Result<()> {
        let drain = self.pending.take();
        ensure!(drain.is_some(), "request already drained");
        let result = drain.map_or(Ok(()), |drain| drain());
        if result.is_err() {
            self.lane.stop();
        }
        result
    }
}

impl<F: FnOnce() -> Result<()>> Drop for Drain<'_, F> {
    fn drop(&mut self) {
        if self.pending.is_some() {
            // finish stops admission; the device drainer reports its failure.
            drop(self.finish());
        }
    }
}

#[cfg(test)]
mod tests;
