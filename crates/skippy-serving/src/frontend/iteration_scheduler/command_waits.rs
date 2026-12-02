//! How the scheduler worker waits for commands: idle until work arrives,
//! briefly while a cache operation defers, while a direct batch coalesces,
//! and between iterations. Each wait is a debug span under `stage.scheduler`,
//! so time the runtime sits unused between native calls has a name.

use super::*;
use crate::runtime_state::panic_recovery::try_lock_runtime;

impl SchedulerWorker {
    /// Give already-queued requests priority over the next checkpoint copy.
    ///
    /// A resident prefix capture copies and assembles a large KV page on the
    /// scheduler thread. While a request is decoding it must not run: each
    /// bounded step is followed by another scheduler turn, so the copy would
    /// interleave with decode and stall every token. Leave the job offered and
    /// resume it once no request is in flight; nothing here blocks on it.
    pub(super) fn run_prefix_capture_after_work(&mut self) -> bool {
        if self.request_in_flight() {
            return true;
        }
        let Some(mut runtime) = try_lock_runtime(&self.runtime) else {
            return true;
        };
        if !runtime.has_prefix_capture_work() {
            return true;
        }
        match self.commands.try_recv() {
            Ok(SchedulerCommand::Shutdown) | Err(std_mpsc::TryRecvError::Disconnected) => {
                drop(runtime);
                self.fail_all(InferenceError::backend("iteration scheduler stopped"));
                false
            }
            Ok(command) => {
                drop(runtime);
                self.handle_command(command);
                true
            }
            Err(std_mpsc::TryRecvError::Empty) => {
                runtime.run_prefix_capture_step();
                true
            }
        }
    }

    /// Whether any admitted request still has scheduler work, a sampling
    /// lane, a decode wave, or token state in the runtime.
    fn request_in_flight(&self) -> bool {
        !self.requests.is_empty()
            || !self.direct_iterations.is_empty()
            || !self.verifications.is_empty()
            || !self.drafts.is_empty()
            || self.active_runtime_sessions > 0
            || try_lock_runtime(&self.runtime).is_some_and(|runtime| {
                runtime.nonempty_active_session_count() > 0 || runtime.active_session_count() > 0
            })
    }

    pub(super) fn advance_prefix_capture(&mut self) -> bool {
        if self.request_in_flight() {
            return false;
        }
        try_lock_runtime(&self.runtime).is_some_and(|mut runtime| runtime.run_prefix_capture_step())
    }

    /// Advance pending checkpoint copies while idle, checking for requests
    /// before every bounded step. When no copy can run, block for commands.
    pub(super) fn wait_idle(&mut self) -> bool {
        loop {
            match self.commands.try_recv() {
                Ok(SchedulerCommand::Shutdown) | Err(std_mpsc::TryRecvError::Disconnected) => {
                    return false;
                }
                Ok(command) => {
                    self.handle_command(command);
                    return true;
                }
                Err(std_mpsc::TryRecvError::Empty) if self.advance_prefix_capture() => {}
                Err(std_mpsc::TryRecvError::Empty) => break,
            }
        }
        let span = ActiveSpan::start(
            self.telemetry.as_ref(),
            "stage.scheduler_idle",
            SpanLevel::Debug,
        );
        let command = self.commands.recv();
        span.end();
        match command {
            Ok(SchedulerCommand::Shutdown) | Err(_) => false,
            Ok(command) => {
                self.handle_command(command);
                true
            }
        }
    }

    /// Wait up to `timeout` for one command, as the span `name`; false once
    /// the worker should stop.
    pub(super) fn wait_for_scheduler_command(
        &mut self,
        name: &'static str,
        timeout: Duration,
    ) -> bool {
        let span = ActiveSpan::start(self.telemetry.as_ref(), name, SpanLevel::Debug);
        let command = self.commands.recv_timeout(timeout);
        span.end();
        match command {
            Ok(SchedulerCommand::Shutdown) => {
                self.fail_all(InferenceError::backend("iteration scheduler stopped"));
                false
            }
            Ok(command) => {
                self.handle_command(command);
                true
            }
            Err(std_mpsc::RecvTimeoutError::Timeout) => true,
            Err(std_mpsc::RecvTimeoutError::Disconnected) => false,
        }
    }

    /// Hold a direct batch open for up to the coalesce window while more
    /// active sessions may still join it; false once the worker should stop.
    ///
    /// A batch that holds a prefill waits for a full wave rather than for the
    /// sessions already active, and for a window sized to the prompt: the
    /// requests that arrive together should prefill together. While it
    /// waits, cache operations that would admit another session into the
    /// wave run at once instead of taking a turn of their own, so a request
    /// that is a few milliseconds behind can still submit its prefill in time.
    pub(super) fn coalesce_direct_iterations(&mut self) -> bool {
        let Gather { target, window } = self.batch_policy.gather(&BatchView::of(
            &self.direct_iterations,
            self.active_runtime_sessions,
            self.direct_group_batch_size,
            self.max_direct_iteration_tokens,
        ));
        let queued_before = self.direct_iterations.len();
        if target <= queued_before {
            return true;
        }

        let mut span = ActiveSpan::start(
            self.telemetry.as_ref(),
            "stage.scheduler_coalesce",
            SpanLevel::Debug,
        );
        let deadline = Instant::now() + window;
        let mut timed_out = false;
        let mut running = true;
        while running
            && !self.direct_iterations.is_empty()
            && self.drafts.is_empty()
            && self.verifications.is_empty()
            && self.direct_iterations.len() < target
        {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                timed_out = true;
                break;
            };
            match self.commands.recv_timeout(remaining) {
                Ok(SchedulerCommand::Shutdown) => {
                    self.fail_all(InferenceError::backend("iteration scheduler stopped"));
                    running = false;
                }
                Ok(command) => {
                    self.handle_command(command);
                    self.admit_into_wave_while_coalescing();
                }
                Err(std_mpsc::RecvTimeoutError::Timeout) => timed_out = true,
                Err(std_mpsc::RecvTimeoutError::Disconnected) => running = false,
            }
            if timed_out {
                break;
            }
        }
        span.extend_attributes([
            (
                "skippy.scheduler.coalesce_target".to_string(),
                json!(target),
            ),
            (
                "skippy.scheduler.coalesce_window_ms".to_string(),
                json!(window.as_secs_f64() * 1_000.0),
            ),
            (
                "skippy.scheduler.coalesce_queued_before".to_string(),
                json!(queued_before),
            ),
            (
                "skippy.scheduler.coalesce_queued_after".to_string(),
                json!(self.direct_iterations.len()),
            ),
            (
                "skippy.scheduler.coalesce_timed_out".to_string(),
                json!(timed_out),
            ),
        ]);
        span.end();
        running
    }

    /// Run the cache operations that admit sessions into the wave being
    /// coalesced, while it still has room. Each is a few hundred
    /// microseconds; its request then submits the prefill the wave waits for.
    fn admit_into_wave_while_coalescing(&mut self) {
        self.refresh_cache_wave_sessions();
        while should_fill_cache_runtime_wave(
            true,
            self.cache_runtime_queue.has_wave_aware_operations(),
            self.cache_wave_sessions,
            self.max_direct_batch_size,
        ) {
            self.cache_runtime_queue.advance_turn();
            self.run_cache_runtime_operation();
            self.refresh_cache_wave_sessions();
        }
    }

    /// The configured pause between iterations, open to commands; false once
    /// the worker should stop.
    pub(super) fn wait_iteration_interval(&mut self) -> bool {
        if self.iteration_interval.is_zero()
            || !self.drafts.is_empty()
            || !self.verifications.is_empty()
        {
            return true;
        }
        self.wait_for_scheduler_command("stage.scheduler_interval", self.iteration_interval)
    }
}
