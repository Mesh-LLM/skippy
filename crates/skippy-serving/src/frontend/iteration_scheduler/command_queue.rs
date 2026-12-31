//! How a caller hands a command to the scheduler worker when its bounded
//! command queue has no room: new work is refused so the client can retry,
//! while work a request is already part way through waits for room.

use super::*;
use std::sync::Condvar;

/// Maximum wait interval before re-checking cancellation/deadlines when blocked
/// on a full scheduler command queue. Normal wakeups happen immediately via
/// [`CommandRoomSignal`] when the worker pops a command.
const QUEUE_ROOM_WAIT_CAP: Duration = Duration::from_millis(10);

/// Fast-path-lock-free wakeup primitive for callers waiting for room in the
/// bounded scheduler command channel. Uncontended pops pay one atomic load;
/// contended waiters wake immediately via OS condvar instead of sleeping on
/// coarse OS timer ticks (e.g. 15.6 ms on Windows).
#[derive(Default)]
pub(super) struct CommandRoomSignal {
    pops: std::sync::atomic::AtomicU64,
    waiters: AtomicUsize,
    lock: Mutex<()>,
    cv: Condvar,
}

impl CommandRoomSignal {
    pub(super) fn pops(&self) -> u64 {
        self.pops.load(Ordering::SeqCst)
    }

    pub(super) fn notify_one(&self) {
        self.pops.fetch_add(1, Ordering::SeqCst);
        if self.waiters.load(Ordering::SeqCst) > 0 {
            let _guard = self
                .lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.cv.notify_one();
        }
    }

    pub(super) fn wait_timeout(&self, observed_pops: u64, timeout: Duration) {
        self.waiters.fetch_add(1, Ordering::SeqCst);
        struct Guard<'a>(&'a AtomicUsize);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Release);
            }
        }
        let _guard = Guard(&self.waiters);
        let locked = self
            .lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.pops.load(Ordering::SeqCst) != observed_pops {
            return;
        }
        let _ = self
            .cv
            .wait_timeout(locked, timeout)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }
}

/// What a command does when the scheduler's command queue is full.
#[derive(Clone, Copy)]
pub(super) enum WhenQueueFull<'a> {
    /// Refuse with "generation queue is full". For new work, which the client
    /// can retry, and for best-effort work that may be queued from the worker
    /// thread itself, where waiting for the worker would never end.
    Refuse,
    /// Wait for room until the deadline passes or the request is cancelled.
    /// For work of a request that holds a lane and may already have streamed
    /// tokens. Its caller then waits for the result on another thread than
    /// the worker, so the worker keeps draining the queue. Queued from the
    /// worker itself, which is the only thread that makes room, it is refused
    /// instead.
    Wait {
        deadline: Option<Instant>,
        cancellation: Option<&'a skippy_inference_api::CancellationToken>,
    },
}

impl IterationScheduler {
    pub(super) fn enqueue_command(
        &self,
        mut command: SchedulerCommand,
        when_full: WhenQueueFull<'_>,
    ) -> InferenceResult<()> {
        if let Some(control) = command.cache_control() {
            control.ensure_active()?;
        }
        loop {
            let observed_pops = self.shared.direct_sessions.command_room_pops();
            match self.shared.commands.try_send(command) {
                Ok(()) => return Ok(()),
                Err(std_mpsc::TrySendError::Disconnected(_)) => {
                    return Err(InferenceError::backend("iteration scheduler stopped"));
                }
                Err(std_mpsc::TrySendError::Full(returned)) => match when_full {
                    WhenQueueFull::Refuse => return Err(generation_queue_full_error()),
                    WhenQueueFull::Wait { .. } if self.on_worker_thread() => {
                        return Err(generation_queue_full_error());
                    }
                    WhenQueueFull::Wait {
                        deadline,
                        cancellation,
                    } => {
                        ensure_direct_iteration_active(deadline, cancellation)?;
                        command = returned;
                        let wait_for = deadline
                            .map(|d| d.saturating_duration_since(Instant::now()))
                            .map_or(QUEUE_ROOM_WAIT_CAP, |rem| rem.min(QUEUE_ROOM_WAIT_CAP));
                        if !wait_for.is_zero() {
                            self.shared
                                .direct_sessions
                                .wait_for_command_room(observed_pops, wait_for);
                        }
                        ensure_direct_iteration_active(deadline, cancellation)?;
                        if let Some(control) = command.cache_control() {
                            control.ensure_active()?;
                        }
                    }
                },
            }
        }
    }

    /// Whether the calling thread is this scheduler's worker.
    fn on_worker_thread(&self) -> bool {
        self.shared
            .worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .is_some_and(|worker| worker.thread().id() == thread::current().id())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::iteration_scheduler::cache_runtime::CacheAwareRuntimeRequest;
    use crate::kv_integration::{InflightFillTable, StagingLease};
    use skippy_scheduler::step_plan::PrefixKey;
    use std::num::NonZeroUsize;
    use std::sync::atomic::AtomicU64;

    fn open_queue_scheduler() -> (IterationScheduler, std_mpsc::Receiver<SchedulerCommand>) {
        let (commands, receiver) = std_mpsc::sync_channel(4);
        let scheduler = IterationScheduler {
            shared: Arc::new(IterationSchedulerShared {
                local_execution: Default::default(),
                commands,
                max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
                uses_step_planner: false,
                shared_verify: skippy_protocol::SharedVerifyPolicy::Enabled,
                shared_draft: skippy_protocol::SharedDraftPolicy::Enabled,
                adaptive_block_mode: skippy_protocol::AdaptiveBlockMode::Adaptive,
                direct_sessions: Arc::default(),
                off_primary_batcher: Arc::new(OffPrimaryWaveBatcher::default()),
                owner_count: AtomicUsize::new(1),
                worker: Mutex::new(None),
                step_cost: None,
                active_transfers: None,
                shutdown_flush: Arc::default(),
                shutdown_deadline: Arc::default(),
                drop_shutdown_timeout: DROP_SHUTDOWN_JOIN_TIMEOUT,
            }),
        };
        (scheduler, receiver)
    }

    #[test]
    fn enqueue_skips_already_cancelled_execute_runtime_and_cache_runtime() {
        static RESERVED: AtomicU64 = AtomicU64::new(0);
        let claims = Arc::new(InflightFillTable::default());
        let (scheduler, receiver) = open_queue_scheduler();
        let cancelled = skippy_inference_api::CancellationToken::new();
        cancelled.cancel();

        let runtime_err = scheduler
            .execute_runtime_timed_bounded(
                "already-cancelled-runtime",
                "req-rt".to_string(),
                Instant::now() + Duration::from_secs(5),
                Some(&cancelled),
                |_| Ok(()),
            )
            .unwrap_err();
        assert!(
            runtime_err.to_string().contains("cancelled"),
            "{runtime_err}"
        );
        assert!(
            matches!(receiver.try_recv(), Err(std_mpsc::TryRecvError::Empty)),
            "cancelled ExecuteRuntime must not be enqueued into command channel"
        );

        let prepared = StagingLease::for_scheduler_test(
            PrefixKey(7),
            NonZeroUsize::new(32).unwrap(),
            32,
            512,
            &RESERVED,
            &claims,
            "claim-pre-cancelled",
        );
        let cache_err = scheduler
            .execute_cache_aware_runtime_timed(
                "already-cancelled-cache",
                CacheAwareRuntimeRequest {
                    operation_id: "req-cache".to_string(),
                    deadline: Instant::now() + Duration::from_secs(5),
                    cancellation: Some(&cancelled),
                    prompt_tokens: Arc::from([1, 2]),
                    priority: 0,
                    scheduling: CacheSchedulingPolicy::Cooperative,
                    refresh_affinity: Box::new(skippy_scheduler::CacheAffinity::default),
                    prepared: Some(prepared),
                },
                |_, _, _| Ok(()),
            )
            .unwrap_err();
        assert!(cache_err.to_string().contains("cancelled"), "{cache_err}");
        assert!(
            matches!(receiver.try_recv(), Err(std_mpsc::TryRecvError::Empty)),
            "cancelled ExecuteCacheAwareRuntime must not be enqueued"
        );
        assert_eq!(RESERVED.load(Ordering::Acquire), 0);
        assert!(claims.is_empty());
    }
}
