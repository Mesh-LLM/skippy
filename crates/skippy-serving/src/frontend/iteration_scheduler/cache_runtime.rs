use super::{
    CacheRuntimeContext, GlobalRuntimeMutation, IterationScheduler, RuntimeOperation,
    SchedulerCommand, SchedulerRuntimeOutcome, WhenQueueFull, cache_runtime_operation,
    wait_for_cache_result,
};
use crate::kv_integration::PreparedExactStateRestore;
use crate::kv_integration::scheduling::CacheSchedulingPolicy;
use skippy_inference_api::InferenceResult;
use skippy_scheduler::step_plan::{DeviceImportOffer, TransferHoldReason};
use skippy_scheduler::{
    CacheAffinity, CacheAwareCandidate, PriorityPassovers, order_cache_aware_candidates,
};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub(super) type CacheAffinityRefresh = Box<dyn Fn() -> CacheAffinity + Send>;
pub(super) type PendingPreparedRestore = Arc<Mutex<Option<PreparedExactStateRestore>>>;

pub(super) struct CacheAwareRuntimeOperation {
    pub(super) operation: RuntimeOperation,
    staged: Option<PendingPreparedRestore>,
    affinity: CacheAffinity,
    prompt_tokens: Arc<[i32]>,
    priority: u64,
    enqueued_turn: u64,
    enqueued_at: Instant,
    order: u64,
    passover_mark: u64,
    scheduling: CacheSchedulingPolicy,
    refresh_affinity: Option<CacheAffinityRefresh>,
    affinity_initialized: bool,
    stale_affinity_fallback: bool,
}

impl CacheAwareRuntimeOperation {
    fn has_staged_import(&self) -> bool {
        self.staged.as_ref().is_some_and(|pending| {
            pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_ref()
                .is_some_and(PreparedExactStateRestore::has_staged_import)
        })
    }

    fn import_offer(&self) -> Option<DeviceImportOffer> {
        let pending = self.staged.as_ref()?;
        let guard = pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .as_ref()
            .and_then(|prepared| prepared.import_offer(self.order))
    }
}

pub(super) struct CacheRuntimeTelemetry {
    pub(super) matched_tokens: usize,
    pub(super) saved_cost: u64,
    pub(super) age_turns: u64,
    pub(super) stage_hits: usize,
    pub(super) cache_epoch: u64,
    pub(super) wave_aware: bool,
    pub(super) stale_affinity_fallback: bool,
}

struct CacheRuntimeEnqueueState {
    scheduling: CacheSchedulingPolicy,
    refresh_affinity: Option<CacheAffinityRefresh>,
    affinity_initialized: bool,
    staged: Option<PendingPreparedRestore>,
}

pub(super) struct CacheRuntimeQueue {
    operations: Vec<CacheAwareRuntimeOperation>,
    order_dirty: bool,
    turn: u64,
    passovers: PriorityPassovers,
    next_order: u64,
    aging_cost_per_turn: u64,
    group_waiting_prefixes: bool,
}

impl CacheRuntimeQueue {
    /// Drops every queued operation; their callers see a closed reply channel.
    pub(super) fn clear(&mut self) {
        self.operations.clear();
        self.order_dirty = false;
    }

    pub(super) fn new(aging_cost_per_turn: u64, group_waiting_prefixes: bool) -> Self {
        Self {
            operations: Vec::new(),
            order_dirty: false,
            turn: 0,
            passovers: PriorityPassovers::default(),
            next_order: 0,
            aging_cost_per_turn,
            group_waiting_prefixes,
        }
    }

    /// A saturated wave can defer every restore indefinitely. Drop dead
    /// operations before testing wave admission, even when no work can run.
    pub(super) fn prune_inactive(&mut self) {
        let before = self.operations.len();
        self.operations.retain(|queued| {
            queued
                .operation
                .control
                .as_ref()
                .is_none_or(|control| control.ensure_active().is_ok())
        });
        self.order_dirty |= self.operations.len() != before;
    }

    pub(super) fn is_empty(&self) -> bool {
        self.operations.is_empty()
    }

    #[cfg(test)]
    pub(super) fn enqueue(
        &mut self,
        operation: RuntimeOperation,
        affinity: CacheAffinity,
        prompt_tokens: Arc<[i32]>,
        priority: u64,
        refresh_affinity: Option<CacheAffinityRefresh>,
    ) {
        self.enqueue_with_affinity_state(
            operation,
            affinity,
            prompt_tokens,
            priority,
            CacheRuntimeEnqueueState {
                scheduling: CacheSchedulingPolicy::Serialized,
                refresh_affinity,
                affinity_initialized: true,
                staged: None,
            },
        );
    }

    #[cfg(test)]
    pub(super) fn enqueue_with_policy(
        &mut self,
        operation: RuntimeOperation,
        affinity: CacheAffinity,
        prompt_tokens: Arc<[i32]>,
        priority: u64,
        scheduling: CacheSchedulingPolicy,
        refresh_affinity: Option<CacheAffinityRefresh>,
    ) {
        self.enqueue_with_affinity_state(
            operation,
            affinity,
            prompt_tokens,
            priority,
            CacheRuntimeEnqueueState {
                scheduling,
                refresh_affinity,
                affinity_initialized: true,
                staged: None,
            },
        );
    }

    pub(super) fn enqueue_lazy(
        &mut self,
        operation: RuntimeOperation,
        prompt_tokens: Arc<[i32]>,
        priority: u64,
        scheduling: CacheSchedulingPolicy,
        refresh_affinity: CacheAffinityRefresh,
        staged: Option<PendingPreparedRestore>,
    ) {
        self.enqueue_with_affinity_state(
            operation,
            CacheAffinity::default(),
            prompt_tokens,
            priority,
            CacheRuntimeEnqueueState {
                scheduling,
                refresh_affinity: Some(refresh_affinity),
                affinity_initialized: false,
                staged,
            },
        );
    }

    fn enqueue_with_affinity_state(
        &mut self,
        operation: RuntimeOperation,
        affinity: CacheAffinity,
        prompt_tokens: Arc<[i32]>,
        priority: u64,
        state: CacheRuntimeEnqueueState,
    ) {
        let order = self.next_order;
        self.next_order = self.next_order.saturating_add(1);
        self.operations.push(CacheAwareRuntimeOperation {
            operation,
            staged: state.staged,
            affinity,
            prompt_tokens,
            priority,
            enqueued_turn: self.turn,
            enqueued_at: Instant::now(),
            order,
            passover_mark: self.passovers.mark(priority),
            scheduling: state.scheduling,
            refresh_affinity: state.refresh_affinity,
            affinity_initialized: state.affinity_initialized,
            stale_affinity_fallback: false,
        });
        self.order_dirty = true;
    }

    pub(super) fn has_staged_imports(&self) -> bool {
        self.operations
            .iter()
            .any(CacheAwareRuntimeOperation::has_staged_import)
    }

    pub(super) fn oldest_headroom_staged_order(
        &self,
        held: &[(u64, TransferHoldReason)],
    ) -> Option<u64> {
        self.operations
            .iter()
            .filter(|queued| {
                queued.has_staged_import()
                    && held.iter().any(|&(order, reason)| {
                        order == queued.order && reason == TransferHoldReason::KvHeadroom
                    })
            })
            .map(|queued| queued.order)
            .min()
    }

    pub(super) fn oldest_non_headroom_staged_wait(
        &self,
        held: &[(u64, TransferHoldReason)],
        now: Instant,
    ) -> Option<(u64, Duration)> {
        self.operations
            .iter()
            .filter(|queued| {
                held.iter().any(|&(order, reason)| {
                    order == queued.order && reason != TransferHoldReason::KvHeadroom
                })
            })
            .min_by_key(|queued| queued.order)
            .map(|queued| {
                (
                    queued.order,
                    now.saturating_duration_since(queued.enqueued_at),
                )
            })
    }

    /// Refresh affinities and sort once per scheduling pop decision so
    /// priority inspection, offer emission, and removal never repeat work.
    pub(super) fn prepare_for_pop(&mut self) {
        self.refresh_affinities();
        self.reorder_if_dirty();
    }

    pub(super) fn top_operation_is_non_staged_prepared(&self) -> bool {
        self.operations
            .last()
            .is_some_and(|queued| !queued.has_staged_import())
    }

    pub(super) fn ordered_device_import_offers_into_prepared(
        &self,
        out: &mut Vec<DeviceImportOffer>,
    ) {
        out.clear();
        // Highest-ranked operation sits at the back (for `pop()`), so emit in
        // reverse to let the step planner evaluate highest-priority/affinity first.
        for queued in self.operations.iter().rev() {
            if queued
                .operation
                .control
                .as_ref()
                .is_some_and(|control| control.ensure_active().is_err())
            {
                continue;
            }
            if let Some(offer) = queued.import_offer() {
                out.push(offer);
            }
        }
    }

    pub(super) fn pop_next_prepared(
        &mut self,
    ) -> Option<(CacheAwareRuntimeOperation, CacheRuntimeTelemetry)> {
        let queued = self.operations.pop()?;
        Some(self.finish_pop(queued))
    }

    pub(super) fn pop_by_order_prepared(
        &mut self,
        order: u64,
    ) -> Option<(CacheAwareRuntimeOperation, CacheRuntimeTelemetry)> {
        let index = self
            .operations
            .iter()
            .position(|queued| queued.order == order)?;
        let queued = self.operations.remove(index);
        Some(self.finish_pop(queued))
    }

    pub(super) fn pop_next_non_staged_prepared(
        &mut self,
    ) -> Option<(CacheAwareRuntimeOperation, CacheRuntimeTelemetry)> {
        let index = self
            .operations
            .iter()
            .rposition(|queued| !queued.has_staged_import())?;
        let queued = self.operations.remove(index);
        Some(self.finish_pop(queued))
    }

    #[cfg(test)]
    pub(super) fn pop_next(
        &mut self,
    ) -> Option<(CacheAwareRuntimeOperation, CacheRuntimeTelemetry)> {
        self.prepare_for_pop();
        self.pop_next_prepared()
    }

    fn finish_pop(
        &mut self,
        queued: CacheAwareRuntimeOperation,
    ) -> (CacheAwareRuntimeOperation, CacheRuntimeTelemetry) {
        self.passovers.record_selection(queued.priority);
        // Passing lower priorities over can age them past another level.
        self.order_dirty |= self
            .operations
            .iter()
            .any(|operation| operation.priority < queued.priority);
        let affinity = &queued.affinity;
        let telemetry = CacheRuntimeTelemetry {
            matched_tokens: affinity.matched_tokens(),
            saved_cost: affinity.estimated_saved_cost(),
            age_turns: self.turn.saturating_sub(queued.enqueued_turn),
            stage_hits: affinity
                .stages
                .iter()
                .filter(|stage| stage.matched_tokens > 0)
                .count(),
            cache_epoch: affinity
                .stages
                .iter()
                .map(|stage| stage.cache_epoch)
                .max()
                .unwrap_or(0),
            wave_aware: cache_runtime_wave_enabled(queued.scheduling),
            stale_affinity_fallback: queued.stale_affinity_fallback,
        };
        (queued, telemetry)
    }

    pub(super) fn advance_turn(&mut self) {
        self.turn = self.turn.saturating_add(1);
    }

    pub(super) fn has_wave_aware_operations(&self) -> bool {
        self.operations
            .iter()
            .any(|operation| cache_runtime_wave_enabled(operation.scheduling))
    }

    fn refresh_affinities(&mut self) {
        for queued in &mut self.operations {
            let Some(refresh) = queued.refresh_affinity.as_ref() else {
                continue;
            };
            let refreshed = refresh();
            if !queued.affinity_initialized {
                queued.affinity = refreshed;
                queued.affinity_initialized = true;
                self.order_dirty = true;
            } else if refreshed != queued.affinity {
                queued.affinity = refreshed;
                queued.stale_affinity_fallback = true;
                self.order_dirty = true;
            }
        }
    }

    fn reorder_if_dirty(&mut self) {
        if !self.order_dirty {
            return;
        }
        let order = order_cache_aware_candidates(
            self.operations
                .iter()
                .enumerate()
                .map(|(index, queued)| CacheAwareCandidate {
                    index,
                    priority: queued.priority,
                    affinity: &queued.affinity,
                    prompt_tokens: queued.prompt_tokens.as_ref(),
                    enqueued_turn: queued.enqueued_turn,
                    order: queued.order,
                    passed_over: self
                        .passovers
                        .passed_over(queued.priority, queued.passover_mark),
                }),
            self.turn,
            self.aging_cost_per_turn,
            self.group_waiting_prefixes,
        );
        if !is_complete_permutation(&order, self.operations.len()) {
            self.order_dirty = false;
            return;
        }
        let mut pending = self.operations.drain(..).map(Some).collect::<Vec<_>>();
        self.operations = order
            .into_iter()
            .rev()
            .filter_map(|index| pending[index].take())
            .collect();
        self.order_dirty = false;
    }
}

fn is_complete_permutation(order: &[usize], len: usize) -> bool {
    if order.len() != len {
        return false;
    }
    let mut seen = vec![false; len];
    order
        .iter()
        .copied()
        .all(|index| index < len && !std::mem::replace(&mut seen[index], true))
}

pub(super) fn should_serve_cache_runtime(
    has_cache_runtime: bool,
    has_iteration: bool,
    last_served_cache_runtime: bool,
) -> bool {
    if has_cache_runtime && has_iteration {
        !last_served_cache_runtime
    } else {
        has_cache_runtime
    }
}

/// Keep restoring cache-aware sessions while direct work is waiting for a
/// batch and there is still room in the native runtime wave. If an operation
/// does not create a session, the finite queue is drained and direct work can
/// proceed instead of waiting indefinitely for capacity to change.
pub(super) fn should_fill_cache_runtime_wave(
    has_direct_iterations: bool,
    has_wave_aware_cache_runtime: bool,
    active_runtime_sessions: usize,
    max_direct_batch_size: usize,
) -> bool {
    has_direct_iterations
        && has_wave_aware_cache_runtime
        && active_runtime_sessions < max_direct_batch_size
}

pub(super) fn should_suppress_cache_runtime(
    has_wave_aware_cache_runtime: bool,
    direct_wave_full: bool,
    active_runtime_sessions: usize,
    max_direct_batch_size: usize,
) -> bool {
    has_wave_aware_cache_runtime
        && direct_wave_full
        && active_runtime_sessions >= max_direct_batch_size
}

/// Serialized resident work retains its existing turn cadence. Loaded
/// checkpoint-capable work cooperates with direct iteration waves regardless
/// of whether its state is retained as a native owner or serialized payload.
pub(super) fn should_coalesce_direct_iterations(
    has_cache_runtime: bool,
    has_wave_aware_cache_runtime: bool,
) -> bool {
    !has_cache_runtime || has_wave_aware_cache_runtime
}

pub(super) fn cache_runtime_wave_enabled(scheduling: CacheSchedulingPolicy) -> bool {
    scheduling.cooperative()
}

pub(crate) struct CacheAwareRuntimeRequest<'a> {
    pub(crate) operation_id: String,
    pub(crate) deadline: Instant,
    pub(crate) cancellation: Option<&'a skippy_inference_api::CancellationToken>,
    pub(crate) prompt_tokens: Arc<[i32]>,
    pub(crate) priority: u64,
    pub(crate) scheduling: CacheSchedulingPolicy,
    pub(crate) refresh_affinity: CacheAffinityRefresh,
    pub(crate) prepared: Option<PreparedExactStateRestore>,
}

impl IterationScheduler {
    /// Queue cache restore/prefill work by stage-local radix affinity while
    /// retaining aging and decode-turn fairness.
    pub(crate) fn execute_cache_aware_runtime_timed<T>(
        &self,
        label: &'static str,
        request: CacheAwareRuntimeRequest<'_>,
        operation: impl FnOnce(
            &mut GlobalRuntimeMutation<'_>,
            &CacheRuntimeContext,
            Option<PreparedExactStateRestore>,
        ) -> InferenceResult<T>
        + Send
        + 'static,
    ) -> InferenceResult<SchedulerRuntimeOutcome<T>>
    where
        T: Send + 'static,
    {
        // The request may stop waiting while the command is still in the
        // channel. Only the worker can take ownership for an active import.
        let pending = request
            .prepared
            .map(|prepared| Arc::new(Mutex::new(Some(prepared))));
        let worker_pending = pending.clone();
        let (runtime_operation, result, control) = cache_runtime_operation(
            label,
            request.operation_id,
            request.deadline,
            request.cancellation,
            move |runtime, control| {
                let prepared = worker_pending.and_then(|pending| {
                    pending
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take()
                });
                control.ensure_active()?;
                operation(runtime, control, prepared)
            },
        );
        control.ensure_active()?;
        let queue_pending = pending.clone();
        self.enqueue_command(
            SchedulerCommand::ExecuteCacheAwareRuntime(
                runtime_operation,
                request.prompt_tokens,
                request.priority,
                request.scheduling,
                request.refresh_affinity,
                queue_pending,
            ),
            WhenQueueFull::Wait {
                deadline: Some(request.deadline),
                cancellation: request.cancellation,
            },
        )?;
        let outcome = wait_for_cache_result(result, &control, "iteration scheduler stopped");
        if let Some(pending) = pending {
            let _ = pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
        }
        if outcome.is_err() && control.ensure_active().is_err() {
            let _ = self.shared.commands.try_send(SchedulerCommand::Wake);
        }
        outcome
    }
}

#[cfg(test)]
mod tests {
    use super::super::RuntimeOperationMetrics;
    use super::*;
    use skippy_scheduler::StageCacheAffinity;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    fn operation(selected: &mpsc::Sender<&'static str>, label: &'static str) -> RuntimeOperation {
        let selected = selected.clone();
        RuntimeOperation {
            kind: super::super::RuntimeOperationKind::Mutation,
            label,
            control: None,
            fail: None,
            run: Box::new(move |_| {
                selected.send(label).unwrap();
                RuntimeOperationMetrics::from_compute(Duration::ZERO)
            }),
        }
    }

    #[test]
    fn cache_runtime_and_decode_work_alternate_without_starvation() {
        assert!(should_serve_cache_runtime(true, true, false));
        assert!(!should_serve_cache_runtime(true, true, true));
        assert!(should_serve_cache_runtime(true, false, true));
        assert!(!should_serve_cache_runtime(false, true, false));
    }

    #[test]
    fn cache_fill_wave_fills_below_direct_batch_capacity() {
        assert!(should_fill_cache_runtime_wave(true, true, 1, 4));
    }

    #[test]
    fn cache_fill_wave_stops_at_direct_batch_capacity() {
        assert!(!should_fill_cache_runtime_wave(true, true, 4, 4));
        assert!(!should_fill_cache_runtime_wave(true, true, 5, 4));
    }

    #[test]
    fn cache_fill_wave_does_not_change_planned_only_work() {
        assert!(!should_fill_cache_runtime_wave(false, true, 1, 4));
    }

    #[test]
    fn cache_fill_wave_does_not_run_without_cache_work() {
        assert!(!should_fill_cache_runtime_wave(true, false, 1, 4));
    }

    #[test]
    fn cache_runtime_is_suppressed_at_full_direct_capacity() {
        assert!(should_suppress_cache_runtime(true, true, 4, 4));
        assert!(!should_suppress_cache_runtime(true, true, 3, 4));
        assert!(!should_suppress_cache_runtime(false, true, 4, 4));
    }

    #[test]
    fn cache_wave_gates_follow_cooperative_scheduling() {
        assert!(!cache_runtime_wave_enabled(
            CacheSchedulingPolicy::Serialized
        ));
        assert!(cache_runtime_wave_enabled(
            CacheSchedulingPolicy::Cooperative
        ));

        assert!(!should_fill_cache_runtime_wave(true, false, 1, 4));
        assert!(!should_suppress_cache_runtime(false, true, 4, 4));
        assert!(!should_coalesce_direct_iterations(true, false));
        assert!(should_coalesce_direct_iterations(true, true));
    }

    #[test]
    fn queue_wave_awareness_and_coalescing_follow_scheduling_policy() {
        let (selected, _selected_rx) = mpsc::channel();
        let mut resident_queue = CacheRuntimeQueue::new(4_096, true);
        resident_queue.enqueue(
            operation(&selected, "resident"),
            CacheAffinity::default(),
            Arc::from([1]),
            0,
            None,
        );
        assert!(!resident_queue.has_wave_aware_operations());
        assert!(!should_coalesce_direct_iterations(
            !resident_queue.is_empty(),
            resident_queue.has_wave_aware_operations(),
        ));
        assert!(!should_fill_cache_runtime_wave(
            true,
            resident_queue.has_wave_aware_operations(),
            1,
            4,
        ));
        assert!(!should_suppress_cache_runtime(
            resident_queue.has_wave_aware_operations(),
            true,
            4,
            4,
        ));
        let _ = resident_queue.pop_next();
        assert!(should_coalesce_direct_iterations(
            !resident_queue.is_empty(),
            resident_queue.has_wave_aware_operations(),
        ));

        {
            let scheduling = CacheSchedulingPolicy::Cooperative;
            let mut queue = CacheRuntimeQueue::new(4_096, true);
            queue.enqueue_with_policy(
                operation(&selected, "recurrent"),
                CacheAffinity::default(),
                Arc::from([1]),
                0,
                scheduling,
                None,
            );
            assert!(queue.has_wave_aware_operations());
            assert!(should_fill_cache_runtime_wave(
                true,
                queue.has_wave_aware_operations(),
                1,
                4,
            ));
            assert!(should_suppress_cache_runtime(
                queue.has_wave_aware_operations(),
                true,
                4,
                4,
            ));
            assert!(should_coalesce_direct_iterations(
                !queue.is_empty(),
                queue.has_wave_aware_operations(),
            ));
        }
    }

    #[test]
    fn queue_selects_the_longest_prefix_first() {
        let (selected, selected_rx) = mpsc::channel();
        let mut queue = CacheRuntimeQueue::new(4_096, true);
        queue.enqueue(
            operation(&selected, "cold"),
            CacheAffinity::default(),
            Arc::from([0]),
            0,
            None,
        );
        queue.enqueue(
            operation(&selected, "hot"),
            CacheAffinity::from_stage(StageCacheAffinity {
                stage_index: 0,
                matched_tokens: 32,
                prefill_cost_per_token: 1,
                restore_cost: 0,
                cache_epoch: 0,
            }),
            Arc::from([1]),
            0,
            None,
        );

        (queue.pop_next().unwrap().0.operation.run)(&fake_runtime());
        (queue.pop_next().unwrap().0.operation.run)(&fake_runtime());

        assert_eq!(selected_rx.recv().unwrap(), "hot");
        assert_eq!(selected_rx.recv().unwrap(), "cold");
    }

    #[test]
    fn queue_keeps_shared_waiting_prefixes_adjacent() {
        let (selected, selected_rx) = mpsc::channel();
        let mut queue = CacheRuntimeQueue::new(4_096, true);
        queue.enqueue(
            operation(&selected, "unique"),
            CacheAffinity::default(),
            Arc::from([9, 9, 9]),
            0,
            None,
        );
        queue.advance_turn();
        queue.enqueue(
            operation(&selected, "shared-a"),
            CacheAffinity::default(),
            Arc::from([1, 2, 3]),
            0,
            None,
        );
        queue.advance_turn();
        queue.enqueue(
            operation(&selected, "shared-b"),
            CacheAffinity::default(),
            Arc::from([1, 2, 4]),
            0,
            None,
        );
        // Production advances the scheduler turn before selecting work.
        queue.advance_turn();

        (queue.pop_next().unwrap().0.operation.run)(&fake_runtime());
        (queue.pop_next().unwrap().0.operation.run)(&fake_runtime());
        (queue.pop_next().unwrap().0.operation.run)(&fake_runtime());

        assert_eq!(selected_rx.recv().unwrap(), "shared-a");
        assert_eq!(selected_rx.recv().unwrap(), "shared-b");
        assert_eq!(selected_rx.recv().unwrap(), "unique");
    }

    #[test]
    fn stale_affinity_is_refreshed_before_selection() {
        let (selected, selected_rx) = mpsc::channel();
        let mut queue = CacheRuntimeQueue::new(4_096, true);
        queue.enqueue(
            operation(&selected, "stale-hot"),
            CacheAffinity::from_stage(StageCacheAffinity {
                stage_index: 0,
                matched_tokens: 32,
                prefill_cost_per_token: 1,
                restore_cost: 0,
                cache_epoch: 1,
            }),
            Arc::from([9]),
            0,
            Some(Box::new(CacheAffinity::default)),
        );
        queue.enqueue(
            operation(&selected, "fresh-hot"),
            CacheAffinity::default(),
            Arc::from([1]),
            0,
            Some(Box::new(|| {
                CacheAffinity::from_stage(StageCacheAffinity {
                    stage_index: 0,
                    matched_tokens: 64,
                    prefill_cost_per_token: 1,
                    restore_cost: 0,
                    cache_epoch: 2,
                })
            })),
        );

        let (queued, telemetry) = queue.pop_next().unwrap();
        (queued.operation.run)(&fake_runtime());

        assert_eq!(selected_rx.recv().unwrap(), "fresh-hot");
        assert!(telemetry.stale_affinity_fallback);
        assert_eq!(telemetry.cache_epoch, 2);
    }

    #[test]
    fn lazy_affinity_is_computed_once_without_reporting_staleness() {
        let (selected, selected_rx) = mpsc::channel();
        let refreshes = Arc::new(AtomicUsize::new(0));
        let refresh_count = Arc::clone(&refreshes);
        let mut queue = CacheRuntimeQueue::new(4_096, true);
        queue.enqueue_lazy(
            operation(&selected, "lazy"),
            Arc::from([1, 2, 3]),
            0,
            CacheSchedulingPolicy::Serialized,
            Box::new(move || {
                refresh_count.fetch_add(1, Ordering::Relaxed);
                CacheAffinity::from_stage(StageCacheAffinity {
                    stage_index: 0,
                    matched_tokens: 3,
                    prefill_cost_per_token: 1,
                    restore_cost: 0,
                    cache_epoch: 7,
                })
            }),
            None,
        );

        let (queued, telemetry) = queue.pop_next().unwrap();
        (queued.operation.run)(&fake_runtime());

        assert_eq!(selected_rx.recv().unwrap(), "lazy");
        assert_eq!(refreshes.load(Ordering::Relaxed), 1);
        assert!(!telemetry.stale_affinity_fallback);
        assert_eq!(telemetry.cache_epoch, 7);
    }

    #[test]
    fn idle_headroom_guard_ignores_bus_contention_holds() {
        let (selected, _selected_rx) = mpsc::channel();
        let mut queue = CacheRuntimeQueue::new(4_096, true);
        let root0 = tempfile::tempdir().unwrap();
        let (kv0, id0) = crate::kv_integration::restore_fixture::fixture(root0.path());
        crate::kv_integration::restore_fixture::spill(&kv0, &id0);
        let root1 = tempfile::tempdir().unwrap();
        let (kv1, id1) = crate::kv_integration::restore_fixture::fixture(root1.path());
        crate::kv_integration::restore_fixture::spill(&kv1, &id1);
        let p0 = Arc::new(Mutex::new(Some(
            kv0.prepare_local_restore(std::slice::from_ref(&id0)),
        )));
        let p1 = Arc::new(Mutex::new(Some(
            kv1.prepare_local_restore(std::slice::from_ref(&id1)),
        )));
        assert!(p0.lock().unwrap().as_ref().unwrap().has_staged_import());
        assert!(p1.lock().unwrap().as_ref().unwrap().has_staged_import());
        queue.enqueue_lazy(
            operation(&selected, "bus-held"),
            Arc::from([1]),
            0,
            CacheSchedulingPolicy::Cooperative,
            Box::new(CacheAffinity::default),
            Some(p0),
        );
        queue.enqueue_lazy(
            operation(&selected, "headroom-held"),
            Arc::from([2]),
            0,
            CacheSchedulingPolicy::Cooperative,
            Box::new(CacheAffinity::default),
            Some(p1),
        );

        let bus_only = vec![(0, TransferHoldReason::BusContention)];
        assert_eq!(queue.oldest_headroom_staged_order(&bus_only), None);
        assert!(
            queue
                .oldest_non_headroom_staged_wait(&bus_only, Instant::now())
                .is_some_and(|(order, _)| order == 0)
        );

        let mixed = vec![
            (0, TransferHoldReason::BusContention),
            (1, TransferHoldReason::KvHeadroom),
        ];
        assert_eq!(queue.oldest_headroom_staged_order(&mixed), Some(1));
        drop(kv0);
        drop(kv1);
        root0.close().unwrap();
        root1.close().unwrap();
    }

    fn fake_runtime() -> std::sync::Arc<std::sync::Mutex<crate::runtime_state::RuntimeState>> {
        std::sync::Arc::new(std::sync::Mutex::new(
            crate::runtime_state::RuntimeState::new_modelless_for_test(1),
        ))
    }
}
