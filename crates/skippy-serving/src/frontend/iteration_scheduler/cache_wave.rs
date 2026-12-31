//! Cooperative restore waves count usable token state, not allocated sampling lanes.
use super::*;

impl SchedulerWorker {
    /// Refresh only while cache work needs wave admission. A sampling setup may
    /// allocate a lane before its required restore/prefill has been scheduled.
    pub(super) fn refresh_cache_wave_sessions(&mut self) {
        self.cache_runtime_queue.prune_inactive();
        if !self.cache_runtime_queue.has_wave_aware_operations() {
            return;
        }
        self.cache_wave_sessions = lock_runtime(&self.runtime).nonempty_active_session_count();
        if self.cache_wave_sessions < self.max_direct_batch_size {
            self.direct_wave_full = false;
        }
    }

    pub(super) fn should_defer_cache_runtime(&self) -> bool {
        self.cache_runtime_queue.has_wave_aware_operations()
            && self.direct_wave_full
            && self.cache_wave_sessions >= self.max_direct_batch_size
            && self.direct_iterations.is_empty()
            && self.requests.is_empty()
            && !self.cache_runtime_queue.is_empty()
    }

    pub(super) fn run_work_turn(&mut self) -> bool {
        self.cache_runtime_queue.prune_inactive();
        let has_cache_runtime = !self.cache_runtime_queue.is_empty();
        let has_wave_aware_cache_runtime = self.cache_runtime_queue.has_wave_aware_operations();
        let has_direct = !self.direct_iterations.is_empty();
        let has_planned = !self.requests.is_empty();
        let has_iteration = has_planned || has_direct;
        if !has_cache_runtime && !has_iteration {
            return false;
        }
        if has_wave_aware_cache_runtime
            && has_direct
            && self.cache_wave_sessions >= self.max_direct_batch_size
        {
            self.direct_wave_full = true;
        }
        let suppress_cache_runtime = should_suppress_cache_runtime(
            has_wave_aware_cache_runtime,
            self.direct_wave_full,
            self.cache_wave_sessions,
            self.max_direct_batch_size,
        );
        let fill_cache_wave = should_fill_cache_runtime_wave(
            has_direct,
            has_wave_aware_cache_runtime,
            self.cache_wave_sessions,
            self.max_direct_batch_size,
        );
        let serve_cache_runtime = !suppress_cache_runtime
            && (fill_cache_wave
                || should_serve_cache_runtime(
                    has_cache_runtime,
                    has_iteration,
                    self.last_served_cache_runtime,
                ));
        self.cache_runtime_queue.advance_turn();
        if serve_cache_runtime {
            if let Some((queued, telemetry)) = self.pop_admitted_cache_runtime_operation() {
                self.last_served_cache_runtime = true;
                self.execute_cache_runtime_operation(queued, telemetry);
                return true;
            }
            if !has_iteration {
                return false;
            }
        }
        self.last_served_cache_runtime = false;
        self.run_iteration();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn worker(runtime: Arc<Mutex<RuntimeState>>, executable: usize) -> SchedulerWorker {
        let (_commands, receiver) = std_mpsc::channel();
        SchedulerWorker {
            local_execution: Default::default(),
            #[cfg(feature = "fault-injection")]
            stage_id: String::new(),
            compute_meter: Arc::default(),
            runtime,
            scheduler: Scheduler::new(build_scheduler_config(
                4,
                8192,
                0,
                Some(32),
                Some(32),
                8,
                false,
            )),
            requests: BTreeMap::new(),
            direct_iterations: VecDeque::new(),
            verifications: VerificationQueue::new(),
            drafts: VecDeque::new(),
            deferred_commands: DeferredCommandQueue::new(),
            verify_cost_estimator: VerifyCostEstimator::default(),
            max_verify_iteration_tokens: 512,
            cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
            commands: receiver,
            kv_capacity_tokens: 8192,
            max_direct_batch_size: 4,
            direct_group_batch_size: 4,
            batch_policy: crate::frontend::iteration_scheduler::batch_policy::default_policy(),
            step_planner: None,
            max_direct_iteration_tokens: 32,
            max_commands_per_turn: 8,
            iteration_interval: Duration::ZERO,
            active_runtime_sessions: 4,
            direct_sessions: Arc::default(),
            cache_wave_sessions: executable,
            direct_wave_full: true,
            telemetry: None,
            last_served_direct: true,
            last_served_cache_runtime: false,
            last_emitted_lifecycle_counters: (0, 0, 0, 0),
            projection_scratch: Vec::new(),
            projection_tokens_scratch: Vec::new(),
            shutdown_flush: Arc::default(),
            shutdown_deadline: Arc::default(),
            stopping: false,
        }
    }

    fn queue_restore(worker: &mut SchedulerWorker, operation: RuntimeOperation) {
        worker.cache_runtime_queue.enqueue_with_policy(
            operation,
            skippy_scheduler::CacheAffinity::default(),
            Arc::from([1, 2, 3]),
            0,
            CacheSchedulingPolicy::Cooperative,
            None,
        );
        for index in 0..3 {
            let mut direct = super::super::tests::direct_iteration(&format!("decode-{index}"), 1);
            // If restore is incorrectly suppressed, draining this test batch
            // must fail safely rather than touching a modelless runtime.
            direct.deadline = Some(Instant::now());
            worker.direct_iterations.push_back(direct);
        }
    }

    #[test]
    fn local_clock_covers_an_inline_restore_outside_a_work_turn() {
        let mut worker = worker(
            Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(4))),
            0,
        );
        let clock = worker.local_execution.clone();
        let (started, ready) = std_mpsc::channel();
        let (release, blocked) = std_mpsc::channel();
        queue_restore(
            &mut worker,
            RuntimeOperation {
                kind: RuntimeOperationKind::Mutation,
                label: "inline-restore",
                fail: None,
                control: None,
                run: Box::new(move |_| {
                    started.send(()).unwrap();
                    blocked.recv_timeout(Duration::from_secs(5)).unwrap();
                    RuntimeOperationMetrics::from_compute(Duration::ZERO)
                }),
            },
        );
        assert!(clock.busy_for().is_none());
        let task = std::thread::spawn(move || worker.run_cache_runtime_operation());
        ready.recv_timeout(Duration::from_secs(5)).unwrap();
        let busy = clock.busy_for();
        release.send(()).unwrap();
        task.join().unwrap();
        assert!(busy.is_some());
        assert!(clock.busy_for().is_none());
    }

    #[test]
    fn local_clock_covers_prefix_capture_after_work_and_when_idle() {
        use crate::runtime_state::CaptureStep;
        use skippy_scheduler::step_plan::CacheCaptureUrgency;

        let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(4)));
        let mut worker = worker(runtime.clone(), 0);
        let (commands, receiver) = std_mpsc::channel();
        worker.commands = receiver;
        let clock = worker.local_execution.clone();
        let (observations, results) = std_mpsc::channel();
        let mut first = true;
        let mut state = lock_runtime(&runtime);
        state.insert_detached_lane_for_test("active");
        assert!(
            state.offer_prefix_capture("seed", CacheCaptureUrgency::TurnEnd, move |_, _| {
                observations.send(clock.busy_for()).unwrap();
                if std::mem::take(&mut first) {
                    CaptureStep::Continue {
                        copied: 1,
                        next: None,
                    }
                } else {
                    commands.send(SchedulerCommand::Shutdown).unwrap();
                    CaptureStep::Break { copied: 1 }
                }
            })
        );
        drop(state);
        assert!(worker.run_prefix_capture_after_work());
        assert!(results.try_recv().unwrap().is_some());
        assert!(worker.local_execution.busy_for().is_none());
        assert!(!worker.wait_idle());
        assert!(results.try_recv().unwrap().is_some());
        assert!(worker.local_execution.busy_for().is_none());
    }

    #[test]
    fn fourth_allocated_lane_does_not_suppress_its_required_restore() {
        let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(4)));
        let mut worker = worker(runtime, 3);
        let restored = Arc::new(AtomicBool::new(false));
        let observed = restored.clone();
        queue_restore(
            &mut worker,
            RuntimeOperation {
                kind: RuntimeOperationKind::Mutation,
                label: "fourth-required-restore",
                control: None,
                fail: None,
                run: Box::new(move |_| {
                    observed.store(true, Ordering::Release);
                    RuntimeOperationMetrics::from_compute(Duration::ZERO)
                }),
            },
        );
        assert!(!worker.should_defer_cache_runtime());
        worker.run_work_turn();
        assert!(
            restored.load(Ordering::Acquire),
            "three executable lanes must allow the fourth restore"
        );
        assert_eq!(
            worker.direct_iterations.len(),
            3,
            "restore must run before the existing wave drains"
        );
        assert!(worker.cache_runtime_queue.is_empty());
    }

    #[test]
    fn four_executable_lanes_keep_the_existing_wave_protection() {
        let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(4)));
        let mut worker = worker(runtime, 4);
        let restored = Arc::new(AtomicBool::new(false));
        let observed = restored.clone();
        queue_restore(
            &mut worker,
            RuntimeOperation {
                kind: RuntimeOperationKind::Mutation,
                label: "next-wave-restore",
                control: None,
                fail: None,
                run: Box::new(move |_| {
                    observed.store(true, Ordering::Release);
                    RuntimeOperationMetrics::from_compute(Duration::ZERO)
                }),
            },
        );
        worker.run_work_turn();
        assert!(!restored.load(Ordering::Acquire));
        assert!(!worker.cache_runtime_queue.is_empty());
        assert!(worker.should_defer_cache_runtime());
    }

    #[test]
    fn full_decode_wave_prunes_cancelled_and_expired_staged_ops_synchronously() {
        use crate::frontend::iteration_scheduler::cache_runtime::CacheAwareRuntimeRequest;
        use crate::kv_integration::StagingLease;
        use skippy_scheduler::step_plan::PrefixKey;
        use std::collections::BTreeSet;
        use std::num::NonZeroUsize;

        static RESERVED: Mutex<u64> = Mutex::new(0);
        let claims = Arc::new(Mutex::new(BTreeSet::new()));
        let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(4)));
        let (commands, receiver) = std_mpsc::sync_channel(8);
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
        let mut worker = worker(runtime, 4);
        worker.commands = receiver;

        let cancel_token = skippy_inference_api::CancellationToken::new();
        let cancel_for_caller = cancel_token.clone();
        let prepared_cancelled = StagingLease::for_scheduler_test(
            PrefixKey(101),
            NonZeroUsize::new(64).unwrap(),
            64,
            2048,
            &RESERVED,
            &claims,
            "claim-cancelled",
        );
        let prepared_expired = StagingLease::for_scheduler_test(
            PrefixKey(102),
            NonZeroUsize::new(64).unwrap(),
            64,
            4096,
            &RESERVED,
            &claims,
            "claim-expired",
        );
        assert_eq!(*RESERVED.lock().unwrap(), 6144);
        assert_eq!(claims.lock().unwrap().len(), 2);

        let closure_ran = Arc::new(AtomicBool::new(false));
        let ran_cancelled = Arc::clone(&closure_ran);
        let ran_expired = Arc::clone(&closure_ran);
        let expired_deadline = Instant::now() + Duration::from_millis(250);

        std::thread::scope(|scope| {
            let sched_a = &scheduler;
            let caller_cancelled = scope.spawn(move || {
                sched_a.execute_cache_aware_runtime_timed(
                    "staged-cancelled",
                    CacheAwareRuntimeRequest {
                        operation_id: "op-cancelled".to_string(),
                        deadline: Instant::now() + Duration::from_secs(1),
                        cancellation: Some(&cancel_for_caller),
                        prompt_tokens: Arc::from([1, 2, 3]),
                        priority: 0,
                        scheduling: CacheSchedulingPolicy::Cooperative,
                        refresh_affinity: Box::new(skippy_scheduler::CacheAffinity::default),
                        prepared: Some(prepared_cancelled),
                    },
                    move |_, _, _| {
                        ran_cancelled.store(true, Ordering::Release);
                        Ok(())
                    },
                )
            });

            let sched_b = &scheduler;
            let caller_expired = scope.spawn(move || {
                sched_b.execute_cache_aware_runtime_timed(
                    "staged-expired",
                    CacheAwareRuntimeRequest {
                        operation_id: "op-expired".to_string(),
                        deadline: expired_deadline,
                        cancellation: None,
                        prompt_tokens: Arc::from([4, 5, 6]),
                        priority: 0,
                        scheduling: CacheSchedulingPolicy::Cooperative,
                        refresh_affinity: Box::new(skippy_scheduler::CacheAffinity::default),
                        prepared: Some(prepared_expired),
                    },
                    move |_, _, _| {
                        ran_expired.store(true, Ordering::Release);
                        Ok(())
                    },
                )
            });

            // Receive both enqueued ops on the worker side under a full decode wave.
            for _ in 0..2 {
                let cmd = worker
                    .commands
                    .recv_timeout(Duration::from_secs(2))
                    .expect("staged op enqueued");
                worker.handle_command(cmd);
            }
            assert!(worker.should_defer_cache_runtime());
            assert_eq!(*RESERVED.lock().unwrap(), 6144);
            assert_eq!(claims.lock().unwrap().len(), 2);

            // Cancel first op and wait past second op's deadline, then run
            // `refresh_cache_wave_sessions` while the decode wave is still full.
            cancel_token.cancel();
            let now = Instant::now();
            if expired_deadline > now {
                std::thread::sleep(expired_deadline - now + Duration::from_millis(5));
            }
            worker.refresh_cache_wave_sessions();

            // Both FillClaims and SnapshotReservations must be released synchronously
            // by prune_inactive() before callers even finish joining.
            assert!(worker.cache_runtime_queue.is_empty());
            assert!(!worker.should_defer_cache_runtime());
            assert_eq!(*RESERVED.lock().unwrap(), 0);
            assert!(claims.lock().unwrap().is_empty());
            // Empty queue + no direct/planned work returns early safely.
            worker.run_work_turn();

            let err_cancelled = caller_cancelled.join().unwrap().unwrap_err();
            let err_expired = caller_expired.join().unwrap().unwrap_err();
            assert!(
                err_cancelled.to_string().contains("cancelled"),
                "expected cancelled, got: {err_cancelled}"
            );
            assert!(
                err_expired.to_string().contains("exceeded its deadline"),
                "expected timeout, got: {err_expired}"
            );
        });

        assert!(!closure_ran.load(Ordering::Acquire));
    }

    #[allow(clippy::too_many_arguments)]
    fn queue_staged_import(
        worker: &mut SchedulerWorker,
        label: &'static str,
        prefix: u64,
        kv_room_tokens: usize,
        bytes: u64,
        reserved: &'static Mutex<u64>,
        claims: &Arc<Mutex<std::collections::BTreeSet<String>>>,
        ran: Arc<AtomicBool>,
    ) {
        use crate::frontend::iteration_scheduler::cache_runtime::StagedRestoreSlot;
        use crate::kv_integration::StagingLease;
        use skippy_scheduler::step_plan::PrefixKey;
        use std::num::NonZeroUsize;

        let prepared = StagingLease::for_scheduler_test(
            PrefixKey(prefix),
            NonZeroUsize::new(kv_room_tokens).unwrap(),
            kv_room_tokens,
            bytes,
            reserved,
            claims,
            label,
        );
        let (slot, handoff, _caller_release) = StagedRestoreSlot::new(prepared);
        worker.cache_runtime_queue.enqueue_lazy(
            RuntimeOperation {
                kind: RuntimeOperationKind::Mutation,
                label,
                fail: None,
                control: None,
                run: Box::new(move |_| {
                    let _prepared = handoff.take_for_execution();
                    ran.store(true, Ordering::Release);
                    RuntimeOperationMetrics::from_compute(Duration::ZERO)
                }),
            },
            Arc::from([1, 2, 3]),
            0,
            CacheSchedulingPolicy::Cooperative,
            Box::new(skippy_scheduler::CacheAffinity::default),
            Some(slot),
        );
    }

    fn assert_staged_import_pacing(
        kind: skippy_protocol::BatchPolicyKind,
        reserved: &'static Mutex<u64>,
    ) {
        use std::collections::BTreeSet;
        use std::num::NonZeroU32;

        let claims = Arc::new(Mutex::new(BTreeSet::new()));
        let runtime = Arc::new(Mutex::new(
            RuntimeState::new_modelless_with_capacity_for_test(4, 256),
        ));
        let mut worker = worker(runtime, 1);
        worker.direct_wave_full = false;
        worker.step_planner = Some(StepPlannerState::for_scheduler(
            kind,
            Some(512),
            NonZeroU32::new(20),
        ));

        let mut decode = super::super::tests::direct_iteration("decode-0", 1);
        decode.work = IterationWork::Generation;
        worker.direct_iterations.push_back(decode);

        let ran_first = Arc::new(AtomicBool::new(false));
        let ran_second = Arc::new(AtomicBool::new(false));
        let ran_non_staged = Arc::new(AtomicBool::new(false));
        queue_staged_import(
            &mut worker,
            "staged-1",
            10,
            64,
            4096,
            reserved,
            &claims,
            Arc::clone(&ran_first),
        );
        queue_staged_import(
            &mut worker,
            "staged-2",
            11,
            64,
            4096,
            reserved,
            &claims,
            Arc::clone(&ran_second),
        );
        let non_staged_flag = Arc::clone(&ran_non_staged);
        worker.cache_runtime_queue.enqueue_with_policy(
            RuntimeOperation {
                kind: RuntimeOperationKind::Mutation,
                label: "non-staged-radix",
                fail: None,
                control: None,
                run: Box::new(move |_| {
                    non_staged_flag.store(true, Ordering::Release);
                    RuntimeOperationMetrics::from_compute(Duration::ZERO)
                }),
            },
            skippy_scheduler::CacheAffinity::default(),
            Arc::from([7, 8, 9]),
            0,
            CacheSchedulingPolicy::Cooperative,
            None,
        );

        // Turn 1: first staged import fits StallCap + pool_room_tokens -> admitted.
        assert!(
            worker.run_work_turn(),
            "{kind:?}: turn 1 must make progress"
        );
        assert!(
            ran_first.load(Ordering::Acquire),
            "{kind:?}: staged-1 admitted"
        );
        assert!(
            !ran_second.load(Ordering::Acquire),
            "{kind:?}: staged-2 still queued"
        );
        assert!(!ran_non_staged.load(Ordering::Acquire));
        assert!(
            worker
                .step_planner
                .as_ref()
                .unwrap()
                .last_step_stalled_decode(),
            "{kind:?}: admitting staged import during active decode sets stall guard"
        );

        // Turn 2: staged-2 is held behind active decode, so non-staged op runs instead.
        assert!(
            worker.run_work_turn(),
            "{kind:?}: turn 2 must run non-staged op"
        );
        assert!(
            ran_non_staged.load(Ordering::Acquire),
            "{kind:?}: non-staged op must not block behind held staged import"
        );
        assert!(!ran_second.load(Ordering::Acquire));

        // Coalescing admission must break cleanly when only a held staged import remains.
        assert!(worker.admit_into_wave_while_coalescing().is_none());
        assert!(!ran_second.load(Ordering::Acquire));

        // Turn 3: only held staged-2 remains in cache queue -> fall through to decode.
        assert!(
            worker.run_work_turn(),
            "{kind:?}: turn 3 must run direct decode"
        );
        assert!(worker.direct_iterations.is_empty());
        assert!(!ran_second.load(Ordering::Acquire));

        // Re-queue decode and record the completed decode step clearing the stall guard.
        let mut next_decode = super::super::tests::direct_iteration("decode-0", 1);
        next_decode.work = IterationWork::Generation;
        worker.step_planner.as_mut().unwrap().observe_step(
            [&next_decode],
            64,
            Duration::from_millis(5),
            true,
        );
        assert!(
            !worker
                .step_planner
                .as_ref()
                .unwrap()
                .last_step_stalled_decode(),
            "{kind:?}: decode step clears stall guard"
        );
        worker.direct_iterations.push_back(next_decode);

        // Turn 4: stall guard cleared -> staged-2 is admitted.
        assert!(
            worker.run_work_turn(),
            "{kind:?}: turn 4 must admit staged-2"
        );
        assert!(
            ran_second.load(Ordering::Acquire),
            "{kind:?}: staged-2 admitted"
        );
        assert!(worker.cache_runtime_queue.is_empty());
        assert_eq!(*reserved.lock().unwrap(), 0);
        assert!(claims.lock().unwrap().is_empty());
    }

    #[test]
    fn staged_import_admits_under_stall_cap_holds_second_behind_decode_and_resumes() {
        use skippy_protocol::BatchPolicyKind;

        static RESERVED: Mutex<u64> = Mutex::new(0);
        for kind in [
            BatchPolicyKind::ShortestFirst,
            BatchPolicyKind::ArrivalOrder,
        ] {
            assert_staged_import_pacing(kind, &RESERVED);
        }
    }

    #[test]
    fn idle_stage_deadlock_guard_drains_oversized_staged_import() {
        use skippy_protocol::BatchPolicyKind;
        use std::collections::BTreeSet;
        use std::num::NonZeroU32;

        static RESERVED: Mutex<u64> = Mutex::new(0);
        let claims = Arc::new(Mutex::new(BTreeSet::new()));

        // While off-primary compute is actively cycling, an oversized staged import stays held.
        let busy_runtime = Arc::new(Mutex::new(
            RuntimeState::new_modelless_with_capacity_for_test(4, 128),
        ));
        lock_runtime(&busy_runtime).insert_detached_lane_for_test("busy");
        let mut busy_worker = worker(busy_runtime, 0);
        busy_worker.direct_wave_full = false;
        busy_worker.step_planner = Some(StepPlannerState::for_scheduler(
            BatchPolicyKind::ShortestFirst,
            Some(512),
            NonZeroU32::new(20),
        ));
        let _cycling = DirectSession::enter(
            &busy_worker.direct_sessions,
            DirectRole::OffPrimarySpeculating,
        );
        let busy_ran = Arc::new(AtomicBool::new(false));
        queue_staged_import(
            &mut busy_worker,
            "oversized-busy",
            20,
            256,
            4096,
            &RESERVED,
            &claims,
            Arc::clone(&busy_ran),
        );
        assert!(!busy_worker.run_work_turn());
        assert!(!busy_ran.load(Ordering::Acquire));
        assert!(!busy_worker.cache_runtime_queue.is_empty());
        drop(_cycling);
        busy_worker.cache_runtime_queue.clear();
        assert_eq!(*RESERVED.lock().unwrap(), 0);
        assert!(claims.lock().unwrap().is_empty());

        // On an empty stage with no active compute, the deadlock guard pops it anyway.
        let idle_runtime = Arc::new(Mutex::new(
            RuntimeState::new_modelless_with_capacity_for_test(4, 128),
        ));
        let mut idle_worker = worker(idle_runtime, 0);
        idle_worker.direct_wave_full = false;
        idle_worker.step_planner = Some(StepPlannerState::for_scheduler(
            BatchPolicyKind::ShortestFirst,
            Some(512),
            NonZeroU32::new(20),
        ));
        let idle_ran = Arc::new(AtomicBool::new(false));
        queue_staged_import(
            &mut idle_worker,
            "oversized-idle",
            21,
            256,
            4096,
            &RESERVED,
            &claims,
            Arc::clone(&idle_ran),
        );
        assert!(idle_worker.run_work_turn());
        assert!(idle_ran.load(Ordering::Acquire));
        assert!(idle_worker.cache_runtime_queue.is_empty());
        assert_eq!(*RESERVED.lock().unwrap(), 0);
        assert!(claims.lock().unwrap().is_empty());
    }

    #[test]
    fn parked_session_deadlock_guard_drains_staged_import_when_scheduler_idle() {
        use skippy_protocol::BatchPolicyKind;
        use std::collections::BTreeSet;
        use std::num::NonZeroU32;

        static RESERVED: Mutex<u64> = Mutex::new(0);
        let claims = Arc::new(Mutex::new(BTreeSet::new()));

        let runtime = Arc::new(Mutex::new(
            RuntimeState::new_modelless_with_capacity_for_test(4, 128),
        ));
        {
            let mut rt = lock_runtime(&runtime);
            rt.insert_detached_lane_for_test("parked");
            rt.set_session_token_count_for_test("parked", 128);
            assert_eq!(rt.kv_pool_room_tokens(), Some(0));
            assert_eq!(rt.active_session_count(), 1);
        }

        let mut w = worker(runtime, 0);
        w.direct_wave_full = false;
        w.step_planner = Some(StepPlannerState::for_scheduler(
            BatchPolicyKind::ShortestFirst,
            Some(512),
            NonZeroU32::new(20),
        ));
        let ran = Arc::new(AtomicBool::new(false));
        queue_staged_import(
            &mut w,
            "staged-over-parked",
            30,
            256,
            4096,
            &RESERVED,
            &claims,
            Arc::clone(&ran),
        );

        // With active direct work queued, the staged import remains held so
        // compute can finish and free cells.
        w.direct_iterations
            .push_back(super::super::tests::direct_iteration("active-gen", 1));
        assert!(w.pop_admitted_cache_runtime_operation().is_none());
        assert!(!w.cache_runtime_queue.is_empty());

        // Once no direct iterations or off-primary cycling remain, a parked
        // session holding all 128 KV cells must not deadlock the staged import.
        w.direct_iterations.clear();
        assert!(w.run_work_turn());
        assert!(ran.load(Ordering::Acquire));
        assert!(w.cache_runtime_queue.is_empty());
        assert_eq!(*RESERVED.lock().unwrap(), 0);
        assert!(claims.lock().unwrap().is_empty());
    }

    /// Partial prefill is already direct iteration work. A full nonempty wave
    /// may suppress the next request's restore without blocking this suffix.
    fn partial_prefill_progresses_inside_full_wave(
        worker: &mut SchedulerWorker,
        runtime: &Arc<Mutex<RuntimeState>>,
    ) -> anyhow::Result<()> {
        worker.direct_iterations.clear();
        let mut suffix = super::super::tests::direct_iteration("sampling-only", 1);
        suffix.token_ids = vec![4];
        suffix.sample_last = false;
        worker.direct_iterations.push_back(suffix);
        let next_restore = Arc::new(AtomicBool::new(false));
        let observed = next_restore.clone();
        worker.cache_runtime_queue.enqueue_with_policy(
            RuntimeOperation {
                kind: RuntimeOperationKind::Mutation,
                label: "next-wave-required-restore",
                control: None,
                fail: None,
                run: Box::new(move |_| {
                    observed.store(true, Ordering::Release);
                    RuntimeOperationMetrics::from_compute(Duration::ZERO)
                }),
            },
            skippy_scheduler::CacheAffinity::default(),
            Arc::from([9]),
            0,
            CacheSchedulingPolicy::Cooperative,
            None,
        );
        worker.refresh_cache_wave_sessions();
        worker.run_work_turn();
        assert!(!next_restore.load(Ordering::Acquire));
        assert!(!worker.cache_runtime_queue.is_empty());
        let rt = lock_runtime(runtime);
        assert_eq!(
            rt.canonical_session_position("sampling-only")?,
            4,
            "remaining suffix must progress inside the full wave"
        );
        assert_eq!(rt.active_session_count(), 4);
        for index in 0..3 {
            assert_eq!(
                rt.canonical_session_position(&format!("decode-{index}"))?,
                3
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires SKIPPY_RECURRENT_CACHE_TEST_MODEL and _LAYERS; actual loaded checkpoint runtime"]
    fn sampling_only_fourth_native_lane_restores_before_other_lanes_are_released()
    -> anyhow::Result<()> {
        skippy_runtime::test_support::require_native_runtime();
        let config = StageConfig {
            model_path: Some(env::var("SKIPPY_RECURRENT_CACHE_TEST_MODEL")?),
            layer_end: env::var("SKIPPY_RECURRENT_CACHE_TEST_MODEL_LAYERS")?.parse()?,
            ctx_size: 2048,
            lane_count: 4,
            n_batch: Some(32),
            n_ubatch: Some(32),
            n_gpu_layers: env::var("SKIPPY_RECURRENT_CACHE_TEST_GPU_LAYERS")
                .ok()
                .map(|v| v.parse())
                .transpose()?
                .unwrap_or(0),
            flash_attn_type: skippy_protocol::FlashAttentionType::Enabled,
            ..Default::default()
        };
        let runtime = crate::runtime_state::load_runtime(&config)?.expect("native runtime loaded");
        assert!(
            crate::runtime_state::loaded_memory_cache_capabilities(Some(&runtime))
                .unwrap()
                .resident_checkpoint
        );
        {
            let mut rt = lock_runtime(&runtime);
            for index in 0..3 {
                rt.iteration_batch_sampled(&[RuntimeIterationBatchRequest {
                    session_id: &format!("decode-{index}"),
                    token_ids: &[1, 2, 3],
                    positions: &[],
                    sampling: None,
                    input: None,
                    sample_last: false,
                    phase: IterationBatchPhase::Prefill,
                }])?;
            }
            rt.save_resident_prefix("decode-0", 16, 3)?;
            rt.configure_chat_sampling("sampling-only", r#"{"grammar":""}"#, 4, None)?;
            assert_eq!(
                rt.active_session_count(),
                4,
                "sampling reserves a real execution lane"
            );
            assert_eq!(rt.nonempty_active_session_count(), 3);
            assert_eq!(rt.canonical_session_position("sampling-only")?, 0);
        }
        let mut worker = worker(runtime.clone(), 4);
        let (operation, result) = runtime_operation("fourth-required-native-restore", |rt| {
            rt.restore_resident_prefix("sampling-only", 16, &[1, 2, 3])
                .map_err(openai_backend_error)?;
            Ok((
                rt.active_session_count(),
                rt.canonical_session_position("sampling-only")
                    .map_err(openai_backend_error)?,
            ))
        });
        queue_restore(&mut worker, operation);
        worker.refresh_cache_wave_sessions();
        assert_eq!(
            worker.active_runtime_sessions, 4,
            "physical admission remains unchanged"
        );
        assert_eq!(worker.cache_wave_sessions, 3);
        assert!(!worker.should_defer_cache_runtime());
        worker.run_work_turn();
        let restored = result.recv_timeout(Duration::from_secs(2))??;
        assert_eq!(
            restored.value,
            (4, 3),
            "restore must retain all existing lane owners"
        );
        assert_eq!(worker.direct_iterations.len(), 3);
        assert_eq!(lock_runtime(&runtime).nonempty_active_session_count(), 4);
        partial_prefill_progresses_inside_full_wave(&mut worker, &runtime)?;
        lock_runtime(&runtime).drop_resident_prefix_sequence("sampling-only", 16)?;
        Ok(())
    }
}
