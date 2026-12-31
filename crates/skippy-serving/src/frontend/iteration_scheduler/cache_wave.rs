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
        if serve_cache_runtime && self.run_cache_runtime_operation() {
            self.last_served_cache_runtime = true;
            return true;
        }
        if !has_iteration {
            return false;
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
    fn full_wave_releases_cancelled_and_expired_staged_claims() {
        use crate::kv_integration::restore_fixture;
        let root = tempfile::tempdir().unwrap();
        let (kv, identity) = restore_fixture::fixture(root.path());
        restore_fixture::spill(&kv, &identity);
        let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(4)));
        let mut worker = worker(runtime, 4);
        for expired in [false, true] {
            let cancellation = skippy_inference_api::CancellationToken::new();
            let prepared = kv.prepare_local_restore(std::slice::from_ref(&identity));
            assert_eq!(kv.inflight_fills.len(), 1);
            let deadline = if expired {
                Instant::now()
            } else {
                Instant::now() + Duration::from_secs(30)
            };
            let (operation, _result, _) = cache_runtime_operation::<()>(
                "queued-restore",
                "request".to_string(),
                deadline,
                Some(&cancellation),
                move |_, _| {
                    drop(prepared);
                    panic!("inactive restore ran")
                },
            );
            worker.cache_runtime_queue.enqueue_with_policy(
                operation,
                skippy_scheduler::CacheAffinity::default(),
                Arc::from([1]),
                0,
                CacheSchedulingPolicy::Cooperative,
                None,
            );
            assert!(worker.should_defer_cache_runtime());
            if expired {
                worker.refresh_cache_wave_sessions();
            } else {
                cancellation.cancel();
                worker.run_work_turn();
            }
            assert!(worker.cache_runtime_queue.is_empty());
            assert!(kv.inflight_fills.is_empty());
        }
        drop(kv);
        root.close().unwrap();
    }

    #[test]
    fn reactive_cache_reply_wakes_immediately_on_cancel_and_wake_prunes_queue() {
        let cancellation = skippy_inference_api::CancellationToken::new();
        let (_sender, receiver) = cache_reply_channel::<()>();
        let control = CacheRuntimeContext::new(
            "reactive-cancel".to_string(),
            Instant::now() + Duration::from_secs(30),
            Some(&cancellation),
        );
        let cancel_handle = cancellation.clone();
        let waiter = std::thread::spawn(move || {
            let started = Instant::now();
            let result = wait_for_cache_result(receiver, &control, "stopped");
            (result, started.elapsed())
        });
        std::thread::sleep(Duration::from_millis(5));
        cancel_handle.cancel();
        let (result, elapsed) = waiter.join().unwrap();
        assert!(result.is_err());
        assert!(elapsed < Duration::from_secs(1), "cancel took {elapsed:?}");

        let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(4)));
        let mut worker = worker(runtime, 4);
        let (operation, _rx, _) = cache_runtime_operation::<()>(
            "wake-prune",
            "req-wake".to_string(),
            Instant::now() + Duration::from_secs(30),
            Some(&cancellation),
            |_, _| Ok(()),
        );
        worker.cache_runtime_queue.enqueue_with_policy(
            operation,
            skippy_scheduler::CacheAffinity::default(),
            Arc::from([1]),
            0,
            CacheSchedulingPolicy::Cooperative,
            None,
        );
        assert!(!worker.cache_runtime_queue.is_empty());
        worker.handle_command(SchedulerCommand::Wake);
        assert!(worker.cache_runtime_queue.is_empty());
    }

    #[test]
    fn pop_admitted_refreshes_affinities_at_most_once_per_pop_with_staged_import() {
        use crate::kv_integration::restore_fixture;
        use std::sync::atomic::AtomicUsize;

        let root = tempfile::tempdir().unwrap();
        let (kv, identity) = restore_fixture::fixture(root.path());
        restore_fixture::spill(&kv, &identity);
        let prepared = kv.prepare_local_restore(std::slice::from_ref(&identity));
        assert!(prepared.has_staged_import());
        let pending = Arc::new(Mutex::new(Some(prepared)));

        let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(4)));
        let mut worker = worker(runtime, 0);
        worker.direct_wave_full = false;
        worker.step_planner = Some(step_planner::StepPlannerState::for_scheduler(
            skippy_protocol::BatchPolicyKind::ShortestFirst,
            None,
            None,
        ));
        let refreshes = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&refreshes);
        let (operation, _rx, _) = cache_runtime_operation::<()>(
            "staged-dedup",
            "req-dedup".to_string(),
            Instant::now() + Duration::from_secs(30),
            None,
            |_, _| Ok(()),
        );
        worker.cache_runtime_queue.enqueue_lazy(
            operation,
            Arc::from([1, 2, 3]),
            0,
            CacheSchedulingPolicy::Cooperative,
            Box::new(move || {
                counter.fetch_add(1, Ordering::Relaxed);
                skippy_scheduler::CacheAffinity::default()
            }),
            Some(pending),
        );

        let popped = worker.pop_admitted_cache_runtime_operation();
        assert!(popped.is_some());
        assert_eq!(
            refreshes.load(Ordering::Relaxed),
            1,
            "pop_admitted_cache_runtime_operation must refresh affinities at most once"
        );
        drop(kv);
        root.close().unwrap();
    }

    #[test]
    fn suppressed_cache_only_turn_returns_false_instead_of_running_empty_iteration() {
        let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(4)));
        let mut worker = worker(runtime, 4);
        let (operation, _rx, _) = cache_runtime_operation::<()>(
            "suppressed-cache-op",
            "req-suppressed".to_string(),
            Instant::now() + Duration::from_secs(30),
            None,
            |_, _| Ok(()),
        );
        worker.cache_runtime_queue.enqueue_with_policy(
            operation,
            skippy_scheduler::CacheAffinity::default(),
            Arc::from([1]),
            0,
            CacheSchedulingPolicy::Cooperative,
            None,
        );
        assert!(worker.should_defer_cache_runtime());
        assert!(
            !worker.run_work_turn(),
            "suppressed cache-only turn with no iterations must return false so the loop waits"
        );
    }

    #[test]
    fn planner_unavailable_staged_import_falls_back_instead_of_starving() {
        use crate::kv_integration::restore_fixture;

        let root = tempfile::tempdir().unwrap();
        let (kv, identity) = restore_fixture::fixture(root.path());
        restore_fixture::spill(&kv, &identity);
        let prepared = kv.prepare_local_restore(std::slice::from_ref(&identity));
        assert!(prepared.has_staged_import());
        let pending = Arc::new(Mutex::new(Some(prepared)));

        let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(4)));
        let mut worker = worker(runtime, 0);
        worker.direct_wave_full = false;
        // Two prompt iterations with identical PromptStart order force
        // StepPlannerState::queued_view to return None (Unavailable) while also
        // keeping direct_iterations non-empty so the idle guard cannot mask it.
        let first = super::super::tests::direct_iteration("dup-order-a", 4);
        let mut second = super::super::tests::direct_iteration("dup-order-b", 4);
        second.work = first.work;
        worker.direct_iterations.push_back(first);
        worker.direct_iterations.push_back(second);
        worker.step_planner = Some(step_planner::StepPlannerState::for_scheduler(
            skippy_protocol::BatchPolicyKind::ShortestFirst,
            None,
            None,
        ));
        let (operation, _rx, _) = cache_runtime_operation::<()>(
            "staged-unavailable",
            "req-unavailable".to_string(),
            Instant::now() + Duration::from_secs(30),
            None,
            |_, _| Ok(()),
        );
        worker.cache_runtime_queue.enqueue_lazy(
            operation,
            Arc::from([1, 2, 3]),
            0,
            CacheSchedulingPolicy::Cooperative,
            Box::new(skippy_scheduler::CacheAffinity::default),
            Some(pending),
        );

        let limits = worker.batch_limits();
        let selection = {
            let mut rt = lock_runtime(&worker.runtime);
            let engine = worker.capture_engine_facts(&rt);
            worker
                .step_planner
                .as_mut()
                .expect("step planner configured")
                .select_staged_import_order(
                    &mut rt,
                    &worker.direct_iterations,
                    limits,
                    engine,
                    |offers| {
                        worker
                            .cache_runtime_queue
                            .ordered_device_import_offers_into_prepared(offers)
                    },
                )
        };
        assert_eq!(
            selection,
            step_planner::StagedImportSelection::Unavailable,
            "test must genuinely exercise StagedImportSelection::Unavailable"
        );

        assert!(
            worker.pop_admitted_cache_runtime_operation().is_some(),
            "planner Unavailable must fall back to popping the staged op instead of starving"
        );
        drop(kv);
        root.close().unwrap();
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
        let task = std::thread::spawn(move || {
            let _ = worker.run_cache_runtime_operation();
        });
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
