use super::*;

fn verify(
    session_id: &str,
) -> (
    NativeMtpVerify,
    std_mpsc::Receiver<InferenceResult<NativeMtpVerifyOutcome>>,
) {
    let (reply, result) = std_mpsc::sync_channel(1);
    (
        NativeMtpVerify {
            session_id: session_id.to_string(),
            rows: NativeMtpVerifyRows::new(1, &[2]).unwrap(),
            sampling: None,
            max_draft_tokens: 2,
            enqueued_at: Instant::now(),
            reply,
        },
        result,
    )
}

#[test]
fn verify_rows_need_a_drafted_token() {
    assert!(NativeMtpVerifyRows::new(5, &[]).is_err());
    let rows = NativeMtpVerifyRows::new(5, &[6, 7]).unwrap();
    assert_eq!(rows.tokens(), &[5, 6, 7]);
    assert_eq!(rows.draft(), &[6, 7]);
    assert_eq!(rows.len(), 3);
}

#[test]
fn every_lane_joins_one_batch_and_a_second_span_from_one_session_is_refused() {
    let (first, _first_result) = verify("lane-a");
    let (second, _second_result) = verify("lane-b");
    let (repeat, repeat_result) = verify("lane-a");
    let mut queue = vec![first, second, repeat];

    let batch = take_native_mtp_verify_batch(&mut queue);

    assert!(queue.is_empty());
    assert_eq!(
        batch
            .iter()
            .map(|verify| verify.session_id.as_str())
            .collect::<Vec<_>>(),
        ["lane-a", "lane-b"]
    );
    let error = repeat_result.try_recv().unwrap().unwrap_err();
    assert!(error.to_string().contains("second native MTP verify"));
}

#[test]
fn verifies_queued_behind_busy_work_are_all_answered_in_the_next_turn() {
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(2)));
    let (commands, receiver) = std_mpsc::sync_channel(8);
    let worker = thread::spawn(move || {
        SchedulerWorker {
            compute_meter: std::sync::Arc::default(),
            runtime,
            scheduler: Scheduler::new(build_scheduler_config(2, 64, 0, Some(8), Some(8), 8, false)),
            requests: BTreeMap::new(),
            direct_iterations: VecDeque::new(),
            stepped_aside: SteppedAside::default(),
            native_mtp_verifies: Vec::new(),
            verifications: VecDeque::new(),
            drafts: VecDeque::new(),
            max_verify_iteration_tokens: 512,
            cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
            commands: receiver,
            kv_capacity_tokens: 64,
            max_direct_batch_size: 2,
            direct_group_batch_size: 2,
            batch_policy: crate::frontend::iteration_scheduler::batch_policy::wave_policy(),
            max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
            max_commands_per_turn: 8,
            iteration_interval: Duration::ZERO,
            active_runtime_sessions: 0,
            direct_sessions: Arc::default(),
            cache_wave_sessions: 0,
            direct_wave_full: false,
            telemetry: None,
            last_served_direct: false,
            last_served_cache_runtime: false,
            last_emitted_lifecycle_counters: (0, 0, 0, 0),
        }
        .run();
    });
    let (worker_blocked, worker_blocked_rx) = std_mpsc::sync_channel(0);
    let (release_worker, release_worker_rx) = std_mpsc::sync_channel(0);
    commands
        .send(SchedulerCommand::ExecuteRuntime(RuntimeOperation {
            kind: RuntimeOperationKind::Mutation,
            label: "mtp-verify-test-gate",
            control: None,
            run: Box::new(move |_| {
                worker_blocked.send(()).unwrap();
                release_worker_rx.recv().unwrap();
                Duration::ZERO
            }),
        }))
        .unwrap();
    worker_blocked_rx.recv().unwrap();

    let results = ["lane-a", "lane-b"].map(|session_id| {
        let (request, result) = verify(session_id);
        commands
            .send(SchedulerCommand::VerifyNativeMtp(Box::new(request)))
            .unwrap();
        result
    });
    release_worker.send(()).unwrap();

    for result in results {
        let error = result
            .recv_timeout(Duration::from_secs(1))
            .expect("queued verify was answered")
            .unwrap_err();
        assert!(error.to_string().contains("is not active"));
    }
    commands.send(SchedulerCommand::Shutdown).unwrap();
    worker.join().unwrap();
}
