use super::super::*;

fn worker(commands: std_mpsc::Receiver<SchedulerCommand>) -> SchedulerWorker {
    SchedulerWorker {
        compute_meter: Arc::default(),
        // Zero native lanes make planned runtime admission fail in Rust,
        // before the modelless fixture could dereference a native handle.
        runtime: Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(0))),
        scheduler: Scheduler::new(build_scheduler_config(4, 64, 0, Some(8), Some(8), 8, false)),
        requests: BTreeMap::new(),
        direct_iterations: VecDeque::new(),
        verifications: VecDeque::new(),
        drafts: VecDeque::new(),
        max_verify_iteration_tokens: 512,
        stepped_aside: SteppedAside::default(),
        native_mtp_verifies: Vec::new(),
        cache_runtime_queue: CacheRuntimeQueue::new(CACHE_AGING_COST_PER_TURN, true),
        commands,
        kv_capacity_tokens: 64,
        max_direct_batch_size: 4,
        direct_group_batch_size: 4,
        batch_policy: crate::frontend::iteration_scheduler::batch_policy::wave_policy(),
        max_direct_iteration_tokens: MAX_NATIVE_ITERATION_TOKENS,
        // Leave the sentinel command for coalescing or the next idle turn.
        max_commands_per_turn: 0,
        iteration_interval: Duration::ZERO,
        active_runtime_sessions: 4,
        direct_sessions: Arc::default(),
        cache_wave_sessions: 0,
        direct_wave_full: false,
        telemetry: None,
        last_served_direct: true,
        last_served_cache_runtime: false,
        last_emitted_lifecycle_counters: (0, 0, 0, 0),
    }
}

#[test]
fn active_sessions_do_not_start_an_empty_direct_batch() {
    for active in [0, 1, 4, 16, 32] {
        for limit in [0, 1, 4, 16] {
            assert_eq!(direct_coalesce_target(active, 0, limit), 0);
        }
    }
}

#[test]
fn nonempty_coalescing_still_tracks_sessions_queue_and_group_limit() {
    for (active, queued, limit, expected) in [
        (1, 1, 16, 1),
        (16, 1, 16, 16),
        (32, 4, 16, 16),
        (0, 4, 16, 4),
        (4, 1, 2, 2),
    ] {
        assert_eq!(direct_coalesce_target(active, queued, limit), expected);
    }
}

#[test]
fn direct_waits_count_only_the_sessions_handing_in_steps() {
    let (_commands, receiver) = std_mpsc::channel();
    let mut worker = worker(receiver);
    assert_eq!(worker.awaited_sessions(), 4);
    let config = skippy_protocol::BatchConfig {
        wait_sessions: Some(skippy_protocol::WaitSessions::Direct),
        ..Default::default()
    };
    worker.batch_policy = batch_policy(
        skippy_protocol::BatchPolicyKind::default(),
        BatchTuning::resolve(BatchPlatform::Other, &config, None),
    );
    let _generating = DirectSession::enter(&worker.direct_sessions, DirectRole::Generating);
    assert_eq!(worker.awaited_sessions(), 1);
}

/// A chunk for session `prompt` that may step aside for a minute.
fn chunk_that_may_step_aside() -> DirectIteration {
    let mut chunk = tests::direct_iteration("prompt", 4);
    chunk.step_aside = StepAside::Until(Instant::now() + Duration::from_secs(60));
    chunk
}

#[test]
fn a_prompt_chunk_steps_aside_until_the_last_generating_session_leaves() {
    let (_commands, receiver) = std_mpsc::channel();
    let mut worker = worker(receiver);
    let config = skippy_protocol::BatchConfig {
        wait_sessions: Some(skippy_protocol::WaitSessions::Direct),
        ..Default::default()
    };
    worker.batch_policy = batch_policy(
        skippy_protocol::BatchPolicyKind::default(),
        BatchTuning::resolve(BatchPlatform::Other, &config, None),
    );
    let _prefilling = DirectSession::enter(&worker.direct_sessions, DirectRole::Prefilling);
    let generating = DirectSession::enter(&worker.direct_sessions, DirectRole::Generating);

    worker.handle_command(SchedulerCommand::ExecuteIteration(Box::new(
        chunk_that_may_step_aside(),
    )));

    // Aside: no batch takes the chunk, and none waits for its prompt.
    assert!(worker.direct_iterations.is_empty());
    assert_eq!(worker.stepped_aside.len(), 1);
    assert_eq!(worker.awaited_sessions(), 1);
    worker.release_stepped_aside();
    assert!(worker.direct_iterations.is_empty());

    drop(generating);
    worker.release_stepped_aside();

    assert_eq!(worker.direct_iterations.len(), 1);
    assert_eq!(worker.direct_iterations[0].session_id, "prompt");
    assert!(worker.stepped_aside.is_empty());
    assert_eq!(worker.awaited_sessions(), 1);
}

fn wait_for(worker: &mut SchedulerWorker, sessions: skippy_protocol::WaitSessions) {
    let config = skippy_protocol::BatchConfig {
        wait_sessions: Some(sessions),
        ..Default::default()
    };
    worker.batch_policy = batch_policy(
        skippy_protocol::BatchPolicyKind::default(),
        BatchTuning::resolve(BatchPlatform::Other, &config, None),
    );
}

fn generated_token(session: &str) -> DirectIteration {
    let mut step = tests::direct_iteration(session, 1);
    step.work = IterationWork::Generation;
    step
}

#[test]
fn runtime_waits_leave_out_a_prompt_whose_chunk_stepped_aside() {
    let (commands, receiver) = std_mpsc::channel();
    let mut worker = worker(receiver);
    wait_for(&mut worker, skippy_protocol::WaitSessions::Runtime);
    let _generating = DirectSession::enter(&worker.direct_sessions, DirectRole::Generating);
    worker.handle_command(SchedulerCommand::ExecuteIteration(Box::new(
        chunk_that_may_step_aside(),
    )));
    assert_eq!(worker.stepped_aside.len(), 1);
    assert_eq!(worker.awaited_sessions(), 3);

    for session in ["first", "second", "third"] {
        worker.direct_iterations.push_back(generated_token(session));
    }
    commands
        .send(SchedulerCommand::ExecuteIteration(Box::new(
            generated_token("late"),
        )))
        .unwrap();

    // The three generating sessions are all in: the batch runs without
    // waiting for the prompt aside, so the late step stays unread.
    assert!(worker.coalesce_direct_iterations());
    assert_eq!(worker.direct_iterations.len(), 3);
    assert!(worker.commands.try_recv().is_ok());
}

#[test]
fn runtime_waits_count_a_prompt_again_once_its_chunk_is_queued() {
    let (_commands, receiver) = std_mpsc::channel();
    let mut worker = worker(receiver);
    wait_for(&mut worker, skippy_protocol::WaitSessions::Runtime);
    let generating = DirectSession::enter(&worker.direct_sessions, DirectRole::Generating);
    worker.handle_command(SchedulerCommand::ExecuteIteration(Box::new(
        chunk_that_may_step_aside(),
    )));
    assert_eq!(worker.awaited_sessions(), 3);

    drop(generating);
    worker.release_stepped_aside();

    assert!(worker.stepped_aside.is_empty());
    assert_eq!(worker.direct_iterations.len(), 1);
    assert_eq!(worker.awaited_sessions(), 4);
}

#[test]
fn waits_count_no_fewer_than_zero_sessions_whatever_is_aside() {
    for sessions in [
        skippy_protocol::WaitSessions::Runtime,
        skippy_protocol::WaitSessions::Direct,
    ] {
        let (_commands, receiver) = std_mpsc::channel();
        let mut worker = worker(receiver);
        wait_for(&mut worker, sessions);
        worker.active_runtime_sessions = 1;
        let _generating = DirectSession::enter(&worker.direct_sessions, DirectRole::Generating);
        for _ in 0..2 {
            worker.handle_command(SchedulerCommand::ExecuteIteration(Box::new(
                chunk_that_may_step_aside(),
            )));
        }
        assert_eq!(worker.stepped_aside.len(), 2);
        assert_eq!(worker.awaited_sessions(), 0, "{sessions:?}");
    }
}

#[test]
fn a_chunk_that_may_step_aside_is_queued_at_once_when_no_session_generates() {
    let (_commands, receiver) = std_mpsc::channel();
    let mut worker = worker(receiver);

    worker.handle_command(SchedulerCommand::ExecuteIteration(Box::new(
        chunk_that_may_step_aside(),
    )));

    assert_eq!(worker.direct_iterations.len(), 1);
    assert!(worker.stepped_aside.is_empty());
}

#[test]
fn a_chunk_whose_time_aside_is_already_up_is_queued_though_a_session_generates() {
    let (_commands, receiver) = std_mpsc::channel();
    let mut worker = worker(receiver);
    let _generating = DirectSession::enter(&worker.direct_sessions, DirectRole::Generating);
    let mut chunk = tests::direct_iteration("prompt", 4);
    chunk.step_aside = StepAside::Until(Instant::now());

    worker.handle_command(SchedulerCommand::ExecuteIteration(Box::new(chunk)));

    assert_eq!(worker.direct_iterations.len(), 1);
    assert!(worker.stepped_aside.is_empty());
}

#[test]
fn an_idle_worker_looks_again_while_a_chunk_is_aside() {
    let (_commands, receiver) = std_mpsc::channel();
    let mut worker = worker(receiver);
    let _generating = DirectSession::enter(&worker.direct_sessions, DirectRole::Generating);
    worker.handle_command(SchedulerCommand::ExecuteIteration(Box::new(
        chunk_that_may_step_aside(),
    )));

    // No command is coming: a wait that did not end by itself would never
    // return, and the chunk would stay aside past its time.
    assert!(worker.wait_while_idle());
    assert_eq!(worker.stepped_aside.len(), 1);
}

#[test]
fn a_stopping_worker_answers_a_chunk_that_stepped_aside() {
    let (_commands, receiver) = std_mpsc::channel();
    let mut worker = worker(receiver);
    let _generating = DirectSession::enter(&worker.direct_sessions, DirectRole::Generating);
    let (reply, result) = std_mpsc::sync_channel(1);
    let mut chunk = chunk_that_may_step_aside();
    chunk.reply = reply.into();
    worker.handle_command(SchedulerCommand::ExecuteIteration(Box::new(chunk)));
    assert_eq!(worker.stepped_aside.len(), 1);

    worker.fail_all(InferenceError::backend("iteration scheduler stopped"));

    assert!(worker.stepped_aside.is_empty());
    assert!(result.try_recv().unwrap().is_err());
}

#[test]
fn nonempty_direct_batch_collects_queued_commands_to_its_target() {
    let (commands, receiver) = std_mpsc::channel();
    let mut worker = worker(receiver);
    worker.active_runtime_sessions = 2;
    worker
        .direct_iterations
        .push_back(tests::direct_iteration("first", 1));
    commands
        .send(SchedulerCommand::ExecuteIteration(Box::new(
            tests::direct_iteration("second", 1),
        )))
        .unwrap();

    assert!(worker.coalesce_direct_iterations());
    assert_eq!(worker.direct_iterations.len(), 2);
    assert_eq!(worker.direct_iterations[1].session_id, "second");
}

#[test]
fn planned_work_reaches_runtime_admission_without_coalescing_an_empty_direct_queue() {
    let (commands, receiver) = std_mpsc::channel();
    let mut worker = worker(receiver);
    let (reply, events) = std_mpsc::channel();
    worker.submit(ScheduledRequest {
        id: "planned".into(),
        priority: 0,
        prompt_tokens: vec![1, 2],
        max_tokens: 1,
        sampling: None,
        chat_sampling_metadata: None,
        generated_tokens: Vec::new(),
        runtime_configured: false,
        retain_runtime: false,
        reply,
    });
    // An erroneous empty-queue coalesce would consume Shutdown and fail the
    // planned request. Correct scheduling leaves it for the next idle turn.
    commands.send(SchedulerCommand::Shutdown).unwrap();

    worker.run_loop();

    let SchedulerEvent::Error(error) = events.try_recv().unwrap() else {
        panic!("planned work must reach the fixture's runtime admission guard");
    };
    assert!(
        error
            .to_string()
            .contains("prepare scheduler session planned: all execution lanes are busy")
    );
    assert!(worker.requests.is_empty());
    assert!(worker.direct_iterations.is_empty());
    assert!(!worker.last_served_direct);
}

#[test]
fn verification_interrupts_direct_gather_without_waiting_for_its_target() {
    let (commands, receiver) = std_mpsc::channel();
    let mut worker = worker(receiver);
    worker
        .direct_iterations
        .push_back(tests::direct_iteration("direct", 1));
    commands
        .send(SchedulerCommand::Verify(
            shared_verification::tests::operation("verify", 4),
        ))
        .unwrap();
    commands.send(SchedulerCommand::Shutdown).unwrap();
    assert!(worker.coalesce_direct_iterations());
    assert_eq!(worker.verifications.len(), 1);
    assert_eq!(worker.direct_iterations.len(), 1);
    assert!(matches!(
        worker.commands.try_recv(),
        Ok(SchedulerCommand::Shutdown)
    ));
    worker.iteration_interval = Duration::from_secs(1);
    assert!(worker.wait_iteration_interval());
}
