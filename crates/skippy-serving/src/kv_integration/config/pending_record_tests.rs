//! A lookup and the record worker meet on a record queued but not yet
//! published: the lookup waits for it, and a dropped record releases it.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use skippy_protocol::PendingRecordWait;

use super::reserved_admission_harness::{WAIT, acquire, harness, identity, record};
use crate::kv_integration::ExactStateRecordAdmission;
use crate::kv_integration::exact_state::CaptureAdmission;
use crate::kv_integration::pending_records::PendingRecordWaitEnd;

const PROMPT_END: [i32; 6] = [1, 2, 3, 4, 5, 6];
const NEXT_PROMPT: [i32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

/// Queue the prompt-end record and hold it in the paused worker.
fn queue_paused_prompt_end(
    kv: &crate::kv_integration::KvStageIntegration,
    config: &skippy_protocol::StageConfig,
    admission: CaptureAdmission,
) {
    kv.exact_state_worker_pause.store(true, Ordering::Release);
    let prompt_end = identity(kv, config, &PROMPT_END);
    let mut pending = record(
        &prompt_end.page_id,
        PROMPT_END.to_vec(),
        acquire(kv, admission).expect("admitted"),
    );
    pending.namespace = prompt_end.namespace;
    assert_eq!(
        kv.enqueue_exact_state_record(pending),
        ExactStateRecordAdmission::Queued
    );
    kv.wait_for_exact_state_worker_received(1, WAIT)
        .expect("the worker holds the prompt-end record");
}

fn published_tokens(
    kv: &crate::kv_integration::KvStageIntegration,
    config: &skippy_protocol::StageConfig,
) -> usize {
    let next = identity(kv, config, &NEXT_PROMPT);
    kv.radix
        .lock()
        .unwrap()
        .peek_recurrent(&next.namespace, &next.token_ids)
        .map_or(0, |hit| hit.matched_tokens)
}

#[test]
fn the_next_prompt_waits_until_the_prompt_end_record_is_published() {
    let (kv, config) = harness();
    queue_paused_prompt_end(&kv, &config, CaptureAdmission::BestEffort);
    assert_eq!(published_tokens(&kv, &config), 0);
    // The worker resumes only once the lookup entered its wait: the budget
    // callback runs after the pending record was found, so settlement cannot
    // race the lookup's entry.
    let (entered, entered_rx) = std::sync::mpsc::channel::<()>();
    let worker = {
        let kv = std::sync::Arc::clone(&kv);
        std::thread::spawn(move || {
            entered_rx.recv().expect("the lookup entered its wait");
            std::thread::sleep(Duration::from_millis(100));
            kv.exact_state_worker_pause.store(false, Ordering::Release);
        })
    };

    let outcome = kv
        .wait_for_pending_exact_record(
            &identity(&kv, &config, &NEXT_PROMPT),
            Instant::now() + WAIT,
            |saved| {
                assert_eq!(saved, PROMPT_END.len());
                let _ = entered.send(());
                Some(WAIT)
            },
            || false,
        )
        .expect("the prompt-end record was pending");

    assert_eq!(outcome.end, PendingRecordWaitEnd::Settled);
    assert!(outcome.waited < WAIT);
    assert_eq!(
        published_tokens(&kv, &config),
        PROMPT_END.len(),
        "the record is in L1 by the time the lookup proceeds"
    );
    worker.join().unwrap();
}

#[test]
fn a_dropped_record_releases_the_waiting_lookup() {
    let (kv, config) = harness();
    queue_paused_prompt_end(&kv, &config, CaptureAdmission::BestEffort);
    // The worker drops the held record once it resumes, which it does only
    // after the lookup entered its wait: the budget callback runs after the
    // pending record was found, so settlement cannot race the entry.
    kv.exact_state_record_worker_healthy
        .store(false, Ordering::Release);
    let (entered, entered_rx) = std::sync::mpsc::channel::<()>();
    let worker = {
        let kv = std::sync::Arc::clone(&kv);
        std::thread::spawn(move || {
            entered_rx.recv().expect("the lookup entered its wait");
            std::thread::sleep(Duration::from_millis(100));
            kv.exact_state_worker_pause.store(false, Ordering::Release);
        })
    };

    let outcome = kv
        .wait_for_pending_exact_record(
            &identity(&kv, &config, &NEXT_PROMPT),
            Instant::now() + WAIT,
            |_| {
                let _ = entered.send(());
                Some(WAIT)
            },
            || false,
        )
        .expect("the prompt-end record was pending");

    assert_eq!(outcome.end, PendingRecordWaitEnd::Settled);
    assert!(outcome.waited < WAIT);
    assert_eq!(published_tokens(&kv, &config), 0);
    worker.join().unwrap();
}

#[test]
fn a_rejected_rewarm_preserves_the_capture_for_the_same_page() {
    let (kv, config) = harness();
    let capture = identity(&kv, &config, &PROMPT_END);
    assert!(kv.try_begin_record(&capture.page_id));
    queue_paused_prompt_end(&kv, &config, CaptureAdmission::Continuation);
    let mut rewarm = record(
        &capture.page_id,
        PROMPT_END[..3].to_vec(),
        acquire(&kv, CaptureAdmission::BestEffort).expect("admitted"),
    );
    rewarm.namespace = capture.namespace.clone();
    let skippy_cache::FillAcquireOutcome::Claimed(fill_leader) =
        kv.inflight_fills.acquire_or_subscribe("fill")
    else {
        panic!("expected fill claim leadership");
    };
    rewarm.l3_fill_claim = Some(fill_leader);
    kv.exact_state_record_worker_healthy
        .store(false, Ordering::Release);
    assert_eq!(
        kv.enqueue_exact_state_record(rewarm),
        ExactStateRecordAdmission::WorkerStopped
    );
    assert!(
        kv.inflight_records
            .lock()
            .unwrap()
            .contains(&capture.page_id)
    );
    assert_eq!(
        kv.pending_records
            .longest_on_path(&capture.namespace, &PROMPT_END, 0),
        Some(PROMPT_END.len())
    );
    kv.exact_state_worker_pause.store(false, Ordering::Release);
}

#[test]
fn the_off_policy_never_waits() {
    let (kv, config) = harness();
    let mut kv = std::sync::Arc::into_inner(kv).expect("sole owner");
    kv.pending_record_wait = PendingRecordWait::Off;
    queue_paused_prompt_end(&kv, &config, CaptureAdmission::BestEffort);

    assert!(
        kv.wait_for_pending_exact_record(
            &identity(&kv, &config, &NEXT_PROMPT),
            Instant::now() + WAIT,
            |_| Some(WAIT),
            || false,
        )
        .is_none()
    );
    kv.exact_state_worker_pause.store(false, Ordering::Release);
}

#[test]
fn a_record_off_the_prompts_path_is_not_waited_for() {
    let (kv, config) = harness();
    queue_paused_prompt_end(&kv, &config, CaptureAdmission::BestEffort);

    assert!(
        kv.wait_for_pending_exact_record(
            &identity(&kv, &config, &[1, 2, 3, 9, 9, 9, 9, 9]),
            Instant::now() + WAIT,
            |_| Some(WAIT),
            || false,
        )
        .is_none()
    );
    kv.exact_state_worker_pause.store(false, Ordering::Release);
}

#[test]
fn radix_contention_before_the_wait_comes_out_of_the_request_deadline() {
    let (kv, config) = harness();
    queue_paused_prompt_end(&kv, &config, CaptureAdmission::BestEffort);
    let (deadline_tx, deadline_rx) = std::sync::mpsc::channel::<Instant>();
    let (held, held_rx) = std::sync::mpsc::channel::<()>();
    let holder = {
        let kv = std::sync::Arc::clone(&kv);
        std::thread::spawn(move || {
            let guard = kv.radix.lock().unwrap();
            held.send(()).expect("the lookup is waiting for the radix");
            let deadline = deadline_rx.recv().unwrap();
            std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
            drop(guard);
        })
    };
    held_rx.recv().expect("the holder took the radix");
    let entered = Instant::now();
    let deadline = entered + Duration::from_millis(30);
    deadline_tx.send(deadline).unwrap();

    // The radix is held past the request deadline, so the lookup reaches
    // the pending record with no time left to wait for it.
    let outcome = kv.wait_for_pending_exact_record(
        &identity(&kv, &config, &NEXT_PROMPT),
        deadline,
        |_| Some(WAIT),
        || false,
    );

    assert_eq!(outcome, None);
    assert!(entered.elapsed() < WAIT);
    holder.join().unwrap();
    kv.exact_state_worker_pause.store(false, Ordering::Release);
}
