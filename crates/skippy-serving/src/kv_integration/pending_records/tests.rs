use std::sync::Arc;
use std::time::{Duration, Instant};

use super::*;

const LONG: Duration = Duration::from_secs(10);

/// A request deadline that does not bind within a test.
fn far() -> Instant {
    Instant::now() + LONG * 6
}

fn tokens(count: i32) -> Vec<i32> {
    (0..count).collect()
}

#[test]
fn only_longer_records_on_the_path_are_pending() {
    let records = PendingRecords::default();
    records.register("ns", &tokens(64));
    records.register("ns", &tokens(96));
    records.register("other", &tokens(120));
    let mut branch = tokens(80);
    branch.extend([7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7]);
    records.register("ns", &branch);

    let prompt = tokens(110);
    assert_eq!(records.longest_on_path("ns", &prompt, 32), Some(96));
    assert_eq!(records.longest_on_path("ns", &prompt, 96), None);
    assert_eq!(records.longest_on_path("ns", &tokens(90), 32), Some(64));
    assert_eq!(records.longest_on_path("absent", &prompt, 0), None);
}

#[test]
fn a_lookup_waits_for_the_record_on_its_path_to_settle() {
    let records = Arc::new(PendingRecords::default());
    let selected = records.register("ns", &tokens(96));
    // Settlement must not race the lookup's entry into its wait: the worker
    // starts its delay only once the budget callback ran, which happens
    // after the pending record was found.
    let (entered, entered_rx) = std::sync::mpsc::channel::<()>();
    let worker = {
        let records = Arc::clone(&records);
        std::thread::spawn(move || {
            entered_rx.recv().expect("the lookup entered its wait");
            std::thread::sleep(Duration::from_millis(100));
            let later = records.register("ns", &tokens(110));
            let rejected = records.register("ns", &tokens(115));
            assert!(records.settle(rejected).is_some());
            assert!(records.settle(selected).is_some());
            later
        })
    };

    let outcome = records
        .wait_for_path(
            "ns",
            &tokens(110),
            || 32,
            far(),
            |_| {
                let _ = entered.send(());
                Some(LONG)
            },
            || false,
        )
        .expect("a longer record is pending");

    assert_eq!(outcome.end, PendingRecordWaitEnd::Settled);
    assert_eq!(outcome.pending_tokens, 96);
    assert!(outcome.waited >= Duration::from_millis(50));
    assert!(outcome.waited < LONG);
    let later = worker.join().unwrap();
    assert_eq!(records.longest_on_path("ns", &tokens(110), 32), Some(110));
    assert!(records.settle(later).is_some());
    assert_eq!(records.longest_on_path("ns", &tokens(110), 32), None);
}

#[test]
fn the_wait_is_bounded_by_the_prefill_it_would_save() {
    let records = PendingRecords::default();
    records.register("ns", &tokens(96));
    let mut saved = None;

    let outcome = records
        .wait_for_path(
            "ns",
            &tokens(110),
            || 32,
            far(),
            |tokens| {
                saved = Some(tokens);
                Some(Duration::from_millis(30))
            },
            || false,
        )
        .expect("a longer record is pending");

    assert_eq!(saved, Some(64));
    assert_eq!(outcome.end, PendingRecordWaitEnd::TimedOut);
    assert!(outcome.waited >= Duration::from_millis(30));
    assert!(outcome.waited < LONG);
}

#[test]
fn the_request_deadline_ends_a_wait_the_estimate_would_allow() {
    let records = PendingRecords::default();
    records.register("ns", &tokens(96));
    let deadline = Instant::now() + Duration::from_millis(40);

    let outcome = records.wait_for_path(
        "ns",
        &tokens(110),
        || 32,
        deadline,
        |_| Some(LONG),
        || false,
    );
    assert!(Instant::now() >= deadline);
    if let Some(outcome) = outcome {
        assert_eq!(outcome.end, PendingRecordWaitEnd::TimedOut);
        assert!(outcome.waited < LONG);
    }
}

#[test]
fn time_spent_reaching_the_wait_comes_out_of_the_request_deadline() {
    let records = PendingRecords::default();
    records.register("ns", &tokens(96));
    let deadline = Instant::now() + Duration::from_millis(30);

    // The selection work runs past the request deadline: a full budget
    // returned afterwards must not open a wait beyond it.
    let outcome = records.wait_for_path(
        "ns",
        &tokens(110),
        || 32,
        deadline,
        |_| {
            std::thread::sleep(Duration::from_millis(60));
            Some(LONG)
        },
        || false,
    );

    assert_eq!(outcome, None);
}

#[test]
fn contention_for_the_pending_set_comes_out_of_the_request_deadline() {
    let records = Arc::new(PendingRecords::default());
    records.register("ns", &tokens(96));
    let (deadline_tx, deadline_rx) = std::sync::mpsc::channel::<Instant>();
    let (held, held_rx) = std::sync::mpsc::channel::<()>();
    let holder = {
        let records = Arc::clone(&records);
        std::thread::spawn(move || {
            let guard = records.lock();
            held.send(()).expect("the lookup is waiting for the lock");
            let deadline = deadline_rx.recv().unwrap();
            std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
            drop(guard);
        })
    };
    held_rx.recv().expect("the holder took the lock");
    let entered = Instant::now();
    let deadline = entered + Duration::from_millis(30);
    deadline_tx.send(deadline).unwrap();

    let outcome = records.wait_for_path(
        "ns",
        &tokens(110),
        || 32,
        deadline,
        |_| Some(LONG),
        || false,
    );

    assert_eq!(outcome, None);
    assert!(entered.elapsed() < LONG);
    holder.join().unwrap();
}

#[test]
fn a_longer_publication_before_the_wait_supersedes_the_pending_record() {
    let records = PendingRecords::default();
    records.register("ns", &tokens(64));
    let outcome = records.wait_for_path(
        "ns",
        &tokens(110),
        || 96,
        far(),
        |_| panic!("no tokens saved"),
        || false,
    );
    assert_eq!(outcome, None);
}

#[test]
fn nothing_pending_or_no_budget_does_not_wait() {
    let records = PendingRecords::default();
    assert!(
        records
            .wait_for_path("ns", &tokens(110), || 0, far(), |_| Some(LONG), || false)
            .is_none()
    );
    records.register("ns", &tokens(96));
    assert!(
        records
            .wait_for_path("ns", &tokens(110), || 0, far(), |_| None, || false)
            .is_none()
    );
    assert!(
        records
            .wait_for_path(
                "ns",
                &tokens(110),
                || 0,
                far(),
                |_| Some(Duration::ZERO),
                || false
            )
            .is_none()
    );
}

#[test]
fn a_cancelled_lookup_stops_waiting() {
    let records = PendingRecords::default();
    records.register("ns", &tokens(96));

    let outcome = records
        .wait_for_path("ns", &tokens(110), || 0, far(), |_| Some(LONG), || true)
        .expect("a longer record is pending");

    assert_eq!(outcome.end, PendingRecordWaitEnd::Cancelled);
    assert!(outcome.waited < LONG);
}

#[test]
fn settling_an_unknown_record_is_a_no_op() {
    let records = PendingRecords::default();
    let registration = records.register("ns", &tokens(96));
    assert!(records.settle(registration).is_some());
    assert_eq!(records.settle(registration), None);
}

#[test]
fn the_environment_overrides_the_configured_policy() {
    assert_eq!(
        resolve_pending_record_wait(Some(" Off "), PendingRecordWait::Bounded),
        PendingRecordWait::Off
    );
    assert_eq!(
        resolve_pending_record_wait(Some("bounded"), PendingRecordWait::Off),
        PendingRecordWait::Bounded
    );
    assert_eq!(
        resolve_pending_record_wait(Some("sometimes"), PendingRecordWait::Off),
        PendingRecordWait::Off
    );
    assert_eq!(
        resolve_pending_record_wait(None, PendingRecordWait::Bounded),
        PendingRecordWait::Bounded
    );
}
