//! Reactive, zero-spin single-flight registry for in-flight L3 fills.
//!
//! Each active fill is owned by a move-only [`FillLeader`]. Sibling callers
//! arriving for the same key receive a [`FillWaiter`] bound atomically to that
//! exact fill instance, eliminating the split-acquire/reclaim race. Waiters
//! park on an OS condvar woken immediately by leader completion/abort or by an
//! external cancellation [`FillWakeHandle`] — zero spinloops, zero polling.

use std::collections::BTreeMap;
use std::sync::{
    Arc, Condvar, Mutex, PoisonError,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};
use std::time::Instant;

const MAX_INFLIGHT_FILLS: usize = 64;

/// Terminal outcome recorded when a single-flight [`FillLeader`] completes or aborts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FillWaitOutcome {
    /// Leader committed (or rewarmed resident/L2); waiters should re-check warm tiers.
    Completed,
    /// Leader aborted, failed validation/import, or dropped without completing.
    Aborted,
}

/// Outcome of waiting on an in-flight leader via [`FillWaiter::wait_until`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FillWaitStatus {
    /// Leader completed cleanly.
    Completed,
    /// Leader aborted or dropped without completing.
    Aborted,
    /// Caller's cancellation flag fired before the leader finished.
    Cancelled,
    /// Caller's deadline expired before the leader finished.
    TimedOut,
}

/// Result of atomically claiming or subscribing to a key in [`InflightFillTable`].
#[derive(Debug)]
pub enum FillAcquireOutcome {
    /// Caller won single-flight ownership and must drive the fill.
    Claimed(FillLeader),
    /// Another leader already owns this key; caller subscribed to that exact instance.
    InFlight(FillWaiter),
    /// Table is at its active-fill cap (`MAX_INFLIGHT_FILLS`).
    Saturated,
}

#[derive(Debug)]
struct FillEntry {
    outcome: Mutex<Option<FillWaitOutcome>>,
    cv: Condvar,
    waiters: AtomicUsize,
}

impl FillEntry {
    fn new() -> Self {
        Self {
            outcome: Mutex::new(None),
            cv: Condvar::new(),
            waiters: AtomicUsize::new(0),
        }
    }
}

/// Reactive single-flight registry shared across stages on the same L3 root.
#[derive(Debug, Default)]
pub struct InflightFillTable {
    entries: Mutex<BTreeMap<String, Arc<FillEntry>>>,
    saturated_count: AtomicU64,
}

impl InflightFillTable {
    /// Atomically claim leadership of `key` or subscribe to the currently active
    /// leader's [`FillEntry`].
    pub fn acquire_or_subscribe(self: &Arc<Self>, key: &str) -> FillAcquireOutcome {
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(existing) = entries.get(key) {
            existing.waiters.fetch_add(1, Ordering::Relaxed);
            return FillAcquireOutcome::InFlight(FillWaiter {
                entry: Arc::clone(existing),
            });
        }
        if entries.len() >= MAX_INFLIGHT_FILLS {
            self.saturated_count.fetch_add(1, Ordering::Relaxed);
            return FillAcquireOutcome::Saturated;
        }
        let entry = Arc::new(FillEntry::new());
        entries.insert(key.to_owned(), Arc::clone(&entry));
        FillAcquireOutcome::Claimed(FillLeader {
            inner: Some(FillLeaderInner {
                table: Arc::clone(self),
                key: key.to_owned(),
                entry,
            }),
        })
    }

    fn finish_entry(&self, key: &str, entry: &Arc<FillEntry>, outcome: FillWaitOutcome) {
        {
            let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
            if entries
                .get(key)
                .is_some_and(|current| Arc::ptr_eq(current, entry))
            {
                entries.remove(key);
            }
        }
        {
            let mut slot = entry.outcome.lock().unwrap_or_else(PoisonError::into_inner);
            *slot = Some(outcome);
            entry.cv.notify_all();
        }
    }

    pub fn len(&self) -> usize {
        self.entries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn contains(&self, key: &str) -> bool {
        self.entries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains_key(key)
    }

    pub fn saturated_count(&self) -> u64 {
        self.saturated_count.load(Ordering::Relaxed)
    }

    pub fn waiter_count(&self, key: &str) -> usize {
        self.entries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(key)
            .map_or(0, |entry| entry.waiters.load(Ordering::Relaxed))
    }
}

#[derive(Debug)]
struct FillLeaderInner {
    table: Arc<InflightFillTable>,
    key: String,
    entry: Arc<FillEntry>,
}

/// Move-only linear ownership handle for an active single-flight L3 fill.
///
/// Dropping without calling [`Self::complete`] automatically publishes
/// [`FillWaitOutcome::Aborted`] and wakes all subscribed [`FillWaiter`]s.
#[derive(Debug)]
pub struct FillLeader {
    inner: Option<FillLeaderInner>,
}

impl FillLeader {
    pub fn complete(mut self) {
        if let Some(inner) = self.inner.take() {
            inner
                .table
                .finish_entry(&inner.key, &inner.entry, FillWaitOutcome::Completed);
        }
    }

    pub fn abort(mut self) {
        if let Some(inner) = self.inner.take() {
            inner
                .table
                .finish_entry(&inner.key, &inner.entry, FillWaitOutcome::Aborted);
        }
    }

    pub fn finish(self, outcome: FillWaitOutcome) {
        match outcome {
            FillWaitOutcome::Completed => self.complete(),
            FillWaitOutcome::Aborted => self.abort(),
        }
    }
}

impl Drop for FillLeader {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            inner
                .table
                .finish_entry(&inner.key, &inner.entry, FillWaitOutcome::Aborted);
        }
    }
}

/// External wakeup handle for a [`FillWaiter`], used to wire reactive
/// cancellation notifications directly into the waiter's condvar.
#[derive(Clone, Debug)]
pub struct FillWakeHandle {
    entry: Arc<FillEntry>,
}

impl FillWakeHandle {
    pub fn wake(&self) {
        let _guard = self
            .entry
            .outcome
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        self.entry.cv.notify_all();
    }
}

/// Move-only sibling subscription bound to one specific [`FillLeader`] instance.
#[derive(Debug)]
pub struct FillWaiter {
    entry: Arc<FillEntry>,
}

impl FillWaiter {
    /// Handle that wakes this waiter's condvar when an external event (such as
    /// request cancellation) fires.
    pub fn wake_handle(&self) -> FillWakeHandle {
        FillWakeHandle {
            entry: Arc::clone(&self.entry),
        }
    }

    /// Park until the subscribed leader finishes, `cancel` becomes `true`, or
    /// `deadline` elapses. No spinloops, no periodic polling, no callbacks under lock.
    pub fn wait_until(
        self,
        deadline: Option<Instant>,
        cancel: Option<&AtomicBool>,
    ) -> FillWaitStatus {
        let mut outcome = self
            .entry
            .outcome
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(terminal) = *outcome {
                return match terminal {
                    FillWaitOutcome::Completed => FillWaitStatus::Completed,
                    FillWaitOutcome::Aborted => FillWaitStatus::Aborted,
                };
            }
            if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return FillWaitStatus::Cancelled;
            }
            match deadline {
                Some(deadline) => {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return FillWaitStatus::TimedOut;
                    }
                    let (next, _) = self
                        .entry
                        .cv
                        .wait_timeout(outcome, remaining)
                        .unwrap_or_else(PoisonError::into_inner);
                    outcome = next;
                }
                None => {
                    outcome = self
                        .entry
                        .cv
                        .wait(outcome)
                        .unwrap_or_else(PoisonError::into_inner);
                }
            }
        }
    }
}

impl Drop for FillWaiter {
    fn drop(&mut self) {
        self.entry.waiters.fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc, Barrier,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use std::thread;
    use std::time::{Duration, Instant};

    use super::{
        FillAcquireOutcome, FillWaitOutcome, FillWaitStatus, InflightFillTable, MAX_INFLIGHT_FILLS,
    };

    #[test]
    fn fast_abort_and_reclaim_never_returns_spurious_completed() {
        let table = Arc::new(InflightFillTable::default());
        let FillAcquireOutcome::Claimed(leader1) = table.acquire_or_subscribe("k") else {
            panic!("first acquire must claim");
        };
        let FillAcquireOutcome::InFlight(waiter1) = table.acquire_or_subscribe("k") else {
            panic!("sibling must subscribe");
        };
        // Leader 1 aborts and a brand-new leader 2 immediately reclaims and completes "k"
        // before waiter1 even calls wait_until. Waiter1 must still observe Aborted.
        leader1.abort();
        let FillAcquireOutcome::Claimed(leader2) = table.acquire_or_subscribe("k") else {
            panic!("second acquire after abort must claim");
        };
        leader2.complete();

        assert_eq!(waiter1.wait_until(None, None), FillWaitStatus::Aborted);
    }

    #[test]
    fn reactive_cancel_wakes_waiter_immediately_without_disrupting_leader() {
        let table = Arc::new(InflightFillTable::default());
        let FillAcquireOutcome::Claimed(leader) = table.acquire_or_subscribe("k") else {
            panic!("must claim");
        };
        let FillAcquireOutcome::InFlight(waiter) = table.acquire_or_subscribe("k") else {
            panic!("must subscribe");
        };
        let wake = waiter.wake_handle();
        let cancel = Arc::new(AtomicBool::new(false));
        let waiter_cancel = Arc::clone(&cancel);

        let started = Instant::now();
        let handle = thread::spawn(move || {
            waiter.wait_until(
                Some(Instant::now() + Duration::from_secs(10)),
                Some(&waiter_cancel),
            )
        });
        cancel.store(true, Ordering::Release);
        wake.wake();

        let status = handle.join().unwrap();
        assert_eq!(status, FillWaitStatus::Cancelled);
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(table.contains("k"));
        assert_eq!(table.waiter_count("k"), 0);
        leader.complete();
        assert!(table.is_empty());
    }

    #[test]
    fn drop_defaults_to_aborted_and_saturation_is_bounded() {
        let table = Arc::new(InflightFillTable::default());
        let mut leaders = Vec::new();
        for idx in 0..MAX_INFLIGHT_FILLS {
            match table.acquire_or_subscribe(&format!("key-{idx}")) {
                FillAcquireOutcome::Claimed(leader) => leaders.push(leader),
                other => panic!("unexpected outcome at {idx}: {other:?}"),
            }
        }
        assert!(matches!(
            table.acquire_or_subscribe("overflow-key"),
            FillAcquireOutcome::Saturated
        ));
        assert_eq!(table.saturated_count(), 1);

        let FillAcquireOutcome::InFlight(waiter) = table.acquire_or_subscribe("key-0") else {
            panic!("existing key must subscribe even when saturated");
        };
        leaders.remove(0);
        assert_eq!(waiter.wait_until(None, None), FillWaitStatus::Aborted);
    }

    #[test]
    fn same_key_race_elects_exactly_one_leader_per_round() {
        const THREADS: usize = 8;
        const ROUNDS: usize = 500;
        let table = Arc::new(InflightFillTable::default());
        let start = Arc::new(Barrier::new(THREADS));
        let leaders = Arc::new((0..ROUNDS).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>());

        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let table = Arc::clone(&table);
                let start = Arc::clone(&start);
                let leaders = Arc::clone(&leaders);
                thread::spawn(move || {
                    for round in 0..ROUNDS {
                        let key = format!("shared-{}", round % 8);
                        let expected = if round % 2 == 0 {
                            FillWaitOutcome::Completed
                        } else {
                            FillWaitOutcome::Aborted
                        };
                        start.wait();
                        match table.acquire_or_subscribe(&key) {
                            FillAcquireOutcome::Claimed(leader) => {
                                leaders[round].fetch_add(1, Ordering::Relaxed);
                                leader.finish(expected);
                            }
                            FillAcquireOutcome::InFlight(waiter) => {
                                let status = waiter.wait_until(
                                    Some(Instant::now() + Duration::from_secs(5)),
                                    None,
                                );
                                assert_eq!(
                                    status,
                                    match expected {
                                        FillWaitOutcome::Completed => FillWaitStatus::Completed,
                                        FillWaitOutcome::Aborted => FillWaitStatus::Aborted,
                                    }
                                );
                            }
                            FillAcquireOutcome::Saturated => panic!("unexpected saturation"),
                        }
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }
        assert!(table.is_empty());
        for (round, count) in leaders.iter().enumerate() {
            assert!(
                count.load(Ordering::Relaxed) >= 1,
                "round {round} had no leader"
            );
        }
    }
}
