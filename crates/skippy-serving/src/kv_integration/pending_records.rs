//! Exact-state records between capture and L1 publication.
//!
//! A captured recurrent or full state reaches the radix only after the record
//! worker has stored it, which takes seconds for a payload of hundreds of
//! MiB. A request that arrives in that window, such as the next call of an
//! agent's tool loop right after the previous response, would otherwise
//! restore a shorter checkpoint and prefill the difference again. Records are
//! registered here when they are queued and settled when the worker finishes
//! with them, published or not, so such a lookup can wait for the record on
//! its own token path instead.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use skippy_protocol::PendingRecordWait;

use super::{KvStageIntegration, PrefillKvIdentity};
use crate::telemetry::log_events::{self, KvPendingRecordWait, KvRecordSettled};

/// Environment override for `kv_cache.pending_record_wait`.
pub const PENDING_RECORD_WAIT_ENV: &str = "SKIPPY_KV_PENDING_RECORD_WAIT";

/// The longest a waiting lookup sleeps before it checks its cancellation.
const WAIT_SLICE: Duration = Duration::from_millis(50);

/// The configured policy, unless the environment names a valid one.
pub(crate) fn resolve_pending_record_wait(
    env_value: Option<&str>,
    configured: PendingRecordWait,
) -> PendingRecordWait {
    env_value
        .and_then(|value| {
            serde_json::from_value(serde_json::Value::String(value.trim().to_ascii_lowercase()))
                .ok()
        })
        .unwrap_or(configured)
}

/// The stage's pending-record wait: the `SKIPPY_KV_PENDING_RECORD_WAIT`
/// override, else the configured one.
pub(crate) fn stage_pending_record_wait(configured: PendingRecordWait) -> PendingRecordWait {
    resolve_pending_record_wait(
        std::env::var(PENDING_RECORD_WAIT_ENV).ok().as_deref(),
        configured,
    )
}

/// A rewarm and a capture can share a page while publishing different prefixes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Registration(u64);

#[derive(Debug)]
struct PendingRecord {
    registration: Registration,
    namespace: String,
    token_ids: Vec<i32>,
    queued_at: Instant,
}

/// Records queued for the worker and not yet settled.
#[derive(Debug, Default)]
pub(crate) struct PendingRecords {
    next: AtomicU64,
    records: Mutex<Vec<PendingRecord>>,
    settled: Condvar,
}

/// How a wait for a pending record ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PendingRecordWaitEnd {
    /// The selected record settled before the wait's deadline, published or
    /// dropped.
    Settled,
    /// The deadline passed while the selected record was still pending.
    TimedOut,
    /// The request was cancelled during the wait.
    Cancelled,
}

impl PendingRecordWaitEnd {
    /// The `skippy.kv.result` value a wait's telemetry reports.
    pub(crate) fn result(self) -> &'static str {
        match self {
            Self::Settled => "settled",
            Self::TimedOut => "timed_out",
            Self::Cancelled => "cancelled",
        }
    }
}

/// What a lookup waited for, for its telemetry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PendingRecordWaitOutcome {
    /// Token length of the pending record the wait was for when the wait
    /// began.
    pub(crate) pending_tokens: usize,
    pub(crate) published_tokens: usize,
    pub(crate) waited: Duration,
    /// How the wait ended.
    pub(crate) end: PendingRecordWaitEnd,
}

impl PendingRecords {
    /// Register a record before it is handed to the worker, so the worker
    /// cannot settle it first.
    pub(super) fn register(&self, namespace: &str, token_ids: &[i32]) -> Registration {
        let registration = Registration(self.next.fetch_add(1, Ordering::Relaxed));
        self.lock().push(PendingRecord {
            registration,
            namespace: namespace.to_string(),
            token_ids: token_ids.to_vec(),
            queued_at: Instant::now(),
        });
        registration
    }

    /// Settle the record for this registration, published or dropped, and wake every
    /// waiting lookup. Returns how long it was pending.
    pub(super) fn settle(&self, registration: Registration) -> Option<Duration> {
        let queued_at = {
            let mut records = self.lock();
            let index = records
                .iter()
                .position(|record| record.registration == registration)?;
            records.swap_remove(index).queued_at
        };
        self.settled.notify_all();
        Some(queued_at.elapsed())
    }

    /// Settle the record for this registration once the worker is done with it, and
    /// report how long it waited to be `published` or dropped.
    pub(super) fn settle_record(&self, registration: Registration, tokens: usize, published: bool) {
        if let Some(pending) = self.settle(registration) {
            log_events::record(&KvRecordSettled {
                tokens: u64::try_from(tokens).unwrap_or(u64::MAX),
                pending_ms: pending.as_secs_f64() * 1_000.0,
                published,
            });
        }
    }

    /// The longest pending record whose tokens are a prefix of `tokens` and
    /// longer than `published_tokens`.
    #[cfg(test)]
    pub(crate) fn longest_on_path(
        &self,
        namespace: &str,
        tokens: &[i32],
        published_tokens: usize,
    ) -> Option<usize> {
        longest_on_path(&self.lock(), namespace, tokens, published_tokens).map(|(_, tokens)| tokens)
    }

    /// Wait for the longest pending record on `tokens`' path that is longer
    /// than `published_tokens` to settle, for at most `budget(saved_tokens)`,
    /// where `saved_tokens` is what that record would save, and never past
    /// the absolute `deadline`. Returns `None` without waiting when there is
    /// nothing to wait for, no budget, or `deadline` has already passed once
    /// the record is selected, so time spent reaching the wait, such as lock
    /// contention, comes out of the wait. The selected record's settlement,
    /// published or dropped, ends the wait; another record's does not.
    /// `cancelled` is checked between slices.
    pub(crate) fn wait_for_path(
        &self,
        namespace: &str,
        tokens: &[i32],
        published: impl FnOnce() -> usize,
        deadline: Instant,
        budget: impl FnOnce(usize) -> Option<Duration>,
        cancelled: impl Fn() -> bool,
    ) -> Option<PendingRecordWaitOutcome> {
        let started = Instant::now();
        let (selected_registration, selected_tokens) =
            longest_on_path(&self.lock(), namespace, tokens, 0)?;
        // A longer record may have published before selection. Read the radix
        // after selecting and release it before taking the pending lock again.
        let published_tokens = published();
        let saved = selected_tokens.checked_sub(published_tokens)?;
        if saved == 0 {
            return None;
        }
        let mut records = self.lock();
        let budget = budget(saved).filter(|budget| !budget.is_zero())?;
        let now = Instant::now();
        let deadline = now
            .checked_add(budget)
            .map_or(deadline, |budgeted| budgeted.min(deadline));
        if now >= deadline {
            return None;
        }
        let end = loop {
            if !records
                .iter()
                .any(|record| record.registration == selected_registration)
            {
                break PendingRecordWaitEnd::Settled;
            }
            let now = Instant::now();
            if now >= deadline {
                break PendingRecordWaitEnd::TimedOut;
            }
            if cancelled() {
                break PendingRecordWaitEnd::Cancelled;
            }
            let slice = (deadline - now).min(WAIT_SLICE);
            records = self
                .settled
                .wait_timeout(records, slice)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        };
        Some(PendingRecordWaitOutcome {
            pending_tokens: selected_tokens,
            published_tokens,
            waited: started.elapsed(),
            end,
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<PendingRecord>> {
        self.records.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl KvStageIntegration {
    /// Before a lookup: wait for a captured exact-state record on
    /// `identity`'s token path that is longer than the longest published one,
    /// for at most `budget(saved_tokens)` and never past the absolute
    /// `deadline`, which also covers the radix lookup before the wait. The
    /// record worker publishes such a record seconds after its capture;
    /// restoring it then beats prefilling the tokens it covers. Returns what
    /// was waited for, if anything.
    pub(crate) fn wait_for_pending_exact_record(
        &self,
        identity: &PrefillKvIdentity,
        deadline: Instant,
        budget: impl FnOnce(usize) -> Option<Duration>,
        cancelled: impl Fn() -> bool,
    ) -> Option<PendingRecordWaitOutcome> {
        if self.pending_record_wait == PendingRecordWait::Off
            || !self.should_lookup()
            || self.exact_state_payload().is_none()
        {
            return None;
        }
        let outcome = self.pending_records.wait_for_path(
            &identity.namespace,
            &identity.token_ids,
            || {
                self.radix
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .peek_recurrent(&identity.namespace, &identity.token_ids)
                    .map_or(0, |hit| hit.matched_tokens)
            },
            deadline,
            budget,
            cancelled,
        )?;
        log_events::record(&KvPendingRecordWait {
            published_tokens: u64::try_from(outcome.published_tokens).unwrap_or(u64::MAX),
            pending_tokens: u64::try_from(outcome.pending_tokens).unwrap_or(u64::MAX),
            waited_ms: outcome.waited.as_secs_f64() * 1_000.0,
            result: outcome.end.result(),
        });
        Some(outcome)
    }
}

/// The longest pending record whose tokens are a prefix of `tokens` and
/// longer than `published_tokens`.
fn longest_on_path(
    records: &[PendingRecord],
    namespace: &str,
    tokens: &[i32],
    published_tokens: usize,
) -> Option<(Registration, usize)> {
    records
        .iter()
        .filter(|record| {
            record.namespace == namespace
                && record.token_ids.len() > published_tokens
                && tokens.starts_with(&record.token_ids)
        })
        .max_by_key(|record| record.token_ids.len())
        .map(|record| (record.registration, record.token_ids.len()))
}

#[cfg(test)]
#[path = "pending_records/tests.rs"]
mod tests;
