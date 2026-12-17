//! Bounded flush of the hottest resident prefixes to the durable tier when
//! the stage stops serving. Shutdown is the last chance to keep a prefix, so
//! the entries that cost the most to recompute go first and the flush stops
//! at its byte budget or its deadline, whichever comes first.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use super::work::PrefixCapture;
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FlushLimits {
    pub(crate) budget_bytes: u64,
    pub(crate) timeout: Duration,
}

impl FlushLimits {
    /// The flush's budget and deadline from the cache's persistence policy;
    /// `None` while the policy's shutdown flush is off.
    pub(crate) fn resolve(cache: &skippy_protocol::StageKvCacheConfig) -> Option<Self> {
        match cache
            .persistence
            .map_or(skippy_protocol::ShutdownFlushPolicy::default(), |policy| {
                policy.shutdown_flush
            }) {
            skippy_protocol::ShutdownFlushPolicy::Disabled => None,
            skippy_protocol::ShutdownFlushPolicy::Bounded {
                budget_bytes,
                timeout_ms,
            } => Some(Self {
                budget_bytes: budget_bytes.get(),
                timeout: Duration::from_millis(timeout_ms.get()),
            }),
        }
    }
}

/// One resident entry the flush may offer, copied out of the radix so the
/// capture loop never holds the radix lock. `export_bytes` is the payload
/// size the capture will allocate, measured before planning so the budget
/// charges what the export actually copies rather than resident metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FlushCandidate {
    pub(crate) namespace: String,
    pub(crate) tokens: Vec<i32>,
    pub(crate) token_count: u64,
    pub(crate) export_bytes: u64,
    pub(crate) recompute_cost: u64,
    pub(crate) last_used: u64,
}

impl FlushCandidate {
    fn new(entry: &skippy_cache::RadixEvictionCandidate<RadixResidentEntry>) -> Self {
        Self {
            namespace: entry.namespace.clone(),
            tokens: entry.tokens.clone(),
            token_count: entry.value.token_count,
            export_bytes: 0,
            recompute_cost: entry.value.recompute_cost,
            last_used: entry.last_used,
        }
    }

    fn with_export_bytes(mut self, export_bytes: u64) -> Self {
        self.export_bytes = export_bytes;
        self
    }
}

/// The entries a flush offers, in capture order, and why it left the rest.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct ShutdownFlushPlan {
    pub(crate) captures: Vec<FlushCandidate>,
    pub(crate) skipped_min_tokens: usize,
    pub(crate) skipped_durable: usize,
    pub(crate) skipped_budget: usize,
}

/// Order resident entries for a shutdown flush.
///
/// Entries are ordered by recompute cost, then token count, then recency,
/// so the most expensive prefix to recreate is offered first. An entry is
/// skipped when it is shorter than `min_tokens`, already durable
/// (`durable_len` returns a recorded length covering it), or does not fit
/// in `budget_bytes`; a smaller entry behind an oversize one still may.
pub(crate) fn plan_shutdown_flush(
    candidates: Vec<FlushCandidate>,
    durable_len: impl Fn(&FlushCandidate) -> Option<u64>,
    min_tokens: u64,
    budget_bytes: u64,
) -> ShutdownFlushPlan {
    let mut ordered = candidates;
    ordered.sort_by(|a, b| {
        b.recompute_cost
            .cmp(&a.recompute_cost)
            .then_with(|| b.token_count.cmp(&a.token_count))
            .then_with(|| b.last_used.cmp(&a.last_used))
            .then_with(|| a.namespace.cmp(&b.namespace))
            .then_with(|| a.tokens.cmp(&b.tokens))
    });
    let mut plan = ShutdownFlushPlan::default();
    let mut offered_bytes = 0u64;
    let mut seen = BTreeSet::new();
    for candidate in ordered {
        if !seen.insert((candidate.namespace.clone(), candidate.tokens.clone())) {
            continue;
        }
        if candidate.token_count < min_tokens {
            plan.skipped_min_tokens += 1;
        } else if durable_len(&candidate).is_some_and(|len| len >= candidate.token_count) {
            plan.skipped_durable += 1;
        } else if offered_bytes.saturating_add(candidate.export_bytes) > budget_bytes {
            plan.skipped_budget += 1;
        } else {
            offered_bytes += candidate.export_bytes;
            plan.captures.push(candidate);
        }
    }
    plan
}

/// How a flush ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShutdownFlushOutcome {
    /// The stage keeps no resident prefixes, has no durable tier or writer,
    /// or the flush is off; nothing was offered.
    Disabled,
    /// The deadline arrived with entries still to offer.
    TimedOut,
    /// Every planned entry was offered.
    Complete,
}

/// Counters for one flush. `bytes` sums the measured export bytes of the
/// entries offered; the durable writer completes them after the capture phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShutdownFlushSummary {
    pub(crate) outcome: ShutdownFlushOutcome,
    pub(crate) captured: usize,
    pub(crate) skipped_durable: usize,
    pub(crate) skipped_min_tokens: usize,
    pub(crate) skipped_budget: usize,
    pub(crate) failed: usize,
    pub(crate) bytes: u64,
    pub(crate) elapsed_ms: u64,
}

impl ShutdownFlushSummary {
    fn disabled() -> Self {
        Self {
            outcome: ShutdownFlushOutcome::Disabled,
            captured: 0,
            skipped_durable: 0,
            skipped_min_tokens: 0,
            skipped_budget: 0,
            failed: 0,
            bytes: 0,
            elapsed_ms: 0,
        }
    }
}

const IDLE_SESSION: &str = "native-prefix-durable-capture";

/// A shutdown flush in progress on the scheduler thread. The plan is made
/// under one short hold of the runtime lock; each capture then advances one
/// step per hold, so the lock is never kept across the durable tier's reads
/// or across the pause before a refused step is tried again.
pub(crate) struct ShutdownFlush {
    kv: Arc<KvStageIntegration>,
    started: Instant,
    deadline: Instant,
    expects_native_kv: bool,
    /// The resident entries measured under the lock, not yet ordered.
    measured: Vec<FlushCandidate>,
    /// The planned entries still to capture, first to capture first.
    pending: VecDeque<FlushCandidate>,
    /// The entry being captured and where its capture stands.
    current: Option<(FlushCandidate, Option<PrefixCapture>)>,
    /// A capture that ended without reaching the writer, to classify once
    /// the runtime lock is released: that asks the durable tier.
    stopped: Option<FlushCandidate>,
    summary: ShutdownFlushSummary,
}

impl ShutdownFlush {
    /// Plan the flush while the runtime lock is held: drop the captures
    /// already queued, which would redo a copy this flush makes itself, and
    /// copy the resident entries out of the radix. Nothing here reads disk.
    pub(crate) fn plan(
        kv: Arc<KvStageIntegration>,
        runtime: &mut RuntimeState,
        started: Instant,
        deadline: Instant,
    ) -> Self {
        runtime.cancel_prefix_captures();
        let expects_native_kv = kv
            .loaded_memory_cache
            .is_some_and(|capabilities| capabilities.resident_attention);
        let mut flush = Self {
            kv,
            started,
            deadline,
            expects_native_kv,
            measured: Vec::new(),
            pending: VecDeque::new(),
            current: None,
            stopped: None,
            summary: ShutdownFlushSummary {
                outcome: ShutdownFlushOutcome::Complete,
                captured: 0,
                skipped_durable: 0,
                skipped_min_tokens: 0,
                skipped_budget: 0,
                failed: 0,
                bytes: 0,
                elapsed_ms: 0,
            },
        };
        if !flush.kv.records_resident_prefixes()
            || flush.kv.l3.is_none()
            || flush.kv.durable_sender().is_none()
        {
            flush.summary = ShutdownFlushSummary::disabled();
            return flush;
        }
        flush.measured = flush.measure(runtime);
        flush
    }

    /// Export bytes each resident entry's capture would allocate, measured
    /// from the state selection the capture path uses. Runs under the lock
    /// and reads nothing from disk; an entry that cannot be measured is
    /// counted as failed.
    fn measure(&mut self, runtime: &mut RuntimeState) -> Vec<FlushCandidate> {
        let radix_candidates = self
            .kv
            .radix
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .resident_eviction_candidates();
        let active = runtime.active_session_id();
        let session = match active.clone() {
            Some(session) => session,
            None => match runtime.ensure_session_active(IDLE_SESSION) {
                Ok(()) => IDLE_SESSION.to_owned(),
                Err(error) => {
                    tracing::debug!(%error, "shutdown prefix flush could not acquire idle lane");
                    self.summary.failed = radix_candidates.len();
                    return Vec::new();
                }
            },
        };
        let mut candidates = Vec::with_capacity(radix_candidates.len());
        for entry in radix_candidates {
            let candidate = FlushCandidate::new(&entry);
            match self
                .kv
                .shutdown_export_bytes(runtime, &session, entry.value.seq_id, &candidate)
            {
                Ok(Some(export_bytes)) => {
                    candidates.push(candidate.with_export_bytes(export_bytes));
                }
                Ok(None) => {
                    tracing::debug!(
                        namespace = %candidate.namespace,
                        "shutdown flush skipped a resident prefix with no exportable state"
                    );
                    self.summary.failed += 1;
                }
                Err(error) => {
                    tracing::debug!(%error, "shutdown flush could not measure a resident prefix");
                    self.summary.failed += 1;
                }
            }
        }
        if active.is_none()
            && let Err(error) = runtime.drop_session_timed(&session)
        {
            tracing::debug!(%error, "shutdown prefix flush could not release idle lane");
        }
        candidates
    }

    /// Order the measured entries and drop the ones the flush will not
    /// offer. Asks the durable tier which entries a record already covers,
    /// so it runs once the runtime lock is released.
    pub(crate) fn rank(&mut self) {
        if self.summary.outcome == ShutdownFlushOutcome::Disabled {
            return;
        }
        let expects_native_kv = self.expects_native_kv;
        let plan = plan_shutdown_flush(
            std::mem::take(&mut self.measured),
            |candidate| self.kv.durable_prefix_len(candidate, expects_native_kv),
            self.kv.checkpoint_policy.min_tokens,
            self.kv
                .shutdown_flush_limits
                .map_or(0, |limits| limits.budget_bytes),
        );
        self.summary.skipped_durable = plan.skipped_durable;
        self.summary.skipped_min_tokens = plan.skipped_min_tokens;
        self.summary.skipped_budget = plan.skipped_budget;
        self.pending = plan.captures.into();
    }

    /// Whether nothing is left to capture.
    pub(crate) fn finished(&self) -> bool {
        self.pending.is_empty() && self.current.is_none()
    }

    /// Advance the capture in progress by one step under the runtime lock:
    /// at most one bounded copy, one ancestor-probe check, or one attempt to
    /// hand a finished copy to the writer. Returns whether the step copied
    /// or concluded something; a step that only laid the capture out or found
    /// the writer's queue full returns false, and the caller waits before
    /// the next one rather than spinning on the lock.
    pub(crate) fn step(&mut self, runtime: &mut RuntimeState) -> bool {
        if self.current.is_none() {
            let Some(candidate) = self.pending.pop_front() else {
                return false;
            };
            self.current = Some((candidate, None));
        }
        let Some((candidate, mut capture)) = self.current.take() else {
            unreachable!("the capture in progress was just installed");
        };
        let active = runtime.active_session_id();
        let session = match active.clone() {
            Some(session) => session,
            None => match runtime.ensure_session_active(IDLE_SESSION) {
                Ok(()) => IDLE_SESSION.to_owned(),
                Err(error) => {
                    tracing::debug!(%error, "shutdown prefix flush could not acquire idle lane");
                    self.summary.failed += 1;
                    return true;
                }
            },
        };
        let step = self.kv.advance_prefix_capture(
            runtime,
            &session,
            &candidate.namespace,
            &candidate.tokens,
            &mut capture,
            Some(self.deadline),
        );
        if active.is_none()
            && let Err(error) = runtime.drop_session_timed(&session)
        {
            tracing::debug!(%error, "shutdown prefix flush could not release idle lane");
        }
        match step {
            Ok(std::ops::ControlFlow::Continue(progress)) => {
                self.current = Some((candidate, capture));
                progress.copied > 0
            }
            Ok(std::ops::ControlFlow::Break(true)) => {
                self.summary.captured += 1;
                self.summary.bytes += candidate.export_bytes;
                true
            }
            Ok(std::ops::ControlFlow::Break(false)) => {
                // Whether a record covers it is the durable tier's answer, not
                // this lock's.
                self.stopped = Some(candidate);
                true
            }
            Err(error) => {
                tracing::debug!(%error, "shutdown prefix capture abandoned");
                self.summary.failed += 1;
                true
            }
        }
    }

    /// Account for a capture that ended without reaching the writer. Asks
    /// the durable tier; run it without the runtime lock.
    pub(crate) fn resolve_stopped(&mut self) {
        let Some(candidate) = self.stopped.take() else {
            return;
        };
        if self
            .kv
            .durable_covering_len(
                &candidate.namespace,
                &candidate.tokens,
                self.expects_native_kv,
            )
            .is_some_and(|len| len >= candidate.token_count)
        {
            self.summary.skipped_durable += 1;
        } else if Instant::now() >= self.deadline {
            self.summary.outcome = ShutdownFlushOutcome::TimedOut;
        } else {
            self.summary.failed += 1;
        }
    }

    /// The flush's deadline arrived: nothing still pending is offered.
    pub(crate) fn time_out(&mut self) {
        if !self.finished() {
            self.summary.outcome = ShutdownFlushOutcome::TimedOut;
        }
    }

    /// Report the flush through the lifecycle observer and the log.
    pub(crate) fn finish(mut self) -> ShutdownFlushSummary {
        self.summary.elapsed_ms =
            u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.kv
            .notify_kv_lifecycle(KvLifecycleEvent::ShutdownFlush {
                captured: self.summary.captured,
                skipped_durable: self.summary.skipped_durable,
                skipped_min_tokens: self.summary.skipped_min_tokens,
                skipped_budget: self.summary.skipped_budget,
                failed: self.summary.failed,
                bytes: self.summary.bytes,
                elapsed_ms: self.summary.elapsed_ms,
            });
        tracing::info!(
            captured = self.summary.captured,
            skipped_durable = self.summary.skipped_durable,
            skipped_min_tokens = self.summary.skipped_min_tokens,
            skipped_budget = self.summary.skipped_budget,
            failed = self.summary.failed,
            bytes = self.summary.bytes,
            elapsed_ms = self.summary.elapsed_ms,
            outcome = ?self.summary.outcome,
            "resident prefix shutdown flush"
        );
        self.summary
    }
}

impl KvStageIntegration {
    /// Export bytes one planned capture will allocate, measured from the
    /// same state selection the capture path uses: the native record's
    /// attention page plus recurrent checkpoint, or the full-state export.
    fn shutdown_export_bytes(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        sequence: i32,
        candidate: &FlushCandidate,
    ) -> Result<Option<u64>> {
        if self.durable_payload == Some(StagePrefixCachePayload::FullState) {
            return runtime.resident_full_state_export_bytes(sequence, &candidate.tokens);
        }
        let Some(capabilities) = self.loaded_memory_cache else {
            return Ok(None);
        };
        let attention_bytes = if capabilities.resident_attention {
            runtime
                .resident_kv_page_desc(session, sequence, 0..candidate.token_count)?
                .payload_bytes
        } else {
            0
        };
        let recurrent_bytes = if capabilities.resident_checkpoint {
            u64::try_from(runtime.resident_recurrent_state_bytes(session, sequence)?)?
        } else {
            0
        };
        let bytes = attention_bytes.checked_add(recurrent_bytes);
        Ok(bytes.filter(|bytes| *bytes > 0 && *bytes <= super::work::MAX_CAPTURE_BYTES))
    }

    /// The recorded length of the longest durable record covering this
    /// prefix, verified against the L3 index.
    fn durable_prefix_len(
        &self,
        candidate: &FlushCandidate,
        expects_native_kv: bool,
    ) -> Option<u64> {
        self.durable_covering_len(&candidate.namespace, &candidate.tokens, expects_native_kv)
            .filter(|len| *len >= candidate.token_count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy_protocol::{StageKvCacheConfig, StageKvCacheMode, StageKvRetention};

    fn candidate(
        namespace: &str,
        tokens: &[i32],
        bytes: u64,
        cost: u64,
        last_used: u64,
    ) -> FlushCandidate {
        FlushCandidate {
            namespace: namespace.to_owned(),
            tokens: tokens.to_vec(),
            token_count: tokens.len() as u64,
            export_bytes: bytes,
            recompute_cost: cost,
            last_used,
        }
    }

    fn offered(plan: &ShutdownFlushPlan) -> Vec<Vec<i32>> {
        plan.captures
            .iter()
            .map(|entry| entry.tokens.clone())
            .collect()
    }

    #[test]
    fn shutdown_flush_offers_the_costliest_prefix_first() {
        let plan = plan_shutdown_flush(
            vec![
                candidate("m", &[1, 1], 10, 5, 9),
                candidate("m", &[2, 2], 10, 5, 3),
                candidate("m", &[3, 3], 10, 5, 3),
                candidate("m", &[4], 10, 5, 1),
                candidate("m", &[5], 10, 2, 9),
            ],
            |_| None,
            1,
            u64::MAX,
        );
        // Equal cost and length order by recency, then by tokens.
        assert_eq!(
            offered(&plan),
            [vec![1, 1], vec![2, 2], vec![3, 3], vec![4], vec![5]]
        );
        assert_eq!(
            (
                plan.skipped_min_tokens,
                plan.skipped_durable,
                plan.skipped_budget
            ),
            (0, 0, 0)
        );
    }

    #[test]
    fn shutdown_flush_keeps_one_entry_per_prefix() {
        let plan = plan_shutdown_flush(
            vec![
                candidate("m", &[1], 10, 5, 1),
                candidate("m", &[1], 10, 5, 1),
            ],
            |_| None,
            1,
            u64::MAX,
        );
        assert_eq!(offered(&plan), [vec![1]]);
    }

    #[test]
    fn shutdown_flush_skips_short_and_durable_entries_before_the_budget() {
        let plan = plan_shutdown_flush(
            vec![
                candidate("m", &[1, 1], 100, 9, 1),
                candidate("m", &[2, 2, 2], 30, 8, 1),
                candidate("m", &[3], 10, 7, 1),
                candidate("m", &[4, 4], 30, 6, 1),
                candidate("m", &[5, 5, 5], 30, 5, 1),
            ],
            |entry| (entry.tokens == [2, 2, 2]).then_some(3),
            2,
            60,
        );
        // [1 1] exceeds the budget on its own; [2 2 2] is already durable;
        // [3] is too short; the smaller entries behind the oversize one fit.
        assert_eq!(offered(&plan), [vec![4, 4], vec![5, 5, 5]]);
        assert_eq!(plan.skipped_min_tokens, 1);
        assert_eq!(plan.skipped_durable, 1);
        assert_eq!(plan.skipped_budget, 1);
    }

    #[test]
    fn a_durable_ancestor_shorter_than_the_entry_does_not_cover_it() {
        let plan = plan_shutdown_flush(
            vec![candidate("m", &[1, 2, 3], 10, 1, 1)],
            |entry| Some(entry.token_count - 1),
            1,
            u64::MAX,
        );
        assert_eq!(offered(&plan), [vec![1, 2, 3]]);
        assert_eq!(plan.skipped_durable, 0);
    }

    fn cache_with(policy: skippy_protocol::CachePersistencePolicy) -> StageKvCacheConfig {
        StageKvCacheConfig {
            mode: StageKvCacheMode::LookupRecord,
            max_entries: 0,
            max_bytes: 0,
            l2_max_bytes: 0,
            l1_checkpoint_max_bytes: None,
            exact_max_bytes: None,
            codec: Default::default(),
            min_tokens: 1,
            shared_prefix_stride_tokens: 1,
            shared_prefix_record_limit: 1,
            prefill_admission: Default::default(),
            retention: StageKvRetention::default(),
            persistence: Some(policy),
        }
    }

    #[test]
    fn flush_limits_follow_the_persistence_policy() {
        use skippy_protocol::{CachePersistencePolicy, ShutdownFlushPolicy};
        // Without a policy the flush is off: the protocol default is the
        // operator's, and the serving defaults turn it on with the disk tier.
        let mut cache = cache_with(CachePersistencePolicy::default());
        cache.persistence = None;
        assert_eq!(FlushLimits::resolve(&cache), None);
        assert_eq!(
            FlushLimits::resolve(&cache_with(CachePersistencePolicy::default())),
            None,
            "the policy's own default leaves the flush off"
        );
        let bounded = cache_with(CachePersistencePolicy {
            shutdown_flush: ShutdownFlushPolicy::Bounded {
                budget_bytes: NonZeroU64::new(1 << 30).unwrap(),
                timeout_ms: NonZeroU64::new(5_000).unwrap(),
            },
            ..CachePersistencePolicy::default()
        });
        assert_eq!(
            FlushLimits::resolve(&bounded),
            Some(FlushLimits {
                budget_bytes: 1 << 30,
                timeout: Duration::from_millis(5_000),
            })
        );
        let small = cache_with(CachePersistencePolicy {
            shutdown_flush: ShutdownFlushPolicy::Bounded {
                budget_bytes: NonZeroU64::new(64).unwrap(),
                timeout_ms: NonZeroU64::new(250).unwrap(),
            },
            ..CachePersistencePolicy::default()
        });
        assert_eq!(
            FlushLimits::resolve(&small),
            Some(FlushLimits {
                budget_bytes: 64,
                timeout: Duration::from_millis(250),
            })
        );
    }
}
