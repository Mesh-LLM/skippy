//! Bounded flush of the hottest resident prefixes to the durable tier when
//! the stage stops serving. Shutdown is the last chance to keep a prefix, so
//! the entries that cost the most to recompute go first and the flush stops
//! at its byte budget or its deadline, whichever comes first.

use std::time::{Duration, Instant};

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

/// What became of one offered entry.
enum ShutdownCapture {
    /// The copy reached the durable writer's queue.
    Queued(u64),
    /// A record already covers the prefix.
    AlreadyDurable,
    /// The prefix was not offered to the writer.
    Failed,
    /// The capture deadline arrived before the copy was offered.
    TimedOut,
}

impl KvStageIntegration {
    /// Offer the hottest resident prefixes to the durable writer before the
    /// stage stops. Runs on the thread that owns `runtime`; the durable
    /// writer drains what was queued when the stage's record worker drops.
    pub(crate) fn flush_resident_prefixes(
        &self,
        runtime: &mut RuntimeState,
        limits: FlushLimits,
    ) -> ShutdownFlushSummary {
        if !self.records_resident_prefixes() || self.l3.is_none() || self.durable_sender().is_none()
        {
            return ShutdownFlushSummary::disabled();
        }
        let started = Instant::now();
        let deadline = started + limits.timeout;
        let expects_native_kv = self
            .loaded_memory_cache
            .is_some_and(|capabilities| capabilities.resident_attention);
        let radix_candidates = self
            .radix
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .resident_eviction_candidates();
        let candidate_count = radix_candidates.len();
        const IDLE_SESSION: &str = "native-prefix-durable-capture";
        let active = runtime.active_session_id();
        let created_idle = active.is_none();
        let session = match active {
            Some(session) => session,
            None => match runtime.ensure_session_active(IDLE_SESSION) {
                Ok(()) => IDLE_SESSION.to_owned(),
                Err(error) => {
                    tracing::debug!(%error, "shutdown prefix flush could not acquire idle lane");
                    let summary = ShutdownFlushSummary {
                        outcome: ShutdownFlushOutcome::Complete,
                        captured: 0,
                        skipped_durable: 0,
                        skipped_min_tokens: 0,
                        skipped_budget: 0,
                        failed: candidate_count,
                        bytes: 0,
                        elapsed_ms: 0,
                    };
                    return self.finish_shutdown_flush(summary, started);
                }
            },
        };
        let mut candidates = Vec::with_capacity(candidate_count);
        let mut unmeasured = 0usize;
        let mut timed_out_measuring = false;
        for entry in radix_candidates {
            if Instant::now() >= deadline {
                timed_out_measuring = true;
                break;
            }
            let candidate = FlushCandidate::new(&entry);
            match self.shutdown_export_bytes(runtime, &session, entry.value.seq_id, &candidate) {
                Ok(Some(export_bytes)) => {
                    candidates.push(candidate.with_export_bytes(export_bytes));
                }
                Ok(None) => {
                    tracing::debug!(
                        namespace = %candidate.namespace,
                        "shutdown flush skipped a resident prefix with no exportable state"
                    );
                    unmeasured += 1;
                }
                Err(error) => {
                    tracing::debug!(%error, "shutdown flush could not measure a resident prefix");
                    unmeasured += 1;
                }
            }
        }
        let plan = plan_shutdown_flush(
            candidates,
            |candidate| self.durable_prefix_len(candidate, expects_native_kv),
            self.checkpoint_policy.min_tokens,
            limits.budget_bytes,
        );
        let mut summary = ShutdownFlushSummary {
            outcome: if timed_out_measuring {
                ShutdownFlushOutcome::TimedOut
            } else {
                ShutdownFlushOutcome::Complete
            },
            captured: 0,
            skipped_durable: plan.skipped_durable,
            skipped_min_tokens: plan.skipped_min_tokens,
            skipped_budget: plan.skipped_budget,
            failed: unmeasured,
            bytes: 0,
            elapsed_ms: 0,
        };
        if !timed_out_measuring {
            for candidate in &plan.captures {
                if Instant::now() >= deadline {
                    summary.outcome = ShutdownFlushOutcome::TimedOut;
                    break;
                }
                match self.capture_for_shutdown(
                    runtime,
                    &session,
                    candidate,
                    deadline,
                    expects_native_kv,
                ) {
                    ShutdownCapture::Queued(bytes) => {
                        summary.captured += 1;
                        summary.bytes += bytes;
                    }
                    ShutdownCapture::AlreadyDurable => summary.skipped_durable += 1,
                    ShutdownCapture::Failed => summary.failed += 1,
                    ShutdownCapture::TimedOut => {
                        summary.outcome = ShutdownFlushOutcome::TimedOut;
                        break;
                    }
                }
            }
        }
        if created_idle && let Err(error) = runtime.drop_session_timed(&session) {
            tracing::debug!(%error, "shutdown prefix flush could not release idle lane");
        }
        self.finish_shutdown_flush(summary, started)
    }

    fn finish_shutdown_flush(
        &self,
        mut summary: ShutdownFlushSummary,
        started: Instant,
    ) -> ShutdownFlushSummary {
        summary.elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.notify_kv_lifecycle(KvLifecycleEvent::ShutdownFlush {
            captured: summary.captured,
            skipped_durable: summary.skipped_durable,
            skipped_min_tokens: summary.skipped_min_tokens,
            skipped_budget: summary.skipped_budget,
            failed: summary.failed,
            bytes: summary.bytes,
            elapsed_ms: summary.elapsed_ms,
        });
        tracing::info!(
            captured = summary.captured,
            skipped_durable = summary.skipped_durable,
            skipped_min_tokens = summary.skipped_min_tokens,
            skipped_budget = summary.skipped_budget,
            failed = summary.failed,
            bytes = summary.bytes,
            elapsed_ms = summary.elapsed_ms,
            outcome = ?summary.outcome,
            "resident prefix shutdown flush"
        );
        summary
    }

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

    /// Copy one resident prefix to the durable writer using `session`, the
    /// active lane or the flush's idle capture lane.
    fn capture_for_shutdown(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        candidate: &FlushCandidate,
        deadline: Instant,
        expects_native_kv: bool,
    ) -> ShutdownCapture {
        let mut capture = None;
        let mut queued = false;
        loop {
            if Instant::now() >= deadline {
                drop(capture);
                break;
            }
            match self.advance_prefix_capture(
                runtime,
                session,
                &candidate.namespace,
                &candidate.tokens,
                &mut capture,
                Some(deadline),
            ) {
                Ok(std::ops::ControlFlow::Continue(_)) => {}
                Ok(std::ops::ControlFlow::Break(committed)) => {
                    queued = committed;
                    break;
                }
                Err(error) => {
                    tracing::debug!(%error, "shutdown prefix capture abandoned");
                    break;
                }
            }
        }
        if queued {
            return ShutdownCapture::Queued(candidate.export_bytes);
        }
        if self
            .durable_covering_len(&candidate.namespace, &candidate.tokens, expects_native_kv)
            .is_some_and(|len| len >= candidate.token_count)
        {
            ShutdownCapture::AlreadyDurable
        } else if Instant::now() >= deadline {
            ShutdownCapture::TimedOut
        } else {
            ShutdownCapture::Failed
        }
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
