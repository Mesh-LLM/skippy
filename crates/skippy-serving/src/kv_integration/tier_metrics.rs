//! This stage's cache tiers as the resource sampler reads them: weak handles,
//! so the sampler never keeps a stage alive, and a non-blocking radix lock,
//! so it never waits behind the scheduler. Cache decisions also become the
//! `skippy.kv.*` events.

use std::sync::{
    Arc, Mutex, PoisonError, Weak,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

use skippy_cache::{L2InsertRefusal, L2Tier, L3Tier, UnifiedRadixCache, UnifiedRadixCacheStats};

use super::{KvLifecycleEvent, KvStageIntegration, RadixExactEntry, RadixResidentEntry};
use crate::telemetry::log_events::{self, KvAdmissionShortfall, KvEviction, KvLookup, KvTier};
use crate::telemetry::resource_metrics::kv_tiers::{
    self, KvTierReading, KvTierSource, L1Reading, L2Reading, L3Reading, RecordQueueReading,
};

type Radix = Mutex<UnifiedRadixCache<RadixResidentEntry, RadixExactEntry>>;

/// The radix component that holds this stage's recurrent checkpoints, and so
/// the byte count its checkpoint budget is charged against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CheckpointOwner {
    /// Native checkpoints recorded with resident prefixes: their bytes are
    /// the resident entries'.
    Resident,
    /// Serialized exact-state entries.
    ExactState,
}

impl CheckpointOwner {
    fn of(integration: &KvStageIntegration) -> Self {
        if integration.records_resident_prefixes() {
            Self::Resident
        } else {
            Self::ExactState
        }
    }

    fn bytes(self, stats: &UnifiedRadixCacheStats) -> u64 {
        match self {
            Self::Resident => stats.resident_logical_bytes,
            Self::ExactState => stats.recurrent_logical_bytes,
        }
    }
}

struct StageTierSource {
    radix: Weak<Radix>,
    checkpoints: CheckpointOwner,
    recurrent_limit_bytes: u64,
    l2: Option<Weak<L2Tier>>,
    l3: Option<Weak<L3Tier>>,
    records_pending: Weak<AtomicUsize>,
    record_queue_bytes: Weak<AtomicU64>,
    records_dropped: Weak<AtomicU64>,
    /// The latest L1 reading, reused while the radix lock is held elsewhere.
    last_l1: Mutex<L1Reading>,
}

/// Make `integration`'s tiers visible to the resource sampler.
pub(super) fn register(integration: &KvStageIntegration) {
    kv_tiers::register(Box::new(StageTierSource {
        radix: Arc::downgrade(&integration.radix),
        checkpoints: CheckpointOwner::of(integration),
        recurrent_limit_bytes: integration.resident_checkpoint_max_bytes,
        l2: integration.l2.as_ref().map(|l2| Arc::downgrade(l2.tier())),
        l3: integration.l3.as_ref().map(Arc::downgrade),
        records_pending: Arc::downgrade(&integration.exact_state_records_pending),
        record_queue_bytes: Arc::downgrade(&integration.exact_state_record_queue_bytes),
        records_dropped: Arc::downgrade(&integration.exact_state_records_dropped),
        last_l1: Mutex::new(L1Reading::default()),
    }));
}

/// Count an L1 decision for the tier gauges.
pub(super) fn record_lifecycle(event: KvLifecycleEvent) {
    match event {
        KvLifecycleEvent::CacheLookupHit { matched_tokens, .. } => {
            kv_tiers::record_l1_hit(matched_tokens as u64);
            log_events::record(&KvLookup {
                tier: KvTier::L1,
                matched_tokens: Some(matched_tokens as u64),
            });
            record_transition(KvTier::L1, TierTransition::Hit, Some(matched_tokens as u64));
        }
        KvLifecycleEvent::CacheLookupMiss => {
            kv_tiers::record_l1_miss();
            log_events::record(&KvLookup {
                tier: KvTier::L1,
                matched_tokens: None,
            });
            record_transition(
                KvTier::L1,
                TierTransition::Miss(TierMissReason::Absent),
                None,
            );
        }
        KvLifecycleEvent::PrefixRestored {
            restored_tokens, ..
        } => kv_tiers::record_l1_restore(restored_tokens as u64),
        KvLifecycleEvent::CacheEviction {
            evicted_entries,
            evicted_tokens,
        } => {
            kv_tiers::record_l1_eviction(evicted_tokens);
            log_events::record(&KvEviction {
                tier: KvTier::L1,
                entries: evicted_entries as u64,
                tokens: evicted_tokens,
            });
            record_transition(KvTier::L1, TierTransition::Demote, Some(evicted_tokens));
        }
        KvLifecycleEvent::CapacityApproachingLimit {
            admission_deficit_tokens,
        } => {
            kv_tiers::record_l1_admission_shortfall();
            log_events::record(&KvAdmissionShortfall {
                deficit_tokens: admission_deficit_tokens,
            });
        }
        _ => {}
    }
}

/// A lookup in L2 or L3, which serving decides outside the L1 lifecycle.
pub(super) fn record_lookup(tier: KvTier, matched_tokens: Option<u64>) {
    log_events::record(&KvLookup {
        tier,
        matched_tokens,
    });
}

/// Why a tier lookup found no reusable prefix. Each variant names one
/// distinct cause, so a summary can tell a cold cache from an eviction,
/// a budget refusal or a stale manifest without reading the decision text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TierMissReason {
    /// The tier had no entry for this prefix.
    Absent,
    /// A stored entry no longer matched its durable manifest and was removed.
    Stale,
    /// The lookup itself failed, so the tier could not answer.
    LookupError,
    /// Admission of the entry into the tier was refused by its budget.
    Refused,
    /// The tier could not admit the entry because its stored form is not one
    /// this runtime understands: an unknown payload kind or a manifest that
    /// does not parse. Unlike `Stale`, no digest ever described usable bytes.
    Incompatible,
}

impl TierMissReason {
    fn name(self) -> &'static str {
        match self {
            Self::Absent => "absent",
            Self::Stale => "stale",
            Self::LookupError => "lookup_error",
            Self::Refused => "refused",
            Self::Incompatible => "incompatible",
        }
    }
}

/// A state transition in one tier: the tier and what happened to an entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TierTransition {
    /// The tier answered a lookup with a reusable prefix.
    Hit,
    /// The tier answered a lookup with no reusable prefix.
    Miss(TierMissReason),
    /// An entry moved up into the tier from the tier below it.
    Promote,
    /// An entry moved down out of the tier, by eviction or invalidation.
    Demote,
    /// An entry was written into the durable tier.
    Write,
}

impl TierTransition {
    fn result(self) -> &'static str {
        match self {
            Self::Hit => "hit",
            Self::Miss(_) => "miss",
            Self::Promote => "promote",
            Self::Demote => "demote",
            Self::Write => "write",
        }
    }
}

/// `skippy.kv.tier`: one state transition in one tier of the KV cache,
/// recorded next to the `stage.openai_kv_*_decision` events so a replay
/// can join both by request. A miss carries its reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KvTierTransition {
    pub(crate) tier: KvTier,
    pub(crate) transition: TierTransition,
    /// Prompt tokens the tier answered with, when it answered.
    pub(crate) tokens: Option<u64>,
}

impl log_events::Event for KvTierTransition {
    const NAME: &'static str = "skippy.kv.tier";
    const SEVERITY: log_events::Severity = log_events::Severity::Info;

    fn attributes(&self) -> std::collections::BTreeMap<String, serde_json::Value> {
        let mut attributes = std::collections::BTreeMap::from([
            (
                "skippy.kv.tier".to_string(),
                serde_json::json!(self.tier.name()),
            ),
            (
                "skippy.kv.result".to_string(),
                serde_json::json!(self.transition.result()),
            ),
        ]);
        if let TierTransition::Miss(reason) = self.transition {
            attributes.insert(
                "skippy.kv.miss_reason".to_string(),
                serde_json::json!(reason.name()),
            );
        }
        if let Some(tokens) = self.tokens {
            attributes.insert(
                "skippy.kv.matched_tokens".to_string(),
                serde_json::json!(tokens),
            );
        }
        attributes
    }
}

/// Record one tier transition as the `skippy.kv.tier` event.
pub(super) fn record_transition(tier: KvTier, transition: TierTransition, tokens: Option<u64>) {
    log_events::record(&KvTierTransition {
        tier,
        transition,
        tokens,
    });
}

/// Name the bounded admission refusal of an L2 promotion.
pub(crate) fn l2_refusal_reason(refusal: &L2InsertRefusal) -> TierMissReason {
    match refusal {
        L2InsertRefusal::EmptyPayload
        | L2InsertRefusal::OverBudget { .. }
        | L2InsertRefusal::ProtectedOvercommit { .. } => TierMissReason::Refused,
        L2InsertRefusal::MalformedDigest
        | L2InsertRefusal::DigestMismatch { .. }
        | L2InsertRefusal::SegmentDigestMismatch { .. }
        | L2InsertRefusal::ConflictingSegment { .. } => TierMissReason::Stale,
        L2InsertRefusal::UnknownPayloadKind(_) | L2InsertRefusal::MalformedManifest(_) => {
            TierMissReason::Incompatible
        }
    }
}

impl KvTierSource for StageTierSource {
    fn read(&self) -> Option<KvTierReading> {
        let radix = self.radix.upgrade()?;
        Some(KvTierReading {
            l1: self.l1(&radix),
            l2: self
                .l2
                .as_ref()
                .and_then(Weak::upgrade)
                .map(|tier| l2(&tier)),
            l3: self
                .l3
                .as_ref()
                .and_then(Weak::upgrade)
                .map(|tier| l3(&tier)),
            record_queue: RecordQueueReading {
                records: self
                    .records_pending
                    .upgrade()
                    .map_or(0, |pending| pending.load(Ordering::Relaxed) as u64),
                bytes: load(&self.record_queue_bytes),
                dropped: load(&self.records_dropped),
            },
        })
    }
}

impl StageTierSource {
    fn l1(&self, radix: &Radix) -> L1Reading {
        let mut last = self.last_l1.lock().unwrap_or_else(PoisonError::into_inner);
        if let Ok(radix) = radix.try_lock() {
            *last = l1(&radix.stats(), self.checkpoints, self.recurrent_limit_bytes);
        }
        *last
    }
}

fn load(counter: &Weak<AtomicU64>) -> u64 {
    counter
        .upgrade()
        .map_or(0, |counter| counter.load(Ordering::Relaxed))
}

fn l1(
    stats: &UnifiedRadixCacheStats,
    checkpoints: CheckpointOwner,
    recurrent_limit_bytes: u64,
) -> L1Reading {
    L1Reading {
        entries: stats.resident_entries as u64,
        tokens: stats.resident_tokens,
        pinned_tokens: stats.resident_pinned_tokens,
        recurrent_bytes: checkpoints.bytes(stats),
        recurrent_limit_bytes,
        attention_evictions: stats.resident_evictions,
        recurrent_evictions: stats.recurrent_evictions,
    }
}

fn l2(tier: &L2Tier) -> L2Reading {
    let stats = tier.stats();
    L2Reading {
        entries: stats.entries,
        bytes: stats.bytes,
        budget_bytes: stats.budget_bytes,
        hits: stats.hits,
        misses: stats.misses,
        inserts: stats.inserts,
        evictions: stats.evictions,
        refusals: stats.admission_rejects,
    }
}

fn l3(tier: &L3Tier) -> L3Reading {
    let store = tier.store();
    let pressure = store.pressure();
    let activity = tier.manager().activity_without_inventory();
    L3Reading {
        store: std::ptr::from_ref(store) as usize,
        used_bytes: pressure.used_bytes,
        budget_bytes: pressure.budget_bytes,
        reserved_bytes: pressure.reserved_inflight_bytes,
        filesystem_available_bytes: pressure.filesystem_available_bytes,
        hits: activity.hits,
        misses: activity.misses,
        fills: activity.fills,
        writes: activity.writes,
        bytes_read: activity.bytes_read,
        bytes_written: activity.bytes_written,
        evictions: activity.evictions,
        corrupt: activity.corrupt_entries,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tier_transition_names_its_result_and_a_miss_names_its_reason() {
        use log_events::Event;

        let hit = KvTierTransition {
            tier: KvTier::L2,
            transition: TierTransition::Hit,
            tokens: Some(512),
        };
        let attributes = hit.attributes();
        assert_eq!(KvTierTransition::NAME, "skippy.kv.tier");
        assert_eq!(attributes["skippy.kv.tier"], serde_json::json!("l2"));
        assert_eq!(attributes["skippy.kv.result"], serde_json::json!("hit"));
        assert_eq!(
            attributes["skippy.kv.matched_tokens"],
            serde_json::json!(512)
        );
        assert!(!attributes.contains_key("skippy.kv.miss_reason"));

        let miss = KvTierTransition {
            tier: KvTier::L3,
            transition: TierTransition::Miss(TierMissReason::Stale),
            tokens: None,
        };
        let attributes = miss.attributes();
        assert_eq!(attributes["skippy.kv.result"], serde_json::json!("miss"));
        assert_eq!(
            attributes["skippy.kv.miss_reason"],
            serde_json::json!("stale")
        );
        assert!(!attributes.contains_key("skippy.kv.matched_tokens"));

        for transition in [TierTransition::Promote, TierTransition::Demote] {
            let attributes = KvTierTransition {
                tier: KvTier::L2,
                transition,
                tokens: None,
            }
            .attributes();
            assert!(!attributes.contains_key("skippy.kv.miss_reason"));
        }
    }

    /// One row per transition a tier can emit, so a summary can be built by
    /// counting `skippy.kv.result` and `skippy.kv.miss_reason` alone.
    fn emitted_attributes(
        transition: TierTransition,
    ) -> std::collections::BTreeMap<String, serde_json::Value> {
        use log_events::Event;
        KvTierTransition {
            tier: KvTier::L2,
            transition,
            tokens: None,
        }
        .attributes()
    }

    #[test]
    fn every_tier_transition_emits_its_result_and_miss_reason() {
        use TierMissReason::*;
        let cases = [
            (TierTransition::Hit, "hit", None),
            (TierTransition::Promote, "promote", None),
            (TierTransition::Demote, "demote", None),
            (TierTransition::Write, "write", None),
            (TierTransition::Miss(Absent), "miss", Some("absent")),
            (TierTransition::Miss(Stale), "miss", Some("stale")),
            (
                TierTransition::Miss(LookupError),
                "miss",
                Some("lookup_error"),
            ),
            (TierTransition::Miss(Refused), "miss", Some("refused")),
            (
                TierTransition::Miss(Incompatible),
                "miss",
                Some("incompatible"),
            ),
        ];
        for (transition, result, reason) in cases {
            assert_eq!(transition.result(), result, "{transition:?}");
            let attributes = emitted_attributes(transition);
            assert_eq!(
                attributes["skippy.kv.result"],
                serde_json::json!(result),
                "{transition:?}"
            );
            match reason {
                Some(reason) => assert_eq!(
                    attributes["skippy.kv.miss_reason"],
                    serde_json::json!(reason),
                    "{transition:?}"
                ),
                None => assert!(
                    !attributes.contains_key("skippy.kv.miss_reason"),
                    "{transition:?}"
                ),
            }
        }
    }

    #[test]
    fn an_l2_admission_refusal_names_why_it_was_refused() {
        use TierMissReason::*;
        let cases = [
            (L2InsertRefusal::EmptyPayload, Refused),
            (L2InsertRefusal::OverBudget { payload_bytes: 10 }, Refused),
            (
                L2InsertRefusal::ProtectedOvercommit {
                    pool_bytes: 10,
                    budget_bytes: 5,
                },
                Refused,
            ),
            (L2InsertRefusal::MalformedDigest, Stale),
            (
                L2InsertRefusal::DigestMismatch {
                    expected: "a".to_string(),
                    actual: "b".to_string(),
                },
                Stale,
            ),
            (
                L2InsertRefusal::SegmentDigestMismatch {
                    digest: "a".to_string(),
                    expected: "a".to_string(),
                    actual: "b".to_string(),
                },
                Stale,
            ),
            (
                L2InsertRefusal::ConflictingSegment {
                    digest: "a".to_string(),
                    detail: "two ranges".to_string(),
                },
                Stale,
            ),
            (
                L2InsertRefusal::UnknownPayloadKind("future".to_string()),
                Incompatible,
            ),
            (
                L2InsertRefusal::MalformedManifest("truncated".to_string()),
                Incompatible,
            ),
        ];
        for (refusal, expected) in cases {
            assert_eq!(l2_refusal_reason(&refusal), expected, "{refusal:?}");
        }
    }

    #[test]
    fn l1_readings_come_from_the_radix_stats_and_the_checkpoint_budget() {
        let stats = UnifiedRadixCacheStats {
            resident_entries: 3,
            resident_tokens: 96,
            resident_pinned_tokens: 32,
            recurrent_logical_bytes: 512,
            resident_evictions: 2,
            recurrent_evictions: 1,
            ..UnifiedRadixCacheStats::default()
        };
        let reading = l1(&stats, CheckpointOwner::ExactState, 4096);
        assert_eq!(
            reading,
            L1Reading {
                entries: 3,
                tokens: 96,
                pinned_tokens: 32,
                recurrent_bytes: 512,
                recurrent_limit_bytes: 4096,
                attention_evictions: 2,
                recurrent_evictions: 1,
            }
        );
    }

    #[test]
    fn a_native_checkpoint_counts_against_the_checkpoint_budget() {
        let radix: Arc<Radix> = Arc::new(Mutex::new(UnifiedRadixCache::new()));
        radix
            .lock()
            .expect("radix lock")
            .insert_resident(
                "model",
                &[1, 2, 3],
                3072,
                RadixResidentEntry {
                    page_id: "0".to_string(),
                    seq_id: 0,
                    token_count: 3,
                    recompute_cost: 1,
                    retention_priority: 0,
                },
            )
            .expect("resident checkpoint");
        let source = StageTierSource {
            radix: Arc::downgrade(&radix),
            checkpoints: CheckpointOwner::Resident,
            recurrent_limit_bytes: 4096,
            l2: None,
            l3: None,
            records_pending: Weak::new(),
            record_queue_bytes: Weak::new(),
            records_dropped: Weak::new(),
            last_l1: Mutex::new(L1Reading::default()),
        };
        let reading = source.read().expect("live stage").l1;
        assert_eq!(
            (reading.recurrent_bytes, reading.recurrent_limit_bytes),
            (3072, 4096)
        );
        assert_eq!(reading.entries, 1);
    }

    #[test]
    fn a_dropped_stage_stops_reporting_and_a_held_lock_reuses_the_last_reading() {
        let radix: Arc<Radix> = Arc::new(Mutex::new(UnifiedRadixCache::new()));
        let source = StageTierSource {
            radix: Arc::downgrade(&radix),
            checkpoints: CheckpointOwner::ExactState,
            recurrent_limit_bytes: 64,
            l2: None,
            l3: None,
            records_pending: Weak::new(),
            record_queue_bytes: Weak::new(),
            records_dropped: Weak::new(),
            last_l1: Mutex::new(L1Reading::default()),
        };
        let first = source.read().expect("live stage");
        assert_eq!(first.l1.recurrent_limit_bytes, 64);
        assert!(first.l2.is_none() && first.l3.is_none());

        let held = radix.lock().expect("radix lock");
        assert_eq!(source.read().map(|reading| reading.l1), Some(first.l1));
        drop(held);

        drop(radix);
        assert!(source.read().is_none());
    }
}
