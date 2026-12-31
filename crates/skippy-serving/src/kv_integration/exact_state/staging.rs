//! Off-lock host-RAM staging for durable exact-state restores.
//!
//! Disk reads, decompression validation, and host-RAM headroom reservation run
//! before entering the scheduler's runtime lock. Every staged lease is linear
//! and RAII-owned: dropping or aborting releases its headroom reservation and
//! single-flight fill claim without evicting healthy cache entries.

use std::{
    collections::BTreeSet,
    num::NonZeroUsize,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use skippy_cache::{
    CacheBytesReconstructStats, ExactStatePayload, KvArchiveCodec, L3LifecycleBusy,
    L3LoadBoundExceeded, L3Location, L3RestoreShape,
};
use skippy_runtime::RuntimeKvPageDesc;
use skippy_scheduler::step_plan::{
    CacheRestoreShape, DeviceImportOffer, DurableCandidate, HostSample, OnlineStepCost, PrefixKey,
    RestoreCandidateView, RestoreChoice, RestorePolicy, RestorePricingPhase, StagingOutcome,
    StepCostModel, StepCostTerms, StepShape, plan_durable_probes, plan_restore_candidates,
};

use crate::frontend::iteration_scheduler::iteration_work::prefix_key_of;
use crate::telemetry::log_events::KvTier;

use super::snapshot_headroom::{self, SnapshotReservation};
use super::{
    KvStageIntegration, MAX_PREFIX_PROBES, PrefillKvIdentity, RestoreProbe, archive_valid,
    l3_fill_claim_key, preflight_l3_kv_location,
};

/// Typed key identifying an entry inside [`super::super::l2_serving::StageL2`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct L2Key(String);

impl L2Key {
    pub(crate) fn new(key: String) -> Self {
        Self(key)
    }

    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }
}

/// RAII guard for one single-flight L3 fill key in `KvStageIntegration::inflight_fills`.
/// Dropping releases the key unless ownership was transferred via [`Self::take_key`].
#[derive(Debug)]
pub(crate) struct FillClaim {
    claims: Arc<Mutex<BTreeSet<String>>>,
    key: Option<String>,
}

impl FillClaim {
    pub(crate) fn acquire(claims: &Arc<Mutex<BTreeSet<String>>>, key: String) -> Option<Self> {
        let inserted = claims
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key.clone());
        inserted.then(|| Self {
            claims: Arc::clone(claims),
            key: Some(key),
        })
    }

    #[allow(dead_code)]
    pub(crate) fn take_key(&mut self) -> Option<String> {
        self.key.take()
    }
}

impl Drop for FillClaim {
    fn drop(&mut self) {
        if let Some(key) = self.key.take() {
            self.claims
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&key);
        }
    }
}

/// Durable tier and archive format from which a staged payload was read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StagedSource {
    L2,
    L3,
    L3CacheGen,
    L3TurboQuant,
}

impl StagedSource {
    #[allow(dead_code)]
    pub(crate) const fn as_str(&self) -> &'static str {
        match self {
            Self::L2 => "l2",
            Self::L3 => "l3",
            Self::L3CacheGen => "l3-cachegen",
            Self::L3TurboQuant => "l3-turboquant",
        }
    }
}

/// Validated KV page ready for device import on the runtime lock.
#[allow(dead_code)]
#[derive(Debug)]
pub(crate) struct ValidatedPage {
    pub(crate) desc: RuntimeKvPageDesc,
    pub(crate) bytes: Arc<Vec<u8>>,
    pub(crate) archive: Option<KvArchiveCodec>,
}

/// Payload bytes validated once off the runtime lock.
#[allow(dead_code)]
#[derive(Debug)]
pub(crate) enum ValidatedPayload {
    FullState(Arc<Vec<u8>>),
    KvRecurrent {
        page: Option<ValidatedPage>,
        recurrent: Arc<Vec<u8>>,
    },
}

impl ValidatedPayload {
    fn kv_desc(&self) -> Option<RuntimeKvPageDesc> {
        match self {
            Self::FullState(_) => None,
            Self::KvRecurrent { page, .. } => page.as_ref().map(|page| page.desc.clone()),
        }
    }
}

/// Destructured parts of a [`StagingLease`] for callers taking explicit ownership.
#[allow(dead_code)]
#[derive(Debug)]
pub(crate) struct StagingLeaseParts {
    pub(crate) index: usize,
    pub(crate) prefix_key: PrefixKey,
    pub(crate) token_count: NonZeroUsize,
    pub(crate) kv_room_tokens: usize,
    pub(crate) shape: CacheRestoreShape,
    pub(crate) source: StagedSource,
    pub(crate) lookup: Duration,
    pub(crate) fill: Duration,
    pub(crate) payload: ValidatedPayload,
    pub(crate) record: ExactStatePayload,
    pub(crate) l2_key: Option<L2Key>,
    pub(crate) manifest_key: String,
    pub(crate) chained: bool,
    pub(crate) reconstruct: CacheBytesReconstructStats,
    pub(crate) claim: Option<FillClaim>,
    pub(in crate::kv_integration) reservation: SnapshotReservation,
}

/// Post-commit handoff returned by [`StagingLease::resolve`] on [`StagingOutcome::Commit`].
/// The host-RAM [`SnapshotReservation`] has already been released; `claim` remains
/// RAII-guarded until transferred to the rewarm worker or dropped.
#[allow(dead_code)]
#[derive(Debug)]
pub(crate) struct CommittedStaging {
    pub(crate) index: usize,
    pub(crate) token_count: NonZeroUsize,
    pub(crate) shape: CacheRestoreShape,
    pub(crate) source: StagedSource,
    pub(crate) lookup: Duration,
    pub(crate) fill: Duration,
    pub(crate) record: ExactStatePayload,
    pub(crate) kv_desc: Option<RuntimeKvPageDesc>,
    pub(crate) manifest_key: String,
    pub(crate) chained: bool,
    pub(crate) reconstruct: CacheBytesReconstructStats,
    pub(crate) claim: Option<FillClaim>,
}

/// Move-only host-RAM lease for one staged durable checkpoint.
///
/// Implicit `Drop` behaves identically to [`StagingOutcome::TransientAbort`]:
/// it releases the headroom reservation and single-flight fill claim without
/// evicting healthy L2/L3 entries.
#[derive(Debug)]
pub(crate) struct StagingLease {
    index: usize,
    prefix_key: PrefixKey,
    token_count: NonZeroUsize,
    kv_room_tokens: usize,
    shape: CacheRestoreShape,
    source: StagedSource,
    lookup: Duration,
    fill: Duration,
    payload: ValidatedPayload,
    record: ExactStatePayload,
    l2_key: Option<L2Key>,
    manifest_key: String,
    chained: bool,
    reconstruct: CacheBytesReconstructStats,
    claim: Option<FillClaim>,
    reservation: SnapshotReservation,
}

#[allow(dead_code)]
impl StagingLease {
    pub(crate) fn index(&self) -> usize {
        self.index
    }

    pub(crate) fn prefix_key(&self) -> PrefixKey {
        self.prefix_key
    }

    pub(crate) fn staged_tokens(&self) -> NonZeroUsize {
        self.token_count
    }

    pub(crate) fn kv_room_tokens(&self) -> usize {
        self.kv_room_tokens
    }

    pub(crate) fn shape(&self) -> CacheRestoreShape {
        self.shape
    }

    pub(crate) fn source(&self) -> StagedSource {
        self.source
    }

    pub(crate) fn lookup(&self) -> Duration {
        self.lookup
    }

    pub(crate) fn fill(&self) -> Duration {
        self.fill
    }

    pub(crate) fn payload(&self) -> &ValidatedPayload {
        &self.payload
    }

    pub(crate) fn manifest_key(&self) -> &str {
        &self.manifest_key
    }

    pub(crate) fn import_offer(&self, order: u64) -> DeviceImportOffer {
        DeviceImportOffer {
            order,
            prefix: self.prefix_key,
            tokens: self.token_count,
            kv_room_tokens: self.kv_room_tokens,
            shape: self.shape,
        }
    }

    pub(crate) fn into_parts(self) -> StagingLeaseParts {
        StagingLeaseParts {
            index: self.index,
            prefix_key: self.prefix_key,
            token_count: self.token_count,
            kv_room_tokens: self.kv_room_tokens,
            shape: self.shape,
            source: self.source,
            lookup: self.lookup,
            fill: self.fill,
            payload: self.payload,
            record: self.record,
            l2_key: self.l2_key,
            manifest_key: self.manifest_key,
            chained: self.chained,
            reconstruct: self.reconstruct,
            claim: self.claim,
            reservation: self.reservation,
        }
    }

    pub(crate) fn resolve(
        self,
        outcome: StagingOutcome,
        kv: &KvStageIntegration,
    ) -> Option<CommittedStaging> {
        let parts = self.into_parts();
        match outcome {
            StagingOutcome::Commit => {
                let kv_desc = parts.payload.kv_desc();
                drop(parts.reservation);
                Some(CommittedStaging {
                    index: parts.index,
                    token_count: parts.token_count,
                    shape: parts.shape,
                    source: parts.source,
                    lookup: parts.lookup,
                    fill: parts.fill,
                    record: parts.record,
                    kv_desc,
                    manifest_key: parts.manifest_key,
                    chained: parts.chained,
                    reconstruct: parts.reconstruct,
                    claim: parts.claim,
                })
            }
            StagingOutcome::CorruptPayload => {
                if let Some(l2) = &kv.l2 {
                    if let Some(l2_key) = &parts.l2_key {
                        l2.remove(l2_key.as_str());
                    }
                    l2.invalidate_digest(&parts.manifest_key);
                }
                drop(parts.claim);
                drop(parts.reservation);
                None
            }
            StagingOutcome::TransientAbort => {
                drop(parts.claim);
                drop(parts.reservation);
                None
            }
        }
    }
}

/// Completed off-lock restore preparation, optionally carrying a staged lease.
#[allow(dead_code)]
#[derive(Debug)]
pub(crate) struct PreparedStagedRestore {
    pub(crate) policy: RestorePolicy,
    pub(crate) identities: Vec<PrefillKvIdentity>,
    pub(crate) locations: Vec<Option<L3Location>>,
    pub(crate) shapes: Vec<Option<L3RestoreShape>>,
    pub(crate) lease: Option<StagingLease>,
    pub(crate) lookup_time: Duration,
    pub(crate) preparation_time: Duration,
}

#[allow(dead_code)]
impl PreparedStagedRestore {
    pub(crate) fn identities(&self) -> &[PrefillKvIdentity] {
        &self.identities
    }

    pub(crate) fn lease(&self) -> Option<&StagingLease> {
        self.lease.as_ref()
    }

    pub(crate) fn take_lease(&mut self) -> Option<StagingLease> {
        self.lease.take()
    }
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<StagingLease>();
    assert_send_sync::<PreparedStagedRestore>();
    assert_send_sync::<CommittedStaging>();
};

struct PreStageCostAdapter<'a> {
    cost: Option<&'a OnlineStepCost>,
    probe: &'a RestoreProbe,
    now: Instant,
}

impl StepCostModel for PreStageCostAdapter<'_> {
    fn predict(&self, shape: &StepShape) -> Duration {
        self.cost.map_or(Duration::ZERO, |cost| cost.predict(shape))
    }

    fn observe(&mut self, _shape: &StepShape, _actual: Duration) {}

    fn terms(&self) -> Option<StepCostTerms> {
        self.cost.and_then(StepCostModel::terms)
    }

    fn set_terms(&mut self, _terms: StepCostTerms) {}

    fn note_host(&mut self, _host: &HostSample) {}

    fn restore_beats_prefill(
        &self,
        restore: &CacheRestoreShape,
        prefill_tokens: usize,
        deepest_context: usize,
    ) -> bool {
        if prefill_tokens == 0 {
            return false;
        }
        let Some(cost) = self.cost else {
            return true;
        };
        self.probe
            .admits_restore(cost, restore, prefill_tokens, deepest_context, self.now)
    }

    fn import_beats_prefill(
        &self,
        restore: &CacheRestoreShape,
        prefill_tokens: usize,
        deepest_context: usize,
    ) -> bool {
        if prefill_tokens == 0 {
            return false;
        }
        let Some(cost) = self.cost else {
            return true;
        };
        cost.import_beats_prefill(restore, prefill_tokens, deepest_context)
    }
}

/// Only corruption or missing-manifest/segment errors justify invalidating L2's
/// digest mirror; size-bound refusals and transient lifecycle/IO errors do not.
fn should_invalidate_l2_on_l3_load_error(error: &anyhow::Error) -> bool {
    if error.downcast_ref::<L3LoadBoundExceeded>().is_some()
        || error.downcast_ref::<L3LifecycleBusy>().is_some()
    {
        return false;
    }
    if let Some(io_error) = error
        .chain()
        .find_map(|cause| cause.downcast_ref::<std::io::Error>())
    {
        return io_error.kind() == std::io::ErrorKind::NotFound;
    }
    true
}

impl KvStageIntegration {
    /// Probe L3 metadata and stage the best durable candidate into host RAM off
    /// the scheduler's runtime lock.
    #[allow(dead_code)]
    pub(crate) fn stage_exact_state_restore(
        &self,
        identities: &[PrefillKvIdentity],
        shared_durable_fallback: bool,
        policy: RestorePolicy,
    ) -> PreparedStagedRestore {
        let prep_started = Instant::now();
        let mut locations = vec![None; identities.len()];
        let mut shapes = vec![None; identities.len()];

        if !self.should_lookup() || self.exact_state_payload().is_none() || self.l3.is_none() {
            return PreparedStagedRestore {
                policy,
                identities: identities.to_vec(),
                locations,
                shapes,
                lease: None,
                lookup_time: Duration::ZERO,
                preparation_time: prep_started.elapsed(),
            };
        }

        let mut views = self.snapshot_ram_candidates(identities, shared_durable_fallback);
        let probes = plan_durable_probes(&views, policy);

        let lookup_started = Instant::now();
        let l3 = self.l3.as_ref().expect("l3 checked above");
        for probe in probes {
            let identity = &identities[probe.index];
            let tokens = if shared_durable_fallback {
                self.durable_exact_lookup_token_ids(&identity.token_ids)
            } else {
                &identity.token_ids
            };
            let location = l3
                .locate_longest_at_least(
                    &identity.namespace,
                    tokens,
                    MAX_PREFIX_PROBES,
                    probe.min_tokens.get() as u64,
                )
                .ok()
                .flatten();
            super::super::tier_metrics::record_lookup(
                KvTier::L3,
                location.as_ref().map(|loc| loc.token_count),
            );
            let shape = location.as_ref().and_then(|loc| l3.restore_shape(loc).ok());
            if let (Some(loc), Some(shape)) = (&location, shape)
                && preflight_l3_kv_location(loc).is_ok()
                && let Some(token_count) = usize::try_from(loc.token_count)
                    .ok()
                    .and_then(NonZeroUsize::new)
            {
                views[probe.index].durable = Some(DurableCandidate {
                    token_count,
                    shape: CacheRestoreShape {
                        bytes: shape.bytes,
                        chain_depth: shape.chain_depth,
                    },
                });
            }
            locations[probe.index] = location;
            shapes[probe.index] = shape;
        }
        let lookup_time = lookup_started.elapsed();

        let deepest_context = views
            .iter()
            .map(|view| view.prompt_tokens)
            .max()
            .unwrap_or(0);
        let plan = {
            let cost_guard = self.step_cost.get().map(|published| {
                published
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
            });
            let adapter = PreStageCostAdapter {
                cost: cost_guard.as_deref(),
                probe: &self.restore_probe,
                now: Instant::now(),
            };
            plan_restore_candidates(
                &views,
                policy,
                RestorePricingPhase::PreStage,
                deepest_context,
                &adapter,
            )
        };

        let lease = match plan.primary {
            Some(RestoreChoice::Durable {
                index, token_count, ..
            }) => {
                let location = locations[index].as_ref();
                let shape = shapes[index];
                match (location, shape) {
                    (Some(location), Some(shape)) => self.stage_durable_candidate(
                        index,
                        &identities[index],
                        l3,
                        location,
                        shape,
                        token_count,
                        lookup_time,
                    ),
                    _ => None,
                }
            }
            _ => None,
        };

        PreparedStagedRestore {
            policy,
            identities: identities.to_vec(),
            locations,
            shapes,
            lease,
            lookup_time,
            preparation_time: prep_started.elapsed(),
        }
    }

    fn snapshot_ram_candidates(
        &self,
        identities: &[PrefillKvIdentity],
        shared_durable_fallback: bool,
    ) -> Vec<RestoreCandidateView> {
        let radix = self
            .radix
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let check_radix = self.payload.is_exact_state();
        let check_resident = self.records_resident_prefixes();
        identities
            .iter()
            .enumerate()
            .map(|(index, identity)| {
                let tokens = if shared_durable_fallback {
                    self.durable_exact_lookup_token_ids(&identity.token_ids)
                } else {
                    &identity.token_ids
                };
                let radix_tokens = if check_radix {
                    radix
                        .peek_recurrent(&identity.namespace, &identity.token_ids)
                        .filter(|hit| self.meets_shared_prefix_min_tokens(hit.matched_tokens))
                        .map_or(0, |hit| hit.matched_tokens)
                } else {
                    0
                };
                let resident_tokens = if check_resident {
                    self.peek_native_prefix(&radix, &identity.namespace, &identity.token_ids)
                        .filter(|hit| self.meets_shared_prefix_min_tokens(hit.matched_tokens))
                        .map_or(0, |hit| hit.matched_tokens)
                } else {
                    0
                };
                RestoreCandidateView {
                    index,
                    prompt_tokens: tokens.len(),
                    radix_tokens,
                    resident_tokens,
                    durable: None,
                }
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_durable_candidate(
        &self,
        index: usize,
        identity: &PrefillKvIdentity,
        l3: &Arc<skippy_cache::L3Tier>,
        location: &L3Location,
        shape: L3RestoreShape,
        token_count: NonZeroUsize,
        lookup: Duration,
    ) -> Option<StagingLease> {
        let Ok(native_kv_desc) = preflight_l3_kv_location(location) else {
            return None;
        };

        if location.kv_archive.is_none()
            && let Some(l2) = &self.l2
        {
            match self.try_stage_from_l2(index, identity, l2, location, shape, token_count, lookup)
            {
                Ok(lease) => return Some(lease),
                Err(L2StageMiss::HeadroomRefused) => return None,
                Err(L2StageMiss::MissOrEvicted) => {}
            }
        }

        let claim = FillClaim::acquire(&self.inflight_fills, l3_fill_claim_key(l3, location))?;
        let reservation = snapshot_headroom::reserve_staging(shape.bytes)?;
        let fill_started = Instant::now();
        let fill = match l3.load_bounded_for_restore(location, shape.bytes) {
            Ok(fill) => fill,
            Err(error) => {
                if should_invalidate_l2_on_l3_load_error(&error)
                    && let Some(l2) = &self.l2
                {
                    l2.invalidate_digest(&location.manifest_key);
                }
                return None;
            }
        };
        let fill_time = fill_started.elapsed();

        if fill.payload.byte_len() == 0 || fill.token_count != location.token_count {
            if let Some(l2) = &self.l2 {
                l2.invalidate_digest(&location.manifest_key);
            }
            return None;
        }
        if (location.native_kv_passthrough || location.kv_archive.is_some())
            && (fill.kv_desc_json != location.kv_desc_json
                || fill.kv_archive != location.kv_archive
                || fill.kv_decoded_bytes != location.kv_decoded_bytes)
        {
            if let Some(l2) = &self.l2 {
                l2.invalidate_digest(&location.manifest_key);
            }
            return None;
        }
        if !self.native_payload_is_complete(fill.payload.kind()) {
            return None;
        }
        let kv_desc = match native_kv_desc {
            Some(desc) => Some(desc),
            None => match fill.kv_desc_json.as_deref() {
                Some(json) => match serde_json::from_str::<RuntimeKvPageDesc>(json) {
                    Ok(desc) => Some(desc),
                    Err(_) => {
                        if let Some(l2) = &self.l2 {
                            l2.invalidate_digest(&location.manifest_key);
                        }
                        return None;
                    }
                },
                None => None,
            },
        };
        let Some((payload, reconstruct, kv_room_tokens)) =
            self.validate_staged_payload(&fill.payload, kv_desc, fill.kv_archive, token_count)
        else {
            if let Some(l2) = &self.l2 {
                l2.invalidate_digest(&location.manifest_key);
            }
            return None;
        };

        let logical_bytes = if fill.kv_archive.is_some() {
            fill.kv_decoded_bytes
                .saturating_add(
                    fill.payload
                        .recurrent_state_bytes()
                        .map(|bytes| bytes.len() as u64)
                        .unwrap_or_default(),
                )
                .max(fill.payload_bytes)
        } else {
            fill.payload.byte_len()
        };
        let source = match fill.kv_archive {
            Some(KvArchiveCodec::CacheGen) => StagedSource::L3CacheGen,
            Some(KvArchiveCodec::TurboQuant) => StagedSource::L3TurboQuant,
            None => StagedSource::L3,
        };
        Some(StagingLease {
            index,
            prefix_key: prefix_key_of(&location.prefix_key),
            token_count,
            kv_room_tokens,
            shape: CacheRestoreShape {
                bytes: logical_bytes,
                chain_depth: fill.chain_depth,
            },
            source,
            lookup,
            fill: fill_time,
            payload,
            record: fill.payload,
            l2_key: None,
            manifest_key: location.manifest_key.clone(),
            chained: fill.chained,
            reconstruct,
            claim: Some(claim),
            reservation,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn try_stage_from_l2(
        &self,
        index: usize,
        identity: &PrefillKvIdentity,
        l2: &super::super::l2_serving::StageL2,
        location: &L3Location,
        shape: L3RestoreShape,
        token_count: NonZeroUsize,
        lookup: Duration,
    ) -> Result<StagingLease, L2StageMiss> {
        let fill_started = Instant::now();
        let Some((raw_key, hit)) = l2.get(identity, location) else {
            super::super::tier_metrics::record_lookup(KvTier::L2, None);
            return Err(L2StageMiss::MissOrEvicted);
        };
        super::super::tier_metrics::record_lookup(KvTier::L2, Some(hit.token_count));
        let l2_key = L2Key::new(raw_key);

        if hit.token_count == 0 || hit.token_count != location.token_count {
            l2.remove(l2_key.as_str());
            return Err(L2StageMiss::MissOrEvicted);
        }
        let record = hit.to_payload();
        if record.byte_len() == 0 || !self.native_payload_is_complete(record.kind()) {
            l2.remove(l2_key.as_str());
            return Err(L2StageMiss::MissOrEvicted);
        }
        let kv_desc = match hit.payload.kv_desc_json() {
            Some(json) => match serde_json::from_str::<RuntimeKvPageDesc>(json) {
                Ok(desc) => Some(desc),
                Err(_) => {
                    l2.remove(l2_key.as_str());
                    return Err(L2StageMiss::MissOrEvicted);
                }
            },
            None => None,
        };

        let reserve_bytes = shape.bytes.max(record.byte_len());
        let Some(reservation) = snapshot_headroom::reserve_staging(reserve_bytes) else {
            return Err(L2StageMiss::HeadroomRefused);
        };
        let Some((payload, reconstruct, kv_room_tokens)) =
            self.validate_staged_payload(&record, kv_desc, None, token_count)
        else {
            drop(reservation);
            l2.remove(l2_key.as_str());
            return Err(L2StageMiss::MissOrEvicted);
        };

        let logical_bytes = record.byte_len();
        Ok(StagingLease {
            index,
            prefix_key: prefix_key_of(&location.prefix_key),
            token_count,
            kv_room_tokens,
            shape: CacheRestoreShape {
                bytes: logical_bytes,
                chain_depth: 0,
            },
            source: StagedSource::L2,
            lookup,
            fill: fill_started.elapsed(),
            payload,
            record,
            l2_key: Some(l2_key),
            manifest_key: location.manifest_key.clone(),
            chained: false,
            reconstruct,
            claim: None,
            reservation,
        })
    }

    fn validate_staged_payload(
        &self,
        record: &ExactStatePayload,
        kv_desc: Option<RuntimeKvPageDesc>,
        archive: Option<KvArchiveCodec>,
        token_count: NonZeroUsize,
    ) -> Option<(ValidatedPayload, CacheBytesReconstructStats, usize)> {
        let token_count_u64 = token_count.get() as u64;
        match record {
            ExactStatePayload::FullState { bytes } => {
                let (shared, stats) = bytes.shared_bytes().ok()?;
                if shared.is_empty() {
                    return None;
                }
                Some((
                    ValidatedPayload::FullState(shared),
                    stats,
                    token_count.get(),
                ))
            }
            ExactStatePayload::KvRecurrent { kv, recurrent, .. } => {
                let (kv_shared, kv_stats) = kv.shared_bytes().ok()?;
                let (rec_shared, rec_stats) = recurrent.shared_bytes().ok()?;
                let stats = CacheBytesReconstructStats {
                    reconstruct_ms: kv_stats.reconstruct_ms + rec_stats.reconstruct_ms,
                    reconstruct_bytes: kv_stats
                        .reconstruct_bytes
                        .saturating_add(rec_stats.reconstruct_bytes),
                    reconstruct_blocks: kv_stats
                        .reconstruct_blocks
                        .saturating_add(rec_stats.reconstruct_blocks),
                };
                if !self.native_components_are_complete(
                    kv_shared.len() as u64,
                    rec_shared.len() as u64,
                    kv_desc.is_some(),
                ) {
                    return None;
                }
                if rec_shared.is_empty() && !self.dense_without_recurrent {
                    return None;
                }
                let page = match kv_desc {
                    Some(desc) => {
                        let valid = if let Some(codec) = archive {
                            usize::try_from(desc.payload_bytes)
                                .ok()
                                .is_some_and(|raw_len| archive_valid(&kv_shared, raw_len, codec))
                        } else {
                            desc.validate_payload(kv_shared.len()).is_ok()
                        };
                        if !valid || desc.token_start != 0 || desc.token_count != token_count_u64 {
                            return None;
                        }
                        Some(ValidatedPage {
                            desc,
                            bytes: kv_shared,
                            archive,
                        })
                    }
                    None if !kv_shared.is_empty() => return None,
                    None => None,
                };
                if self
                    .loaded_memory_cache
                    .is_some_and(|caps| caps.resident && caps.resident_attention)
                    && page.is_none()
                {
                    return None;
                }
                let kv_room_tokens = if page.is_some() { token_count.get() } else { 0 };
                Some((
                    ValidatedPayload::KvRecurrent {
                        page,
                        recurrent: rec_shared,
                    },
                    stats,
                    kv_room_tokens,
                ))
            }
            ExactStatePayload::RecurrentOnly { .. } => None,
        }
    }
}

enum L2StageMiss {
    HeadroomRefused,
    MissOrEvicted,
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use skippy_cache::{L2Origin, L3CacheManager, StoreLimits, l2_cache_key};
    use skippy_protocol::{MessageBase, StageConfig, StageKvCacheConfig, StageKvCacheMode};
    use skippy_runtime::{MemoryCacheCapabilities, ModelStateKind};

    use super::*;
    use crate::kv_integration::{ExactStateExtra, RadixExactEntry};

    fn fixture(root: &Path) -> (KvStageIntegration, StageConfig, MessageBase) {
        let manager = L3CacheManager::acquire(root, StoreLimits::new(1 << 20, 0)).unwrap();
        let config = StageConfig {
            layer_end: 1,
            source_model_sha256: Some("ab".repeat(32)),
            kv_cache: Some(StageKvCacheConfig {
                mode: StageKvCacheMode::LookupRecord,
                min_tokens: 1,
                max_entries: 8,
                max_bytes: 0,
                l2_max_bytes: 64 * 1024,
                l1_checkpoint_max_bytes: None,
                exact_max_bytes: None,
                codec: Default::default(),
                shared_prefix_stride_tokens: 1,
                shared_prefix_record_limit: 0,
                prefill_admission: Default::default(),
                retention: Default::default(),
                persistence: None,
            }),
            ..StageConfig::default()
        };
        let kv = KvStageIntegration::from_loaded_model_with_l3_manager(
            &config,
            Some(ModelStateKind::Hybrid),
            Some(MemoryCacheCapabilities {
                resident: false,
                resident_checkpoint: false,
                resident_attention: false,
                kv_recurrent: true,
                full_state: true,
            }),
            Some(manager),
            None,
        )
        .unwrap()
        .unwrap();
        let base: MessageBase = serde_json::from_value(serde_json::json!({
            "schema_version":1,"run_id":"run","request_id":"request","session_id":"session",
            "stage_id":"stage","stage_index":0,"topology_id":"topology"
        }))
        .unwrap();
        (kv, config, base)
    }

    fn spill_kv(kv: &KvStageIntegration, identity: &PrefillKvIdentity, tokens: &[i32]) -> String {
        let desc = RuntimeKvPageDesc {
            token_start: 0,
            token_count: tokens.len() as u64,
            ..super::super::tests::native_desc()
        };
        let payload =
            ExactStatePayload::kv_recurrent(vec![1u8; desc.payload_bytes as usize], vec![2u8; 16]);
        kv.l3
            .as_ref()
            .unwrap()
            .spill(
                &identity.namespace,
                tokens,
                &payload,
                Some(serde_json::to_string(&desc).unwrap()),
                None,
            )
            .unwrap()
    }

    fn insert_radix(kv: &KvStageIntegration, identity: &PrefillKvIdentity, count: usize) {
        let desc = RuntimeKvPageDesc {
            token_start: 0,
            token_count: count as u64,
            ..super::super::tests::native_desc()
        };
        let payload =
            ExactStatePayload::kv_recurrent(vec![3u8; desc.payload_bytes as usize], vec![4u8; 16]);
        kv.radix
            .lock()
            .unwrap()
            .insert_recurrent(
                &identity.namespace,
                &identity.token_ids[..count],
                payload.byte_len(),
                RadixExactEntry {
                    page_id: format!("radix-{count}"),
                    payload,
                    extra: ExactStateExtra {
                        kv_desc: Some(desc),
                    },
                    retention_priority: Default::default(),
                    l3_promotion_eligible: false,
                },
            )
            .unwrap();
    }

    #[test]
    fn staging_lease_drop_and_transient_abort_preserve_l2_while_corrupt_payload_evicts() {
        let root = tempfile::tempdir().unwrap();
        let (kv, config, base) = fixture(root.path());
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        let identity = kv.prefill_identity(&config, &base, 0, &tokens);
        let manifest_key = spill_kv(&kv, &identity, &tokens);
        let l3 = kv.l3.as_ref().unwrap();
        let loc = l3
            .locate_longest(&identity.namespace, &tokens, 8)
            .unwrap()
            .unwrap();

        // First stage from L3 -> drop releases fill claim cleanly.
        let policy = RestorePolicy::LocalExtend {
            stride_tokens: NonZeroUsize::new(4).unwrap(),
        };
        let prepared = kv.stage_exact_state_restore(std::slice::from_ref(&identity), false, policy);
        let lease = prepared.lease.expect("L3 staged");
        assert_eq!(lease.source(), StagedSource::L3);
        assert_eq!(lease.staged_tokens().get(), 8);
        assert_eq!(lease.import_offer(7).order, 7);
        assert_eq!(lease.import_offer(7).kv_room_tokens, 8);
        assert_eq!(kv.inflight_fills.lock().unwrap().len(), 1);
        drop(lease);
        assert!(kv.inflight_fills.lock().unwrap().is_empty());

        // Populate healthy L2 mirror for the same manifest.
        let fill = l3.load(&loc).unwrap();
        let desc: RuntimeKvPageDesc =
            serde_json::from_str(fill.kv_desc_json.as_deref().unwrap()).unwrap();
        assert!(kv.l2.as_ref().unwrap().promote(
            &identity.namespace,
            &tokens,
            &manifest_key,
            &fill.payload,
            &ExactStateExtra {
                kv_desc: Some(desc)
            },
        ));

        // TransientAbort preserves healthy L2 entry.
        let prepared = kv.stage_exact_state_restore(std::slice::from_ref(&identity), false, policy);
        let lease = prepared.lease.expect("L2 staged");
        assert_eq!(lease.source(), StagedSource::L2);
        assert!(lease.resolve(StagingOutcome::TransientAbort, &kv).is_none());
        assert!(kv.l2.as_ref().unwrap().get(&identity, &loc).is_some());

        // CorruptPayload evicts L2 key + invalidates digest.
        let prepared = kv.stage_exact_state_restore(std::slice::from_ref(&identity), false, policy);
        let lease = prepared.lease.expect("L2 still present");
        assert!(lease.resolve(StagingOutcome::CorruptPayload, &kv).is_none());
        assert!(kv.l2.as_ref().unwrap().get(&identity, &loc).is_none());

        // Commit releases reservation and returns CommittedStaging with transferable claim.
        let prepared = kv.stage_exact_state_restore(std::slice::from_ref(&identity), false, policy);
        let lease = prepared.lease.expect("L3 staged after L2 eviction");
        assert_eq!(lease.source(), StagedSource::L3);
        let mut committed = lease
            .resolve(StagingOutcome::Commit, &kv)
            .expect("commit hands off record and claim");
        let claim_key = committed.claim.as_mut().unwrap().take_key().unwrap();
        drop(committed);
        assert!(kv.inflight_fills.lock().unwrap().contains(&claim_key));
        kv.inflight_fills.lock().unwrap().remove(&claim_key);

        root.close().unwrap();
    }

    #[test]
    fn corrupt_l2_entry_is_evicted_and_falls_back_to_l3() {
        let root = tempfile::tempdir().unwrap();
        let (kv, config, base) = fixture(root.path());
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        let identity = kv.prefill_identity(&config, &base, 0, &tokens);
        let manifest_key = spill_kv(&kv, &identity, &tokens);
        let l3 = kv.l3.as_ref().unwrap();
        let loc = l3
            .locate_longest(&identity.namespace, &tokens, 8)
            .unwrap()
            .unwrap();
        let fill = l3.load(&loc).unwrap();

        // Admit an L2 entry with corrupt kv_desc_json under the valid manifest digest.
        let l2 = kv.l2.as_ref().unwrap();
        let key = l2_cache_key(
            l3.model_identity(),
            l3.state_identity(),
            &identity.namespace,
            &tokens,
        );
        l2.tier()
            .admit_payload(
                key,
                tokens.len() as u64,
                &manifest_key,
                &fill.payload,
                Some("{not-valid-json".to_string()),
                L2Origin::FromL3,
            )
            .unwrap();

        let prepared = kv.stage_exact_state_restore(
            std::slice::from_ref(&identity),
            false,
            RestorePolicy::SplitBoundary,
        );
        let lease = prepared.lease.expect("must fall back to healthy L3");
        assert_eq!(lease.source(), StagedSource::L3);
        assert!(l2.get(&identity, &loc).is_none());
        drop(lease);
        root.close().unwrap();
    }

    #[test]
    fn stage_exact_state_restore_respects_local_extend_and_split_boundary_policies() {
        let root = tempfile::tempdir().unwrap();
        let (kv, config, base) = fixture(root.path());
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        let identity = kv.prefill_identity(&config, &base, 0, &tokens);
        spill_kv(&kv, &identity, &tokens);
        insert_radix(&kv, &identity, 4);

        // SplitBoundary keeps the 4-token radix hit and skips L3 probing/staging.
        let split = kv.stage_exact_state_restore(
            std::slice::from_ref(&identity),
            false,
            RestorePolicy::SplitBoundary,
        );
        assert!(split.lease.is_none());
        assert!(split.locations[0].is_none());

        // LocalExtend with stride=5 cannot reach 4+5=9 on an 8-token prompt -> skips L3.
        let too_short = kv.stage_exact_state_restore(
            std::slice::from_ref(&identity),
            false,
            RestorePolicy::LocalExtend {
                stride_tokens: NonZeroUsize::new(5).unwrap(),
            },
        );
        assert!(too_short.lease.is_none());
        assert!(too_short.locations[0].is_none());

        // LocalExtend with stride=4 probes min_tokens=8 and stages the 8-token L3 entry.
        let extended = kv.stage_exact_state_restore(
            std::slice::from_ref(&identity),
            false,
            RestorePolicy::LocalExtend {
                stride_tokens: NonZeroUsize::new(4).unwrap(),
            },
        );
        let lease = extended
            .lease
            .expect("8-token L3 extends 4-token radix by stride 4");
        assert_eq!(lease.staged_tokens().get(), 8);
        assert_eq!(lease.source(), StagedSource::L3);
        drop(lease);
        root.close().unwrap();
    }
}
