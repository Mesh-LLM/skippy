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

use anyhow::Result;
use skippy_cache::{
    CacheBytesReconstructStats, ExactStatePayload, ExactStatePayloadKind, KvArchiveCodec,
    L3LifecycleBusy, L3LoadBoundExceeded, L3Location, L3RestoreShape,
};
use skippy_runtime::RuntimeKvPageDesc;
use skippy_scheduler::step_plan::{
    CacheRestoreShape, DeviceImportOffer, DurableCandidate, HostSample, OnlineStepCost, PrefixKey,
    RestoreCandidatePlan, RestoreCandidateView, RestoreChoice, RestorePolicy, RestorePricingPhase,
    StagingOutcome, StepCostModel, StepCostTerms, StepShape, plan_durable_probes,
    plan_restore_candidates,
};

use crate::frontend::iteration_scheduler::iteration_work::prefix_key_of;
use crate::telemetry::log_events::KvTier;

use super::restore::{self, StagedRestoreRuntime};
use super::snapshot_headroom::{self, SnapshotReservation};
use super::{
    CaptureAdmission, ExactStateAdmissionCredit, ExactStateExtra, ExactStateRecordAdmission,
    ExactStateRestore, KvStageIntegration, MAX_PREFIX_PROBES, PendingExactStateRecord,
    PrefillKvIdentity, RestoreProbe, archive_valid, is_deterministic_native_import_error,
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

    pub(crate) fn key(&self) -> Option<&str> {
        self.key.as_deref()
    }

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
#[derive(Debug)]
pub(crate) struct ValidatedPage {
    pub(crate) desc: RuntimeKvPageDesc,
    pub(crate) bytes: Arc<Vec<u8>>,
    pub(crate) archive: Option<KvArchiveCodec>,
}

/// Payload bytes validated once off the runtime lock.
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

/// Post-commit handoff returned by [`StagingLease::resolve`] on [`StagingOutcome::Commit`].
/// The host-RAM [`SnapshotReservation`] has already been released; `claim` remains
/// RAII-guarded until transferred to the rewarm worker or dropped.
#[derive(Debug)]
pub(crate) struct CommittedStaging {
    pub(crate) token_count: NonZeroUsize,
    pub(crate) shape: CacheRestoreShape,
    pub(crate) source: StagedSource,
    pub(crate) fill: Duration,
    pub(crate) record: ExactStatePayload,
    pub(crate) kv_desc: Option<RuntimeKvPageDesc>,
    pub(crate) manifest_key: String,
    pub(crate) chained: bool,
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

impl StagingLease {
    pub(crate) fn index(&self) -> usize {
        self.index
    }

    pub(crate) fn staged_tokens(&self) -> NonZeroUsize {
        self.token_count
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

    pub(crate) fn record_kind(&self) -> ExactStatePayloadKind {
        self.record.kind()
    }

    pub(crate) fn reconstruct(&self) -> CacheBytesReconstructStats {
        self.reconstruct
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

    #[cfg(test)]
    pub(crate) fn for_scheduler_test(
        prefix_key: PrefixKey,
        token_count: NonZeroUsize,
        kv_room_tokens: usize,
        reserved_bytes: u64,
        reservation_counter: &'static Mutex<u64>,
        claims: &Arc<Mutex<BTreeSet<String>>>,
        claim_key: &str,
    ) -> PreparedStagedRestore {
        let claim = FillClaim::acquire(claims, claim_key.to_string())
            .expect("test fill claim key should be free");
        let reservation = snapshot_headroom::reserve_staging_on_counter_for_test(
            reservation_counter,
            reserved_bytes,
        );
        let raw = vec![0x5a; usize::try_from(reserved_bytes).unwrap_or(64).max(1)];
        let bytes = Arc::new(raw.clone());
        let lease = Self {
            index: 0,
            prefix_key,
            token_count,
            kv_room_tokens,
            shape: CacheRestoreShape {
                bytes: reserved_bytes,
                chain_depth: 0,
            },
            source: StagedSource::L3,
            lookup: Duration::ZERO,
            fill: Duration::ZERO,
            payload: ValidatedPayload::FullState(bytes),
            record: ExactStatePayload::FullState {
                bytes: skippy_cache::CacheBytes::inline(raw),
            },
            l2_key: None,
            manifest_key: claim_key.to_string(),
            chained: false,
            reconstruct: CacheBytesReconstructStats::default(),
            claim: Some(claim),
            reservation,
        };
        PreparedStagedRestore {
            policy: RestorePolicy::SplitBoundary,
            identities: Vec::new(),
            locations: Vec::new(),
            lease: Some(lease),
            preparation_time: Duration::ZERO,
        }
    }

    #[cfg(test)]
    pub(super) fn reservation_bytes(&self) -> u64 {
        self.reservation.bytes()
    }

    pub(crate) fn resolve(
        self,
        outcome: StagingOutcome,
        kv: &KvStageIntegration,
    ) -> Option<CommittedStaging> {
        let Self {
            token_count,
            shape,
            source,
            fill,
            payload,
            record,
            l2_key,
            manifest_key,
            chained,
            claim,
            reservation,
            ..
        } = self;
        match outcome {
            StagingOutcome::Commit => {
                let kv_desc = payload.kv_desc();
                drop(reservation);
                Some(CommittedStaging {
                    token_count,
                    shape,
                    source,
                    fill,
                    record,
                    kv_desc,
                    manifest_key,
                    chained,
                    claim,
                })
            }
            StagingOutcome::CorruptPayload => {
                if let Some(l2) = &kv.l2 {
                    if let Some(l2_key) = &l2_key {
                        l2.remove(l2_key.as_str());
                    }
                    l2.invalidate_digest(&manifest_key);
                }
                drop(claim);
                drop(reservation);
                None
            }
            StagingOutcome::TransientAbort => {
                drop(claim);
                drop(reservation);
                None
            }
        }
    }
}

/// Completed off-lock restore preparation, optionally carrying a staged lease.
#[derive(Debug)]
pub(crate) struct PreparedStagedRestore {
    pub(crate) policy: RestorePolicy,
    pub(crate) identities: Vec<PrefillKvIdentity>,
    pub(crate) locations: Vec<Option<L3Location>>,
    pub(crate) lease: Option<StagingLease>,
    pub(crate) preparation_time: Duration,
}

impl PreparedStagedRestore {
    pub(crate) fn identities(&self) -> &[PrefillKvIdentity] {
        &self.identities
    }

    pub(crate) fn lease(&self) -> Option<&StagingLease> {
        self.lease.as_ref()
    }

    pub(crate) fn staged_tokens(&self) -> Option<NonZeroUsize> {
        self.lease.as_ref().map(StagingLease::staged_tokens)
    }

    pub(crate) fn preparation_time(&self) -> Duration {
        self.preparation_time
    }
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<StagingLease>();
    assert_send_sync::<PreparedStagedRestore>();
    assert_send_sync::<CommittedStaging>();
};

struct RestoreCostAdapter<'a> {
    cost: Option<&'a OnlineStepCost>,
    probe: &'a RestoreProbe,
    now: Instant,
}

impl StepCostModel for RestoreCostAdapter<'_> {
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
    pub(crate) fn local_restore_policy(&self) -> RestorePolicy {
        let stride = usize::try_from(self.checkpoint_policy.stride_tokens)
            .unwrap_or(usize::MAX)
            .max(1);
        RestorePolicy::LocalExtend {
            stride_tokens: NonZeroUsize::new(stride).expect("stride is at least 1"),
        }
    }

    /// Probe L3 metadata and stage the best durable candidate into host RAM off
    /// the scheduler's runtime lock.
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
                lease: None,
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
        let plan = self.plan_restore_with_cost(
            &views,
            policy,
            RestorePricingPhase::PreStage,
            deepest_context,
        );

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
            lease,
            preparation_time: prep_started.elapsed(),
        }
    }

    fn plan_restore_with_cost(
        &self,
        views: &[RestoreCandidateView],
        policy: RestorePolicy,
        phase: RestorePricingPhase,
        deepest_context: usize,
    ) -> RestoreCandidatePlan {
        let cost_guard = self.step_cost.get().map(|published| {
            published
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        });
        let adapter = RestoreCostAdapter {
            cost: cost_guard.as_deref(),
            probe: &self.restore_probe,
            now: Instant::now(),
        };
        plan_restore_candidates(views, policy, phase, deepest_context, &adapter)
    }

    pub(super) fn restore_staged_exact_state_with<R: StagedRestoreRuntime + ?Sized>(
        &self,
        runtime: &mut R,
        session_id: &str,
        prepared: PreparedStagedRestore,
        cold_prefill_cost: Option<f64>,
    ) -> Result<Option<ExactStateRestore>> {
        let PreparedStagedRestore {
            policy,
            identities,
            locations,
            mut lease,
            preparation_time: _,
        } = prepared;

        if !self.should_lookup() || self.exact_state_payload().is_none() {
            if let Some(staged) = lease.take() {
                staged.resolve(StagingOutcome::TransientAbort, self);
            }
            return Ok(None);
        }

        let mut views = self.snapshot_ram_candidates(&identities, false);
        if let Some(ref staged) = lease
            && let Some(view) = views.get_mut(staged.index())
        {
            view.durable = Some(DurableCandidate {
                token_count: staged.staged_tokens(),
                shape: staged.shape(),
            });
        }
        let deepest_context = views
            .iter()
            .map(|view| view.prompt_tokens)
            .max()
            .unwrap_or(0)
            .max(lease.as_ref().map_or(0, |l| l.staged_tokens().get()));

        let plan = self.plan_restore_with_cost(
            &views,
            policy,
            RestorePricingPhase::PreImport,
            deepest_context,
        );

        match plan.primary {
            Some(RestoreChoice::Durable { index, .. })
                if lease.as_ref().is_some_and(|staged| staged.index() == index) =>
            {
                let staged = lease.take().expect("lease matched primary index");
                let identity = &identities[index];
                let location = locations.get(index).and_then(Option::as_ref);
                let result = runtime.restore_transaction(session_id, |runtime| {
                    self.import_and_commit_staged(
                        runtime,
                        session_id,
                        identity,
                        location,
                        staged,
                        cold_prefill_cost,
                    )
                });
                match result {
                    Ok(restored) => Ok(restored),
                    Err(error) => {
                        if !matches!(runtime.canonical_session_position(session_id), Ok(0)) {
                            return Err(error);
                        }
                        self.try_ram_fallbacks_after_durable_error(
                            runtime,
                            session_id,
                            &identities,
                            &views,
                            &plan.fallbacks,
                            cold_prefill_cost,
                            error,
                        )
                    }
                }
            }
            Some(RestoreChoice::Ram { index, .. }) => {
                if let Some(staged) = lease.take() {
                    staged.resolve(StagingOutcome::TransientAbort, self);
                }
                self.try_ram_candidates(
                    runtime,
                    session_id,
                    &identities,
                    &views,
                    std::iter::once(index).chain(plan.fallbacks.iter().map(|fb| fb.index)),
                    cold_prefill_cost,
                )
            }
            _ => {
                if let Some(staged) = lease.take() {
                    staged.resolve(StagingOutcome::TransientAbort, self);
                }
                Ok(None)
            }
        }
    }

    fn import_and_commit_staged<R: StagedRestoreRuntime + ?Sized>(
        &self,
        runtime: &mut R,
        session_id: &str,
        identity: &PrefillKvIdentity,
        location: Option<&L3Location>,
        staged: StagingLease,
        cold_prefill_cost: Option<f64>,
    ) -> Result<Option<ExactStateRestore>> {
        let token_count = staged.staged_tokens().get() as u64;
        let import_started = Instant::now();
        let (kv_import_ms, recurrent_import_ms) =
            match self.import_validated_payload(runtime, session_id, token_count, staged.payload())
            {
                Ok(timings) => timings,
                Err(error) => {
                    let outcome = if is_deterministic_native_import_error(&error) {
                        StagingOutcome::CorruptPayload
                    } else {
                        StagingOutcome::TransientAbort
                    };
                    staged.resolve(outcome, self);
                    return Err(error);
                }
            };
        let import_took = import_started.elapsed();

        let reconstruct = staged.reconstruct();
        let restored = ExactStateRestore {
            page_id: identity.page_id.clone(),
            token_count: staged.staged_tokens().get(),
            payload_kind: staged.record_kind(),
            logical_bytes: staged.shape().bytes,
            entries: 0,
            reconstruct_ms: reconstruct.reconstruct_ms,
            reconstruct_bytes: reconstruct.reconstruct_bytes,
            reconstruct_blocks: reconstruct.reconstruct_blocks,
            lookup_ms: staged.lookup().as_secs_f64() * 1000.0,
            kv_import_ms,
            recurrent_import_ms,
            source: staged.source().as_str(),
            fill_ms: staged.fill().as_secs_f64() * 1000.0,
            rewarm_enqueued: false,
        };
        // Commit sampler history before any irreversible observation, cost
        // sample, or rewarm side effect.
        let Some(mut restored) =
            (match restore::finish_restore(runtime, session_id, identity, restored) {
                Ok(restored) => restored,
                Err(error) => {
                    staged.resolve(StagingOutcome::TransientAbort, self);
                    return Err(error);
                }
            })
        else {
            staged.resolve(StagingOutcome::TransientAbort, self);
            return Ok(None);
        };

        let committed = staged
            .resolve(StagingOutcome::Commit, self)
            .expect("StagingOutcome::Commit always yields CommittedStaging");
        runtime.note_restore(committed.shape, committed.fill, import_took);

        if committed.source != StagedSource::L2
            && let (Some(l3), Some(location)) = (&self.l3, location)
            && let Some(tokens) = identity.token_ids.get(..committed.token_count.get())
        {
            let restore_took = committed.fill + import_took;
            l3.benefit_observe_l3_restore(
                &identity.namespace,
                tokens,
                location,
                cold_prefill_cost,
                restore_took.as_secs_f64() * 1_000.0,
            );
        }

        restored.rewarm_enqueued = self.rewarm_staged(runtime, session_id, identity, committed);
        Ok(Some(restored))
    }

    fn import_validated_payload<R: StagedRestoreRuntime + ?Sized>(
        &self,
        runtime: &mut R,
        session_id: &str,
        token_count: u64,
        payload: &ValidatedPayload,
    ) -> Result<(f64, f64)> {
        match payload {
            ValidatedPayload::FullState(bytes) => {
                let started = Instant::now();
                runtime.import_full_state_for_token_count(
                    session_id,
                    bytes.as_ref(),
                    token_count,
                )?;
                Ok((started.elapsed().as_secs_f64() * 1000.0, 0.0))
            }
            ValidatedPayload::KvRecurrent { page, recurrent } => {
                let kv_import_ms = if let Some(page) = page {
                    let started = Instant::now();
                    match page.archive {
                        Some(KvArchiveCodec::CacheGen) => {
                            runtime.import_cachegen_kv_page(
                                session_id,
                                &page.desc,
                                page.bytes.as_ref(),
                            )?;
                        }
                        Some(KvArchiveCodec::TurboQuant) => {
                            runtime.import_turboquant_kv_page(
                                session_id,
                                &page.desc,
                                page.bytes.as_ref(),
                            )?;
                        }
                        None => {
                            runtime.import_kv_page(session_id, &page.desc, page.bytes.as_ref())?;
                        }
                    }
                    started.elapsed().as_secs_f64() * 1000.0
                } else {
                    0.0
                };
                let started = Instant::now();
                if recurrent.is_empty() {
                    runtime.set_session_position(session_id, token_count)?;
                } else {
                    runtime.import_recurrent_state_for_token_count(
                        session_id,
                        recurrent.as_ref(),
                        token_count,
                    )?;
                }
                let recurrent_import_ms = started.elapsed().as_secs_f64() * 1000.0;
                Ok((kv_import_ms, recurrent_import_ms))
            }
        }
    }

    fn rewarm_staged<R: StagedRestoreRuntime + ?Sized>(
        &self,
        runtime: &mut R,
        session_id: &str,
        identity: &PrefillKvIdentity,
        mut committed: CommittedStaging,
    ) -> bool {
        let Some(tokens) = identity.token_ids.get(..committed.token_count.get()) else {
            return false;
        };
        let resident = self.records_resident_prefixes();
        if resident {
            let _ = runtime.rewarm_resident_prefix(self, session_id, identity, tokens);
        }
        let is_archive = matches!(
            committed.source,
            StagedSource::L3CacheGen | StagedSource::L3TurboQuant
        );
        let l2_promotion_digest =
            if committed.source == StagedSource::L2 || is_archive || committed.chained {
                None
            } else {
                self.l2.as_ref().and_then(|l2| {
                    l2.consider_l3_fill(
                        &committed.manifest_key,
                        committed.token_count.get() as u64,
                        committed.record.byte_len(),
                    )
                    .then(|| committed.manifest_key.clone())
                })
            };
        if is_archive || (resident && l2_promotion_digest.is_none()) {
            return false;
        }
        let Some(admission_credit) = ExactStateAdmissionCredit::acquire(
            self.exact_state_admission_budget,
            &self.admission_outstanding,
            &self.admission_best_effort_outstanding,
            CaptureAdmission::BestEffort,
        ) else {
            return false;
        };
        if !self.try_begin_record(&identity.page_id) {
            return false;
        }
        let claim_key = committed
            .claim
            .as_ref()
            .and_then(FillClaim::key)
            .map(str::to_owned);
        let queued = matches!(
            self.enqueue_exact_state_record(PendingExactStateRecord {
                page_id: identity.page_id.clone(),
                payload: committed.record,
                extra: ExactStateExtra {
                    kv_desc: committed.kv_desc,
                },
                namespace: identity.namespace.clone(),
                retention_priority: identity
                    .exact_state_retention_priority(CaptureAdmission::BestEffort),
                token_ids: tokens.to_vec(),
                l3_fill_claim: claim_key,
                write_through_l3: false,
                l2_promotion_digest,
                l3_cost: None,
                admission_credit,
            }),
            ExactStateRecordAdmission::Queued
        );
        if queued && let Some(claim) = committed.claim.as_mut() {
            let _ = claim.take_key();
        }
        queued
    }

    #[allow(clippy::too_many_arguments)]
    fn try_ram_fallbacks_after_durable_error<R: StagedRestoreRuntime + ?Sized>(
        &self,
        runtime: &mut R,
        session_id: &str,
        identities: &[PrefillKvIdentity],
        views: &[RestoreCandidateView],
        fallbacks: &[skippy_scheduler::step_plan::FallbackCandidate],
        cold_prefill_cost: Option<f64>,
        primary_error: anyhow::Error,
    ) -> Result<Option<ExactStateRestore>> {
        let mut last_error = primary_error;
        for fallback in fallbacks {
            let Some(view) = views.get(fallback.index) else {
                continue;
            };
            if view.radix_tokens == 0 {
                if view.resident_tokens > 0 && self.records_resident_prefixes() {
                    return Ok(None);
                }
                continue;
            }
            let Some(identity) = identities.get(fallback.index) else {
                continue;
            };
            match self.restore_radix_candidate_in_transaction(
                runtime,
                session_id,
                identity,
                cold_prefill_cost,
            ) {
                Ok(Some(restored)) => return Ok(Some(restored)),
                Ok(None) => {}
                Err(fallback_error) => {
                    if !matches!(runtime.canonical_session_position(session_id), Ok(0)) {
                        return Err(fallback_error);
                    }
                    last_error = fallback_error;
                }
            }
        }
        if self.records_resident_prefixes() {
            return Ok(None);
        }
        Err(last_error)
    }

    fn try_ram_candidates<R: StagedRestoreRuntime + ?Sized>(
        &self,
        runtime: &mut R,
        session_id: &str,
        identities: &[PrefillKvIdentity],
        views: &[RestoreCandidateView],
        candidate_indices: impl IntoIterator<Item = usize>,
        cold_prefill_cost: Option<f64>,
    ) -> Result<Option<ExactStateRestore>> {
        let mut last_error = None;
        for index in candidate_indices {
            let Some(view) = views.get(index) else {
                continue;
            };
            if view.radix_tokens == 0 {
                if view.resident_tokens > 0 && self.records_resident_prefixes() {
                    return Ok(None);
                }
                continue;
            }
            let Some(identity) = identities.get(index) else {
                continue;
            };
            match self.restore_radix_candidate_in_transaction(
                runtime,
                session_id,
                identity,
                cold_prefill_cost,
            ) {
                Ok(Some(restored)) => return Ok(Some(restored)),
                Ok(None) => {}
                Err(error) => {
                    if !matches!(runtime.canonical_session_position(session_id), Ok(0)) {
                        return Err(error);
                    }
                    last_error = Some(error);
                }
            }
        }
        if let Some(error) = last_error
            && !self.records_resident_prefixes()
        {
            return Err(error);
        }
        Ok(None)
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
        let _guard = super::super::TEST_HEADROOM_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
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

    #[derive(Default)]
    struct TestRestoreRuntime {
        position: u64,
        rollback_position: u64,
        rollbacks: usize,
        fail_kv_imports: std::collections::VecDeque<Result<()>>,
        fail_token_history: bool,
        restore_samples: Vec<(CacheRestoreShape, Duration, Duration)>,
        rewarm_resident_calls: usize,
        resident_fallback: Option<crate::kv_integration::ResidentPrefixRestore>,
    }

    impl StagedRestoreRuntime for TestRestoreRuntime {
        fn restore_transaction<T>(
            &mut self,
            _session_id: &str,
            restore: impl FnOnce(&mut Self) -> Result<T>,
        ) -> Result<T> {
            match restore(self) {
                Ok(value) => Ok(value),
                Err(error) => {
                    self.rollbacks += 1;
                    self.position = self.rollback_position;
                    Err(error)
                }
            }
        }

        fn canonical_session_position(&self, _session_id: &str) -> Result<u64> {
            Ok(self.position)
        }

        fn import_full_state_for_token_count(
            &mut self,
            _session_id: &str,
            _bytes: &[u8],
            token_count: u64,
        ) -> Result<()> {
            self.position = token_count;
            Ok(())
        }

        fn import_kv_page(
            &mut self,
            _session_id: &str,
            desc: &RuntimeKvPageDesc,
            _bytes: &[u8],
        ) -> Result<()> {
            if let Some(outcome) = self.fail_kv_imports.pop_front() {
                outcome?;
            }
            self.position = self.position.max(desc.token_start + desc.token_count);
            Ok(())
        }

        fn import_cachegen_kv_page(
            &mut self,
            _session_id: &str,
            desc: &RuntimeKvPageDesc,
            _archive: &[u8],
        ) -> Result<()> {
            self.position = self.position.max(desc.token_start + desc.token_count);
            Ok(())
        }

        fn import_turboquant_kv_page(
            &mut self,
            _session_id: &str,
            desc: &RuntimeKvPageDesc,
            _archive: &[u8],
        ) -> Result<()> {
            self.position = self.position.max(desc.token_start + desc.token_count);
            Ok(())
        }

        fn import_recurrent_state_for_token_count(
            &mut self,
            _session_id: &str,
            _bytes: &[u8],
            token_count: u64,
        ) -> Result<()> {
            self.position = token_count;
            Ok(())
        }

        fn set_session_position(&mut self, _session_id: &str, token_count: u64) -> Result<()> {
            self.position = token_count;
            Ok(())
        }

        fn restore_token_history(&mut self, _session_id: &str, _tokens: &[i32]) -> Result<()> {
            if self.fail_token_history {
                anyhow::bail!("injected token history failure");
            }
            Ok(())
        }

        fn note_restore(&mut self, shape: CacheRestoreShape, staging: Duration, import: Duration) {
            self.restore_samples.push((shape, staging, import));
        }

        fn rewarm_resident_prefix(
            &mut self,
            _kv: &KvStageIntegration,
            _session_id: &str,
            _identity: &PrefillKvIdentity,
            _tokens: &[i32],
        ) -> Result<()> {
            self.rewarm_resident_calls += 1;
            Ok(())
        }
    }

    impl restore::StagedFallbackRuntime for TestRestoreRuntime {
        type ExactRuntime = Self;

        fn as_exact_runtime(&mut self) -> &mut Self {
            self
        }

        fn restore_resident_prefix(
            &mut self,
            _kv: &KvStageIntegration,
            _session_id: &str,
            _identities: &[PrefillKvIdentity],
            _prefill_tokens: &[i32],
        ) -> Result<Option<crate::kv_integration::ResidentPrefixRestore>> {
            Ok(self.resident_fallback.take())
        }
    }

    #[test]
    fn split_boundary_clean_rollback_falls_back_instead_of_hard_failing() {
        let _guard = super::super::TEST_HEADROOM_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let root = tempfile::tempdir().unwrap();
        let (mut kv, config, base) = fixture(root.path());
        kv.payload = crate::kv_integration::StagePrefixCachePayload::KvRecurrent;
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        let identity = kv.prefill_identity(&config, &base, 0, &tokens);
        let shared_tokens = kv.durable_exact_lookup_token_ids(&tokens);
        spill_kv(&kv, &identity, shared_tokens);

        // Clean rollback without resident prefix falls back to cold prefill (Ok(None)).
        let prepared = kv.stage_exact_state_restore(
            std::slice::from_ref(&identity),
            true,
            RestorePolicy::SplitBoundary,
        );
        assert!(prepared.lease().is_some());
        let mut runtime = TestRestoreRuntime::default();
        runtime
            .fail_kv_imports
            .push_back(Err(anyhow::anyhow!("transient device busy")));
        let outcome = kv
            .restore_staged_exact_or_fallback_with(&mut runtime, "split", prepared, &tokens, None)
            .expect("clean rollback under SplitBoundary must fall back instead of hard-failing");
        assert!(outcome.hit.is_none());
        assert!(outcome.recovered_exact_error.is_some());
        assert_eq!(runtime.rollbacks, 1);
        assert!(kv.inflight_fills.lock().unwrap().is_empty());

        // Clean rollback with resident prefixes enabled falls back to restore_resident_prefix.
        kv.payload = crate::kv_integration::StagePrefixCachePayload::ResidentKv;
        kv.durable_payload = Some(crate::kv_integration::StagePrefixCachePayload::KvRecurrent);
        kv.loaded_memory_cache = Some(skippy_runtime::MemoryCacheCapabilities {
            resident: true,
            resident_checkpoint: true,
            resident_attention: true,
            kv_recurrent: true,
            full_state: true,
        });
        let prepared = kv.stage_exact_state_restore(
            std::slice::from_ref(&identity),
            true,
            RestorePolicy::SplitBoundary,
        );
        assert!(prepared.lease().is_some());
        let mut runtime = TestRestoreRuntime {
            resident_fallback: Some(crate::kv_integration::ResidentPrefixRestore {
                page_id: "res-4".to_string(),
                token_count: 4,
                seq_id: 7,
                entries: 1,
            }),
            ..TestRestoreRuntime::default()
        };
        runtime
            .fail_kv_imports
            .push_back(Err(anyhow::anyhow!("transient device busy")));
        let outcome = kv
            .restore_staged_exact_or_fallback_with(&mut runtime, "split", prepared, &tokens, None)
            .expect("clean rollback with resident prefix must recover via resident fallback");
        assert_eq!(
            outcome
                .hit
                .as_ref()
                .map(restore::PrefixRestoreHit::token_count),
            Some(4)
        );
        assert!(kv.inflight_fills.lock().unwrap().is_empty());

        // Non-zero (dirty) rollback still propagates an exact error.
        let prepared = kv.stage_exact_state_restore(
            std::slice::from_ref(&identity),
            true,
            RestorePolicy::SplitBoundary,
        );
        let mut dirty = TestRestoreRuntime {
            rollback_position: 4,
            ..TestRestoreRuntime::default()
        };
        dirty
            .fail_kv_imports
            .push_back(Err(anyhow::anyhow!("corrupt lane")));
        let err = kv
            .restore_staged_exact_or_fallback_with(&mut dirty, "split", prepared, &tokens, None)
            .err()
            .expect("dirty rollback must propagate exact error");
        assert!(matches!(err, restore::StagedRestoreFallbackError::Exact(_)));
        root.close().unwrap();
    }

    #[test]
    fn pre_import_recheck_supersedes_staged_lease_and_releases_claim_and_reservation() {
        let _guard = super::super::TEST_HEADROOM_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let root = tempfile::tempdir().unwrap();
        let (kv, config, base) = fixture(root.path());
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        let identity = kv.prefill_identity(&config, &base, 0, &tokens);
        spill_kv(&kv, &identity, &tokens);

        let policy = RestorePolicy::LocalExtend {
            stride_tokens: NonZeroUsize::new(4).unwrap(),
        };
        let reserved_before = snapshot_headroom::reserved_bytes();
        let prepared = kv.stage_exact_state_restore(std::slice::from_ref(&identity), false, policy);
        let held_bytes = prepared
            .lease()
            .expect("8-token L3 staged before RAM growth")
            .reservation_bytes();
        assert!(held_bytes > 0);
        assert_eq!(kv.inflight_fills.lock().unwrap().len(), 1);
        assert!(snapshot_headroom::reserved_bytes() >= reserved_before + held_bytes);

        // Live radix grows to 6 tokens after staging (saving only 2 < stride 4).
        insert_radix(&kv, &identity, 6);
        let mut runtime = TestRestoreRuntime::default();
        let restored = kv
            .restore_staged_exact_state_with(&mut runtime, "sess", prepared, None)
            .unwrap()
            .expect("live radix should supersede staged L3");
        assert_eq!(restored.source, "radix");
        assert_eq!(restored.token_count, 6);
        assert!(kv.inflight_fills.lock().unwrap().is_empty());
        assert_eq!(snapshot_headroom::reserved_bytes(), reserved_before);
        assert!(runtime.restore_samples.is_empty());
        root.close().unwrap();
    }

    #[test]
    fn finish_restore_failure_rolls_back_without_side_effects() {
        let _guard = super::super::TEST_HEADROOM_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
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

        let reserved_before = snapshot_headroom::reserved_bytes();
        let prepared = kv.stage_exact_state_restore(
            std::slice::from_ref(&identity),
            false,
            RestorePolicy::SplitBoundary,
        );
        assert_eq!(
            prepared.lease().expect("staged from L2").source(),
            StagedSource::L2
        );

        let mut runtime = TestRestoreRuntime {
            fail_token_history: true,
            ..TestRestoreRuntime::default()
        };
        let err = kv
            .restore_staged_exact_state_with(&mut runtime, "sess", prepared, Some(50.0))
            .expect_err("finish_restore error must propagate and roll back");
        assert!(format!("{err:#}").contains("injected token history failure"));
        assert_eq!(runtime.rollbacks, 1);
        assert_eq!(runtime.position, 0);
        assert_eq!(kv.radix.lock().unwrap().stats().recurrent_entries, 0);
        assert!(runtime.restore_samples.is_empty());
        assert_eq!(runtime.rewarm_resident_calls, 0);
        assert_eq!(
            kv.exact_state_records_queued
                .load(std::sync::atomic::Ordering::Acquire),
            0
        );
        assert!(kv.inflight_fills.lock().unwrap().is_empty());
        assert_eq!(snapshot_headroom::reserved_bytes(), reserved_before);
        // TransientAbort preserves healthy L2 mirror.
        assert!(kv.l2.as_ref().unwrap().get(&identity, &loc).is_some());
        root.close().unwrap();
    }

    #[test]
    fn deterministic_import_error_evicts_l2_and_falls_through_cross_identity_fallback() {
        let _guard = super::super::TEST_HEADROOM_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let root = tempfile::tempdir().unwrap();
        let (kv, config, base) = fixture(root.path());
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        let id0 = kv.prefill_identity(&config, &base, 0, &tokens);
        let mut id1 = kv.prefill_identity(&config, &base, 0, &tokens);
        id1.namespace = format!("{}-shared", id0.namespace);
        id1.page_id = format!("{}-shared", id0.page_id);

        let manifest_key = spill_kv(&kv, &id0, &tokens);
        let l3 = kv.l3.as_ref().unwrap();
        let loc0 = l3
            .locate_longest(&id0.namespace, &tokens, 8)
            .unwrap()
            .unwrap();
        let fill = l3.load(&loc0).unwrap();
        let desc: RuntimeKvPageDesc =
            serde_json::from_str(fill.kv_desc_json.as_deref().unwrap()).unwrap();
        assert!(kv.l2.as_ref().unwrap().promote(
            &id0.namespace,
            &tokens,
            &manifest_key,
            &fill.payload,
            &ExactStateExtra {
                kv_desc: Some(desc)
            },
        ));
        // Put a 6-token radix fallback on a DIFFERENT identity (id1).
        insert_radix(&kv, &id1, 6);

        let policy = RestorePolicy::LocalExtend {
            stride_tokens: NonZeroUsize::new(2).unwrap(),
        };
        let prepared = kv.stage_exact_state_restore(&[id0.clone(), id1.clone()], false, policy);
        assert_eq!(
            prepared.lease().expect("id0 staged from L2").source(),
            StagedSource::L2
        );

        let mut runtime = TestRestoreRuntime::default();
        runtime
            .fail_kv_imports
            .push_back(Err(anyhow::Error::new(skippy_runtime::NativeError {
                status: skippy_runtime::Status::InvalidArgument,
                message: "corrupt kv page header".to_string(),
            })));
        let restored = kv
            .restore_staged_exact_state_with(&mut runtime, "sess", prepared, None)
            .unwrap()
            .expect("must fall through to id1 radix fallback after clean rollback");
        assert_eq!(runtime.rollbacks, 1);
        assert_eq!(restored.source, "radix");
        assert_eq!(restored.token_count, 6);
        assert_eq!(restored.page_id, "radix-6");
        // CorruptPayload evicted L2 and invalidated the digest.
        assert!(kv.l2.as_ref().unwrap().get(&id0, &loc0).is_none());

        // Dirty rollback (position != 0) must NOT attempt fallbacks.
        let prepared_dirty =
            kv.stage_exact_state_restore(&[id0.clone(), id1.clone()], false, policy);
        assert_eq!(
            prepared_dirty
                .lease()
                .expect("id0 re-staged from L3 after L2 eviction")
                .source(),
            StagedSource::L3
        );
        let mut dirty_runtime = TestRestoreRuntime {
            rollback_position: 3,
            ..TestRestoreRuntime::default()
        };
        dirty_runtime
            .fail_kv_imports
            .push_back(Err(anyhow::Error::new(skippy_runtime::NativeError {
                status: skippy_runtime::Status::RuntimeError,
                message: "transient backend error".to_string(),
            })));
        let err = kv
            .restore_staged_exact_state_with(&mut dirty_runtime, "sess", prepared_dirty, None)
            .expect_err("dirty rollback must return error without trying fallbacks");
        assert!(format!("{err:#}").contains("transient backend error"));
        assert_eq!(dirty_runtime.rollbacks, 1);
        assert!(kv.inflight_fills.lock().unwrap().is_empty());
        root.close().unwrap();
    }
}
