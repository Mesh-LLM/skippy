//! Stage checkpoint bytes outside the scheduler. Only the scheduler
//! may import them, after checking the live resident and radix prefixes.
use super::*;
use crate::frontend::iteration_scheduler::CacheRuntimeContext;
use crate::frontend::iteration_scheduler::iteration_work::prefix_key_of;
use crate::telemetry::log_events::KvTier;
use resident_preference::RestoreCandidate;
use skippy_cache::{
    CacheBytesReconstructStats, FillAcquireOutcome, FillLeader, FillWaitStatus, KvArchiveCodec,
    L3Location,
};
use skippy_runtime::RuntimeKvPageDesc;
use skippy_scheduler::step_plan::{
    ActiveBusTransfer, DeviceImportOffer, PrefixKey, TransferDirection,
};
use snapshot_headroom::SnapshotReservation;
use std::collections::VecDeque;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::{
    Arc, Condvar, LazyLock, Mutex, PoisonError,
    atomic::{AtomicBool, Ordering},
};

/// Process-wide cap on concurrent off-GPU L3 staging reads and reader threads.
pub(crate) const MAX_STAGING_SLOTS: usize = 4;

#[derive(Clone, Copy, Debug)]
struct ActiveL3Transfer {
    bytes_remaining: NonZeroU64,
    prefix: Option<PrefixKey>,
    target_tokens: Option<NonZeroUsize>,
}

struct StagingTable {
    slots: [Option<ActiveL3Transfer>; MAX_STAGING_SLOTS],
    spawned_workers: usize,
    idle_workers: usize,
    busy_workers: usize,
    #[cfg(test)]
    completed_jobs: usize,
    next_job_id: u64,
    queue: VecDeque<(u64, Box<dyn FnOnce() + Send>)>,
}

impl StagingTable {
    fn new() -> Self {
        Self {
            slots: [None; MAX_STAGING_SLOTS],
            spawned_workers: 0,
            idle_workers: 0,
            busy_workers: 0,
            #[cfg(test)]
            completed_jobs: 0,
            next_job_id: 0,
            queue: VecDeque::new(),
        }
    }
}

struct StagingExecutorInner {
    table: Mutex<StagingTable>,
    cv: Condvar,
}

/// Process-global 4-slot executor for off-GPU L3 staging reads and active
/// `L3ToHost` transfer tracking.
///
/// Spawns 0 threads until the first staging read is dispatched, caps total
/// reader threads at [`MAX_STAGING_SLOTS`] process-wide, and never holds its
/// metadata lock across I/O or foreign calls.
#[derive(Clone)]
pub(crate) struct StagingExecutor {
    inner: Arc<StagingExecutorInner>,
}

/// Why a staging reader job was not dispatched to [`StagingExecutor`].
pub(super) enum StagingDispatchError {
    /// All [`MAX_STAGING_SLOTS`] readers are busy; caller falls back to RAM.
    Busy,
    /// OS refused to spawn a lazy reader thread.
    Spawn(std::io::Error),
}

/// Move-only linear permit bound 1:1 to one active `L3ToHost` slot.
///
/// Acquired only after an L2 miss by a single-flight [`FillLeader`]. Dropping
/// the permit clears its slot deterministically.
pub(super) struct StagingSlotPermit {
    inner: Arc<StagingExecutorInner>,
    slot: u8,
}

impl Drop for StagingSlotPermit {
    fn drop(&mut self) {
        let mut table = self
            .inner
            .table
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        table.slots[usize::from(self.slot)] = None;
    }
}

static GLOBAL_STAGING_EXECUTOR: LazyLock<StagingExecutor> = LazyLock::new(StagingExecutor::new);

impl StagingExecutor {
    pub(crate) fn global() -> &'static Self {
        &GLOBAL_STAGING_EXECUTOR
    }

    pub(crate) fn new() -> Self {
        Self {
            inner: Arc::new(StagingExecutorInner {
                table: Mutex::new(StagingTable::new()),
                cv: Condvar::new(),
            }),
        }
    }

    /// Dispatch a potentially blocking durable lookup/stage job onto the lazy
    /// 0..=[`MAX_STAGING_SLOTS`] reader pool without spawning a thread per request.
    pub(super) fn try_dispatch_reader(
        &self,
        job: impl FnOnce() + Send + 'static,
    ) -> std::result::Result<(), StagingDispatchError> {
        let (job_id, spawn_id) = {
            let mut table = self
                .inner
                .table
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if table.busy_workers.saturating_add(table.queue.len()) >= MAX_STAGING_SLOTS {
                return Err(StagingDispatchError::Busy);
            }
            let job_id = table.next_job_id;
            table.next_job_id = table.next_job_id.wrapping_add(1);
            table.queue.push_back((job_id, Box::new(job)));
            let available_workers = table.spawned_workers.saturating_sub(table.busy_workers);
            let spawn_id = if table.queue.len() > available_workers
                && table.spawned_workers < MAX_STAGING_SLOTS
            {
                let id = table.spawned_workers;
                table.spawned_workers += 1;
                Some(id)
            } else {
                None
            };
            if table.idle_workers > 0 {
                self.inner.cv.notify_one();
            }
            (job_id, spawn_id)
        };

        let Some(id) = spawn_id else {
            return Ok(());
        };
        let worker_inner = Arc::clone(&self.inner);
        match std::thread::Builder::new()
            .name(format!("skippy-staging-reader-{id}"))
            .spawn(move || staging_reader_loop(worker_inner))
        {
            Ok(_) => Ok(()),
            Err(error) => {
                let mut table = self
                    .inner
                    .table
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                table.spawned_workers = table.spawned_workers.saturating_sub(1);
                if let Some(pos) = table.queue.iter().position(|(queued, _)| *queued == job_id) {
                    let _ = table.queue.remove(pos);
                    return Err(StagingDispatchError::Spawn(error));
                }
                // Another existing worker already dequeued and started the job.
                Ok(())
            }
        }
    }

    /// Acquire one of the [`MAX_STAGING_SLOTS`] active transfer slots.
    pub(super) fn try_acquire_slot(
        &self,
        bytes_remaining: NonZeroU64,
        prefix: Option<PrefixKey>,
        target_tokens: Option<NonZeroUsize>,
    ) -> Option<StagingSlotPermit> {
        let mut table = self
            .inner
            .table
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let slot = table.slots.iter().position(Option::is_none)?;
        table.slots[slot] = Some(ActiveL3Transfer {
            bytes_remaining,
            prefix,
            target_tokens,
        });
        Some(StagingSlotPermit {
            inner: Arc::clone(&self.inner),
            slot: slot as u8,
        })
    }

    /// Copy the up to [`MAX_STAGING_SLOTS`] active `L3ToHost` transfers into `out`
    /// under a nanosecond metadata lock (zero allocation once `out` has capacity 4).
    pub(crate) fn snapshot_active_transfers(&self, out: &mut Vec<ActiveBusTransfer>) {
        out.clear();
        let table = self
            .inner
            .table
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for transfer in table.slots.iter().flatten() {
            out.push(ActiveBusTransfer {
                bytes_remaining: transfer.bytes_remaining,
                direction: TransferDirection::L3ToHost,
                prefix: transfer.prefix,
            });
        }
    }

    /// Tokens an in-flight L3 fill for `key` will provide past `current_done`.
    pub(crate) fn awaitable_tokens_for_prefix(
        &self,
        key: PrefixKey,
        current_done: usize,
        fallback_remaining: usize,
    ) -> Option<NonZeroUsize> {
        let table = self
            .inner
            .table
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        table
            .slots
            .iter()
            .flatten()
            .filter(|transfer| transfer.prefix == Some(key))
            .filter_map(|transfer| match transfer.target_tokens {
                Some(target) => NonZeroUsize::new(target.get().saturating_sub(current_done)),
                None => NonZeroUsize::new(fallback_remaining),
            })
            .max()
    }

    #[cfg(test)]
    pub(super) fn busy_workers(&self) -> usize {
        self.inner
            .table
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .busy_workers
    }

    #[cfg(test)]
    pub(super) fn completed_jobs(&self) -> usize {
        self.inner
            .table
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .completed_jobs
    }

    #[cfg(test)]
    fn spawned_workers(&self) -> usize {
        self.inner
            .table
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .spawned_workers
    }

    #[cfg(test)]
    fn idle_workers(&self) -> usize {
        self.inner
            .table
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .idle_workers
    }
}

fn staging_reader_loop(inner: Arc<StagingExecutorInner>) {
    loop {
        let job = {
            let mut table = inner.table.lock().unwrap_or_else(PoisonError::into_inner);
            table.idle_workers += 1;
            loop {
                if let Some((_, job)) = table.queue.pop_front() {
                    table.idle_workers -= 1;
                    table.busy_workers += 1;
                    break job;
                }
                table = inner.cv.wait(table).unwrap_or_else(PoisonError::into_inner);
            }
        };
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
        let mut table = inner.table.lock().unwrap_or_else(PoisonError::into_inner);
        table.busy_workers -= 1;
        #[cfg(test)]
        {
            table.completed_jobs += 1;
        }
    }
}

pub(super) struct ReadyRestore {
    pub(super) index: usize,
    prefix_key: PrefixKey,
    token_count: NonZeroUsize,
    shape: CacheRestoreShape,
    pub(super) lookup: Duration,
    fill: Duration,
    payload: ValidatedPayload,
    record: ExactStatePayload,
    reconstruction: CacheBytesReconstructStats,
    disk: Option<DiskRestore>,
    reservation: SnapshotReservation,
}

pub(super) struct PendingInflightWait {
    pub(super) waiter: skippy_cache::FillWaiter,
    pub(super) index: usize,
    pub(super) started: Instant,
}

pub(super) enum StageOutcome {
    Ready(Box<ReadyRestore>),
    WaitInFlight(PendingInflightWait),
    None,
}

impl ReadyRestore {
    pub(super) fn import_offer(&self, order: u64) -> DeviceImportOffer {
        DeviceImportOffer {
            order,
            prefix: self.prefix_key,
            tokens: self.token_count,
            kv_room_tokens: self.token_count.get(),
            shape: self.shape,
        }
    }
}

struct DiskRestore {
    benefit: Option<skippy_cache::L3RestoreBenefit>,
    chain_depth: u16,
    claim: Option<FillLeader>,
    manifest_key: String,
}

enum ValidatedPayload {
    FullState(Arc<Vec<u8>>),
    KvRecurrent {
        page: Option<ValidatedPage>,
        recurrent: Arc<Vec<u8>>,
    },
}

struct ValidatedPage {
    bytes: Arc<Vec<u8>>,
    desc: RuntimeKvPageDesc,
    archive: Option<KvArchiveCodec>,
}

#[derive(Default)]
struct ImportTime {
    kv: Duration,
    recurrent: Duration,
}

enum PayloadValidationFailure {
    /// Healthy checkpoint whose representation does not cover this stage's capabilities.
    Incompatible,
    /// Structurally corrupt bytes, descriptor, or archive payload.
    Corrupt,
}

fn is_deterministic_import_corruption(error: &anyhow::Error) -> bool {
    skippy_runtime::KvArchiveDecodeError::find(error).is_some()
        || skippy_runtime::NativeError::find(error)
            .is_some_and(|native| native.status == skippy_runtime::Status::InvalidArgument)
}

impl KvStageIntegration {
    #[cfg(test)]
    pub(super) fn stage_restore(
        &self,
        prepared: &PreparedExactStateRestore,
        control: Option<&CacheRuntimeContext>,
    ) -> Option<ReadyRestore> {
        match self.stage_restore_on_executor(prepared, control, StagingExecutor::global()) {
            StageOutcome::Ready(ready) => Some(*ready),
            StageOutcome::WaitInFlight(_) | StageOutcome::None => None,
        }
    }

    pub(super) fn stage_restore_on_executor(
        &self,
        prepared: &PreparedExactStateRestore,
        control: Option<&CacheRuntimeContext>,
        executor: &StagingExecutor,
    ) -> StageOutcome {
        let Some(l3) = self.l3.as_ref() else {
            return StageOutcome::None;
        };
        let mut max_radix = 0usize;
        let mut max_target_tokens = 0usize;
        for identity in prepared.identities() {
            let matched = self.radix_match(identity);
            max_radix = max_radix.max(matched);
            max_target_tokens = max_target_tokens.max(identity.token_ids.len());
        }
        let has_full_radix_hit = max_target_tokens > 0 && max_radix >= max_target_tokens;
        if matches!(
            prepared.policy,
            RestorePolicy::SplitBoundary | RestorePolicy::SplitExactBoundary
        ) && has_full_radix_hit
        {
            return StageOutcome::None;
        }
        for candidate in self.ordered_restore_candidates(prepared) {
            if let Some(control) = control
                && control.ensure_active().is_err()
            {
                return StageOutcome::None;
            }
            let identity = candidate.identity;
            let matched = max_radix.max(self.radix_match(identity));
            if matches!(
                prepared.policy,
                RestorePolicy::SplitBoundary | RestorePolicy::SplitExactBoundary
            ) && !identity.token_ids.is_empty()
                && matched >= identity.token_ids.len()
            {
                continue;
            }
            if let Some(lookup) = candidate.durable_extension(matched, prepared.policy) {
                match self.stage_source(
                    identity,
                    l3,
                    lookup,
                    candidate.index,
                    prepared.policy,
                    executor,
                ) {
                    StageOutcome::Ready(mut staged) => {
                        staged.lookup += prepared.lookup_time;
                        return StageOutcome::Ready(staged);
                    }
                    StageOutcome::WaitInFlight(wait) => return StageOutcome::WaitInFlight(wait),
                    StageOutcome::None => {}
                }
            }
            if let Some(control) = control
                && control.ensure_active().is_err()
            {
                return StageOutcome::None;
            }
        }
        StageOutcome::None
    }

    fn try_stage_l2(
        &self,
        identity: &PrefillKvIdentity,
        location: &L3Location,
        index: usize,
        started: Instant,
    ) -> Option<ReadyRestore> {
        let l2 = self.l2.as_ref()?;
        let hit = l2.get(identity, location);
        super::super::tier_metrics::record_lookup(
            KvTier::L2,
            hit.as_ref().map(|(_, hit)| hit.token_count),
        );
        let (key, hit) = hit?;
        let fill_started = Instant::now();
        let record = hit.to_payload();
        let byte_len = record.byte_len();
        let token_count = NonZeroUsize::new(usize::try_from(hit.token_count).ok()?)?;
        let reservation = snapshot_headroom::reserve_staging(byte_len)?;
        let validated = hit
            .payload
            .kv_desc_json()
            .map(serde_json::from_str::<RuntimeKvPageDesc>)
            .transpose()
            .ok()
            .and_then(|desc| {
                self.validate_payload(&record, hit.token_count, desc, None)
                    .ok()
            });
        if let Some((payload, reconstruction)) = validated {
            return Some(ReadyRestore {
                index,
                prefix_key: prefix_key_of(&identity.page_id),
                token_count,
                shape: CacheRestoreShape {
                    bytes: byte_len,
                    staging_bytes: 0,
                    chain_depth: 0,
                },
                lookup: fill_started.duration_since(started),
                fill: fill_started.elapsed(),
                payload,
                record,
                reconstruction,
                disk: None,
                reservation,
            });
        }
        // A bad host entry does not invalidate the committed disk copy.
        l2.remove(&key);
        None
    }

    fn invalidate_corrupt_l3(&self, l3: &skippy_cache::L3Tier, manifest_key: &str) {
        let _ = l3.invalidate_manifest(manifest_key);
        if let Some(l2) = &self.l2 {
            l2.invalidate_digest(manifest_key);
        }
    }

    pub(super) fn wait_for_inflight_fill(
        &self,
        waiter: skippy_cache::FillWaiter,
        identity: &PrefillKvIdentity,
        location: &L3Location,
        index: usize,
        started: Instant,
        control: Option<&CacheRuntimeContext>,
    ) -> Option<ReadyRestore> {
        let control = control?;
        control.ensure_active().ok()?;
        let location_tokens = usize::try_from(location.token_count).ok()?;
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let _cancel_guard = if let Some(token) = control.cancellation() {
            let wake = waiter.wake_handle();
            let flag = Arc::clone(&cancel_flag);
            let guard = token.register_sync_wakeup(move || {
                flag.store(true, Ordering::Release);
                wake.wake();
            });
            guard.as_ref()?;
            guard
        } else {
            None
        };
        match waiter.wait_until(Some(control.deadline()), Some(&cancel_flag)) {
            FillWaitStatus::Completed => {
                control.ensure_active().ok()?;
                if self.radix_match(identity) >= location_tokens
                    || self.longest_resident(std::slice::from_ref(identity)) >= location_tokens
                {
                    return None;
                }
                self.try_stage_l2(identity, location, index, started)
            }
            FillWaitStatus::Cancelled | FillWaitStatus::Aborted | FillWaitStatus::TimedOut => None,
        }
    }

    fn stage_source(
        &self,
        identity: &PrefillKvIdentity,
        l3: &skippy_cache::L3Tier,
        lookup: DurableRestoreLookup<'_>,
        index: usize,
        policy: RestorePolicy,
        executor: &StagingExecutor,
    ) -> StageOutcome {
        let started = Instant::now();
        let location = lookup.location;
        // A resident checkpoint must pass the native capability check
        // before probing any tier. A serialized host copy has its own
        // descriptor and can still be valid when the disk descriptor is bad.
        let native_kv_desc = if self.records_resident_prefixes() {
            let Ok(desc) = preflight_l3_kv_location(location) else {
                return StageOutcome::None;
            };
            Some(desc)
        } else {
            None
        };
        if let Some(staged) = self.try_stage_l2(identity, location, index, started) {
            return StageOutcome::Ready(Box::new(staged));
        }
        let native_kv_desc = match native_kv_desc {
            Some(desc) => desc,
            None => match preflight_l3_kv_location(location) {
                Ok(desc) => desc,
                Err(_) => return StageOutcome::None,
            },
        };
        let Some(shape) = lookup.shape else {
            return StageOutcome::None;
        };
        let Ok(location_tokens) = usize::try_from(location.token_count) else {
            return StageOutcome::None;
        };
        let Some(token_count) = NonZeroUsize::new(location_tokens) else {
            return StageOutcome::None;
        };
        let baseline_ram = location_tokens.saturating_sub(lookup.saved_prefill.get());
        let effective_prompt = identity.token_ids.len().max(location_tokens);
        let baseline_prefill = effective_prompt.saturating_sub(baseline_ram);
        let suffix_prefill = effective_prompt.saturating_sub(location_tokens);
        if policy != RestorePolicy::SplitExactBoundary
            && !self.restore_beats_marginal_prefill(
                shape,
                baseline_prefill,
                suffix_prefill,
                effective_prompt,
            )
        {
            tracing::debug!(
                namespace = %identity.namespace,
                tokens = location.token_count,
                "durable prefix left in place: its prefill is predicted faster than the restore"
            );
            return StageOutcome::None;
        }
        let claim_key = l3_fill_claim_key(l3, location);
        let leader = match self.inflight_fills.acquire_or_subscribe(&claim_key) {
            FillAcquireOutcome::Claimed(leader) => leader,
            FillAcquireOutcome::InFlight(waiter) => {
                return StageOutcome::WaitInFlight(PendingInflightWait {
                    waiter,
                    index,
                    started,
                });
            }
            FillAcquireOutcome::Saturated => return StageOutcome::None,
        };
        let prefix_key = prefix_key_of(&identity.page_id);
        let transfer_bytes = NonZeroU64::new(shape.wire_bytes.max(1)).expect("non-zero");
        let Some(slot_permit) =
            executor.try_acquire_slot(transfer_bytes, Some(prefix_key), Some(token_count))
        else {
            return StageOutcome::None;
        };
        let Some(reservation) =
            snapshot_headroom::reserve_staging(shape.bytes.max(shape.wire_bytes))
        else {
            return StageOutcome::None;
        };
        let fill_started = Instant::now();
        let load_result = l3.load_bounded_for_restore(location, shape.bytes);
        // Clear the L3ToHost slot immediately once the disk read completes;
        // queued host bytes waiting for device import do not occupy L3 I/O.
        drop(slot_permit);
        let (fill, benefit) = match load_result {
            Ok(fill) => fill,
            Err(error) => {
                if error.is::<skippy_cache::L3RestoreInvalidation>() {
                    self.invalidate_corrupt_l3(l3, &location.manifest_key);
                }
                return StageOutcome::None;
            }
        };
        if fill.token_count != location.token_count
            || fill.kv_archive != location.kv_archive
            || fill.kv_decoded_bytes != location.kv_decoded_bytes
            || (native_kv_desc.is_some() && fill.kv_desc_json != location.kv_desc_json)
        {
            self.invalidate_corrupt_l3(l3, &location.manifest_key);
            return StageOutcome::None;
        }
        let desc = match native_kv_desc {
            Some(desc) => Some(desc),
            None => match fill
                .kv_desc_json
                .as_deref()
                .map(serde_json::from_str)
                .transpose()
            {
                Ok(desc) => desc,
                Err(_) => {
                    self.invalidate_corrupt_l3(l3, &location.manifest_key);
                    return StageOutcome::None;
                }
            },
        };
        let (payload, reconstruction) =
            match self.validate_payload(&fill.payload, fill.token_count, desc, fill.kv_archive) {
                Ok(validated) => validated,
                Err(PayloadValidationFailure::Corrupt) => {
                    self.invalidate_corrupt_l3(l3, &location.manifest_key);
                    return StageOutcome::None;
                }
                Err(PayloadValidationFailure::Incompatible) => return StageOutcome::None,
            };
        StageOutcome::Ready(Box::new(ReadyRestore {
            index,
            prefix_key,
            token_count,
            shape: CacheRestoreShape {
                bytes: shape.bytes,
                staging_bytes: shape.wire_bytes,
                chain_depth: fill.chain_depth,
            },
            lookup: fill_started.duration_since(started),
            fill: fill_started.elapsed(),
            payload,
            record: fill.payload,
            reconstruction,
            disk: Some(DiskRestore {
                benefit: Some(benefit),
                chain_depth: fill.chain_depth,
                claim: Some(leader),
                manifest_key: location.manifest_key.clone(),
            }),
            reservation,
        }))
    }

    fn validate_payload(
        &self,
        record: &ExactStatePayload,
        token_count: u64,
        desc: Option<RuntimeKvPageDesc>,
        archive: Option<KvArchiveCodec>,
    ) -> std::result::Result<(ValidatedPayload, CacheBytesReconstructStats), PayloadValidationFailure>
    {
        if token_count == 0 || record.byte_len() == 0 {
            return Err(PayloadValidationFailure::Corrupt);
        }
        if !self.native_payload_is_complete(record.kind()) {
            return Err(PayloadValidationFailure::Incompatible);
        }
        match record {
            ExactStatePayload::FullState { bytes } => {
                let (state, stats) = bytes
                    .shared_bytes()
                    .map_err(|_| PayloadValidationFailure::Corrupt)?;
                Ok((ValidatedPayload::FullState(state), stats))
            }
            ExactStatePayload::KvRecurrent { kv, recurrent, .. } => {
                if !self.native_components_are_complete(kv.len(), recurrent.len(), desc.is_some())
                    || (recurrent.is_empty() && !self.dense_without_recurrent)
                {
                    return Err(PayloadValidationFailure::Incompatible);
                }
                let (recurrent, mut stats) = recurrent
                    .shared_bytes()
                    .map_err(|_| PayloadValidationFailure::Corrupt)?;
                let page = match desc {
                    Some(desc) => {
                        let (bytes, kv_stats) = kv
                            .shared_bytes()
                            .map_err(|_| PayloadValidationFailure::Corrupt)?;
                        if desc.token_start != 0 || desc.token_count != token_count {
                            return Err(PayloadValidationFailure::Corrupt);
                        }
                        if let Some(codec) = archive {
                            let raw_len = usize::try_from(desc.payload_bytes)
                                .map_err(|_| PayloadValidationFailure::Corrupt)?;
                            if !archive_valid(&bytes, raw_len, codec) {
                                return Err(PayloadValidationFailure::Corrupt);
                            }
                            if codec == KvArchiveCodec::TurboQuant
                                && skippy_runtime::validate_turboquant_kv_page(&desc, &bytes)
                                    .is_err()
                            {
                                return Err(PayloadValidationFailure::Corrupt);
                            }
                        } else {
                            desc.validate_payload(bytes.len())
                                .map_err(|_| PayloadValidationFailure::Corrupt)?;
                        }
                        add_reconstruct_stats(
                            &mut stats.reconstruct_ms,
                            &mut stats.reconstruct_bytes,
                            &mut stats.reconstruct_blocks,
                            kv_stats,
                        );
                        Some(ValidatedPage {
                            bytes,
                            desc,
                            archive,
                        })
                    }
                    None if kv.is_empty() && archive.is_none() => None,
                    None => return Err(PayloadValidationFailure::Corrupt),
                };
                if page.is_none()
                    && self
                        .loaded_memory_cache
                        .is_some_and(|caps| caps.resident && caps.resident_attention)
                {
                    return Err(PayloadValidationFailure::Incompatible);
                }
                Ok((ValidatedPayload::KvRecurrent { page, recurrent }, stats))
            }
            ExactStatePayload::RecurrentOnly { recurrent } => {
                if desc.is_some() || archive.is_some() {
                    return Err(PayloadValidationFailure::Corrupt);
                }
                if !self.native_components_are_complete(0, recurrent.len(), false) {
                    return Err(PayloadValidationFailure::Incompatible);
                }
                let (recurrent, stats) = recurrent
                    .shared_bytes()
                    .map_err(|_| PayloadValidationFailure::Corrupt)?;
                Ok((
                    ValidatedPayload::KvRecurrent {
                        page: None,
                        recurrent,
                    },
                    stats,
                ))
            }
        }
    }

    /// Price the extension before reading any segments. The bounded probe
    /// lets a previous refusal be reconsidered as the tier warms up.
    fn restore_beats_marginal_prefill(
        &self,
        shape: skippy_cache::L3RestoreShape,
        baseline_prefill_tokens: usize,
        suffix_prefill_tokens: usize,
        prompt_tokens: usize,
    ) -> bool {
        let Some(published) = self.step_cost.get() else {
            return true;
        };
        // Release the published model before any segment read.
        let cost = published
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.restore_probe.admits_marginal_restore(
            &cost,
            &CacheRestoreShape {
                bytes: shape.bytes,
                staging_bytes: shape.wire_bytes,
                chain_depth: shape.chain_depth,
            },
            baseline_prefill_tokens,
            suffix_prefill_tokens,
            prompt_tokens,
            Instant::now(),
        )
    }

    pub(super) fn import_staged(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        candidate: &RestoreCandidate<'_>,
        mut staged: ReadyRestore,
        cold_prefill_cost: Option<f64>,
    ) -> Result<Option<ImportedExactState>> {
        let Some(location) = candidate.location else {
            return Ok(None);
        };
        let identity = candidate.identity;
        let token_count = location.token_count;
        let imported = match staged.payload.import(runtime, session_id, token_count) {
            Ok(imported) => imported,
            Err(error) => {
                if is_deterministic_import_corruption(&error)
                    && let Some(disk) = &staged.disk
                    && let Some(l3) = &self.l3
                {
                    self.invalidate_corrupt_l3(l3, &disk.manifest_key);
                }
                return Err(error);
            }
        };
        let mut restored = ImportedExactState {
            page_id: identity.page_id.clone(),
            token_count: token_count as usize,
            payload_kind: staged.record.kind(),
            logical_bytes: staged.record.byte_len(),
            entries: 0,
            reconstruct_ms: staged.reconstruction.reconstruct_ms,
            reconstruct_bytes: staged.reconstruction.reconstruct_bytes,
            reconstruct_blocks: staged.reconstruction.reconstruct_blocks,
            lookup: staged.lookup,
            fill: staged.fill,
            kv_import: imported.kv,
            recurrent_import: imported.recurrent,
            source: "l2",
            rewarm_enqueued: false,
        };
        if let Some(disk) = &mut staged.disk {
            restored.source = match location.kv_archive {
                Some(KvArchiveCodec::CacheGen) => "l3-cachegen",
                Some(KvArchiveCodec::TurboQuant) => "l3-turboquant",
                None => "l3",
            };
            if let Some(shape) = candidate.shape {
                restored.logical_bytes = shape.bytes;
            }
            let staging = staged.lookup + staged.fill;
            let import = imported.kv + imported.recurrent;
            let staging_bytes = candidate
                .shape
                .map_or(restored.logical_bytes, |shape| shape.wire_bytes);
            runtime.note_restore(
                CacheRestoreShape {
                    bytes: restored.logical_bytes,
                    staging_bytes,
                    chain_depth: disk.chain_depth,
                },
                staging,
                import,
            );
            if let Some(benefit) = disk.benefit.take() {
                benefit.observe(cold_prefill_cost, staging + import);
            }
        } else if let Some(l2) = &self.l2 {
            restored.entries = l2.stats().entries as usize;
        }
        let tokens = &identity.token_ids[..restored.token_count];
        if self.records_resident_prefixes() {
            self.rewarm_resident_prefix(runtime, session_id, identity, tokens)?;
            // Resident prefix is now live on device: wake sibling waiters
            // immediately instead of delaying them behind async L2 promotion.
            if let Some(claim) = staged.disk.as_mut().and_then(|disk| disk.claim.take()) {
                claim.complete();
            }
        }
        restored.rewarm_enqueued = self.rewarm_staged(identity, location, staged);
        Ok(Some(restored))
    }

    pub(super) fn rewarm_staged(
        &self,
        identity: &PrefillKvIdentity,
        location: &L3Location,
        staged: ReadyRestore,
    ) -> bool {
        let ReadyRestore {
            record,
            payload,
            mut disk,
            reservation,
            ..
        } = staged;
        if location.kv_archive.is_some() {
            return false;
        }
        let l2_promotion_digest = disk.as_ref().and(self.l2.as_ref()).and_then(|l2| {
            l2.consider_l3_fill(
                &location.manifest_key,
                location.token_count,
                record.byte_len(),
            )
            .then(|| location.manifest_key.clone())
        });
        if self.records_resident_prefixes() && l2_promotion_digest.is_none() {
            return false;
        }
        let Some(mut admission_credit) = ExactStateAdmissionCredit::acquire(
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
        let kv_desc = match payload {
            ValidatedPayload::KvRecurrent { page, .. } => page.map(|page| page.desc),
            ValidatedPayload::FullState(_) => None,
        };
        // The recorder owns the same bytes and reservation until publication.
        admission_credit.snapshot_reservation = Some(reservation);
        matches!(
            self.enqueue_exact_state_record(PendingExactStateRecord {
                page_id: identity.page_id.clone(),
                payload: record,
                extra: ExactStateExtra { kv_desc },
                namespace: identity.namespace.clone(),
                retention_priority: identity
                    .exact_state_retention_priority(CaptureAdmission::BestEffort),
                token_ids: identity.token_ids[..location.token_count as usize].to_vec(),
                l3_fill_claim: disk.as_mut().and_then(|disk| disk.claim.take()),
                write_through_l3: false,
                l2_promotion_digest,
                l3_cost: None,
                admission_credit,
            }),
            ExactStateRecordAdmission::Queued
        )
    }
}

impl ValidatedPayload {
    fn import(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        token_count: u64,
    ) -> Result<ImportTime> {
        let mut time = ImportTime::default();
        match self {
            Self::FullState(bytes) => {
                let started = Instant::now();
                runtime.import_full_state_for_token_count(session_id, bytes, token_count)?;
                time.kv = started.elapsed();
            }
            Self::KvRecurrent { page, recurrent } => {
                if let Some(page) = page {
                    let started = Instant::now();
                    match page.archive {
                        Some(KvArchiveCodec::CacheGen) => {
                            runtime.import_cachegen_kv_page(session_id, &page.desc, &page.bytes)?
                        }
                        // The runtime streams token ranges, bounding scratch space
                        // without materializing a second full decoded checkpoint.
                        Some(KvArchiveCodec::TurboQuant) => runtime.import_turboquant_kv_page(
                            session_id,
                            &page.desc,
                            &page.bytes,
                        )?,
                        None => runtime.import_kv_page(session_id, &page.desc, &page.bytes)?,
                    }
                    time.kv = started.elapsed();
                }
                let started = Instant::now();
                if recurrent.is_empty() {
                    runtime.set_session_position(session_id, token_count)?;
                } else {
                    runtime.import_recurrent_state_for_token_count(
                        session_id,
                        recurrent,
                        token_count,
                    )?;
                }
                time.recurrent = started.elapsed();
            }
        }
        Ok(time)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn staging_executor_tracks_four_slots_and_clears_on_drop() {
        let executor = StagingExecutor::new();
        assert_eq!(executor.spawned_workers(), 0);
        let mut permits = Vec::new();
        for idx in 0..MAX_STAGING_SLOTS {
            let permit = executor
                .try_acquire_slot(
                    NonZeroU64::new((idx as u64 + 1) * 1024).unwrap(),
                    Some(PrefixKey(idx as u64)),
                    NonZeroUsize::new((idx + 1) * 64),
                )
                .expect("slot must be available");
            permits.push(permit);
        }
        assert!(
            executor
                .try_acquire_slot(NonZeroU64::new(512).unwrap(), None, None)
                .is_none(),
            "fifth concurrent slot must fail cleanly without overflow"
        );
        let mut snapshot = Vec::new();
        executor.snapshot_active_transfers(&mut snapshot);
        assert_eq!(snapshot.len(), MAX_STAGING_SLOTS);
        assert!(
            snapshot
                .iter()
                .all(|transfer| transfer.direction == TransferDirection::L3ToHost)
        );
        assert_eq!(
            executor.awaitable_tokens_for_prefix(PrefixKey(2), 32, 999),
            NonZeroUsize::new(160)
        );

        permits.remove(1);
        executor.snapshot_active_transfers(&mut snapshot);
        assert_eq!(snapshot.len(), MAX_STAGING_SLOTS - 1);
        assert!(
            executor
                .try_acquire_slot(NonZeroU64::new(512).unwrap(), Some(PrefixKey(99)), None)
                .is_some()
        );
        assert_eq!(executor.spawned_workers(), 0);
    }

    #[test]
    fn staging_executor_reuses_lazy_workers_without_exceeding_four_threads() {
        let executor = StagingExecutor::new();
        assert_eq!(executor.spawned_workers(), 0);
        for _ in 0..8 {
            let (tx, rx) = mpsc::channel();
            executor
                .try_dispatch_reader(move || {
                    let _ = tx.send(std::thread::current().id());
                })
                .ok()
                .expect("dispatch must succeed");
            rx.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        assert!(executor.spawned_workers() >= 1);
        assert!(executor.spawned_workers() <= MAX_STAGING_SLOTS);
    }

    #[test]
    fn staging_executor_spawns_additional_workers_for_burst_while_one_worker_is_idle() {
        let executor = StagingExecutor::new();
        let (warm_tx, warm_rx) = mpsc::channel();
        executor
            .try_dispatch_reader(move || {
                let _ = warm_tx.send(());
            })
            .ok()
            .expect("warmup dispatch must succeed");
        warm_rx.recv_timeout(Duration::from_secs(5)).unwrap();

        let deadline = Instant::now() + Duration::from_secs(5);
        while executor.idle_workers() == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(executor.spawned_workers(), 1);
        assert_eq!(executor.idle_workers(), 1);

        let gate = Arc::new((Mutex::new(0usize), Condvar::new()));
        let mut receivers = Vec::with_capacity(MAX_STAGING_SLOTS);
        for _ in 0..MAX_STAGING_SLOTS {
            let gate = Arc::clone(&gate);
            let (done_tx, done_rx) = mpsc::channel();
            executor
                .try_dispatch_reader(move || {
                    let (lock, cv) = &*gate;
                    let mut arrived = lock.lock().unwrap();
                    *arrived += 1;
                    if *arrived == MAX_STAGING_SLOTS {
                        cv.notify_all();
                    } else {
                        let deadline = Instant::now() + Duration::from_secs(5);
                        while *arrived < MAX_STAGING_SLOTS {
                            let remaining = deadline.saturating_duration_since(Instant::now());
                            if remaining.is_zero() {
                                break;
                            }
                            let (guard, timeout) = cv.wait_timeout(arrived, remaining).unwrap();
                            arrived = guard;
                            if timeout.timed_out() {
                                break;
                            }
                        }
                    }
                    let _ = done_tx.send(*arrived);
                })
                .ok()
                .expect("burst dispatch must succeed");
            receivers.push(done_rx);
        }

        for rx in receivers {
            let arrived = rx
                .recv_timeout(Duration::from_secs(5))
                .expect("all burst jobs must run concurrently without serialising on 1 worker");
            assert_eq!(arrived, MAX_STAGING_SLOTS);
        }
        assert_eq!(executor.spawned_workers(), MAX_STAGING_SLOTS);
    }
}
