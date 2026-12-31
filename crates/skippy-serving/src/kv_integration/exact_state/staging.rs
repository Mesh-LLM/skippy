//! Off-lock host-RAM staging for durable exact-state restores.
//!
//! Disk reads, decompression validation, and host-RAM headroom reservation run
//! before entering the scheduler's runtime lock. Every staged lease is linear
//! and RAII-owned: dropping or aborting releases its headroom reservation and
//! single-flight fill claim without evicting healthy cache entries.

use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering, fence},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::Result;
use skippy_cache::{
    CacheBytesReconstructStats, ExactStatePayload, ExactStatePayloadKind, KvArchiveCodec,
    L3LifecycleBusy, L3LoadBoundExceeded, L3Location, L3RestoreShape,
};
pub(crate) use skippy_cache::{FillAcquireOutcome, FillClaim, FillWaitOutcome, InflightFillTable};
use skippy_inference_api::InferenceResult;
use skippy_runtime::RuntimeKvPageDesc;
use skippy_scheduler::step_plan::{
    ActiveBusTransfer, CacheRestoreShape, DeviceImportOffer, DurableCandidate, HostSample,
    OnlineStepCost, PrefixKey, RestoreCandidatePlan, RestoreCandidateView, RestoreChoice,
    RestorePolicy, RestorePricingPhase, StagingOutcome, StepCostModel, StepCostTerms, StepShape,
    TransferDirection, plan_durable_probes_with_min_tokens, plan_restore_candidates,
};

use crate::frontend::iteration_scheduler::{
    CacheRuntimeContext, iteration_work::prefix_key_of, wait_for_cache_result,
};
use crate::telemetry::log_events::KvTier;

use super::restore::{self, StagedRestoreRuntime};
use super::snapshot_headroom::{self, SnapshotReservation};
use super::{
    CaptureAdmission, ExactStateAdmissionCredit, ExactStateExtra, ExactStateRecordAdmission,
    ExactStateRestore, ImportFailure, ImportFailureKind, KvStageIntegration, MAX_PREFIX_PROBES,
    PendingExactStateRecord, PrefillKvIdentity, RestoreProbe, archive_valid, l3_fill_claim_key,
    preflight_l3_kv_location,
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

/// Default worker cap for a stage's bounded off-lock durable staging pool.
pub(crate) const DEFAULT_STAGING_MAX_WORKERS: NonZeroUsize = NonZeroUsize::new(4).unwrap();

const MAX_ACTIVE_BUS_TRANSFERS: usize = 32;
const TRANSFER_SLOT_EMPTY: u8 = 0;
const TRANSFER_SLOT_WRITING: u8 = 1;
const TRANSFER_SLOT_ACTIVE: u8 = 2;

const TRANSFER_DIR_L3_TO_HOST: u8 = 0;
const TRANSFER_DIR_HOST_TO_DEVICE: u8 = 1;
const TRANSFER_DIR_DEVICE_TO_HOST: u8 = 2;

fn encode_transfer_direction(direction: TransferDirection) -> u8 {
    match direction {
        TransferDirection::L3ToHost => TRANSFER_DIR_L3_TO_HOST,
        TransferDirection::HostToDevice => TRANSFER_DIR_HOST_TO_DEVICE,
        TransferDirection::DeviceToHost => TRANSFER_DIR_DEVICE_TO_HOST,
    }
}

fn decode_transfer_direction(raw: u8) -> Option<TransferDirection> {
    match raw {
        TRANSFER_DIR_L3_TO_HOST => Some(TransferDirection::L3ToHost),
        TRANSFER_DIR_HOST_TO_DEVICE => Some(TransferDirection::HostToDevice),
        TRANSFER_DIR_DEVICE_TO_HOST => Some(TransferDirection::DeviceToHost),
        _ => None,
    }
}

#[repr(align(128))]
#[derive(Debug)]
struct AtomicTransferSlot {
    seq: AtomicU64,
    state: AtomicU8,
    direction: AtomicU8,
    bytes_remaining: AtomicU64,
    has_prefix: AtomicBool,
    prefix: AtomicU64,
    target_tokens: AtomicUsize,
}

const TRANSFER_SPIN_LIMIT: u32 = 64;

fn spin_or_yield_transfer(spins: &mut u32) {
    if *spins < TRANSFER_SPIN_LIMIT {
        *spins += 1;
        std::hint::spin_loop();
    } else {
        *spins = 0;
        thread::yield_now();
    }
}

impl AtomicTransferSlot {
    fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            state: AtomicU8::new(TRANSFER_SLOT_EMPTY),
            direction: AtomicU8::new(0),
            bytes_remaining: AtomicU64::new(0),
            has_prefix: AtomicBool::new(false),
            prefix: AtomicU64::new(0),
            target_tokens: AtomicUsize::new(0),
        }
    }

    fn read_snapshot(&self) -> Option<(ActiveBusTransfer, Option<NonZeroUsize>)> {
        let mut spins = 0u32;
        loop {
            let seq1 = self.seq.load(Ordering::Acquire);
            if seq1 & 1 != 0 {
                spin_or_yield_transfer(&mut spins);
                continue;
            }
            let state = self.state.load(Ordering::Relaxed);
            if state != TRANSFER_SLOT_ACTIVE {
                fence(Ordering::Acquire);
                if self.seq.load(Ordering::Relaxed) == seq1 {
                    return None;
                }
                spin_or_yield_transfer(&mut spins);
                continue;
            }
            let direction = decode_transfer_direction(self.direction.load(Ordering::Relaxed));
            let bytes_remaining = NonZeroU64::new(self.bytes_remaining.load(Ordering::Relaxed));
            let has_prefix = self.has_prefix.load(Ordering::Relaxed);
            let prefix = self.prefix.load(Ordering::Relaxed);
            let target_tokens = NonZeroUsize::new(self.target_tokens.load(Ordering::Relaxed));
            fence(Ordering::Acquire);
            let seq2 = self.seq.load(Ordering::Relaxed);
            if seq1 == seq2 {
                return Some((
                    ActiveBusTransfer {
                        bytes_remaining: bytes_remaining?,
                        direction: direction?,
                        prefix: has_prefix.then_some(PrefixKey(prefix)),
                    },
                    target_tokens,
                ));
            }
            spin_or_yield_transfer(&mut spins);
        }
    }
}

/// Stage-scoped lock-free registry of in-flight `L3ToHost` and `HostToDevice` transfers.
/// Shared between [`KvStageIntegration`] and the iteration scheduler's step planner.
#[derive(Debug)]
pub(crate) struct ActiveBusTransferTracker {
    slots: [AtomicTransferSlot; MAX_ACTIVE_BUS_TRANSFERS],
    overflow_count: AtomicU64,
}

impl Default for ActiveBusTransferTracker {
    fn default() -> Self {
        Self {
            slots: std::array::from_fn(|_| AtomicTransferSlot::new()),
            overflow_count: AtomicU64::new(0),
        }
    }
}

impl ActiveBusTransferTracker {
    pub(crate) fn register(
        self: &Arc<Self>,
        bytes_remaining: NonZeroU64,
        direction: TransferDirection,
        prefix: Option<PrefixKey>,
        target_tokens: Option<NonZeroUsize>,
    ) -> ActiveTransferGuard {
        for attempt in 0..2 {
            let mut saw_writing = false;
            for (idx, slot) in self.slots.iter().enumerate() {
                match slot.state.compare_exchange(
                    TRANSFER_SLOT_EMPTY,
                    TRANSFER_SLOT_WRITING,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        let seq = slot.seq.load(Ordering::Relaxed);
                        slot.seq.store(seq.wrapping_add(1), Ordering::Relaxed);
                        fence(Ordering::Release);
                        slot.direction
                            .store(encode_transfer_direction(direction), Ordering::Relaxed);
                        slot.bytes_remaining
                            .store(bytes_remaining.get(), Ordering::Relaxed);
                        slot.has_prefix.store(prefix.is_some(), Ordering::Relaxed);
                        slot.prefix
                            .store(prefix.map_or(0, |key| key.0), Ordering::Relaxed);
                        slot.target_tokens.store(
                            target_tokens.map_or(0, NonZeroUsize::get),
                            Ordering::Relaxed,
                        );
                        slot.state.store(TRANSFER_SLOT_ACTIVE, Ordering::Relaxed);
                        slot.seq.store(seq.wrapping_add(2), Ordering::Release);
                        return ActiveTransferGuard {
                            tracker: Arc::clone(self),
                            slot: Some(idx),
                        };
                    }
                    Err(TRANSFER_SLOT_WRITING) => saw_writing = true,
                    Err(_) => {}
                }
            }
            if saw_writing && attempt == 0 {
                thread::yield_now();
            } else {
                break;
            }
        }
        let prev = self.overflow_count.fetch_add(1, Ordering::Relaxed);
        let overflows = prev.saturating_add(1);
        if prev == 0 || overflows.is_power_of_two() {
            tracing::warn!(
                capacity = MAX_ACTIVE_BUS_TRANSFERS,
                overflow_count = overflows,
                ?direction,
                bytes_remaining = bytes_remaining.get(),
                "active bus transfer tracker saturated; transfer will proceed untracked"
            );
        }
        ActiveTransferGuard {
            tracker: Arc::clone(self),
            slot: None,
        }
    }

    pub(crate) fn overflow_count(&self) -> u64 {
        self.overflow_count.load(Ordering::Relaxed)
    }

    pub(crate) fn snapshot_into(&self, out: &mut Vec<ActiveBusTransfer>) {
        out.clear();
        for slot in &self.slots {
            if let Some((transfer, _)) = slot.read_snapshot() {
                out.push(transfer);
            }
        }
    }

    pub(crate) fn awaitable_tokens_for_prefix(
        &self,
        key: PrefixKey,
        current_done: usize,
        fallback_remaining: NonZeroUsize,
    ) -> Option<NonZeroUsize> {
        self.slots
            .iter()
            .filter_map(AtomicTransferSlot::read_snapshot)
            .filter(|(transfer, _)| {
                matches!(
                    transfer.direction,
                    TransferDirection::L3ToHost | TransferDirection::HostToDevice
                ) && transfer.prefix == Some(key)
            })
            .filter_map(|(_, target_tokens)| match target_tokens {
                Some(target) => NonZeroUsize::new(target.get().saturating_sub(current_done)),
                None => Some(fallback_remaining),
            })
            .max()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| slot.read_snapshot().is_some())
            .count()
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Move-only RAII guard clearing an active transfer slot from [`ActiveBusTransferTracker`] on drop.
#[derive(Debug)]
pub(crate) struct ActiveTransferGuard {
    tracker: Arc<ActiveBusTransferTracker>,
    slot: Option<usize>,
}

impl Drop for ActiveTransferGuard {
    fn drop(&mut self) {
        if let Some(idx) = self.slot.take() {
            let slot = &self.tracker.slots[idx];
            let seq = slot.seq.load(Ordering::Relaxed);
            slot.seq.store(seq.wrapping_add(1), Ordering::Relaxed);
            fence(Ordering::Release);
            slot.state.store(TRANSFER_SLOT_WRITING, Ordering::Relaxed);
            slot.bytes_remaining.store(0, Ordering::Relaxed);
            slot.has_prefix.store(false, Ordering::Relaxed);
            slot.prefix.store(0, Ordering::Relaxed);
            slot.target_tokens.store(0, Ordering::Relaxed);
            slot.seq.store(seq.wrapping_add(2), Ordering::Release);
            slot.state.store(TRANSFER_SLOT_EMPTY, Ordering::Release);
        }
    }
}

type StagingJob = Box<dyn FnOnce() + Send + 'static>;

struct WorkerHandle {
    tx: mpsc::SyncSender<StagingJob>,
    join: Option<thread::JoinHandle<()>>,
}

struct WorkerSlot {
    busy: Arc<AtomicBool>,
    worker: Mutex<Option<WorkerHandle>>,
}

impl WorkerSlot {
    fn new() -> Self {
        Self {
            busy: Arc::new(AtomicBool::new(false)),
            worker: Mutex::new(None),
        }
    }

    fn try_send_job(&self, index: usize, job: StagingJob) -> Result<(), StagingJob> {
        let mut guard = self
            .worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_none() {
            let (tx, rx) = mpsc::sync_channel::<StagingJob>(1);
            let busy = Arc::clone(&self.busy);
            match thread::Builder::new()
                .name(format!("skippy-staging-worker-{index}"))
                .spawn(move || run_staging_worker(rx, busy))
            {
                Ok(join) => {
                    *guard = Some(WorkerHandle {
                        tx,
                        join: Some(join),
                    });
                }
                Err(_) => return Err(job),
            }
        }
        let handle = guard.as_ref().expect("worker initialized above");
        match handle.tx.try_send(job) {
            Ok(()) => Ok(()),
            Err(mpsc::TrySendError::Full(returned)) => Err(returned),
            Err(mpsc::TrySendError::Disconnected(returned)) => {
                // Worker exited unexpectedly; clear handle so a later caller can respawn.
                *guard = None;
                Err(returned)
            }
        }
    }
}

/// Stage-scoped lazy bounded worker pool for off-lock durable staging.
///
/// Dropping `StagingPool` closes every worker channel so workers exit cleanly
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StagingPausePoint {
    BeforeL3Locate,
    BeforeL3Load,
}

#[cfg(test)]
struct TestStagingGate {
    point: StagingPausePoint,
    entered_tx: mpsc::SyncSender<()>,
    release_rx: mpsc::Receiver<()>,
}

#[cfg(test)]
pub(crate) struct TestStagingPauseHandle {
    entered_rx: mpsc::Receiver<()>,
    release_tx: Option<mpsc::SyncSender<()>>,
}

#[cfg(test)]
impl TestStagingPauseHandle {
    pub(crate) fn wait_until_entered(&self, timeout: Duration) {
        self.entered_rx
            .recv_timeout(timeout)
            .expect("staging worker never reached test pause point");
    }

    pub(crate) fn release(mut self) {
        if let Some(tx) = self.release_tx.take() {
            let _ = tx.send(());
        }
    }
}

#[cfg(test)]
impl Drop for TestStagingPauseHandle {
    fn drop(&mut self) {
        if let Some(tx) = self.release_tx.take() {
            let _ = tx.send(());
        }
    }
}

/// on `RecvError` without blocking on a worker holding the last `Arc<KvStageIntegration>`.
pub(crate) struct StagingPool {
    max_workers: NonZeroUsize,
    slots: Vec<WorkerSlot>,
    #[cfg(test)]
    test_pause: std::sync::Mutex<Option<TestStagingGate>>,
}

impl std::fmt::Debug for StagingPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StagingPool")
            .field("max_workers", &self.max_workers)
            .finish()
    }
}

impl StagingPool {
    pub(crate) fn new(max_workers: NonZeroUsize) -> Self {
        let slots = (0..max_workers.get()).map(|_| WorkerSlot::new()).collect();
        Self {
            max_workers,
            slots,
            #[cfg(test)]
            test_pause: std::sync::Mutex::new(None),
        }
    }

    #[cfg(test)]
    pub(crate) fn arm_test_pause(&self, point: StagingPausePoint) -> TestStagingPauseHandle {
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        *self
            .test_pause
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(TestStagingGate {
            point,
            entered_tx,
            release_rx,
        });
        TestStagingPauseHandle {
            entered_rx,
            release_tx: Some(release_tx),
        }
    }

    #[cfg(test)]
    fn pause_at(&self, point: StagingPausePoint) {
        let gate = {
            let mut guard = self
                .test_pause
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard
                .as_ref()
                .is_some_and(|gate| gate.point == point)
                .then(|| guard.take())
                .flatten()
        };
        if let Some(gate) = gate {
            let _ = gate.entered_tx.send(());
            let _ = gate.release_rx.recv();
        }
    }

    pub(crate) fn max_workers(&self) -> NonZeroUsize {
        self.max_workers
    }

    #[cfg(test)]
    pub(crate) fn is_idle(&self) -> bool {
        self.slots
            .iter()
            .all(|slot| !slot.busy.load(Ordering::Acquire))
    }

    pub(crate) fn try_submit(&self, mut job: StagingJob) -> Result<(), StagingJob> {
        for (index, slot) in self.slots.iter().enumerate() {
            if slot
                .busy
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                continue;
            }
            match slot.try_send_job(index, job) {
                Ok(()) => return Ok(()),
                Err(returned) => {
                    slot.busy.store(false, Ordering::Release);
                    job = returned;
                }
            }
        }
        Err(job)
    }
}

impl Drop for StagingPool {
    fn drop(&mut self) {
        let mut joins = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            if let Some(mut handle) = slot
                .worker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
            {
                drop(handle.tx);
                if let Some(join) = handle.join.take() {
                    joins.push(join);
                }
            }
        }
        let current = thread::current().id();
        for join in joins {
            if join.thread().id() != current {
                let _ = join.join();
            }
        }
    }
}

fn run_staging_worker(rx: mpsc::Receiver<StagingJob>, busy: Arc<AtomicBool>) {
    struct ClearBusy<'a>(&'a AtomicBool);
    impl Drop for ClearBusy<'_> {
        fn drop(&mut self) {
            self.0.store(false, Ordering::Release);
        }
    }

    while let Ok(job) = rx.recv() {
        let _clear = ClearBusy(&busy);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
    }
}

enum DurableStagingStep {
    Ready(Box<PreparedStagedRestore>),
    AwaitInFlight(PendingInflightWait),
}

struct PendingInflightWait {
    claim_key: String,
    index: usize,
    identities: Vec<PrefillKvIdentity>,
    locations: Vec<Option<L3Location>>,
    shared_durable_fallback: bool,
    policy: RestorePolicy,
    shape: L3RestoreShape,
    token_count: NonZeroUsize,
    lookup: Duration,
    prep_started: Instant,
}

enum StageCandidateOutcome {
    Staged(Box<StagingLease>),
    AwaitInFlight(String),
    None,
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

    pub(crate) fn prefix_key(&self) -> PrefixKey {
        self.prefix_key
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
        reservation_counter: &'static AtomicU64,
        claims: &Arc<InflightFillTable>,
        claim_key: &str,
    ) -> PreparedStagedRestore {
        let FillAcquireOutcome::Claimed(claim) = claims.try_acquire(claim_key) else {
            panic!("test fill claim key should be free");
        };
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
            shape: CacheRestoreShape::uniform(reserved_bytes, 0),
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
                let mut claim = claim;
                if let Some(claim) = claim.as_mut() {
                    claim.mark_committed();
                }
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
                if source == StagedSource::L2 {
                    if let Some(l2) = &kv.l2 {
                        if let Some(l2_key) = &l2_key {
                            l2.remove(l2_key.as_str());
                        }
                        l2.invalidate_digest(&manifest_key);
                    }
                } else {
                    kv.invalidate_corrupt_durable(
                        l2_key.as_ref().map(L2Key::as_str),
                        &manifest_key,
                    );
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

    fn predict_staging(&self, shape: &CacheRestoreShape) -> Duration {
        self.cost
            .map_or(Duration::ZERO, |cost| cost.predict_staging(shape))
    }

    fn predict_import(&self, shape: &CacheRestoreShape) -> Duration {
        self.cost
            .map_or(Duration::ZERO, |cost| cost.predict_import(shape))
    }

    fn predict_restore(&self, shape: &CacheRestoreShape) -> Duration {
        self.cost
            .map_or(Duration::ZERO, |cost| cost.predict_restore(shape))
    }

    fn restore_beats_marginal_prefill(
        &self,
        restore: &CacheRestoreShape,
        baseline_prefill_tokens: usize,
        suffix_prefill_tokens: usize,
        deepest_context: usize,
    ) -> bool {
        if baseline_prefill_tokens <= suffix_prefill_tokens {
            return false;
        }
        let Some(cost) = self.cost else {
            return true;
        };
        self.probe.admits_marginal_restore(
            cost,
            restore,
            baseline_prefill_tokens,
            suffix_prefill_tokens,
            deepest_context,
            self.now,
        )
    }

    fn import_beats_marginal_prefill(
        &self,
        restore: &CacheRestoreShape,
        baseline_prefill_tokens: usize,
        suffix_prefill_tokens: usize,
        deepest_context: usize,
    ) -> bool {
        if baseline_prefill_tokens <= suffix_prefill_tokens {
            return false;
        }
        let Some(cost) = self.cost else {
            return true;
        };
        cost.import_beats_marginal_prefill(
            restore,
            baseline_prefill_tokens,
            suffix_prefill_tokens,
            deepest_context,
        )
    }

    fn restore_beats_prefill(
        &self,
        restore: &CacheRestoreShape,
        prefill_tokens: usize,
        deepest_context: usize,
    ) -> bool {
        self.restore_beats_marginal_prefill(restore, prefill_tokens, 0, deepest_context)
    }

    fn import_beats_prefill(
        &self,
        restore: &CacheRestoreShape,
        prefill_tokens: usize,
        deepest_context: usize,
    ) -> bool {
        self.import_beats_marginal_prefill(restore, prefill_tokens, 0, deepest_context)
    }
}

/// Only corruption or missing-manifest/segment errors justify invalidating L2's
/// digest mirror; size-bound refusals and transient lifecycle/IO errors do not.
fn should_invalidate_l2_on_l3_load_error(error: &anyhow::Error) -> bool {
    if error
        .chain()
        .any(|cause| cause.is::<L3LoadBoundExceeded>() || cause.is::<L3LifecycleBusy>())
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

    fn min_shared_prefix_tokens(&self) -> NonZeroUsize {
        usize::try_from(self.checkpoint_policy.min_tokens)
            .ok()
            .and_then(NonZeroUsize::new)
            .unwrap_or(NonZeroUsize::MIN)
    }

    fn invalidate_corrupt_durable(&self, l2_key: Option<&str>, manifest_key: &str) {
        if let Some(l2) = &self.l2 {
            if let Some(l2_key) = l2_key {
                l2.remove(l2_key);
            }
            l2.invalidate_digest(manifest_key);
        }
        if let Some(l3) = &self.l3 {
            let _ = l3.invalidate_manifest(manifest_key);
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
        if !self.should_lookup() || self.exact_state_payload().is_none() || self.l3.is_none() {
            return PreparedStagedRestore {
                policy,
                identities: identities.to_vec(),
                locations: vec![None; identities.len()],
                lease: None,
                preparation_time: prep_started.elapsed(),
            };
        }
        let views = self.snapshot_ram_candidates(identities, shared_durable_fallback);
        let probes =
            plan_durable_probes_with_min_tokens(&views, policy, self.min_shared_prefix_tokens());
        if probes.is_empty() {
            return PreparedStagedRestore {
                policy,
                identities: identities.to_vec(),
                locations: vec![None; identities.len()],
                lease: None,
                preparation_time: prep_started.elapsed(),
            };
        }
        match self
            .run_durable_staging(
                identities.to_vec(),
                views,
                probes,
                shared_durable_fallback,
                policy,
                prep_started,
                None,
            )
            .expect("uncancellable stage_exact_state_restore cannot return cancel/deadline error")
        {
            DurableStagingStep::Ready(prepared) => *prepared,
            DurableStagingStep::AwaitInFlight(_) => {
                unreachable!("uncancellable stage_exact_state_restore never awaits inflight fills")
            }
        }
    }

    /// Stage a durable restore on this stage's bounded cancellable staging pool.
    ///
    /// Runs cheap RAM/radix planning synchronously first; if no durable probes
    /// are needed or the staging pool is saturated, returns immediately with a
    /// real `preparation_time` (shedding gracefully to RAM-only on saturation).
    /// When a durable probe runs on the pool, cancellation or deadline expiry
    /// returns immediately while the worker retains `FillClaim`,
    /// `SnapshotReservation`, and `ActiveTransferGuard` until OS I/O finishes.
    /// Sibling waiters coalesce on the caller thread so waiting siblings never
    /// occupy bounded `StagingPool` I/O worker slots.
    pub(crate) fn stage_exact_state_restore_for_request(
        self: &Arc<Self>,
        identities: &[PrefillKvIdentity],
        shared_durable_fallback: bool,
        policy: RestorePolicy,
        control: &CacheRuntimeContext,
    ) -> InferenceResult<PreparedStagedRestore> {
        let prep_started = Instant::now();
        control.ensure_active()?;

        if !self.should_lookup() || self.exact_state_payload().is_none() || self.l3.is_none() {
            return Ok(PreparedStagedRestore {
                policy,
                identities: identities.to_vec(),
                locations: vec![None; identities.len()],
                lease: None,
                preparation_time: prep_started.elapsed(),
            });
        }

        let views = self.snapshot_ram_candidates(identities, shared_durable_fallback);
        let probes =
            plan_durable_probes_with_min_tokens(&views, policy, self.min_shared_prefix_tokens());
        if probes.is_empty() {
            return Ok(PreparedStagedRestore {
                policy,
                identities: identities.to_vec(),
                locations: vec![None; identities.len()],
                lease: None,
                preparation_time: prep_started.elapsed(),
            });
        }

        let (tx, rx) = mpsc::sync_channel::<InferenceResult<DurableStagingStep>>(1);
        let kv = Arc::clone(self);
        let job_identities = identities.to_vec();
        let job_control = control.clone();
        let job: StagingJob = Box::new(move || {
            let result = kv.run_durable_staging(
                job_identities,
                views,
                probes,
                shared_durable_fallback,
                policy,
                prep_started,
                Some(&job_control),
            );
            let _ = tx.send(result);
        });

        if self.staging_pool.try_submit(job).is_err() {
            tracing::debug!(
                max_workers = self.staging_pool.max_workers().get(),
                "staging pool saturated; shedding durable restore to RAM-only"
            );
            return Ok(PreparedStagedRestore {
                policy,
                identities: identities.to_vec(),
                locations: vec![None; identities.len()],
                lease: None,
                preparation_time: prep_started.elapsed(),
            });
        }

        match wait_for_cache_result(rx, control, "kv staging worker stopped")? {
            DurableStagingStep::Ready(prepared) => Ok(*prepared),
            DurableStagingStep::AwaitInFlight(pending) => {
                self.finish_awaited_inflight_fill(pending, control)
            }
        }
    }

    fn finish_awaited_inflight_fill(
        &self,
        pending: PendingInflightWait,
        control: &CacheRuntimeContext,
    ) -> InferenceResult<PreparedStagedRestore> {
        let PendingInflightWait {
            claim_key,
            index,
            identities,
            locations,
            shared_durable_fallback,
            policy,
            shape,
            token_count,
            lookup,
            prep_started,
        } = pending;
        let outcome = self.inflight_fills.wait_for_release(&claim_key, || {
            control.ensure_active()?;
            Ok(control.deadline().saturating_duration_since(Instant::now()))
        })?;
        let lease = if outcome == FillWaitOutcome::Completed {
            let identity = &identities[index];
            let refreshed = self
                .snapshot_ram_candidates(std::slice::from_ref(identity), shared_durable_fallback);
            let ram_covers = refreshed.first().is_some_and(|view| {
                view.radix_tokens.max(view.resident_tokens) >= token_count.get()
            });
            if !ram_covers
                && let Some(location) = locations[index].as_ref()
                && location.kv_archive.is_none()
                && let Some(l2) = &self.l2
            {
                self.try_stage_from_l2(index, identity, l2, location, shape, token_count, lookup)
                    .ok()
            } else {
                None
            }
        } else {
            None
        };
        Ok(PreparedStagedRestore {
            policy,
            identities,
            locations,
            lease,
            preparation_time: prep_started.elapsed(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_durable_staging(
        &self,
        identities: Vec<PrefillKvIdentity>,
        mut views: Vec<RestoreCandidateView>,
        probes: Vec<skippy_scheduler::step_plan::DurableProbePlan>,
        shared_durable_fallback: bool,
        policy: RestorePolicy,
        prep_started: Instant,
        control: Option<&CacheRuntimeContext>,
    ) -> InferenceResult<DurableStagingStep> {
        let mut locations = vec![None; identities.len()];
        let mut shapes = vec![None; identities.len()];
        let lookup_started = Instant::now();
        let l3 = self.l3.as_ref().expect("l3 checked by caller");
        for probe in probes {
            if let Some(ctrl) = control {
                ctrl.ensure_active()?;
            }
            let identity = &identities[probe.index];
            let tokens = if shared_durable_fallback {
                self.durable_exact_lookup_token_ids(&identity.token_ids)
            } else {
                &identity.token_ids
            };
            #[cfg(test)]
            self.staging_pool
                .pause_at(StagingPausePoint::BeforeL3Locate);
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
                && self.meets_shared_prefix_min_tokens(token_count.get())
            {
                views[probe.index].durable = Some(DurableCandidate {
                    token_count,
                    shape: CacheRestoreShape::archived(
                        shape.bytes,
                        shape.wire_bytes,
                        shape.chain_depth,
                    ),
                });
            }
            locations[probe.index] = location;
            shapes[probe.index] = shape;
        }
        let lookup_time = lookup_started.elapsed();
        if let Some(ctrl) = control {
            ctrl.ensure_active()?;
        }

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
                    (Some(location), Some(shape)) => match self.stage_durable_candidate(
                        index,
                        &identities[index],
                        l3,
                        location,
                        shape,
                        token_count,
                        lookup_time,
                        control,
                    )? {
                        StageCandidateOutcome::Staged(lease) => Some(*lease),
                        StageCandidateOutcome::None => None,
                        StageCandidateOutcome::AwaitInFlight(claim_key) => {
                            return Ok(DurableStagingStep::AwaitInFlight(PendingInflightWait {
                                claim_key,
                                index,
                                identities,
                                locations,
                                shared_durable_fallback,
                                policy,
                                shape,
                                token_count,
                                lookup: lookup_time,
                                prep_started,
                            }));
                        }
                    },
                    _ => None,
                }
            }
            _ => None,
        };

        Ok(DurableStagingStep::Ready(Box::new(PreparedStagedRestore {
            policy,
            identities,
            locations,
            lease,
            preparation_time: prep_started.elapsed(),
        })))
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
        let transfer_guard = NonZeroU64::new(staged.shape().bytes).map(|bytes| {
            self.active_transfers().register(
                bytes,
                TransferDirection::HostToDevice,
                Some(staged.prefix_key()),
                Some(staged.staged_tokens()),
            )
        });
        let import_result =
            self.import_validated_payload(runtime, session_id, token_count, staged.payload());
        drop(transfer_guard);
        let (kv_import_ms, recurrent_import_ms) = match import_result {
            Ok(timings) => timings,
            Err(failure) => {
                let outcome = match failure.kind {
                    ImportFailureKind::CorruptPayload => StagingOutcome::CorruptPayload,
                    ImportFailureKind::Transient => StagingOutcome::TransientAbort,
                };
                staged.resolve(outcome, self);
                return Err(failure.error);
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
        // sample, or rewarm side effect. A history failure is always transient
        // (never evicts L2/L3).
        let mut restored = match restore::finish_restore(runtime, session_id, identity, restored) {
            Ok(restored) => restored,
            Err(error) => {
                staged.resolve(StagingOutcome::TransientAbort, self);
                return Err(error);
            }
        };

        let committed = staged
            .resolve(StagingOutcome::Commit, self)
            .expect("StagingOutcome::Commit always yields CommittedStaging");
        let staging_sample = (committed.source != StagedSource::L2).then_some(committed.fill);
        runtime.note_restore(committed.shape, staging_sample, import_took);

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
    ) -> std::result::Result<(f64, f64), ImportFailure> {
        runtime
            .ensure_session_lane(session_id)
            .map_err(ImportFailure::transient)?;
        match payload {
            ValidatedPayload::FullState(bytes) => {
                let started = Instant::now();
                runtime
                    .import_full_state_for_token_count(session_id, bytes.as_ref(), token_count)
                    .map_err(ImportFailure::from_payload_import)?;
                Ok((started.elapsed().as_secs_f64() * 1000.0, 0.0))
            }
            ValidatedPayload::KvRecurrent { page, recurrent } => {
                let kv_import_ms = if let Some(page) = page {
                    if page.desc.has_sliding_window_component() {
                        let pos = runtime
                            .canonical_session_position(session_id)
                            .map_err(ImportFailure::transient)?;
                        if pos != 0 {
                            return Err(ImportFailure::transient(anyhow::anyhow!(
                                "composite ISWA KV page import requires a fresh session"
                            )));
                        }
                    }
                    let started = Instant::now();
                    match page.archive {
                        Some(KvArchiveCodec::CacheGen) => {
                            runtime
                                .import_cachegen_kv_page(
                                    session_id,
                                    &page.desc,
                                    page.bytes.as_ref(),
                                )
                                .map_err(ImportFailure::from_payload_import)?;
                        }
                        Some(KvArchiveCodec::TurboQuant) => {
                            runtime
                                .import_turboquant_kv_page(
                                    session_id,
                                    &page.desc,
                                    page.bytes.as_ref(),
                                )
                                .map_err(ImportFailure::from_payload_import)?;
                        }
                        None => {
                            runtime
                                .import_kv_page(session_id, &page.desc, page.bytes.as_ref())
                                .map_err(ImportFailure::from_payload_import)?;
                        }
                    }
                    started.elapsed().as_secs_f64() * 1000.0
                } else {
                    0.0
                };
                let started = Instant::now();
                if recurrent.is_empty() {
                    runtime
                        .set_session_position(session_id, token_count)
                        .map_err(ImportFailure::transient)?;
                } else {
                    runtime
                        .import_recurrent_state_for_token_count(
                            session_id,
                            recurrent.as_ref(),
                            token_count,
                        )
                        .map_err(ImportFailure::from_payload_import)?;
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
            if let Some(claim) = committed.claim.as_mut() {
                claim.set_outcome(FillWaitOutcome::Aborted);
            }
            return false;
        };
        let resident = self.records_resident_prefixes();
        let resident_rewarmed = resident
            && runtime
                .rewarm_resident_prefix(self, session_id, identity, tokens)
                .is_ok();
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
            if !resident_rewarmed && let Some(claim) = committed.claim.as_mut() {
                claim.set_outcome(FillWaitOutcome::Aborted);
            }
            return false;
        }
        let Some(admission_credit) = ExactStateAdmissionCredit::acquire(
            self.exact_state_admission_budget,
            &self.admission_outstanding,
            &self.admission_best_effort_outstanding,
            CaptureAdmission::BestEffort,
        ) else {
            if !resident_rewarmed && let Some(claim) = committed.claim.as_mut() {
                claim.set_outcome(FillWaitOutcome::Aborted);
            }
            return false;
        };
        if !self.try_begin_record(&identity.page_id) {
            if !resident_rewarmed && let Some(claim) = committed.claim.as_mut() {
                claim.set_outcome(FillWaitOutcome::Aborted);
            }
            return false;
        }
        let mut claim = committed.claim.take();
        if !resident_rewarmed && let Some(claim) = claim.as_mut() {
            claim.set_outcome(FillWaitOutcome::Aborted);
        }
        matches!(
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
                l3_fill_claim: claim,
                write_through_l3: false,
                l2_promotion_digest,
                l3_cost: None,
                admission_credit,
            }),
            ExactStateRecordAdmission::Queued
        )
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
                    return Err(last_error);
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
        control: Option<&CacheRuntimeContext>,
    ) -> InferenceResult<StageCandidateOutcome> {
        let Ok(native_kv_desc) = preflight_l3_kv_location(location) else {
            return Ok(StageCandidateOutcome::None);
        };

        if location.kv_archive.is_none()
            && let Some(l2) = &self.l2
        {
            match self.try_stage_from_l2(index, identity, l2, location, shape, token_count, lookup)
            {
                Ok(lease) => return Ok(StageCandidateOutcome::Staged(Box::new(lease))),
                Err(L2StageMiss::HeadroomRefused) => return Ok(StageCandidateOutcome::None),
                Err(L2StageMiss::MissOrEvicted) => {}
            }
        }

        // Lossy archives on non-resident stages never publish to L1/L2, so
        // coalescing siblings behind InflightFillTable would starve them into
        // cold prefills.
        let coalesce_fill = location.kv_archive.is_none() || self.records_resident_prefixes();
        let claim = if coalesce_fill {
            let claim_key = l3_fill_claim_key(l3, location);
            match self.inflight_fills.try_acquire(&claim_key) {
                FillAcquireOutcome::Claimed(claim) => Some(claim),
                FillAcquireOutcome::InFlight => {
                    if control.is_some() {
                        return Ok(StageCandidateOutcome::AwaitInFlight(claim_key));
                    }
                    return Ok(StageCandidateOutcome::None);
                }
                FillAcquireOutcome::Saturated => {
                    tracing::debug!(
                        claim_key = %claim_key,
                        saturated_count = self.inflight_fills.saturated_count(),
                        "single-flight L3 fill table saturated; skipping durable stage"
                    );
                    return Ok(StageCandidateOutcome::None);
                }
            }
        } else {
            None
        };
        let stage_wire_bytes = shape.wire_bytes.max(1);
        let Some(reservation) = snapshot_headroom::reserve_staging(stage_wire_bytes) else {
            return Ok(StageCandidateOutcome::None);
        };
        let transfer_guard = NonZeroU64::new(shape.wire_bytes).map(|bytes| {
            self.active_transfers().register(
                bytes,
                TransferDirection::L3ToHost,
                Some(prefix_key_of(&location.prefix_key)),
                Some(token_count),
            )
        });
        let fill_started = Instant::now();
        #[cfg(test)]
        self.staging_pool.pause_at(StagingPausePoint::BeforeL3Load);
        let fill_result = l3.load_bounded_for_restore(location, shape.bytes.max(shape.wire_bytes));
        drop(transfer_guard);
        let fill = match fill_result {
            Ok(fill) => fill,
            Err(error) => {
                if should_invalidate_l2_on_l3_load_error(&error)
                    && let Some(l2) = &self.l2
                {
                    l2.invalidate_digest(&location.manifest_key);
                }
                return Ok(StageCandidateOutcome::None);
            }
        };
        let fill_time = fill_started.elapsed();
        if let Some(ctrl) = control {
            ctrl.ensure_active()?;
        }

        if fill.payload.byte_len() == 0 || fill.token_count != location.token_count {
            self.invalidate_corrupt_durable(None, &location.manifest_key);
            return Ok(StageCandidateOutcome::None);
        }
        if (location.native_kv_passthrough || location.kv_archive.is_some())
            && (fill.kv_desc_json != location.kv_desc_json
                || fill.kv_archive != location.kv_archive
                || fill.kv_decoded_bytes != location.kv_decoded_bytes)
        {
            self.invalidate_corrupt_durable(None, &location.manifest_key);
            return Ok(StageCandidateOutcome::None);
        }
        if !self.native_payload_is_complete(fill.payload.kind()) {
            return Ok(StageCandidateOutcome::None);
        }
        let kv_desc = match native_kv_desc {
            Some(desc) => Some(desc),
            None => match fill.kv_desc_json.as_deref() {
                Some(json) => match serde_json::from_str::<RuntimeKvPageDesc>(json) {
                    Ok(desc) => Some(desc),
                    Err(_) => {
                        self.invalidate_corrupt_durable(None, &location.manifest_key);
                        return Ok(StageCandidateOutcome::None);
                    }
                },
                None => None,
            },
        };
        let Some((payload, reconstruct, kv_room_tokens)) =
            self.validate_staged_payload(&fill.payload, kv_desc, fill.kv_archive, token_count)
        else {
            self.invalidate_corrupt_durable(None, &location.manifest_key);
            return Ok(StageCandidateOutcome::None);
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
        Ok(StageCandidateOutcome::Staged(Box::new(StagingLease {
            index,
            prefix_key: prefix_key_of(&location.prefix_key),
            token_count,
            kv_room_tokens,
            shape: CacheRestoreShape::archived(logical_bytes, fill.payload_bytes, fill.chain_depth),
            source,
            lookup,
            fill: fill_time,
            payload,
            record: fill.payload,
            l2_key: None,
            manifest_key: location.manifest_key.clone(),
            chained: fill.chained,
            reconstruct,
            claim,
            reservation,
        })))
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
            shape: CacheRestoreShape::uniform(logical_bytes, 0),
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
                        let valid = match archive {
                            Some(KvArchiveCodec::TurboQuant) => {
                                skippy_runtime::validate_turboquant_kv_page(&desc, &kv_shared)
                                    .is_ok()
                            }
                            Some(codec) => usize::try_from(desc.payload_bytes)
                                .ok()
                                .is_some_and(|raw_len| archive_valid(&kv_shared, raw_len, codec)),
                            None => desc.validate_payload(kv_shared.len()).is_ok(),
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
            ExactStatePayload::RecurrentOnly { recurrent } => {
                if kv_desc.is_some() || archive.is_some() {
                    return None;
                }
                let (rec_shared, stats) = recurrent.shared_bytes().ok()?;
                if rec_shared.is_empty()
                    || !self.native_components_are_complete(0, rec_shared.len() as u64, false)
                    || self
                        .loaded_memory_cache
                        .is_some_and(|caps| caps.resident && caps.resident_attention)
                {
                    return None;
                }
                Some((
                    ValidatedPayload::KvRecurrent {
                        page: None,
                        recurrent: rec_shared,
                    },
                    stats,
                    0,
                ))
            }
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
        assert_eq!(kv.inflight_fills.len(), 1);
        drop(lease);
        assert!(kv.inflight_fills.is_empty());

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
        let claim = committed.claim.take().expect("commit hands off claim");
        drop(committed);
        let claim_key = l3_fill_claim_key(l3, &loc);
        assert!(kv.inflight_fills.contains(&claim_key));
        drop(claim);
        assert!(kv.inflight_fills.is_empty());

        root.close().unwrap();
    }

    #[test]
    fn corrupt_l2_entry_is_evicted_and_falls_back_to_l3() {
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

        // SplitBoundary extends past a partial 4-token radix hit to stage the full 8-token boundary.
        let split_partial = kv.stage_exact_state_restore(
            std::slice::from_ref(&identity),
            false,
            RestorePolicy::SplitBoundary,
        );
        assert_eq!(
            split_partial.lease().map(|lease| lease.token_count.get()),
            Some(8)
        );
        drop(split_partial);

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

        // Once radix covers the full prompt boundary, SplitBoundary skips L3 probing/staging.
        insert_radix(&kv, &identity, 8);
        let split_full = kv.stage_exact_state_restore(
            std::slice::from_ref(&identity),
            false,
            RestorePolicy::SplitBoundary,
        );
        assert!(split_full.lease.is_none());
        assert!(split_full.locations[0].is_none());
        root.close().unwrap();
    }

    #[derive(Default)]
    struct TestRestoreRuntime {
        position: u64,
        rollback_position: u64,
        rollbacks: usize,
        fail_lane_acquire: Option<String>,
        fail_kv_imports: std::collections::VecDeque<Result<()>>,
        fail_set_session_positions: std::collections::VecDeque<Result<()>>,
        fail_token_history: Option<String>,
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

        fn ensure_session_lane(&mut self, _session_id: &str) -> Result<()> {
            if let Some(message) = &self.fail_lane_acquire {
                anyhow::bail!("{message}");
            }
            Ok(())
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
            if let Some(outcome) = self.fail_kv_imports.pop_front() {
                outcome?;
            }
            self.position = self.position.max(desc.token_start + desc.token_count);
            Ok(())
        }

        fn import_turboquant_kv_page(
            &mut self,
            _session_id: &str,
            desc: &RuntimeKvPageDesc,
            _archive: &[u8],
        ) -> Result<()> {
            if let Some(outcome) = self.fail_kv_imports.pop_front() {
                outcome?;
            }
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
            if let Some(outcome) = self.fail_set_session_positions.pop_front() {
                outcome?;
            }
            self.position = token_count;
            Ok(())
        }

        fn restore_token_history(&mut self, _session_id: &str, _tokens: &[i32]) -> Result<()> {
            if let Some(message) = &self.fail_token_history {
                anyhow::bail!("{message}");
            }
            Ok(())
        }

        fn note_restore(
            &mut self,
            shape: CacheRestoreShape,
            staging: Option<Duration>,
            import: Duration,
        ) {
            self.restore_samples
                .push((shape, staging.unwrap_or(Duration::ZERO), import));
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
        assert!(kv.inflight_fills.is_empty());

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
        assert!(outcome.recovered_exact_error.is_some());
        assert!(kv.inflight_fills.is_empty());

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
        assert_eq!(kv.inflight_fills.len(), 1);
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
        assert!(kv.inflight_fills.is_empty());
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
            fail_token_history: Some("injected token history failure".to_string()),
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
        assert!(kv.inflight_fills.is_empty());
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
        assert!(kv.inflight_fills.is_empty());
        root.close().unwrap();
    }

    #[test]
    fn typed_import_failure_ignores_misleading_error_substrings() {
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

        // 1. finish_restore failure mentioning "token position mismatch" is
        // always Transient and must preserve the healthy L2 entry.
        let prepared = kv.stage_exact_state_restore(
            std::slice::from_ref(&identity),
            false,
            RestorePolicy::SplitBoundary,
        );
        assert_eq!(
            prepared.lease().expect("staged from L2").source(),
            StagedSource::L2
        );
        let mut history_runtime = TestRestoreRuntime {
            fail_token_history: Some("token position mismatch".to_string()),
            ..TestRestoreRuntime::default()
        };
        let err = kv
            .restore_staged_exact_state_with(&mut history_runtime, "sess", prepared, None)
            .expect_err("finish_restore failure must propagate");
        assert!(format!("{err:#}").contains("token position mismatch"));
        assert!(
            kv.l2.as_ref().unwrap().get(&identity, &loc).is_some(),
            "finish_restore error with 'mismatch' must stay Transient and preserve L2"
        );

        // 2. Lane acquisition failure mentioning "invalid corrupt" is Transient
        // and must preserve the healthy L2 entry.
        let prepared = kv.stage_exact_state_restore(
            std::slice::from_ref(&identity),
            false,
            RestorePolicy::SplitBoundary,
        );
        assert_eq!(
            prepared.lease().expect("staged from L2").source(),
            StagedSource::L2
        );
        let mut lane_runtime = TestRestoreRuntime {
            fail_lane_acquire: Some("invalid corrupt lane state".to_string()),
            ..TestRestoreRuntime::default()
        };
        let err = kv
            .restore_staged_exact_state_with(&mut lane_runtime, "sess", prepared, None)
            .expect_err("lane acquisition failure must propagate");
        assert!(format!("{err:#}").contains("invalid corrupt lane state"));
        assert!(
            kv.l2.as_ref().unwrap().get(&identity, &loc).is_some(),
            "lane acquisition failure must stay Transient and preserve L2"
        );

        // 3. Payload import failure mentioning "lane" on an acquired lane is
        // CorruptPayload and must evict L2.
        let prepared = kv.stage_exact_state_restore(
            std::slice::from_ref(&identity),
            false,
            RestorePolicy::SplitBoundary,
        );
        assert_eq!(
            prepared.lease().expect("staged from L2").source(),
            StagedSource::L2
        );
        let mut payload_runtime = TestRestoreRuntime::default();
        payload_runtime
            .fail_kv_imports
            .push_back(Err(anyhow::Error::new(skippy_runtime::NativeError {
                status: skippy_runtime::Status::InvalidArgument,
                message: "kv archive lane header truncated".to_string(),
            })));
        let err = kv
            .restore_staged_exact_state_with(&mut payload_runtime, "sess", prepared, None)
            .expect_err("payload import failure must propagate");
        assert!(format!("{err:#}").contains("kv archive lane header truncated"));
        assert!(
            kv.l2.as_ref().unwrap().get(&identity, &loc).is_none(),
            "native InvalidArgument mentioning 'lane' must be CorruptPayload and evict L2"
        );
        root.close().unwrap();
    }

    fn wait_until(timeout: Duration, mut predicate: impl FnMut() -> bool) -> bool {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if predicate() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        predicate()
    }

    #[test]
    fn staging_pool_cancel_deadline_and_saturation_preserve_guards_until_io_finishes() {
        let _headroom_guard = super::super::TEST_HEADROOM_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let root = tempfile::tempdir().unwrap();
        let (kv, config, base) = fixture(root.path());
        let kv = Arc::new(kv.with_staging_max_workers(NonZeroUsize::new(1).unwrap()));
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        let identity = kv.prefill_identity(&config, &base, 0, &tokens);
        let _manifest_key = spill_kv(&kv, &identity, &tokens);
        let l3 = kv.l3.as_ref().unwrap();
        let loc = l3
            .locate_longest(&identity.namespace, &tokens, 8)
            .unwrap()
            .unwrap();
        let expected_prefix = prefix_key_of(&loc.prefix_key);
        let policy = RestorePolicy::LocalExtend {
            stride_tokens: NonZeroUsize::new(4).unwrap(),
        };

        // 1. Cancellation returns immediately while FillClaim, SnapshotReservation,
        //    and ActiveBusTransfer(L3ToHost) stay live until OS I/O unblocks.
        //    While the single worker is busy, a second request sheds to RAM-only.
        let pause = kv
            .staging_pool
            .arm_test_pause(StagingPausePoint::BeforeL3Load);
        let cancel_token = skippy_inference_api::CancellationToken::new();
        let control = CacheRuntimeContext::new(
            "cancel-req".to_string(),
            Instant::now() + Duration::from_secs(30),
            Some(&cancel_token),
        );
        let kv_req = Arc::clone(&kv);
        let id_req = identity.clone();
        let handle = thread::spawn(move || {
            kv_req.stage_exact_state_restore_for_request(
                std::slice::from_ref(&id_req),
                false,
                policy,
                &control,
            )
        });

        pause.wait_until_entered(Duration::from_secs(5));
        assert_eq!(kv.inflight_fills.len(), 1);
        assert!(snapshot_headroom::reserved_bytes() > 0);
        let mut transfers = Vec::new();
        kv.active_transfers().snapshot_into(&mut transfers);
        assert_eq!(transfers.len(), 1);
        assert_eq!(transfers[0].direction, TransferDirection::L3ToHost);
        assert_eq!(transfers[0].prefix, Some(expected_prefix));

        // Saturated single-worker pool sheds cleanly to RAM-only with real preparation_time.
        let shed_control = CacheRuntimeContext::new(
            "shed-req".to_string(),
            Instant::now() + Duration::from_secs(5),
            None,
        );
        let shed = kv
            .stage_exact_state_restore_for_request(
                std::slice::from_ref(&identity),
                false,
                policy,
                &shed_control,
            )
            .expect("saturated pool must shed to RAM-only instead of failing");
        assert!(shed.lease().is_none());

        cancel_token.cancel();
        let err = handle
            .join()
            .unwrap()
            .expect_err("cancelled caller must return immediately");
        assert_eq!(
            err.kind(),
            skippy_inference_api::InferenceErrorKind::Cancelled
        );
        assert_eq!(kv.inflight_fills.len(), 1);
        assert!(snapshot_headroom::reserved_bytes() > 0);
        assert!(!kv.active_transfers().is_empty());

        pause.release();
        assert!(
            wait_until(Duration::from_secs(5), || {
                kv.inflight_fills.is_empty()
                    && kv.active_transfers().is_empty()
                    && snapshot_headroom::reserved_bytes() == 0
                    && kv.staging_pool.is_idle()
            }),
            "claim, reservation, and active transfer must clear after read unblocks"
        );

        // 2. Deadline expiry also returns immediately while guards stay live until I/O finishes.
        let pause = kv
            .staging_pool
            .arm_test_pause(StagingPausePoint::BeforeL3Load);
        let deadline_control = CacheRuntimeContext::new(
            "deadline-req".to_string(),
            Instant::now() + Duration::from_millis(250),
            None,
        );
        let kv_req = Arc::clone(&kv);
        let id_req = identity.clone();
        let handle = thread::spawn(move || {
            kv_req.stage_exact_state_restore_for_request(
                std::slice::from_ref(&id_req),
                false,
                policy,
                &deadline_control,
            )
        });

        pause.wait_until_entered(Duration::from_secs(5));
        let err = handle
            .join()
            .unwrap()
            .expect_err("expired caller must return Timeout");
        assert_eq!(
            err.kind(),
            skippy_inference_api::InferenceErrorKind::Timeout
        );
        assert_eq!(kv.inflight_fills.len(), 1);
        assert!(snapshot_headroom::reserved_bytes() > 0);
        assert!(!kv.active_transfers().is_empty());

        pause.release();
        assert!(
            wait_until(Duration::from_secs(5), || {
                kv.inflight_fills.is_empty()
                    && kv.active_transfers().is_empty()
                    && snapshot_headroom::reserved_bytes() == 0
                    && kv.staging_pool.is_idle()
            }),
            "guards must clear cleanly after deadline-expired read unblocks"
        );

        drop(kv);
        root.close().unwrap();
    }

    #[test]
    fn sibling_coalescing_wakes_on_commit_abort_drop_and_sibling_cancel() {
        let _guard = super::super::TEST_HEADROOM_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let root = tempfile::tempdir().unwrap();
        let (kv, config, base) = fixture(root.path());
        let kv = Arc::new(kv);
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        let identity = kv.prefill_identity(&config, &base, 0, &tokens);
        let manifest_key = spill_kv(&kv, &identity, &tokens);
        let l3 = kv.l3.as_ref().unwrap();
        let loc = l3
            .locate_longest(&identity.namespace, &tokens, 8)
            .unwrap()
            .unwrap();
        let claim_key = l3_fill_claim_key(l3, &loc);
        let policy = RestorePolicy::LocalExtend {
            stride_tokens: NonZeroUsize::new(4).unwrap(),
        };

        // Case 1: Request B waits on Request A's FillClaim; A commits + warms L2 -> B wakes and stages from L2.
        let control_a = CacheRuntimeContext::new(
            "req-a-commit".to_string(),
            Instant::now() + Duration::from_secs(10),
            None,
        );
        let prepared_a = kv
            .stage_exact_state_restore_for_request(
                std::slice::from_ref(&identity),
                false,
                policy,
                &control_a,
            )
            .unwrap();
        let lease_a = prepared_a.lease.expect("A staged from L3");
        assert!(kv.inflight_fills.contains(&claim_key));

        let kv_b = Arc::clone(&kv);
        let id_b = identity.clone();
        let control_b = CacheRuntimeContext::new(
            "req-b-commit".to_string(),
            Instant::now() + Duration::from_secs(10),
            None,
        );
        let handle_b = thread::spawn(move || {
            kv_b.stage_exact_state_restore_for_request(
                std::slice::from_ref(&id_b),
                false,
                policy,
                &control_b,
            )
        });

        let wait_deadline = Instant::now() + Duration::from_secs(5);
        while kv.inflight_fills.waiter_count(&claim_key) == 0 {
            assert!(
                Instant::now() < wait_deadline,
                "B never waited on A's FillClaim"
            );
            thread::sleep(Duration::from_millis(2));
        }

        // Simulate A committing and promoting L2 before releasing its FillClaim.
        let fill = l3.load(&loc).unwrap();
        let desc: RuntimeKvPageDesc =
            serde_json::from_str(fill.kv_desc_json.as_deref().unwrap()).unwrap();
        assert!(kv.l2.as_ref().unwrap().promote(
            &identity.namespace,
            &tokens,
            &manifest_key,
            &fill.payload,
            &ExactStateExtra {
                kv_desc: Some(desc),
            },
        ));
        let committed_a = lease_a
            .resolve(StagingOutcome::Commit, &kv)
            .expect("commit succeeds");
        drop(committed_a);

        let prepared_b = handle_b.join().unwrap().unwrap();
        let lease_b = prepared_b
            .lease
            .expect("B must stage from warmed L2 after A commits");
        assert_eq!(lease_b.source(), StagedSource::L2);
        drop(lease_b);
        kv.l2.as_ref().unwrap().invalidate_digest(&manifest_key);

        // Case 2: Request B waits on A; A resolves CorruptPayload (and then Drop) -> B wakes cleanly with lease=None.
        for use_corrupt in [true, false] {
            let prepared_a = kv
                .stage_exact_state_restore_for_request(
                    std::slice::from_ref(&identity),
                    false,
                    policy,
                    &control_a,
                )
                .unwrap();
            let lease_a = prepared_a.lease.expect("A staged from L3");
            let kv_b = Arc::clone(&kv);
            let id_b = identity.clone();
            let control_b = CacheRuntimeContext::new(
                "req-b-abort".to_string(),
                Instant::now() + Duration::from_secs(10),
                None,
            );
            let handle_b = thread::spawn(move || {
                kv_b.stage_exact_state_restore_for_request(
                    std::slice::from_ref(&id_b),
                    false,
                    policy,
                    &control_b,
                )
            });
            let wait_deadline = Instant::now() + Duration::from_secs(5);
            while kv.inflight_fills.waiter_count(&claim_key) == 0 {
                assert!(Instant::now() < wait_deadline, "B never entered wait");
                thread::sleep(Duration::from_millis(2));
            }
            if use_corrupt {
                assert!(
                    lease_a
                        .resolve(StagingOutcome::CorruptPayload, &kv)
                        .is_none()
                );
                // CorruptPayload on an L3 lease evicts the corrupt manifest; re-spill for the next case.
                spill_kv(&kv, &identity, &tokens);
            } else {
                drop(lease_a);
            }
            let prepared_b = handle_b.join().unwrap().unwrap();
            assert!(
                prepared_b.lease().is_none(),
                "aborted/dropped leader must wake B cleanly without fail-storming"
            );
        }

        // Case 3: B's cancellation wakes B immediately without disrupting A's FillClaim.
        let prepared_a = kv
            .stage_exact_state_restore_for_request(
                std::slice::from_ref(&identity),
                false,
                policy,
                &control_a,
            )
            .unwrap();
        let lease_a = prepared_a.lease.expect("A staged from L3");
        let cancel_b = skippy_inference_api::CancellationToken::new();
        let control_b = CacheRuntimeContext::new(
            "req-b-cancel".to_string(),
            Instant::now() + Duration::from_secs(10),
            Some(&cancel_b),
        );
        let kv_b = Arc::clone(&kv);
        let id_b = identity.clone();
        let handle_b = thread::spawn(move || {
            kv_b.stage_exact_state_restore_for_request(
                std::slice::from_ref(&id_b),
                false,
                policy,
                &control_b,
            )
        });
        let wait_deadline = Instant::now() + Duration::from_secs(5);
        while kv.inflight_fills.waiter_count(&claim_key) == 0 {
            assert!(Instant::now() < wait_deadline, "B never entered wait");
            thread::sleep(Duration::from_millis(2));
        }
        cancel_b.cancel();
        let err_b = handle_b
            .join()
            .unwrap()
            .expect_err("cancelled B must return Cancelled");
        assert_eq!(
            err_b.kind(),
            skippy_inference_api::InferenceErrorKind::Cancelled
        );
        assert!(
            kv.inflight_fills.contains(&claim_key),
            "cancelling B must not disrupt A's active FillClaim"
        );
        let committed_a = lease_a
            .resolve(StagingOutcome::Commit, &kv)
            .expect("A still commits cleanly");
        drop(committed_a);
        assert!(kv.inflight_fills.is_empty());

        drop(kv);
        root.close().unwrap();
    }

    #[test]
    fn should_invalidate_l2_on_l3_load_error_table() {
        let bound = L3LoadBoundExceeded {
            total_bytes: 128,
            restore_bytes: 128,
            max_bytes: 64,
        };
        let cases: Vec<(&str, anyhow::Error, bool)> = vec![
            ("direct bound exceeded", anyhow::Error::new(bound), false),
            (
                "wrapped bound exceeded",
                anyhow::Error::new(bound).context("l3 load"),
                false,
            ),
            (
                "direct lifecycle busy",
                anyhow::Error::new(L3LifecycleBusy),
                false,
            ),
            (
                "wrapped lifecycle busy",
                anyhow::Error::new(L3LifecycleBusy).context("l3 load"),
                false,
            ),
            (
                "direct io interrupted",
                anyhow::Error::new(std::io::Error::from(std::io::ErrorKind::Interrupted)),
                false,
            ),
            (
                "wrapped io interrupted",
                anyhow::Error::new(std::io::Error::from(std::io::ErrorKind::Interrupted))
                    .context("read segment"),
                false,
            ),
            (
                "direct io not found",
                anyhow::Error::new(std::io::Error::from(std::io::ErrorKind::NotFound)),
                true,
            ),
            (
                "wrapped io not found",
                anyhow::Error::new(std::io::Error::from(std::io::ErrorKind::NotFound))
                    .context("open manifest"),
                true,
            ),
            (
                "manifest corruption",
                anyhow::anyhow!("corrupt manifest checksum"),
                true,
            ),
        ];

        for (label, error, expected) in cases {
            assert_eq!(
                should_invalidate_l2_on_l3_load_error(&error),
                expected,
                "{label}"
            );
        }
    }

    #[test]
    fn set_session_position_and_radix_quarantine_respect_import_failure_kind() {
        let _guard = super::super::TEST_HEADROOM_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let root = tempfile::tempdir().unwrap();
        let (mut kv, config, base) = fixture(root.path());
        kv.dense_without_recurrent = true;
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        let identity = kv.prefill_identity(&config, &base, 0, &tokens);

        // Dense KV-only spill + L2 mirror so set_session_position runs after KV import.
        let desc = RuntimeKvPageDesc {
            token_start: 0,
            token_count: tokens.len() as u64,
            ..super::super::tests::native_desc()
        };
        let dense_payload =
            ExactStatePayload::kv_recurrent(vec![1u8; desc.payload_bytes as usize], Vec::new());
        let manifest_key = kv
            .l3
            .as_ref()
            .unwrap()
            .spill(
                &identity.namespace,
                &tokens,
                &dense_payload,
                Some(serde_json::to_string(&desc).unwrap()),
                None,
            )
            .unwrap();
        let l3 = kv.l3.as_ref().unwrap();
        let loc = l3
            .locate_longest(&identity.namespace, &tokens, 8)
            .unwrap()
            .unwrap();
        assert!(kv.l2.as_ref().unwrap().promote(
            &identity.namespace,
            &tokens,
            &manifest_key,
            &dense_payload,
            &ExactStateExtra {
                kv_desc: Some(desc.clone()),
            },
        ));

        // 1. Staged set_session_position error (even with NativeError(InvalidArgument)) is Transient -> preserves L2.
        let prepared = kv.stage_exact_state_restore(
            std::slice::from_ref(&identity),
            false,
            RestorePolicy::SplitBoundary,
        );
        assert_eq!(
            prepared.lease().expect("staged from L2").source(),
            StagedSource::L2
        );
        let mut pos_runtime = TestRestoreRuntime::default();
        pos_runtime
            .fail_set_session_positions
            .push_back(Err(anyhow::Error::new(skippy_runtime::NativeError {
                status: skippy_runtime::Status::InvalidArgument,
                message: "position rejected".to_string(),
            })));
        assert!(
            kv.restore_staged_exact_state_with(&mut pos_runtime, "sess", prepared, None)
                .is_err()
        );
        assert!(
            kv.l2.as_ref().unwrap().get(&identity, &loc).is_some(),
            "set_session_position failure must stay Transient and preserve L2"
        );

        // 2. Radix-path quarantine: Transient errors (RuntimeError, plain anyhow!, set_session_position)
        // preserve the radix entry; CorruptPayload (InvalidArgument, ModelError) quarantines it.
        let insert_dense_radix = |kv: &KvStageIntegration, page_id: &str| {
            let payload =
                ExactStatePayload::kv_recurrent(vec![3u8; desc.payload_bytes as usize], Vec::new());
            kv.radix
                .lock()
                .unwrap()
                .insert_recurrent(
                    &identity.namespace,
                    &tokens,
                    payload.byte_len(),
                    RadixExactEntry {
                        page_id: page_id.to_string(),
                        payload,
                        extra: ExactStateExtra {
                            kv_desc: Some(desc.clone()),
                        },
                        retention_priority: Default::default(),
                        l3_promotion_eligible: false,
                    },
                )
                .unwrap();
        };

        insert_dense_radix(&kv, "radix-dense");
        let transient_cases: Vec<(&str, TestRestoreRuntime)> = vec![
            ("native runtime error", {
                let mut rt = TestRestoreRuntime::default();
                rt.fail_kv_imports.push_back(Err(anyhow::Error::new(
                    skippy_runtime::NativeError {
                        status: skippy_runtime::Status::RuntimeError,
                        message: "transient backend error".to_string(),
                    },
                )));
                rt
            }),
            ("plain anyhow rust error", {
                let mut rt = TestRestoreRuntime::default();
                rt.fail_kv_imports
                    .push_back(Err(anyhow::anyhow!("session pool busy")));
                rt
            }),
            ("set_session_position error", {
                let mut rt = TestRestoreRuntime::default();
                rt.fail_set_session_positions
                    .push_back(Err(anyhow::Error::new(skippy_runtime::NativeError {
                        status: skippy_runtime::Status::InvalidArgument,
                        message: "position rejected".to_string(),
                    })));
                rt
            }),
        ];
        for (label, mut rt) in transient_cases {
            assert!(
                kv.restore_radix_candidate_in_transaction(&mut rt, "sess", &identity, None)
                    .is_err(),
                "{label} must return error"
            );
            assert!(
                kv.radix
                    .lock()
                    .unwrap()
                    .recurrent_exact(&identity.namespace, &tokens)
                    .is_some(),
                "{label} must NOT quarantine healthy radix entry"
            );
        }

        for (label, status) in [
            (
                "native invalid argument",
                skippy_runtime::Status::InvalidArgument,
            ),
            ("native model error", skippy_runtime::Status::ModelError),
        ] {
            insert_dense_radix(&kv, label);
            let mut rt = TestRestoreRuntime::default();
            rt.fail_kv_imports
                .push_back(Err(anyhow::Error::new(skippy_runtime::NativeError {
                    status,
                    message: "corrupt page".to_string(),
                })));
            assert!(
                kv.restore_radix_candidate_in_transaction(&mut rt, "sess", &identity, None)
                    .is_err(),
                "{label} must return error"
            );
            assert!(
                kv.radix
                    .lock()
                    .unwrap()
                    .recurrent_exact(&identity.namespace, &tokens)
                    .is_none(),
                "{label} must quarantine corrupt radix entry"
            );
        }

        root.close().unwrap();
    }

    #[test]
    fn active_bus_transfer_tracker_counts_overflow_and_recovers_after_release() {
        const CONCURRENT_CALLERS: usize = MAX_ACTIVE_BUS_TRANSFERS + 1;

        let tracker = Arc::new(ActiveBusTransferTracker::default());
        let barrier = Arc::new(std::sync::Barrier::new(CONCURRENT_CALLERS));
        let bytes = NonZeroU64::new(4096).unwrap();
        let tokens = NonZeroUsize::new(16).unwrap();

        let handles: Vec<_> = (0..CONCURRENT_CALLERS)
            .map(|idx| {
                let tracker = Arc::clone(&tracker);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    tracker.register(
                        bytes,
                        TransferDirection::L3ToHost,
                        Some(PrefixKey(idx as u64 + 1)),
                        Some(tokens),
                    )
                })
            })
            .collect();

        let mut guards: Vec<_> = handles
            .into_iter()
            .map(|handle| handle.join().expect("tracker caller panicked"))
            .collect();

        assert_eq!(tracker.len(), MAX_ACTIVE_BUS_TRANSFERS);
        assert_eq!(tracker.overflow_count(), 1);
        assert_eq!(
            guards.iter().filter(|guard| guard.slot.is_some()).count(),
            MAX_ACTIVE_BUS_TRANSFERS
        );
        assert_eq!(
            guards.iter().filter(|guard| guard.slot.is_none()).count(),
            1
        );

        // Dropping the untracked overflow guard must not vacate any tracked slot.
        let overflow_idx = guards
            .iter()
            .position(|guard| guard.slot.is_none())
            .expect("expected one overflow guard");
        drop(guards.swap_remove(overflow_idx));
        assert_eq!(tracker.len(), MAX_ACTIVE_BUS_TRANSFERS);

        // Releasing one tracked slot allows the next registration to succeed cleanly.
        guards.pop();
        assert_eq!(tracker.len(), MAX_ACTIVE_BUS_TRANSFERS - 1);
        let recovered = tracker.register(
            bytes,
            TransferDirection::HostToDevice,
            Some(PrefixKey(1000)),
            Some(tokens),
        );
        assert_eq!(tracker.len(), MAX_ACTIVE_BUS_TRANSFERS);
        assert_eq!(tracker.overflow_count(), 1);

        let mut snapshot = Vec::new();
        tracker.snapshot_into(&mut snapshot);
        assert!(snapshot.iter().any(|t| t.prefix == Some(PrefixKey(1000))));

        drop(recovered);
        drop(guards);
        assert!(tracker.is_empty());
        assert_eq!(tracker.overflow_count(), 1);
    }

    #[test]
    fn rust_archive_decode_errors_classify_corrupt_and_evict_l2_even_with_lane_text() {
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

        let archive_errors = [
            (
                "turboquant truncated archive mentioning lane",
                skippy_runtime::decode_turboquant_kv_page(&desc, b"truncated")
                    .expect_err("truncated TurboQuant archive must fail Rust decode")
                    .context("turboquant lane header truncated"),
            ),
            (
                "cachegen truncated archive mentioning lane",
                skippy_runtime::decode_cachegen_kv_page(&desc, b"truncated")
                    .expect_err("truncated CacheGen archive must fail Rust decode")
                    .context("cachegen lane header truncated"),
            ),
        ];

        for (label, decode_error) in archive_errors {
            assert!(
                kv.l2.as_ref().unwrap().promote(
                    &identity.namespace,
                    &tokens,
                    &manifest_key,
                    &fill.payload,
                    &ExactStateExtra {
                        kv_desc: Some(desc.clone())
                    },
                ),
                "{label}: L2 promote must succeed"
            );
            let prepared = kv.stage_exact_state_restore(
                std::slice::from_ref(&identity),
                false,
                RestorePolicy::SplitBoundary,
            );
            assert_eq!(
                prepared.lease().expect("staged from L2").source(),
                StagedSource::L2,
                "{label}"
            );
            let mut runtime = TestRestoreRuntime::default();
            runtime.fail_kv_imports.push_back(Err(decode_error));
            let err = kv
                .restore_staged_exact_state_with(&mut runtime, "sess", prepared, None)
                .expect_err("Rust archive decode error must propagate");
            assert!(format!("{err:#}").contains("lane"), "{label}");
            assert!(
                kv.l2.as_ref().unwrap().get(&identity, &loc).is_none(),
                "{label}: Rust archive decode error must classify CorruptPayload and evict L2"
            );
        }

        root.close().unwrap();
    }

    #[test]
    fn saturated_inflight_fill_table_returns_none_without_waiting() {
        let _guard = super::super::TEST_HEADROOM_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let root = tempfile::tempdir().unwrap();
        let (kv, config, base) = fixture(root.path());
        let kv = Arc::new(kv);
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        let identity = kv.prefill_identity(&config, &base, 0, &tokens);
        spill_kv(&kv, &identity, &tokens);

        // Fill all 64 single-flight slots with unrelated keys.
        let mut held_claims = Vec::new();
        for idx in 0..64 {
            match kv.inflight_fills.try_acquire(&format!("busy-key-{idx}")) {
                FillAcquireOutcome::Claimed(claim) => held_claims.push(claim),
                other => panic!("expected Claimed for slot {idx}, got {other:?}"),
            }
        }
        assert_eq!(kv.inflight_fills.saturated_count(), 0);

        let control = CacheRuntimeContext::new(
            "sat-test".to_string(),
            Instant::now() + Duration::from_secs(5),
            None,
        );
        let started = Instant::now();
        let prepared = kv
            .stage_exact_state_restore_for_request(
                std::slice::from_ref(&identity),
                false,
                RestorePolicy::SplitBoundary,
                &control,
            )
            .expect("saturation must degrade cleanly rather than fail");
        assert!(prepared.lease().is_none());
        assert_eq!(kv.inflight_fills.saturated_count(), 1);
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "saturated table must return immediately without calling wait_for_release"
        );

        drop(held_claims);
        assert!(kv.inflight_fills.is_empty());
        root.close().unwrap();
    }

    #[test]
    fn recurrent_only_l3_checkpoint_stages_with_zero_kv_room_tokens() {
        let _guard = super::super::TEST_HEADROOM_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let root = tempfile::tempdir().unwrap();
        let manager = L3CacheManager::acquire(root.path(), StoreLimits::new(1 << 20, 0)).unwrap();
        let (_, config, base) = fixture(root.path());
        let kv = KvStageIntegration::from_loaded_model_with_l3_manager(
            &config,
            Some(ModelStateKind::Recurrent),
            Some(MemoryCacheCapabilities {
                resident: true,
                resident_checkpoint: true,
                resident_attention: false,
                kv_recurrent: true,
                full_state: false,
            }),
            Some(manager),
            None,
        )
        .unwrap()
        .unwrap();
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        let identity = kv.prefill_identity(&config, &base, 0, &tokens);
        let l3 = kv.l3.as_ref().unwrap();
        let payload = ExactStatePayload::recurrent_only(vec![0x3c; 512]);
        l3.spill(&identity.namespace, &tokens, &payload, None, None)
            .expect("spill recurrent-only checkpoint");

        let prepared = kv.stage_exact_state_restore(
            std::slice::from_ref(&identity),
            false,
            RestorePolicy::SplitBoundary,
        );
        let lease = prepared
            .lease()
            .expect("RecurrentOnly L3 checkpoint must stage cleanly");
        assert_eq!(lease.token_count.get(), tokens.len());
        assert_eq!(lease.kv_room_tokens, 0);
        assert_eq!(lease.source(), StagedSource::L3);
        drop(prepared);
        root.close().unwrap();
    }

    #[test]
    fn corrupt_l3_source_evicts_l3_manifest_to_prevent_reload_loop() {
        let _guard = super::super::TEST_HEADROOM_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let root = tempfile::tempdir().unwrap();
        let (kv, config, base) = fixture(root.path());
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        let identity = kv.prefill_identity(&config, &base, 0, &tokens);
        spill_kv(&kv, &identity, &tokens);

        let prepared = kv.stage_exact_state_restore(
            std::slice::from_ref(&identity),
            false,
            RestorePolicy::SplitBoundary,
        );
        let lease = prepared.lease.expect("staged from L3");
        assert_eq!(lease.source(), StagedSource::L3);
        assert!(lease.resolve(StagingOutcome::CorruptPayload, &kv).is_none());

        let retry = kv.stage_exact_state_restore(
            std::slice::from_ref(&identity),
            false,
            RestorePolicy::SplitBoundary,
        );
        assert!(
            retry.lease().is_none(),
            "corrupt L3 manifest must be evicted so subsequent lookups do not loop"
        );
        root.close().unwrap();
    }
}
