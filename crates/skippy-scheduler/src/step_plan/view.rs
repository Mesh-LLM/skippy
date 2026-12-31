//! What a step policy sees: the requests generating tokens, the prompts
//! waiting to prefill, and what one step may hold. Built once per step on
//! the scheduler's own thread; the policy reads it and keeps nothing.

use super::cost::CacheRestoreShape;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::time::Duration;

/// The most tokens one step carries, prompt and generated together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct StepTokens(NonZeroUsize);

impl StepTokens {
    pub const fn new(tokens: NonZeroUsize) -> Self {
        Self(tokens)
    }

    pub const fn get(self) -> usize {
        self.0.get()
    }
}

/// The grid a chunk that stops short of its offer must end on, counted
/// from the start of the prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkGrid(NonZeroUsize);

impl ChunkGrid {
    /// The 64-token grid recurrent models write their state on.
    pub const DEFAULT: Self = Self(NonZeroUsize::new(64).unwrap());

    pub const fn new(stride: NonZeroUsize) -> Self {
        Self(stride)
    }

    pub const fn get(self) -> usize {
        self.0.get()
    }
}

/// The fewest tokens a chunk that does not end its offer may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct MinChunk(NonZeroUsize);

impl MinChunk {
    pub const DEFAULT: Self = Self(NonZeroUsize::new(256).unwrap());

    pub const fn new(tokens: NonZeroUsize) -> Self {
        Self(tokens)
    }

    pub const fn get(self) -> usize {
        self.0.get()
    }
}

/// How a prompt keeps its checkpoints while it prefills.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureMode {
    /// A checkpoint ends a step; the lane's offers stop at the next one.
    Split,
    /// A checkpoint is kept as a snapshot inside a step; offers span them.
    Snapshot,
}

/// The chunk a waiting prompt's lane handed in. A step takes all of it, or
/// at least `at_least` of it ending on the grid, or none of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkOffer {
    tokens: NonZeroUsize,
    at_least: NonZeroUsize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OfferBelowFloor;

impl ChunkOffer {
    /// An offer the step may cut anywhere on the grid.
    pub const fn whole_or_part(tokens: NonZeroUsize) -> Self {
        Self {
            tokens,
            at_least: NonZeroUsize::MIN,
        }
    }

    /// An offer the step may cut only at or after `at_least` tokens, as when
    /// the lane holds a snapshot inside it.
    pub const fn at_least(
        tokens: NonZeroUsize,
        at_least: NonZeroUsize,
    ) -> Result<Self, OfferBelowFloor> {
        if at_least.get() > tokens.get() {
            return Err(OfferBelowFloor);
        }
        Ok(Self { tokens, at_least })
    }

    /// An offer the step takes whole or not at all.
    pub const fn whole(tokens: NonZeroUsize) -> Self {
        Self {
            tokens,
            at_least: tokens,
        }
    }

    pub const fn tokens(self) -> usize {
        self.tokens.get()
    }

    pub const fn floor(self) -> usize {
        self.at_least.get()
    }
}

/// Cohort alignment group identifier shared by lanes verifying together.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CohortAlignGroup(u64);

impl CohortAlignGroup {
    pub const DEFAULT: Self = Self(0);

    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Speculative verification window queued for a generating request.
///
/// Always carries at least two tokens (one anchor plus at least one draft).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyWindow {
    window_tokens: NonZeroUsize,
    align_group: CohortAlignGroup,
}

impl VerifyWindow {
    /// Builds a verify window from total anchor + draft tokens, rejecting `< 2`.
    pub const fn new(window_tokens: usize, align_group: CohortAlignGroup) -> Option<Self> {
        if window_tokens < 2 {
            return None;
        }
        match NonZeroUsize::new(window_tokens) {
            Some(window_tokens) => Some(Self {
                window_tokens,
                align_group,
            }),
            None => None,
        }
    }

    /// Builds a verify window from `draft_tokens`, adding the anchor token.
    pub const fn from_draft_tokens(
        draft_tokens: NonZeroUsize,
        align_group: CohortAlignGroup,
    ) -> Option<Self> {
        match draft_tokens.checked_add(1) {
            Some(window_tokens) => Some(Self {
                window_tokens,
                align_group,
            }),
            None => None,
        }
    }

    pub const fn window_tokens(self) -> NonZeroUsize {
        self.window_tokens
    }

    pub const fn draft_tokens(self) -> NonZeroUsize {
        match NonZeroUsize::new(self.window_tokens.get() - 1) {
            Some(drafts) => drafts,
            None => unreachable!(),
        }
    }

    pub const fn align_group(self) -> CohortAlignGroup {
        self.align_group
    }
}

/// Whether a generating request queues a single serial token or a speculative
/// verification window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GenerationMode {
    #[default]
    Serial,
    VerifyWindow(VerifyWindow),
}

/// A request generating tokens, with a decode row or verify window queued for this step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeneratingRequest {
    /// Tokens it has produced so far.
    pub produced: u32,
    /// How long ago its last token came out.
    pub since_last_token: Duration,
    /// The most it will produce, when the request said and the policy may
    /// use it.
    pub output_bound: Option<NonZeroU32>,
    /// Tokens in its context.
    pub context_tokens: usize,
    /// Serial single-token decode or speculative verify window.
    pub mode: GenerationMode,
}

impl GeneratingRequest {
    /// Tokens it has left to produce, when bounded.
    pub fn remaining(&self) -> Option<u32> {
        self.output_bound
            .map(|bound| bound.get().saturating_sub(self.produced))
    }

    /// Number of target rows/tokens this request consumes in one step.
    pub const fn step_rows(&self) -> usize {
        match self.mode {
            GenerationMode::Serial => 1,
            GenerationMode::VerifyWindow(window) => window.window_tokens().get(),
        }
    }

    /// Whether this request is currently running a speculative verify window.
    pub const fn is_verify_window(&self) -> bool {
        matches!(self.mode, GenerationMode::VerifyWindow(_))
    }
}

/// Prompts with equal keys share a prefix whose checkpoint one of them
/// stores and the others can restore.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PrefixKey(pub u64);

/// What a waiting prompt gains, or could gain, from the prefix cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixReuse {
    pub key: PrefixKey,
    /// Tokens a checkpoint already stored saves it, restored or restorable now.
    pub restorable_now: usize,
    /// Tokens a checkpoint another prompt in flight will store would save
    /// it, if it waited for that prompt; unknown when absent.
    pub awaitable: Option<NonZeroUsize>,
}

/// A prompt that is still prefilling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaitingPrompt {
    /// Its place in the order prompts began in; no two are equal.
    pub order: u64,
    /// Tokens left to prefill after any cache hit, the offer included.
    pub remaining: NonZeroUsize,
    /// Tokens already in its state, restored ones included.
    pub done: usize,
    /// How long since it began.
    pub waited: Duration,
    /// The chunk its lane has handed in; none while it is between chunks.
    pub offer: Option<ChunkOffer>,
    pub capture: CaptureMode,
    /// The most it will generate once prefilled, when the policy may use it.
    pub output_bound: Option<NonZeroU32>,
    /// What it shares with other prompts through the prefix cache, when known.
    pub prefix: Option<PrefixReuse>,
    /// Tokens past `done` to the next checkpoint its lane would keep, if any.
    pub next_checkpoint: Option<NonZeroUsize>,
}

/// A share in [0, 1].
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct Share(f64);

impl Share {
    pub fn new(share: f64) -> Option<Self> {
        (0.0..=1.0).contains(&share).then_some(Self(share))
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

/// What the engine knows beyond the rows of this step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EngineFacts {
    /// Rolling share of prompt tokens restored from the prefix cache.
    pub prefix_hit_ratio: Option<Share>,
    /// Sessions currently cycling off-primary speculative drafting whose next
    /// verify wave will arrive on the primary device even while
    /// `view.generating()` is transiently empty.
    pub off_primary_cycling: bool,
    /// Predicted time until the next off-primary verify wave arrives, when known.
    pub next_verify_wave_eta: Option<Duration>,
}

impl WaitingPrompt {
    /// Whether taking `tokens` of its offer finishes the prompt.
    pub fn finishes_with(&self, tokens: usize) -> bool {
        tokens >= self.remaining.get()
    }
}

/// Whether generating rows and prompt chunks may share a step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StepMixing {
    #[default]
    Mixed,
    Separate,
}

/// Compatible-width verification lane capacity for one primary forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VerifyWidthCapacity {
    /// Head verification width exceeds `max_tokens`; run alone as a single lane.
    SingleOversized,
    /// Up to `n` equal-width lanes fit within both lane and token budgets.
    UpToLanes(NonZeroUsize),
}

impl VerifyWidthCapacity {
    pub const fn from_lane_count(lanes: usize) -> Self {
        match NonZeroUsize::new(lanes) {
            Some(n) => Self::UpToLanes(n),
            None => Self::SingleOversized,
        }
    }

    pub const fn max_lanes(self) -> NonZeroUsize {
        match self {
            Self::SingleOversized => NonZeroUsize::MIN,
            Self::UpToLanes(n) => n,
        }
    }
}

/// Native batch capacity for shared speculative verification windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyBatchCapability {
    pub max_lanes: NonZeroUsize,
    pub max_tokens: NonZeroUsize,
}

impl VerifyBatchCapability {
    /// Maximum lanes of equal `width` that fit in one shared verify forward.
    pub const fn max_lanes_for_width(self, width: NonZeroUsize) -> VerifyWidthCapacity {
        let by_tokens = self.max_tokens.get() / width.get();
        let capped = if by_tokens < self.max_lanes.get() {
            by_tokens
        } else {
            self.max_lanes.get()
        };
        VerifyWidthCapacity::from_lane_count(capped)
    }

    /// Whether `lanes` windows of equal `width` fit within this capability.
    pub const fn fits(self, lanes: usize, width: NonZeroUsize) -> bool {
        if lanes == 0 || lanes > self.max_lanes.get() {
            return false;
        }
        match lanes.checked_mul(width.get()) {
            Some(total) => total <= self.max_tokens.get(),
            None => false,
        }
    }
}

/// What one step may hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepLimits {
    /// Rows: one per generating request in the step plus one per prompt chunk.
    pub lanes: NonZeroUsize,
    pub step_tokens: StepTokens,
    pub grid: ChunkGrid,
    pub min_chunk: MinChunk,
    /// Tokens of cache the pool can still take, when it is bounded.
    pub pool_room_tokens: Option<usize>,
    /// The most prompt chunks one step takes, when bounded.
    pub max_prompts: Option<NonZeroUsize>,
    /// Shared speculative verify batch capability, when supported.
    pub verify_batch: Option<VerifyBatchCapability>,
}

/// How urgent a prefix-cache capture is relative to prompt and decode work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CacheCaptureUrgency {
    Background,
    TurnEnd,
    Shutdown,
}

/// Whether a cache capture checkpoints the full state or a delta from a parent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheCaptureKind {
    Full,
    Delta { parent_tokens: NonZeroUsize },
}

/// A pending prefix-cache capture offered to the step planner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheCaptureOffer {
    pub order: u64,
    pub bytes: NonZeroU64,
    pub tokens: NonZeroUsize,
    pub urgency: CacheCaptureUrgency,
    pub kind: CacheCaptureKind,
}

/// Direction of an in-flight memory transfer occupying shared bus bandwidth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferDirection {
    /// Off-GPU durable read into host staging memory.
    L3ToHost,
    /// Host-to-device import populating KV/recurrent state on the compute lane.
    HostToDevice,
    /// Device-to-host capture copy.
    DeviceToHost,
}

/// Memory and interconnect topology governing how active transfers contend
/// with step-boundary device imports and captures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BusTopology {
    /// Unified memory (Apple Silicon / GB10): host-to-device and device-to-host
    /// share one memory fabric, while NVMe-bound `L3ToHost` reads stay separate.
    #[default]
    UnifiedMemory,
    /// Discrete GPU over full-duplex PCIe (Linux/Windows CUDA/Vulkan):
    /// `HostToDevice` contends only with `HostToDevice`, and `DeviceToHost`
    /// contends only with `DeviceToHost`.
    DiscretePcie,
    /// CPU-only host: imports and captures share host DRAM bandwidth.
    CpuOnly,
}

/// An in-flight host/device memory transfer occupying shared bus bandwidth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActiveBusTransfer {
    pub bytes_remaining: NonZeroU64,
    pub direction: TransferDirection,
    /// Prefix being populated when sibling waiters can coalesce on this transfer.
    pub prefix: Option<PrefixKey>,
}

/// A pending off-GPU `L3/L2 -> Host` staging read offered to the step planner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagingOffer {
    pub order: u64,
    pub prefix: PrefixKey,
    pub tokens: NonZeroUsize,
    pub shape: CacheRestoreShape,
}

/// A staged host checkpoint ready for a step-boundary `Host -> Device` import.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceImportOffer {
    pub order: u64,
    pub prefix: PrefixKey,
    pub tokens: NonZeroUsize,
    /// KV-pool tokens required on device before importing this checkpoint.
    pub kv_room_tokens: usize,
    pub shape: CacheRestoreShape,
}

/// Everything a policy may know at a step.
#[derive(Clone, Copy, Debug)]
pub struct StepView<'a> {
    generating: &'a [GeneratingRequest],
    waiting: &'a [WaitingPrompt],
    captures: &'a [CacheCaptureOffer],
    staging_offers: &'a [StagingOffer],
    device_imports: &'a [DeviceImportOffer],
    active_transfers: &'a [ActiveBusTransfer],
    limits: StepLimits,
    engine: EngineFacts,
    mixing: StepMixing,
    bus_topology: BusTopology,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewError {
    /// Nothing is generating, no prompt has a chunk offered, and no cache work is offered.
    NoWork,
    /// Two waiting prompts share an order.
    OrderTwice,
    /// Two cache capture offers share an order.
    CaptureOrderTwice,
    /// Two staging offers share an order.
    StagingOrderTwice,
    /// Two device-import offers share an order.
    ImportOrderTwice,
    /// A delta cache capture has parent_tokens >= tokens.
    InvalidCaptureDelta,
    /// An offer reaches past what is left of its prompt.
    OfferPastPrompt,
    /// The generating requests need more target rows than `usize` can count.
    RowsOverflow,
}

impl<'a> StepView<'a> {
    pub fn new(
        generating: &'a [GeneratingRequest],
        waiting: &'a [WaitingPrompt],
        limits: StepLimits,
    ) -> Result<Self, ViewError> {
        Self::new_with_captures(generating, waiting, &[], limits)
    }

    pub fn new_with_captures(
        generating: &'a [GeneratingRequest],
        waiting: &'a [WaitingPrompt],
        captures: &'a [CacheCaptureOffer],
        limits: StepLimits,
    ) -> Result<Self, ViewError> {
        Self::new_with_transfers(generating, waiting, captures, &[], &[], &[], limits)
    }

    pub fn new_with_transfers(
        generating: &'a [GeneratingRequest],
        waiting: &'a [WaitingPrompt],
        captures: &'a [CacheCaptureOffer],
        staging_offers: &'a [StagingOffer],
        device_imports: &'a [DeviceImportOffer],
        active_transfers: &'a [ActiveBusTransfer],
        limits: StepLimits,
    ) -> Result<Self, ViewError> {
        if generating.is_empty()
            && waiting.iter().all(|prompt| prompt.offer.is_none())
            && captures.is_empty()
            && staging_offers.is_empty()
            && device_imports.is_empty()
        {
            return Err(ViewError::NoWork);
        }
        // The row totals are summed unchecked by every accessor and planner,
        // so the view refuses a total that cannot be represented.
        generating
            .iter()
            .try_fold(0usize, |total, request| {
                total.checked_add(request.step_rows())
            })
            .ok_or(ViewError::RowsOverflow)?;
        if waiting.iter().any(|prompt| {
            prompt
                .offer
                .is_some_and(|offer| offer.tokens() > prompt.remaining.get())
        }) {
            return Err(ViewError::OfferPastPrompt);
        }
        let mut orders: Vec<u64> = waiting.iter().map(|prompt| prompt.order).collect();
        orders.sort_unstable();
        if orders.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(ViewError::OrderTwice);
        }
        let mut capture_orders: Vec<u64> = captures.iter().map(|capture| capture.order).collect();
        capture_orders.sort_unstable();
        if capture_orders.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(ViewError::CaptureOrderTwice);
        }
        if captures.iter().any(|capture| {
            matches!(
                capture.kind,
                CacheCaptureKind::Delta { parent_tokens } if parent_tokens >= capture.tokens
            )
        }) {
            return Err(ViewError::InvalidCaptureDelta);
        }
        let mut staging_orders: Vec<u64> = staging_offers.iter().map(|offer| offer.order).collect();
        staging_orders.sort_unstable();
        if staging_orders.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(ViewError::StagingOrderTwice);
        }
        let mut import_orders: Vec<u64> = device_imports.iter().map(|offer| offer.order).collect();
        import_orders.sort_unstable();
        if import_orders.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(ViewError::ImportOrderTwice);
        }
        Ok(Self {
            generating,
            waiting,
            captures,
            staging_offers,
            device_imports,
            active_transfers,
            limits,
            engine: EngineFacts::default(),
            mixing: StepMixing::Mixed,
            bus_topology: BusTopology::default(),
        })
    }

    #[must_use]
    pub fn with_active_transfers(self, active_transfers: &'a [ActiveBusTransfer]) -> Self {
        Self {
            active_transfers,
            ..self
        }
    }

    #[must_use]
    pub fn with_bus_topology(self, bus_topology: BusTopology) -> Self {
        Self {
            bus_topology,
            ..self
        }
    }

    #[must_use]
    pub fn bus_topology(&self) -> BusTopology {
        self.bus_topology
    }

    pub fn with_engine(self, engine: EngineFacts) -> Self {
        Self { engine, ..self }
    }

    pub fn engine(&self) -> EngineFacts {
        self.engine
    }

    pub fn with_mixing(self, mixing: StepMixing) -> Self {
        Self { mixing, ..self }
    }

    pub fn mixing(&self) -> StepMixing {
        self.mixing
    }

    pub fn generating(&self) -> &'a [GeneratingRequest] {
        self.generating
    }

    /// Total target rows across all generating requests (1 per serial lane,
    /// `window_tokens` per active speculative verify window).
    pub fn generation_rows(&self) -> usize {
        self.generating
            .iter()
            .map(GeneratingRequest::step_rows)
            .sum()
    }

    /// Number of serial (non-speculative) generating requests.
    pub fn serial_decode_rows(&self) -> usize {
        self.generating
            .iter()
            .filter(|request| !request.is_verify_window())
            .count()
    }

    /// Number of generating requests queued with a speculative verify window.
    pub fn verify_requests(&self) -> usize {
        self.generating
            .iter()
            .filter(|request| request.is_verify_window())
            .count()
    }

    /// Total target rows across all queued speculative verify windows.
    pub fn verify_rows(&self) -> usize {
        self.generating
            .iter()
            .filter(|request| request.is_verify_window())
            .map(GeneratingRequest::step_rows)
            .sum()
    }

    pub fn waiting(&self) -> &'a [WaitingPrompt] {
        self.waiting
    }

    pub fn captures(&self) -> &'a [CacheCaptureOffer] {
        self.captures
    }

    pub fn staging_offers(&self) -> &'a [StagingOffer] {
        self.staging_offers
    }

    pub fn device_imports(&self) -> &'a [DeviceImportOffer] {
        self.device_imports
    }

    pub fn active_transfers(&self) -> &'a [ActiveBusTransfer] {
        self.active_transfers
    }

    /// Total remaining bytes across all active transfers currently sharing the bus.
    pub fn active_bus_bytes(&self) -> u64 {
        self.active_transfers.iter().fold(0u64, |acc, transfer| {
            acc.saturating_add(transfer.bytes_remaining.get())
        })
    }

    /// Remaining bytes across active host/device bus transfers (`HostToDevice`
    /// and `DeviceToHost`), excluding off-GPU `L3ToHost` staging reads.
    pub fn active_device_bus_bytes(&self) -> u64 {
        self.active_transfers
            .iter()
            .filter(|transfer| {
                matches!(
                    transfer.direction,
                    TransferDirection::HostToDevice | TransferDirection::DeviceToHost
                )
            })
            .fold(0u64, |acc, transfer| {
                acc.saturating_add(transfer.bytes_remaining.get())
            })
    }

    /// Remaining transfer bytes that contend with a `HostToDevice` import under
    /// this view's [`BusTopology`].
    pub fn contending_import_bytes(&self) -> u64 {
        self.active_transfers
            .iter()
            .filter(|transfer| match self.bus_topology {
                BusTopology::DiscretePcie => transfer.direction == TransferDirection::HostToDevice,
                BusTopology::UnifiedMemory => matches!(
                    transfer.direction,
                    TransferDirection::HostToDevice | TransferDirection::DeviceToHost
                ),
                BusTopology::CpuOnly => matches!(
                    transfer.direction,
                    TransferDirection::HostToDevice
                        | TransferDirection::DeviceToHost
                        | TransferDirection::L3ToHost
                ),
            })
            .fold(0u64, |acc, transfer| {
                acc.saturating_add(transfer.bytes_remaining.get())
            })
    }

    /// Remaining transfer bytes that contend with a `DeviceToHost` capture under
    /// this view's [`BusTopology`].
    pub fn contending_capture_bytes(&self) -> u64 {
        self.active_transfers
            .iter()
            .filter(|transfer| match self.bus_topology {
                BusTopology::DiscretePcie => transfer.direction == TransferDirection::DeviceToHost,
                BusTopology::UnifiedMemory => matches!(
                    transfer.direction,
                    TransferDirection::HostToDevice | TransferDirection::DeviceToHost
                ),
                BusTopology::CpuOnly => matches!(
                    transfer.direction,
                    TransferDirection::HostToDevice
                        | TransferDirection::DeviceToHost
                        | TransferDirection::L3ToHost
                ),
            })
            .fold(0u64, |acc, transfer| {
                acc.saturating_add(transfer.bytes_remaining.get())
            })
    }

    pub fn limits(&self) -> StepLimits {
        self.limits
    }

    /// The deepest context a step of this view touches.
    pub fn deepest_context(&self) -> usize {
        let generating = self.generating.iter().map(|request| request.context_tokens);
        let waiting = self
            .waiting
            .iter()
            .map(|prompt| prompt.done + prompt.remaining.get());
        generating.chain(waiting).max().unwrap_or(0)
    }
}
