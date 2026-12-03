//! Where the scheduler's batching decisions are made.
//!
//! A [`BatchPolicy`] answers two questions for the direct queue: how long a
//! batch waits for more requests ([`BatchPolicy::gather`]), and which queued
//! requests it takes ([`BatchPolicy::select`]). The scheduler checks every
//! selection before it runs ([`take_batch`]), so a policy can reorder and
//! hold back work but cannot break a session's ordering, starve the head of
//! the queue, or overfill an iteration.
//!
//! A new algorithm is a new [`BatchPolicyKind`] and an implementation here;
//! [`BatchTuning::resolve`] is the one place a backend gets different values.
//! A policy that plans whole steps is a [`skippy_scheduler::step_plan::StepPolicy`]
//! behind [`Planned`], which may also cut prompt chunks and hold rows back.

use super::direct_batch::{
    PREFILL_COALESCE_PER_TOKEN, PREFILL_COALESCE_WINDOW_MAX, direct_coalesce_target,
};
use super::iteration_work::{IterationWork, RowFacts};
use super::{DIRECT_ITERATION_COALESCE_WINDOW, DirectIteration};
use skippy_protocol::{
    BatchConfig, BatchMixing, BatchPolicyKind, PrefillPrompts, PrefillWait, WaitSessions,
};
use skippy_runtime::{BackendDeviceType, IterationBatchPhase};
use std::collections::{BTreeSet, VecDeque};
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

mod planned;
pub(super) use planned::{CostSources, Planned, PlannedStep, RanStep, StepReport};

/// The compute backend the stage's batches run on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BatchPlatform {
    Metal,
    Cuda,
    Vulkan,
    Cpu,
    Other,
}

impl BatchPlatform {
    /// From a backend device name as the runtime reports it (`MTL0`, `CUDA1`).
    pub(super) fn from_device_name(name: &str) -> Self {
        let family = name.trim_end_matches(|c: char| c.is_ascii_digit());
        match family.to_ascii_uppercase().as_str() {
            "MTL" | "METAL" => Self::Metal,
            "CUDA" => Self::Cuda,
            "VULKAN" => Self::Vulkan,
            "CPU" => Self::Cpu,
            _ => Self::Other,
        }
    }

    /// The first GPU the runtime reports, else its first device.
    pub(super) fn detect() -> Self {
        let Ok(devices) = skippy_runtime::backend_devices_untraced() else {
            return Self::Other;
        };
        devices
            .iter()
            .find(|device| {
                matches!(
                    device.device_type,
                    BackendDeviceType::Gpu | BackendDeviceType::IntegratedGpu
                )
            })
            .or_else(|| devices.first())
            .map_or(Self::Cpu, |device| Self::from_device_name(&device.name))
    }

    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Metal => "metal",
            Self::Cuda => "cuda",
            Self::Vulkan => "vulkan",
            Self::Cpu => "cpu",
            Self::Other => "other",
        }
    }
}

/// The values a policy waits and selects by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BatchTuning {
    /// How long generated tokens wait for the other active requests.
    pub(super) decode_window: Duration,
    /// How long a prompt waits for company, per prompt token. A prefill costs
    /// on the order of a millisecond a token, so a few microseconds a token
    /// buys the chance that requests arriving together prefill as one wave.
    pub(super) prefill_window_per_token: Duration,
    /// The longest a prompt waits. May be shorter than `decode_window`, or zero.
    pub(super) prefill_window_max: Duration,
    /// How many prompts one batch prefills. Unset, the policy chooses: all
    /// share under arrival order, and prompt order takes one at a time.
    pub(super) prefill_prompts: PrefillPrompts,
    /// How long a batch that holds a prompt waits for more requests.
    pub(super) prefill_wait: PrefillWait,
    /// Whether prompt chunks and generated tokens share a batch.
    pub(super) mixing: BatchMixing,
    /// The sessions a batch waits for.
    pub(super) wait_sessions: WaitSessions,
}

impl BatchTuning {
    /// The policy's values for `platform`, with whatever the stage configures
    /// laid over them.
    pub(super) fn resolve(
        platform: BatchPlatform,
        config: &BatchConfig,
        prefill_coalesce_max_ms: Option<u32>,
    ) -> Self {
        let base = match platform {
            BatchPlatform::Metal
            | BatchPlatform::Cuda
            | BatchPlatform::Vulkan
            | BatchPlatform::Cpu
            | BatchPlatform::Other => Self {
                decode_window: DIRECT_ITERATION_COALESCE_WINDOW,
                prefill_window_per_token: PREFILL_COALESCE_PER_TOKEN,
                prefill_window_max: PREFILL_COALESCE_WINDOW_MAX,
                prefill_prompts: match config.policy.unwrap_or_default() {
                    BatchPolicyKind::ArrivalOrder
                    | BatchPolicyKind::PlannedShortestFirst
                    | BatchPolicyKind::PlannedCoFinish => PrefillPrompts::All,
                    BatchPolicyKind::PromptOrder => PrefillPrompts::ONE,
                },
                prefill_wait: PrefillWait::Active,
                mixing: BatchMixing::Mixed,
                wait_sessions: WaitSessions::Direct,
            },
        };
        Self {
            decode_window: config.decode_window_us.map_or(base.decode_window, |us| {
                Duration::from_micros(u64::from(us))
            }),
            prefill_window_per_token: config
                .prefill_window_per_token_us
                .map_or(base.prefill_window_per_token, |us| {
                    Duration::from_micros(u64::from(us))
                }),
            prefill_window_max: prefill_coalesce_max_ms.map_or(base.prefill_window_max, |ms| {
                Duration::from_millis(u64::from(ms))
            }),
            prefill_prompts: config.prefill_prompts.unwrap_or(base.prefill_prompts),
            prefill_wait: config.prefill_wait.unwrap_or(base.prefill_wait),
            mixing: config.mixing.unwrap_or(base.mixing),
            wait_sessions: config.wait_sessions.unwrap_or(base.wait_sessions),
        }
    }

    /// The wait for a batch that holds a prefill of `tokens`: a small fraction
    /// of the prefill itself, at least the decode window, never past the cap.
    pub(super) fn prefill_window(&self, tokens: usize) -> Duration {
        (self.prefill_window_per_token * u32::try_from(tokens).unwrap_or(u32::MAX))
            .max(self.decode_window)
            .min(self.prefill_window_max)
    }
}

/// One queued request, as a policy sees it.
#[derive(Clone, Copy, Debug)]
pub(super) struct QueuedRequest<'a> {
    pub(super) session: &'a str,
    pub(super) tokens: usize,
    pub(super) work: IterationWork,
    /// What its lane told a planned policy.
    pub(super) facts: RowFacts,
    /// How long it has been queued.
    pub(super) queued_for: Duration,
}

/// What one batch may hold. Named fields, so the counts cannot be passed in
/// each other's place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BatchLimits {
    /// Requests.
    pub(super) lanes: usize,
    /// Tokens, prompt and generated together.
    pub(super) token_budget: usize,
    /// Prompts with a chunk in the batch.
    pub(super) prefill_prompts: PrefillPrompts,
    /// Whether prompt chunks and generated tokens may share it.
    pub(super) mixing: BatchMixing,
}

/// What the scheduler knows when it is about to form a batch. `queued` is in
/// arrival order.
#[derive(Clone, Debug)]
pub(super) struct BatchView<'a> {
    pub(super) now: Instant,
    pub(super) queued: Vec<QueuedRequest<'a>>,
    /// Sessions a batch waits for, queued or not, as
    /// [`BatchTuning::wait_sessions`] counts them.
    pub(super) active_sessions: usize,
    pub(super) limits: BatchLimits,
}

impl<'a> BatchView<'a> {
    pub(super) fn of(
        queue: &'a VecDeque<DirectIteration>,
        active_sessions: usize,
        limits: BatchLimits,
    ) -> Self {
        let now = Instant::now();
        Self {
            now,
            queued: queue
                .iter()
                .map(|request| QueuedRequest {
                    session: &request.session_id,
                    tokens: request.token_ids.len(),
                    work: request.work,
                    facts: request.facts,
                    queued_for: now.saturating_duration_since(request.enqueued_at),
                })
                .collect(),
            active_sessions,
            limits,
        }
    }
}

/// Wait until `target` requests are queued or `window` has passed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Gather {
    pub(super) target: usize,
    pub(super) window: Duration,
}

/// A prompt chunk the batch runs only the first tokens of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Cut {
    pub(super) position: usize,
    pub(super) tokens: NonZeroUsize,
}

/// The requests to run now: positions in [`BatchView::queued`], the chunks
/// cut short, and, from a planned policy, the plan that left the rest out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Selection {
    pub(super) positions: Vec<usize>,
    pub(super) cuts: Vec<Cut>,
    pub(super) planned: Option<PlannedStep>,
}

impl Selection {
    /// Every chosen request whole, as the queue-order policies choose.
    pub(super) fn whole(positions: Vec<usize>) -> Self {
        Self {
            positions,
            cuts: Vec::new(),
            planned: None,
        }
    }

    /// Tokens the batch runs of the request at `position`.
    fn tokens_at(&self, view: &BatchView<'_>, position: usize) -> usize {
        self.cuts
            .iter()
            .find(|cut| cut.position == position)
            .map_or(view.queued[position].tokens, |cut| cut.tokens.get())
    }
}

pub(super) trait BatchPolicy: Send {
    fn kind(&self) -> BatchPolicyKind;
    fn tuning(&self) -> BatchTuning;
    fn gather(&self, view: &BatchView<'_>) -> Gather;
    fn select(&mut self, view: &BatchView<'_>) -> Selection;
    /// A batch it planned ran; what it learns comes back for the trace.
    /// Called only for selections that carry a plan.
    fn record(&mut self, ran: &RanStep) -> StepReport;
}

/// The settings the scheduler's mechanics tests are written against: arrival
/// order, a prompt waiting for a full wave, and every runtime session awaited.
#[cfg(test)]
pub(in crate::frontend::iteration_scheduler) fn wave_config() -> BatchConfig {
    BatchConfig {
        policy: Some(BatchPolicyKind::ArrivalOrder),
        prefill_wait: Some(PrefillWait::Wave),
        wait_sessions: Some(WaitSessions::Runtime),
        ..BatchConfig::default()
    }
}

/// The [`wave_config`] policy, on an unnamed backend.
#[cfg(test)]
pub(in crate::frontend::iteration_scheduler) fn wave_policy() -> Box<dyn BatchPolicy> {
    batch_policy(
        BatchPolicyKind::ArrivalOrder,
        BatchTuning::resolve(BatchPlatform::Other, &wave_config(), None),
    )
}

#[cfg(test)]
pub(super) fn batch_policy(kind: BatchPolicyKind, tuning: BatchTuning) -> Box<dyn BatchPolicy> {
    batch_policy_with_plan(
        kind,
        tuning,
        skippy_protocol::StepPlanConfig::default(),
        skippy_scheduler::step_plan::Ubatch::DEFAULT,
    )
}

pub(super) fn batch_policy_with_plan(
    kind: BatchPolicyKind,
    tuning: BatchTuning,
    plan: skippy_protocol::StepPlanConfig,
    ubatch: skippy_scheduler::step_plan::Ubatch,
) -> Box<dyn BatchPolicy> {
    match kind {
        BatchPolicyKind::ArrivalOrder => Box::new(ArrivalOrder { tuning }),
        BatchPolicyKind::PromptOrder => Box::new(PromptOrder { tuning }),
        BatchPolicyKind::PlannedShortestFirst | BatchPolicyKind::PlannedCoFinish => Box::new(
            Planned::new(kind, tuning, plan, ubatch, CostSources::local()),
        ),
    }
}

/// Requests join in the order they arrived. A batch of generated tokens
/// waits the decode window for the sessions already active; one that holds a
/// prompt waits as [`BatchTuning::prefill_wait`] says.
pub(super) struct ArrivalOrder {
    pub(super) tuning: BatchTuning,
}

impl BatchPolicy for ArrivalOrder {
    fn kind(&self) -> BatchPolicyKind {
        BatchPolicyKind::ArrivalOrder
    }

    fn tuning(&self) -> BatchTuning {
        self.tuning
    }

    fn gather(&self, view: &BatchView<'_>) -> Gather {
        let prefill_tokens = view
            .queued
            .iter()
            .filter(|request| request.work.phase() == IterationBatchPhase::Prefill)
            .map(|request| request.tokens)
            .max();
        let lanes = view.limits.lanes;
        match (prefill_tokens, self.tuning.prefill_wait) {
            (Some(tokens), PrefillWait::Wave) => Gather {
                target: lanes,
                window: self.tuning.prefill_window(tokens),
            },
            (Some(_), PrefillWait::Active) | (None, _) => Gather {
                target: direct_coalesce_target(view.active_sessions, view.queued.len(), lanes),
                window: self.tuning.decode_window,
            },
        }
    }

    fn select(&mut self, view: &BatchView<'_>) -> Selection {
        select_in_order(view, |_, _| true)
    }

    fn record(&mut self, ran: &RanStep) -> StepReport {
        StepReport::unplanned(ran)
    }
}

/// The oldest prompts prefill first, so with one at a time the first prompt
/// of a wave reaches its first token after its own prefill rather than the
/// whole wave's. A batch takes a chunk from each of the oldest prompts, as
/// many as [`BatchLimits::prefill_prompts`] allows, and the generated tokens
/// queued, unless [`BatchLimits::mixing`] keeps them apart; it waits as
/// [`ArrivalOrder`] does.
pub(super) struct PromptOrder {
    pub(super) tuning: BatchTuning,
}

impl BatchPolicy for PromptOrder {
    fn kind(&self) -> BatchPolicyKind {
        BatchPolicyKind::PromptOrder
    }

    fn tuning(&self) -> BatchTuning {
        self.tuning
    }

    fn gather(&self, view: &BatchView<'_>) -> Gather {
        ArrivalOrder {
            tuning: self.tuning,
        }
        .gather(view)
    }

    fn select(&mut self, view: &BatchView<'_>) -> Selection {
        let mut prompts: Vec<_> = view
            .queued
            .iter()
            .enumerate()
            .filter_map(|(position, request)| {
                request.work.prompt_start().map(|start| (start, position))
            })
            .collect();
        prompts.sort_unstable();
        let oldest: BTreeSet<usize> = prompts
            .into_iter()
            .enumerate()
            .take_while(|&(rank, _)| view.limits.prefill_prompts.allows(rank + 1))
            .map(|(_, (_, position))| position)
            .collect();
        select_in_order(view, |position, request| {
            request.work == IterationWork::Generation || oldest.contains(&position)
        })
    }

    fn record(&mut self, ran: &RanStep) -> StepReport {
        StepReport::unplanned(ran)
    }
}

/// The requests `admits` lets in, in queue order, up to the batch's limits.
fn select_in_order(
    view: &BatchView<'_>,
    admits: impl Fn(usize, &QueuedRequest<'_>) -> bool,
) -> Selection {
    let limits = view.limits;
    // Kept apart, the batch is of the head's kind.
    let only = match limits.mixing {
        BatchMixing::Mixed => None,
        BatchMixing::Separate => view.queued.first().map(|request| request.work.phase()),
    };
    let mut budget = limits.token_budget;
    let mut prompts = 0;
    // Sessions with a request taken or passed over: a later request from
    // one must wait, so it cannot overtake the earlier one.
    let mut claimed = BTreeSet::new();
    let mut selected = Vec::new();
    for (position, request) in view.queued.iter().enumerate() {
        if selected.len() >= limits.lanes || budget == 0 {
            break;
        }
        if !claimed.insert(request.session) {
            continue;
        }
        let prompt = request.work.prompt_start().is_some();
        // Keep scanning past a chunk that does not fit, so smaller decode
        // rows queued behind a large prefill chunk still join this wave.
        if !admits(position, request)
            || request.tokens > budget
            || (prompt && !limits.prefill_prompts.allows(prompts + 1))
            || only.is_some_and(|phase| phase != request.work.phase())
        {
            continue;
        }
        budget -= request.tokens;
        prompts += usize::from(prompt);
        selected.push(position);
    }
    Selection::whole(selected)
}

/// Why a policy's selection was not run as given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BatchRejection {
    Empty,
    NotInQueueOrder,
    OutOfRange,
    TooManyRequests,
    OverTokenBudget,
    SessionTwice,
    OvertakesSession,
    SkipsQueueHead,
    TooManyPrompts,
    MixesPromptsAndTokens,
    CutsWholeOrUnselected,
}

impl BatchRejection {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::NotInQueueOrder => "not_in_queue_order",
            Self::OutOfRange => "out_of_range",
            Self::TooManyRequests => "too_many_requests",
            Self::OverTokenBudget => "over_token_budget",
            Self::TooManyPrompts => "too_many_prompts",
            Self::MixesPromptsAndTokens => "mixes_prompts_and_tokens",
            Self::SessionTwice => "session_twice",
            Self::OvertakesSession => "overtakes_session",
            Self::SkipsQueueHead => "skips_queue_head",
            Self::CutsWholeOrUnselected => "cuts_whole_or_unselected",
        }
    }
}

/// The rules every batch keeps, whichever policy chose it.
///
/// The head of the queue always fits a fresh budget (iterations are validated
/// against it when queued), so requiring it keeps every request moving. A
/// prompt at the head may instead wait while older prompts take the room it
/// would need: prompts start in order and end, so its turn still comes. A
/// planned step may leave the head out when its plan says why (a prompt held
/// under the stall cap, behind the barrier or for a later group, or generated
/// tokens left for the next step); the plan bounds how long that lasts.
pub(super) fn check_selection(
    view: &BatchView<'_>,
    selection: &Selection,
) -> Result<(), BatchRejection> {
    let positions = &selection.positions;
    if positions.is_empty() {
        return Err(BatchRejection::Empty);
    }
    if positions.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(BatchRejection::NotInQueueOrder);
    }
    if positions
        .iter()
        .any(|&position| position >= view.queued.len())
    {
        return Err(BatchRejection::OutOfRange);
    }
    let head_left_by_plan = selection
        .planned
        .as_ref()
        .is_some_and(|planned| planned.leaves_out(0));
    if positions[0] != 0 && !head_left_by_plan && !waits_for_older_prompts(view, positions) {
        return Err(BatchRejection::SkipsQueueHead);
    }
    let cut_well = selection.cuts.iter().all(|cut| {
        positions.binary_search(&cut.position).is_ok()
            && cut.tokens.get() < view.queued[cut.position].tokens
            && view.queued[cut.position].work.prompt_start().is_some()
    });
    if !cut_well {
        return Err(BatchRejection::CutsWholeOrUnselected);
    }
    if let Some(rejection) = over_limits(view, positions, |position| {
        selection.tokens_at(view, position)
    }) {
        return Err(rejection);
    }
    let mut sessions = BTreeSet::new();
    if !positions
        .iter()
        .all(|&position| sessions.insert(view.queued[position].session))
    {
        return Err(BatchRejection::SessionTwice);
    }
    let overtakes = positions.iter().any(|&position| {
        view.queued[..position]
            .iter()
            .enumerate()
            .any(|(earlier, request)| {
                request.session == view.queued[position].session
                    && positions.binary_search(&earlier).is_err()
            })
    });
    if overtakes {
        return Err(BatchRejection::OvertakesSession);
    }
    Ok(())
}

/// The first of the batch's limits `positions` breaks, if any, with
/// `tokens` the tokens the batch runs of each.
fn over_limits(
    view: &BatchView<'_>,
    positions: &[usize],
    tokens: impl Fn(usize) -> usize,
) -> Option<BatchRejection> {
    let limits = view.limits;
    let rows = || positions.iter().map(|&position| &view.queued[position]);
    if positions.len() > limits.lanes {
        return Some(BatchRejection::TooManyRequests);
    }
    if positions
        .iter()
        .map(|&position| tokens(position))
        .sum::<usize>()
        > limits.token_budget
    {
        return Some(BatchRejection::OverTokenBudget);
    }
    let prompts = rows()
        .filter(|request| request.work.prompt_start().is_some())
        .count();
    if !limits.prefill_prompts.allows(prompts) {
        return Some(BatchRejection::TooManyPrompts);
    }
    let mixed = prompts > 0 && prompts < positions.len();
    (limits.mixing == BatchMixing::Separate && mixed)
        .then_some(BatchRejection::MixesPromptsAndTokens)
}

/// Whether the head is a prompt that waits for older ones: the batch runs a
/// prompt, every prompt in it started before the head, and the head would not
/// fit beside them.
fn waits_for_older_prompts(view: &BatchView<'_>, positions: &[usize]) -> bool {
    let Some(head) = view.queued[0].work.prompt_start() else {
        return false;
    };
    let mut starts = positions
        .iter()
        .filter_map(|&position| view.queued[position].work.prompt_start())
        .peekable();
    if starts.peek().is_none() || !starts.all(|start| start < head) {
        return false;
    }
    let with_head: Vec<usize> = std::iter::once(0)
        .chain(positions.iter().copied())
        .collect();
    over_limits(view, &with_head, |position| view.queued[position].tokens).is_some()
}

/// A batch taken off the queue.
pub(super) struct TakenBatch {
    pub(super) batch: Vec<DirectIteration>,
    /// Why the policy's selection was set aside for arrival order.
    pub(super) rejection: Option<BatchRejection>,
    /// The plan the batch runs, from a planned policy.
    pub(super) planned: Option<PlannedStep>,
}

/// A batch off the queue: the policy's selection when it keeps the rules,
/// otherwise arrival order, with the reason the policy's was set aside.
///
/// Requests left behind keep their order; a chunk cut short runs its first
/// tokens and goes back to its lane, which offers the rest. The batch is
/// ordered by session so arrival timing cannot permute graph rows between
/// otherwise identical waves.
pub(super) fn take_batch(
    queue: &mut VecDeque<DirectIteration>,
    policy: &mut dyn BatchPolicy,
    active_sessions: usize,
    limits: BatchLimits,
) -> TakenBatch {
    if queue.is_empty() {
        return TakenBatch {
            batch: Vec::new(),
            rejection: None,
            planned: None,
        };
    }
    let (selection, rejection) = {
        let view = BatchView::of(queue, active_sessions, limits);
        let selection = policy.select(&view);
        match check_selection(&view, &selection) {
            Ok(()) => (selection, None),
            Err(rejection) => {
                let fallback = ArrivalOrder {
                    tuning: policy.tuning(),
                }
                .select(&view);
                (fallback, Some(rejection))
            }
        }
    };
    let Selection {
        positions,
        cuts,
        planned,
    } = selection;
    let mut batch = Vec::with_capacity(positions.len());
    let mut left = VecDeque::with_capacity(queue.len());
    let mut wanted = positions.iter().copied().peekable();
    for (position, mut request) in std::mem::take(queue).into_iter().enumerate() {
        if wanted.peek() == Some(&position) {
            wanted.next();
            if let Some(cut) = cuts.iter().find(|cut| cut.position == position) {
                request.cut(cut.tokens);
            }
            batch.push(request);
        } else {
            left.push_back(request);
        }
    }
    *queue = left;
    batch.sort_unstable_by(|left, right| left.session_id.cmp(&right.session_id));
    TakenBatch {
        batch,
        rejection,
        planned,
    }
}

#[cfg(test)]
mod tests;
