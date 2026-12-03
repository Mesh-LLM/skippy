//! A step policy from `skippy_scheduler::step_plan` on the direct queue: the
//! queue becomes a [`StepView`], the policy's [`StepPlan`] becomes a
//! [`Selection`] with its cuts and holds, and each step that ran refits the
//! policy's cost model. Everything here runs on the scheduler's thread.

use super::{
    ArrivalOrder, BatchPolicy, BatchTuning, BatchView, Cut, Gather, Selection, select_in_order,
};
use crate::frontend::iteration_scheduler::iteration_work::{
    IterationWork, PromptOffer, PromptStart, RowFacts,
};
use serde_json::{Value, json};
use skippy_protocol::{BatchPolicyKind, PlanCost, PlanOutputBound, StepPlanConfig};
use skippy_scheduler::step_plan::{
    CaptureMode, ChunkGrid, ChunkOffer, DecodeRows, EngineFacts, GeneratingRequest, HoldReason,
    HostMetrics, MaxHold, MinChunk, NoHostMetrics, OutputBoundHint, PartitionParams,
    SetupAwarePartition, Share, SharedCostTerms, StallCap, StepClass, StepCostModel,
    StepCostSource, StepCostTerms, StepLimits, StepPolicy, StepShape, StepTokens, StepView, Ubatch,
    WaitingPrompt,
};
use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

pub(in crate::frontend::iteration_scheduler) struct Planned {
    kind: BatchPolicyKind,
    tuning: BatchTuning,
    policy: Box<dyn StepPolicy>,
    cost: Box<dyn StepCostModel>,
    cost_source: StepCostSource,
    min_chunk: MinChunk,
    hits: PrefixHits,
    sources: CostSources,
    /// The version of the outside terms last set into the cost model.
    peer_version: Option<u64>,
}

/// What the cost model reads besides the steps it observes.
pub(in crate::frontend::iteration_scheduler) struct CostSources {
    /// Terms published from outside (mesh-llm), if anything publishes them.
    pub(in crate::frontend::iteration_scheduler) peer: Option<SharedCostTerms>,
    pub(in crate::frontend::iteration_scheduler) host: Box<dyn HostMetrics>,
}

impl CostSources {
    /// Nothing from outside, and a host that reports nothing.
    pub(in crate::frontend::iteration_scheduler) fn local() -> Self {
        Self {
            peer: None,
            host: Box::new(NoHostMetrics),
        }
    }
}

impl Planned {
    pub(in crate::frontend::iteration_scheduler) fn new(
        kind: BatchPolicyKind,
        tuning: BatchTuning,
        plan: StepPlanConfig,
        ubatch: Ubatch,
        sources: CostSources,
    ) -> Self {
        let mut params = match kind {
            BatchPolicyKind::PlannedCoFinish => PartitionParams::co_finish(),
            BatchPolicyKind::PlannedShortestFirst
            | BatchPolicyKind::ArrivalOrder
            | BatchPolicyKind::PromptOrder => PartitionParams::shortest_first(),
        };
        if let Some(ms) = plan.stall_cap_ms {
            params.stall_cap = StallCap::from_millis(ms);
        }
        if let Some(ms) = plan.max_hold_ms {
            params.max_hold = Some(MaxHold::from_millis(ms));
        }
        params.output_bound = match plan.output_bound.unwrap_or_default() {
            PlanOutputBound::None => OutputBoundHint::None,
            PlanOutputBound::MaxTokens => OutputBoundHint::MaxTokens,
        };
        let cost_source = match plan.cost.unwrap_or_default() {
            PlanCost::Fixed => StepCostSource::Fixed,
            PlanCost::Online => StepCostSource::Online,
            PlanCost::ElasticWave => StepCostSource::ElasticWave,
        };
        let min_chunk = plan
            .min_chunk_tokens
            .and_then(|tokens| NonZeroUsize::try_from(tokens).ok())
            .map_or(MinChunk::DEFAULT, MinChunk::new);
        Self {
            kind,
            tuning,
            policy: Box::new(SetupAwarePartition::new(params)),
            cost: cost_source.model(ubatch),
            cost_source,
            min_chunk,
            hits: PrefixHits::default(),
            sources,
            peer_version: None,
        }
    }

    fn arrival(&self, view: &BatchView<'_>) -> Selection {
        select_in_order(view, |_, _| true)
    }
}

/// The queue as a step view: the pure view's rows, and where each sits in
/// the queue.
struct QueueRows {
    generating: Vec<GeneratingRequest>,
    generating_at: Vec<usize>,
    waiting: Vec<WaitingPrompt>,
    waiting_at: Vec<usize>,
}

impl QueueRows {
    fn of(view: &BatchView<'_>) -> Self {
        let mut rows = Self {
            generating: Vec::new(),
            generating_at: Vec::new(),
            waiting: Vec::new(),
            waiting_at: Vec::new(),
        };
        view.queued
            .iter()
            .enumerate()
            .for_each(|(position, request)| match request.work {
                IterationWork::Generation => {
                    let progress = match request.facts {
                        RowFacts::Progress(progress) => Some(progress),
                        RowFacts::None | RowFacts::Offer(_) => None,
                    };
                    rows.generating.push(GeneratingRequest {
                        produced: progress.map_or(0, |progress| progress.produced),
                        since_last_token: request.queued_for,
                        output_bound: progress.and_then(|progress| progress.output_bound),
                        context_tokens: progress.map_or(0, |progress| progress.context_tokens),
                    });
                    rows.generating_at.push(position);
                }
                IterationWork::Prompt(start) => {
                    let Some(tokens) = NonZeroUsize::new(request.tokens) else {
                        return;
                    };
                    rows.waiting
                        .push(waiting_prompt(view.now, start, tokens, request));
                    rows.waiting_at.push(position);
                }
            });
        rows
    }
}

/// A queued chunk as a waiting prompt. A chunk sent without an offer (a
/// whole prompt in one iteration) is taken whole or not at all.
fn waiting_prompt(
    now: Instant,
    start: PromptStart,
    tokens: NonZeroUsize,
    request: &super::QueuedRequest<'_>,
) -> WaitingPrompt {
    match request.facts {
        RowFacts::Offer(offer) => WaitingPrompt {
            order: start.place(),
            remaining: offer.remaining.max(tokens),
            done: offer.done,
            waited: now.saturating_duration_since(offer.began),
            offer: Some(
                ChunkOffer::at_least(tokens, offer.floor.min(tokens))
                    .unwrap_or(ChunkOffer::whole(tokens)),
            ),
            capture: CaptureMode::Snapshot,
            output_bound: offer.output_bound,
            prefix: None,
            next_checkpoint: offer.next_checkpoint,
        },
        RowFacts::None | RowFacts::Progress(_) => WaitingPrompt {
            order: start.place(),
            remaining: tokens,
            done: 0,
            waited: request.queued_for,
            offer: Some(ChunkOffer::whole(tokens)),
            capture: CaptureMode::Snapshot,
            output_bound: None,
            prefix: None,
            next_checkpoint: None,
        },
    }
}

impl BatchPolicy for Planned {
    fn kind(&self) -> BatchPolicyKind {
        self.kind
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
        let started = Instant::now();
        let rows = QueueRows::of(view);
        let (Some(lanes), Some(step_tokens)) = (
            NonZeroUsize::new(view.limits.lanes),
            NonZeroUsize::new(view.limits.token_budget),
        ) else {
            return self.arrival(view);
        };
        let limits = StepLimits {
            lanes,
            step_tokens: StepTokens::new(step_tokens),
            grid: ChunkGrid::DEFAULT,
            min_chunk: self.min_chunk,
            pool_room_tokens: None,
        };
        let Ok(step) = StepView::new(&rows.generating, &rows.waiting, limits) else {
            return self.arrival(view);
        };
        let step = step.with_engine(EngineFacts {
            prefix_hit_ratio: self.hits.ratio.and_then(Share::new),
        });
        let Ok(decision) = self.policy.plan(&step, self.cost.as_ref()) else {
            return self.arrival(view);
        };
        let plan = &decision.plan;
        let decode_rows = match plan.decode() {
            DecodeRows::All => rows.generating_at.clone(),
            DecodeRows::None => Vec::new(),
        };
        let cuts: Vec<Cut> = plan
            .chunks()
            .iter()
            .map(|chunk| (rows.waiting_at[chunk.prompt], chunk.tokens))
            .filter(|&(position, tokens)| tokens.get() < view.queued[position].tokens)
            .map(|(position, tokens)| Cut { position, tokens })
            .collect();
        let mut positions: Vec<usize> = plan
            .chunks()
            .iter()
            .map(|chunk| rows.waiting_at[chunk.prompt])
            .chain(decode_rows.iter().copied())
            .collect();
        positions.sort_unstable();
        let deepest = step.deepest_context();
        let planned = PlannedStep {
            policy: self.policy.name(),
            class: decision.class,
            predicted: decision.predicted,
            predicted_stall: decision.predicted_stall,
            predicted_decode: self
                .cost
                .predict(&StepShape::decode_only(rows.generating.len(), deepest)),
            shrunk: decision.shrunk,
            holds: plan
                .held()
                .iter()
                .map(|held| (rows.waiting_at[held.prompt], held.reason))
                .collect(),
            decode_left: match plan.decode() {
                DecodeRows::All => Vec::new(),
                DecodeRows::None => rows.generating_at.clone(),
            },
            shape: StepShape {
                decode_rows: decode_rows.len(),
                prompt_tokens: plan.prompt_tokens(),
                prompts: plan.chunks().len(),
                deepest_context: deepest,
            },
            inflight_prefill_tokens: rows
                .waiting
                .iter()
                .map(|prompt| prompt.remaining.get())
                .sum(),
            inflight_decode_rows: rows.generating.len(),
            planner_time: started.elapsed(),
        };
        Selection {
            positions,
            cuts,
            planned: Some(planned),
        }
    }

    fn record(&mut self, ran: &RanStep) -> StepReport {
        if let Some(published) = self.sources.peer.as_ref().and_then(SharedCostTerms::read)
            && self.peer_version != Some(published.version)
        {
            self.cost.set_terms(published.terms);
            self.peer_version = Some(published.version);
        }
        self.cost.note_host(&self.sources.host.sample());
        self.cost.observe(&ran.planned.shape, ran.took);
        self.policy.observe(&ran.planned.shape, ran.took);
        ran.prompts
            .iter()
            .for_each(|&(start, offer)| self.hits.observe(start, offer));
        StepReport {
            planned: ran.planned.clone(),
            took: ran.took,
            gap_max: ran.gap_max,
            cost_source: Some(self.cost_source),
            prefix_hit_ratio: self.hits.ratio,
            policy: self.policy.telemetry(),
            terms: self.cost.terms(),
        }
    }
}

/// The share of prompt tokens restored from the prefix cache, as a rolling
/// average over prompts as they begin.
#[derive(Debug, Default)]
struct PrefixHits {
    newest: Option<PromptStart>,
    ratio: Option<f64>,
}

impl PrefixHits {
    const WEIGHT: f64 = 1.0 / 16.0;

    fn observe(&mut self, start: PromptStart, offer: PromptOffer) {
        if self.newest.is_some_and(|newest| newest >= start) {
            return;
        }
        self.newest = Some(start);
        let total = offer.done + offer.remaining.get();
        let share = offer.restored as f64 / total.max(1) as f64;
        self.ratio = Some(
            self.ratio
                .map_or(share, |ratio| ratio + (share - ratio) * Self::WEIGHT),
        );
    }
}

/// What a planned step was to be, as the trace reports it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::frontend::iteration_scheduler) struct PlannedStep {
    policy: &'static str,
    class: StepClass,
    predicted: Duration,
    predicted_stall: Duration,
    predicted_decode: Duration,
    shrunk: bool,
    /// Queue positions of prompts held back, and why.
    holds: Vec<(usize, HoldReason)>,
    /// Queue positions of generated tokens a separate step leaves for the next.
    decode_left: Vec<usize>,
    shape: StepShape,
    inflight_prefill_tokens: usize,
    inflight_decode_rows: usize,
    planner_time: Duration,
}

impl PlannedStep {
    /// Whether the plan leaves the request at `position` out on purpose.
    pub(in crate::frontend::iteration_scheduler) fn leaves_out(&self, position: usize) -> bool {
        self.holds.iter().any(|&(held, _)| held == position) || self.decode_left.contains(&position)
    }
}

/// A planned step that ran.
pub(in crate::frontend::iteration_scheduler) struct RanStep {
    pub(in crate::frontend::iteration_scheduler) planned: PlannedStep,
    /// Its wall time under the runtime lease.
    pub(in crate::frontend::iteration_scheduler) took: Duration,
    /// The prompt chunks it ran, with their offers.
    pub(in crate::frontend::iteration_scheduler) prompts: Vec<(PromptStart, PromptOffer)>,
    /// The longest a generating request in it waited for its token, queued
    /// time and the step together.
    pub(in crate::frontend::iteration_scheduler) gap_max: Duration,
}

/// What a planned step's trace carries.
pub(in crate::frontend::iteration_scheduler) struct StepReport {
    planned: PlannedStep,
    took: Duration,
    gap_max: Duration,
    cost_source: Option<StepCostSource>,
    prefix_hit_ratio: Option<f64>,
    /// The policy's parameters and learned values.
    policy: Vec<(&'static str, f64)>,
    /// The cost model's terms after this step.
    terms: Option<StepCostTerms>,
}

impl StepReport {
    /// A step a queue-order policy ran: its plan as given, nothing learned.
    pub(in crate::frontend::iteration_scheduler) fn unplanned(ran: &RanStep) -> Self {
        Self {
            planned: ran.planned.clone(),
            took: ran.took,
            gap_max: ran.gap_max,
            cost_source: None,
            prefix_hit_ratio: None,
            policy: Vec::new(),
            terms: None,
        }
    }

    pub(in crate::frontend::iteration_scheduler) fn attributes(&self) -> BTreeMap<String, Value> {
        let ms = |duration: Duration| duration.as_secs_f64() * 1_000.0;
        let planned = &self.planned;
        let held = |reason: HoldReason| {
            planned
                .holds
                .iter()
                .filter(|&&(_, held)| held == reason)
                .count()
        };
        let attribute = |key: &str, value: Value| (format!("skippy.scheduler.plan.{key}"), value);
        let mut attributes: BTreeMap<String, Value> = self
            .policy
            .iter()
            .map(|&(key, value)| attribute(&format!("policy.{key}"), json!(value)))
            .collect();
        attributes.extend([
            attribute("policy", json!(planned.policy)),
            attribute("class", json!(planned.class.as_str())),
            attribute("predicted_ms", json!(ms(planned.predicted))),
            attribute("actual_ms", json!(ms(self.took))),
            attribute("predicted_stall_ms", json!(ms(planned.predicted_stall))),
            attribute("predicted_decode_ms", json!(ms(planned.predicted_decode))),
            attribute("gap_max_ms", json!(ms(self.gap_max))),
            attribute("shrunk", json!(planned.shrunk)),
            attribute("decode_rows", json!(planned.shape.decode_rows)),
            attribute("prompt_tokens", json!(planned.shape.prompt_tokens)),
            attribute("prompts", json!(planned.shape.prompts)),
            attribute("deepest_context", json!(planned.shape.deepest_context)),
            attribute("held_stall_cap", json!(held(HoldReason::StallCap))),
            attribute("held_barrier", json!(held(HoldReason::Barrier))),
            attribute("held_later_group", json!(held(HoldReason::LaterGroup))),
            attribute("held_step_full", json!(held(HoldReason::StepFull))),
            attribute("decode_left", json!(planned.decode_left.len())),
            attribute(
                "inflight_prefill_tokens",
                json!(planned.inflight_prefill_tokens),
            ),
            attribute("inflight_decode_rows", json!(planned.inflight_decode_rows)),
            attribute(
                "planner_us",
                json!(planned.planner_time.as_secs_f64() * 1e6),
            ),
            attribute("cost", json!(self.cost_source.map(StepCostSource::as_str))),
            attribute("prefix_hit_ratio", json!(self.prefix_hit_ratio)),
        ]);
        if let Some(terms) = self.terms {
            attributes.extend(
                terms
                    .named()
                    .into_iter()
                    .map(|(key, value)| attribute(&format!("cost.{key}"), json!(value))),
            );
        }
        attributes
    }
}
