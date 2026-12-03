//! The elastic wave scheduler ([`super::elastic_wave`], taken as written) as
//! a [`StepPolicy`]: the view becomes its arguments, its plan becomes a
//! [`StepPlan`], and the steps that ran refit its own estimator. Where a
//! [`StepPlan`] cannot hold one of its decisions, the adapter conforms it and
//! counts that in [`Conformed`].
//!
//! Its admission gate, KV and recurrent residency and SLO slack are not
//! reachable from a step policy and are not part of this arm.

use super::StepPolicy;
use super::cost::{StepCostModel, StepShape, Ubatch};
use super::elastic_wave::{
    CalibrationProfile, DeviceLane, ElasticWaveScheduler, PrefillSlice, QueuedPrefill,
    StepFeatures, StepPlan as WavePlan, StepTimeEstimator, WaveConfig,
};
use super::plan::{
    DecodeRows, Held, HoldReason, PlanError, PlannedChunk, StepClass, StepDecision, StepPlan,
};
use super::view::{StepView, WaitingPrompt};
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

/// How far after the injected base the policy's clock stands, so a prompt's
/// arrival (the clock minus its wait) is always representable.
const CLOCK_HEADROOM: Duration = Duration::from_secs(24 * 60 * 60);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixCache {
    Enabled,
    Disabled,
}

/// His [`WaveConfig`], typed. [`Default`] is his default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaveOptions {
    pub max_elastic_tokens: NonZeroUsize,
    pub coalesce_window: Duration,
    pub max_decode_streak: usize,
    pub prefix_cache: PrefixCache,
    pub explore_interval_steps: usize,
    pub explore_max_pt: usize,
    pub explore_max_decode: usize,
}

impl Default for WaveOptions {
    fn default() -> Self {
        let cfg = WaveConfig::default();
        Self {
            max_elastic_tokens: NonZeroUsize::new(cfg.max_elastic_tokens)
                .unwrap_or(NonZeroUsize::MIN),
            coalesce_window: cfg.coalesce_window,
            max_decode_streak: cfg.max_decode_streak,
            prefix_cache: if cfg.prefix_cache_enabled {
                PrefixCache::Enabled
            } else {
                PrefixCache::Disabled
            },
            explore_interval_steps: cfg.explore_interval_steps,
            explore_max_pt: cfg.explore_max_pt,
            explore_max_decode: cfg.explore_max_decode,
        }
    }
}

impl WaveOptions {
    pub fn config(self) -> WaveConfig {
        WaveConfig {
            max_elastic_tokens: self.max_elastic_tokens.get(),
            coalesce_window: self.coalesce_window,
            max_decode_streak: self.max_decode_streak,
            prefix_cache_enabled: self.prefix_cache == PrefixCache::Enabled,
            explore_interval_steps: self.explore_interval_steps,
            explore_max_pt: self.explore_max_pt,
            explore_max_decode: self.explore_max_decode,
        }
    }
}

/// Where the estimator starts. The probes and the disk cache run dummy
/// forward passes and write files, so the caller that runs them hands the
/// result in; the adapter never does either.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Calibration {
    /// His cold start: no machine-specific assumptions.
    #[default]
    Off,
    /// A profile loaded from his disk cache.
    Profile(CalibrationProfile),
    /// Wall times of `startup_calibration_probes()`, in its order.
    Probes {
        measured_ms: [f64; 7],
        ckpt_ms: Option<f64>,
    },
}

impl Calibration {
    fn estimator(&self) -> StepTimeEstimator {
        match self {
            Self::Off => StepTimeEstimator::new_uncalibrated(DeviceLane::Gpu),
            Self::Profile(profile) => StepTimeEstimator::from_calibration(DeviceLane::Gpu, profile),
            Self::Probes {
                measured_ms,
                ckpt_ms,
            } => StepTimeEstimator::from_probes(DeviceLane::Gpu, *measured_ms, *ckpt_ms),
        }
    }
}

/// Where his plan could not be expressed as a step plan, and what the
/// adapter did, counted in slices (or steps).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Conformed {
    /// A slice longer than the offer its lane handed in, cut to the offer.
    pub cut_to_offer: u64,
    /// A slice longer than the step's token room, cut to it.
    pub cut_to_step_limit: u64,
    /// A partial slice off the 64-token grid, rounded down onto it.
    pub snapped_to_grid: u64,
    /// A partial slice under the minimum chunk, dropped.
    pub dropped_below_min: u64,
    /// A slice past the step's rows, dropped.
    pub dropped_over_lanes: u64,
    /// A checkpoint it asked for after a slice; the lane decides those.
    pub checkpoints_asked: u64,
    /// A pure prefill step whose slices were all dropped, run with the
    /// generating rows instead.
    pub decode_forced: u64,
    /// A pure decode step with nothing generating, which has no step plan.
    pub empty_fallbacks: u64,
}

impl Conformed {
    const STEP: [&'static str; 8] = [
        "step_cut_to_offer",
        "step_cut_to_step_limit",
        "step_snapped_to_grid",
        "step_dropped_below_min",
        "step_dropped_over_lanes",
        "step_checkpoints_asked",
        "step_decode_forced",
        "step_empty_fallbacks",
    ];
    const TOTAL: [&'static str; 8] = [
        "total_cut_to_offer",
        "total_cut_to_step_limit",
        "total_snapped_to_grid",
        "total_dropped_below_min",
        "total_dropped_over_lanes",
        "total_checkpoints_asked",
        "total_decode_forced",
        "total_empty_fallbacks",
    ];

    fn counts(self) -> [u64; 8] {
        [
            self.cut_to_offer,
            self.cut_to_step_limit,
            self.snapped_to_grid,
            self.dropped_below_min,
            self.dropped_over_lanes,
            self.checkpoints_asked,
            self.decode_forced,
            self.empty_fallbacks,
        ]
    }

    fn add(&mut self, other: Self) {
        self.cut_to_offer += other.cut_to_offer;
        self.cut_to_step_limit += other.cut_to_step_limit;
        self.snapped_to_grid += other.snapped_to_grid;
        self.dropped_below_min += other.dropped_below_min;
        self.dropped_over_lanes += other.dropped_over_lanes;
        self.checkpoints_asked += other.checkpoints_asked;
        self.decode_forced += other.decode_forced;
        self.empty_fallbacks += other.empty_fallbacks;
    }

    /// Slices the step plan holds differently from how he asked.
    pub fn slices_changed(self) -> u64 {
        self.cut_to_offer
            + self.cut_to_step_limit
            + self.snapped_to_grid
            + self.dropped_below_min
            + self.dropped_over_lanes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveVariant {
    PureDecode,
    PurePrefill,
    Hybrid,
}

impl WaveVariant {
    const fn code(self) -> f64 {
        match self {
            Self::PureDecode => 0.0,
            Self::PurePrefill => 1.0,
            Self::Hybrid => 2.0,
        }
    }
}

/// What the last plan asked and why, as plain data. The gate fields are
/// his interference gate over the slices he asked for, recomputed from the
/// same estimator; absent when no generating row shared a step with a prompt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaveDecision {
    pub variant: WaveVariant,
    pub n_decode: usize,
    pub avg_ctx_k: f64,
    pub rolling_hit_ratio: f64,
    pub asked_prompts: usize,
    pub asked_tokens: usize,
    pub gate: Option<MixGate>,
    /// His estimator's prediction for the step as planned, in ms.
    pub wave_predicted_ms: f64,
    /// The seam's cost model's prediction for the same step, in ms.
    pub seam_predicted_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixGate {
    pub t_decode_ms: f64,
    pub t_prefill_ms: f64,
    pub t_hybrid_ms: f64,
}

impl MixGate {
    pub fn delta_mix_ms(&self) -> f64 {
        self.t_hybrid_ms - (self.t_decode_ms + self.t_prefill_ms)
    }
}

pub struct ElasticWave {
    inner: ElasticWaveScheduler,
    estimator: StepTimeEstimator,
    ubatch: Ubatch,
    clock: Instant,
    /// Mean decode context of the last plan; the step observed next ran it.
    avg_ctx_k: f64,
    step: Conformed,
    total: Conformed,
    last: Option<WaveDecision>,
}

/// One offered prompt as the policy queues it.
struct Offered {
    index: usize,
    queued: QueuedPrefill,
}

impl ElasticWave {
    /// `base` is the instant its clock is anchored to: every wait it sees
    /// comes from the view, so the same views plan the same steps whatever
    /// the real clock says.
    pub fn new(
        options: WaveOptions,
        calibration: &Calibration,
        ubatch: Ubatch,
        base: Instant,
    ) -> Self {
        Self {
            inner: ElasticWaveScheduler::new(options.config()),
            estimator: calibration.estimator(),
            ubatch,
            clock: base.checked_add(CLOCK_HEADROOM).unwrap_or(base),
            avg_ctx_k: 0.0,
            step: Conformed::default(),
            total: Conformed::default(),
            last: None,
        }
    }

    pub fn estimator(&self) -> &StepTimeEstimator {
        &self.estimator
    }

    pub fn last_decision(&self) -> Option<&WaveDecision> {
        self.last.as_ref()
    }

    pub fn conformed(&self) -> (Conformed, Conformed) {
        (self.step, self.total)
    }

    /// The learned coefficients as a cacheable profile, for the caller that
    /// owns the disk cache.
    pub fn profile(
        &self,
        device_id: &str,
        model_sha256: &str,
        kv_type: &str,
    ) -> CalibrationProfile {
        self.estimator
            .to_calibration(device_id, model_sha256, kv_type)
    }

    pub fn observe_checkpoint(&mut self, took: Duration) {
        self.estimator.observe_ckpt_ms(took.as_secs_f64() * 1_000.0);
    }

    fn features(&self, shape: &StepShape) -> StepFeatures {
        StepFeatures {
            n_decode: shape.decode_rows,
            n_prefill_prompts: shape.prompts,
            prefill_tokens: shape.prompt_tokens,
            avg_ctx_k: self.avg_ctx_k,
            extra_ubatches: self.ubatch.count(shape.prompt_tokens).saturating_sub(1),
        }
    }

    fn predict_ms(&self, shape: &StepShape) -> f64 {
        self.estimator.predict_ms(self.features(shape))
    }

    fn queue(&self, view: &StepView<'_>) -> Vec<Offered> {
        let mut offered: Vec<Offered> = view
            .waiting()
            .iter()
            .enumerate()
            .filter(|(_, prompt)| prompt.offer.is_some())
            .map(|(index, prompt)| Offered {
                index,
                queued: QueuedPrefill {
                    req_id: prompt.order,
                    remaining_tokens: prompt.remaining.get(),
                    arrived_at: self
                        .clock
                        .checked_sub(prompt.waited.min(CLOCK_HEADROOM))
                        .unwrap_or(self.clock),
                    next_reuse_boundary: prompt.next_checkpoint.map(NonZeroUsize::get),
                },
            })
            .collect();
        offered.sort_by_key(|entry| entry.queued.req_id);
        offered
    }

    fn gate(&self, n_decode: usize, slices: &[PrefillSlice]) -> Option<MixGate> {
        if n_decode == 0 || slices.is_empty() {
            return None;
        }
        let features = |decode: usize, prompts: usize, tokens: usize| StepFeatures {
            n_decode: decode,
            n_prefill_prompts: prompts,
            prefill_tokens: tokens,
            avg_ctx_k: self.avg_ctx_k,
            extra_ubatches: 0,
        };
        let tokens = slices.iter().map(|slice| slice.tokens).sum();
        Some(MixGate {
            t_decode_ms: self.estimator.predict_ms(features(n_decode, 0, 0)),
            t_prefill_ms: self.estimator.predict_ms(features(0, slices.len(), tokens)),
            t_hybrid_ms: self
                .estimator
                .predict_ms(features(n_decode, slices.len(), tokens)),
        })
    }

    fn finish(&mut self, step: Conformed) {
        self.step = step;
        self.total.add(step);
    }
}

/// How one of his slices fares against the step's limits.
enum Take {
    Tokens(NonZeroUsize),
    BelowMin,
}

/// The tokens a step plan can take of `asked` from `prompt` within `room`:
/// no more than its offer, and short of the offer only on the grid and no
/// shorter than the minimum chunk or the offer's floor.
fn take(
    view: &StepView<'_>,
    prompt: &WaitingPrompt,
    asked: usize,
    room: usize,
    step: &mut Conformed,
) -> Take {
    let Some(offer) = prompt.offer else {
        return Take::BelowMin;
    };
    if asked > offer.tokens() {
        step.cut_to_offer += 1;
    }
    let wanted = asked.min(offer.tokens());
    if wanted > room {
        step.cut_to_step_limit += 1;
    }
    let tokens = wanted.min(room);
    if tokens == offer.tokens() {
        return NonZeroUsize::new(tokens).map_or(Take::BelowMin, Take::Tokens);
    }
    let limits = view.limits();
    let grid = limits.grid.get();
    let on_grid = ((prompt.done + tokens) / grid * grid).saturating_sub(prompt.done);
    if on_grid != tokens {
        step.snapped_to_grid += 1;
    }
    if on_grid < limits.min_chunk.get().max(offer.floor()) {
        return Take::BelowMin;
    }
    NonZeroUsize::new(on_grid).map_or(Take::BelowMin, Take::Tokens)
}

impl ElasticWave {
    fn conform(
        &self,
        view: &StepView<'_>,
        offered: &[Offered],
        decode: DecodeRows,
        slices: &[PrefillSlice],
        step: &mut Conformed,
    ) -> Vec<PlannedChunk> {
        let limits = view.limits();
        let rows = match decode {
            DecodeRows::All => view.generating().len(),
            DecodeRows::None => 0,
        };
        let mut room = limits
            .pool_room_tokens
            .map_or(limits.step_tokens.get(), |pool| {
                pool.min(limits.step_tokens.get())
            })
            .saturating_sub(rows);
        let mut lanes = limits.lanes.get().saturating_sub(rows);
        let mut chunks = Vec::new();
        for slice in slices {
            let Some(entry) = offered
                .iter()
                .find(|entry| entry.queued.req_id == slice.req_id)
            else {
                continue;
            };
            if lanes == 0 {
                step.dropped_over_lanes += 1;
                continue;
            }
            match take(view, &view.waiting()[entry.index], slice.tokens, room, step) {
                Take::Tokens(tokens) => {
                    room -= tokens.get();
                    lanes -= 1;
                    chunks.push(PlannedChunk {
                        prompt: entry.index,
                        tokens,
                    });
                }
                Take::BelowMin => step.dropped_below_min += 1,
            }
        }
        chunks
    }
}

impl StepPolicy for ElasticWave {
    fn name(&self) -> &'static str {
        "elastic_wave"
    }

    fn plan(
        &mut self,
        view: &StepView<'_>,
        cost: &dyn StepCostModel,
    ) -> Result<StepDecision, PlanError> {
        let generating = view.generating();
        let n_decode = generating.len();
        self.avg_ctx_k = if n_decode == 0 {
            0.0
        } else {
            generating
                .iter()
                .map(|request| request.context_tokens as f64)
                .sum::<f64>()
                / n_decode as f64
                / 1_000.0
        };
        let hit_ratio = view
            .engine()
            .prefix_hit_ratio
            .map_or(0.0, |share| share.get());
        let offered = self.queue(view);
        let queue: Vec<QueuedPrefill> = offered.iter().map(|entry| entry.queued.clone()).collect();
        let wave = self.inner.plan_step(
            self.clock,
            n_decode,
            self.avg_ctx_k,
            hit_ratio,
            &queue,
            &self.estimator,
        );
        let (variant, mut decode, slices) = match wave {
            WavePlan::PureDecode => (WaveVariant::PureDecode, DecodeRows::All, Vec::new()),
            WavePlan::PurePrefill { chunks } => {
                (WaveVariant::PurePrefill, DecodeRows::None, chunks)
            }
            WavePlan::Hybrid { chunks } => (WaveVariant::Hybrid, DecodeRows::All, chunks),
        };
        let mut step = Conformed {
            checkpoints_asked: u64::try_from(
                slices
                    .iter()
                    .filter(|slice| slice.emit_checkpoint_after)
                    .count(),
            )
            .unwrap_or(u64::MAX),
            ..Conformed::default()
        };
        let chunks = self.conform(view, &offered, decode, &slices, &mut step);
        if chunks.is_empty() && decode == DecodeRows::None && n_decode > 0 {
            step.decode_forced += 1;
            decode = DecodeRows::All;
        }
        let held = offered
            .iter()
            .filter(|entry| chunks.iter().all(|chunk| chunk.prompt != entry.index))
            .map(|entry| Held {
                prompt: entry.index,
                reason: HoldReason::NotChosen,
            })
            .collect();
        let asked_tokens = slices.iter().map(|slice| slice.tokens).sum();
        let plan = match StepPlan::new(view, decode, chunks, held) {
            Ok(plan) => plan,
            Err(error) => {
                step.empty_fallbacks += u64::from(error == PlanError::Empty);
                self.finish(step);
                return Err(error);
            }
        };
        let deepest = view.deepest_context();
        let shape = StepShape {
            decode_rows: match plan.decode() {
                DecodeRows::All => n_decode,
                DecodeRows::None => 0,
            },
            prompt_tokens: plan.prompt_tokens(),
            prompts: plan.chunks().len(),
            deepest_context: deepest,
        };
        let millis = |ms: f64| Duration::from_secs_f64(ms.max(0.0) / 1_000.0);
        let predicted_ms = self.predict_ms(&shape);
        let decode_ms = self.predict_ms(&StepShape::decode_only(n_decode, deepest));
        let stall_ms = match (n_decode, plan.decode(), plan.chunks().is_empty()) {
            (0, _, _) | (_, _, true) => 0.0,
            (_, DecodeRows::All, false) => predicted_ms - decode_ms,
            (_, DecodeRows::None, false) => predicted_ms,
        };
        self.last = Some(WaveDecision {
            variant,
            n_decode,
            avg_ctx_k: self.avg_ctx_k,
            rolling_hit_ratio: hit_ratio,
            asked_prompts: slices.len(),
            asked_tokens,
            gate: self.gate(n_decode, &slices),
            wave_predicted_ms: predicted_ms,
            seam_predicted_ms: cost.predict(&shape).as_secs_f64() * 1_000.0,
        });
        let shrunk = step.slices_changed() > 0;
        self.finish(step);
        Ok(StepDecision {
            class: StepClass::of(view, &plan),
            plan,
            predicted: millis(predicted_ms),
            predicted_stall: millis(stall_ms),
            shrunk,
        })
    }

    fn observe(&mut self, shape: &StepShape, took: Duration) {
        let features = self.features(shape);
        self.estimator
            .observe(features, took.as_secs_f64() * 1_000.0);
    }

    fn telemetry(&self) -> Vec<(&'static str, f64)> {
        let cfg = self.inner.cfg;
        let [c0, c_dec, c_kv, c_pf, c_prompt, c_mix0, c_mix_d, c_ubatch] =
            self.estimator.coefficients();
        let mut entries = vec![
            ("max_elastic_tokens", cfg.max_elastic_tokens as f64),
            (
                "coalesce_window_ms",
                cfg.coalesce_window.as_secs_f64() * 1_000.0,
            ),
            ("max_decode_streak", cfg.max_decode_streak as f64),
            (
                "prefix_cache_enabled",
                f64::from(u8::from(cfg.prefix_cache_enabled)),
            ),
            ("explore_interval_steps", cfg.explore_interval_steps as f64),
            ("explore_max_pt", cfg.explore_max_pt as f64),
            ("explore_max_decode", cfg.explore_max_decode as f64),
            ("ckpt_cost_ms", self.estimator.ckpt_cost_ms),
            ("est_c0", c0),
            ("est_c_dec", c_dec),
            ("est_c_kv", c_kv),
            ("est_c_pf", c_pf),
            ("est_c_prompt", c_prompt),
            ("est_c_mix0", c_mix0),
            ("est_c_mix_d", c_mix_d),
            ("est_c_ubatch", c_ubatch),
            (
                "est_needs_mix_exploration",
                f64::from(u8::from(self.estimator.needs_mix_exploration())),
            ),
        ];
        entries.extend(
            Conformed::STEP
                .into_iter()
                .zip(self.step.counts().map(|n| n as f64)),
        );
        entries.extend(
            Conformed::TOTAL
                .into_iter()
                .zip(self.total.counts().map(|n| n as f64)),
        );
        if let Some(last) = &self.last {
            entries.extend([
                ("variant", last.variant.code()),
                ("n_decode", last.n_decode as f64),
                ("avg_ctx_k", last.avg_ctx_k),
                ("rolling_hit_ratio", last.rolling_hit_ratio),
                ("asked_prompts", last.asked_prompts as f64),
                ("asked_tokens", last.asked_tokens as f64),
                ("wave_predicted_ms", last.wave_predicted_ms),
                ("seam_predicted_ms", last.seam_predicted_ms),
            ]);
            if let Some(gate) = last.gate {
                entries.extend([
                    ("gate_t_decode_ms", gate.t_decode_ms),
                    ("gate_t_prefill_ms", gate.t_prefill_ms),
                    ("gate_t_hybrid_ms", gate.t_hybrid_ms),
                    ("gate_delta_mix_ms", gate.delta_mix_ms()),
                ]);
            }
        }
        entries
    }
}

#[cfg(test)]
mod tests;
