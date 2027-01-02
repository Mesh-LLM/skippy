//! What a step costs. A policy prices candidate steps through
//! [`StepCostModel::predict`]; the scheduler reports each finished step
//! through [`StepCostModel::observe`] on its own thread.

use super::sources::HostSample;
use super::view::BusTopology;
use std::num::NonZeroUsize;
use std::time::Duration;

/// A step's composition, as far as its cost depends on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepShape {
    pub decode_rows: usize,
    pub verify_requests: usize,
    pub verify_rows: usize,
    pub prompt_tokens: usize,
    pub prompts: usize,
    /// The deepest context any row of the step attends over.
    pub deepest_context: usize,
}

impl StepShape {
    pub const fn decode_only(rows: usize, deepest_context: usize) -> Self {
        Self {
            decode_rows: rows,
            verify_requests: 0,
            verify_rows: 0,
            prompt_tokens: 0,
            prompts: 0,
            deepest_context,
        }
    }

    pub const fn prompt_only(prompt_tokens: usize, prompts: usize, deepest_context: usize) -> Self {
        Self {
            decode_rows: 0,
            verify_requests: 0,
            verify_rows: 0,
            prompt_tokens,
            prompts,
            deepest_context,
        }
    }

    pub const fn with_verify(mut self, verify_requests: usize, verify_rows: usize) -> Self {
        self.verify_requests = verify_requests;
        self.verify_rows = verify_rows;
        self
    }

    pub const fn total_generation_rows(self) -> usize {
        self.decode_rows + self.verify_rows
    }

    pub const fn is_mixed(self) -> bool {
        self.total_generation_rows() > 0 && self.prompts > 0
    }

    /// The context depth in units of the 4,096-token prefix the fit was
    /// measured at.
    fn depth(self) -> f64 {
        self.deepest_context as f64 / DEPTH_UNIT_TOKENS
    }
}

const DEPTH_UNIT_TOKENS: f64 = 4_096.0;
const BYTES_PER_MIB: f64 = 1_048_576.0;

/// Payload size of a prefix-cache capture step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheCaptureShape {
    pub bytes: u64,
}

/// Payload size and delta chain depth of a prefix-cache restore.
///
/// `bytes` is the decoded/device payload imported onto the compute lane;
/// `staging_bytes` is the compressed/wire payload read from L3/L2 into host
/// staging. For unarchived payloads both are equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheRestoreShape {
    pub bytes: u64,
    pub staging_bytes: u64,
    pub chain_depth: u16,
}

impl CacheRestoreShape {
    /// Unarchived restore where host staging and device import move the same bytes.
    pub const fn uniform(bytes: u64, chain_depth: u16) -> Self {
        Self {
            bytes,
            staging_bytes: bytes,
            chain_depth,
        }
    }

    /// Compressed archive restore where `staging_bytes` (wire/disk) differs from
    /// `bytes` (decoded device KV plus recurrent state).
    pub const fn archived(bytes: u64, staging_bytes: u64, chain_depth: u16) -> Self {
        Self {
            bytes,
            staging_bytes,
            chain_depth,
        }
    }
}

/// Linear wall-time terms for prefix-cache capture, off-GPU staging, and on-GPU
/// device import, in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CacheIoCostTerms {
    fixed_ms: f64,
    import_fixed_ms: f64,
    capture_per_mib_ms: f64,
    staging_per_mib_ms: f64,
    import_per_mib_ms: f64,
    per_chain_hop_ms: f64,
}

impl CacheIoCostTerms {
    pub const DEFAULT: Self = Self {
        fixed_ms: 1.0,
        import_fixed_ms: 0.0,
        capture_per_mib_ms: 0.25,
        staging_per_mib_ms: 0.125,
        import_per_mib_ms: 0.125,
        per_chain_hop_ms: 0.5,
    };

    /// Discrete GPU (CUDA/Vulkan over PCIe) seed carrying non-zero H2D launch
    /// overhead so small imports do not distort `import_per_mib_ms`.
    pub const DISCRETE_PCIE: Self = Self {
        fixed_ms: 1.0,
        import_fixed_ms: 0.25,
        capture_per_mib_ms: 0.20,
        staging_per_mib_ms: 0.125,
        import_per_mib_ms: 0.125,
        per_chain_hop_ms: 0.5,
    };

    /// CPU-only host seed with lower host-RAM copy slope and modest dispatch cost.
    pub const CPU_ONLY: Self = Self {
        fixed_ms: 1.0,
        import_fixed_ms: 0.05,
        capture_per_mib_ms: 0.15,
        staging_per_mib_ms: 0.125,
        import_per_mib_ms: 0.08,
        per_chain_hop_ms: 0.5,
    };

    pub const fn for_topology(topology: BusTopology) -> Self {
        match topology {
            BusTopology::UnifiedMemory => Self::DEFAULT,
            BusTopology::DiscretePcie => Self::DISCRETE_PCIE,
            BusTopology::CpuOnly => Self::CPU_ONLY,
        }
    }

    pub fn new(
        fixed_ms: f64,
        capture_per_mib_ms: f64,
        restore_per_mib_ms: f64,
        per_chain_hop_ms: f64,
    ) -> Option<Self> {
        let staging_per_mib_ms = restore_per_mib_ms * 0.5;
        let import_per_mib_ms = restore_per_mib_ms - staging_per_mib_ms;
        Self::with_restore_split(
            fixed_ms,
            capture_per_mib_ms,
            staging_per_mib_ms,
            import_per_mib_ms,
            per_chain_hop_ms,
        )
    }

    pub fn with_restore_split(
        fixed_ms: f64,
        capture_per_mib_ms: f64,
        staging_per_mib_ms: f64,
        import_per_mib_ms: f64,
        per_chain_hop_ms: f64,
    ) -> Option<Self> {
        let valid = |v: f64| v.is_finite() && v >= 0.0;
        (valid(fixed_ms)
            && valid(capture_per_mib_ms)
            && valid(staging_per_mib_ms)
            && valid(import_per_mib_ms)
            && valid(staging_per_mib_ms + import_per_mib_ms)
            && valid(per_chain_hop_ms))
        .then_some(Self {
            fixed_ms,
            import_fixed_ms: 0.0,
            capture_per_mib_ms,
            staging_per_mib_ms,
            import_per_mib_ms,
            per_chain_hop_ms,
        })
    }

    pub fn with_import_fixed_ms(mut self, import_fixed_ms: f64) -> Option<Self> {
        (import_fixed_ms.is_finite() && import_fixed_ms >= 0.0).then(|| {
            self.import_fixed_ms = import_fixed_ms;
            self
        })
    }

    pub const fn import_fixed_ms(&self) -> f64 {
        self.import_fixed_ms
    }

    pub const fn fixed_ms(&self) -> f64 {
        self.fixed_ms
    }

    pub const fn capture_per_mib_ms(&self) -> f64 {
        self.capture_per_mib_ms
    }

    pub const fn staging_per_mib_ms(&self) -> f64 {
        self.staging_per_mib_ms
    }

    pub const fn import_per_mib_ms(&self) -> f64 {
        self.import_per_mib_ms
    }

    pub const fn restore_per_mib_ms(&self) -> f64 {
        self.staging_per_mib_ms + self.import_per_mib_ms
    }

    pub const fn per_chain_hop_ms(&self) -> f64 {
        self.per_chain_hop_ms
    }

    pub fn predict_capture(&self, shape: &CacheCaptureShape) -> Duration {
        let mib = shape.bytes as f64 / BYTES_PER_MIB;
        duration_from_millis(self.fixed_ms + self.capture_per_mib_ms * mib)
    }

    /// Bandwidth-only capture transfer time (without `fixed_ms`) for pricing
    /// contention from already-in-flight bus transfers.
    pub fn predict_capture_transfer_only(&self, bytes: u64) -> Duration {
        let mib = bytes as f64 / BYTES_PER_MIB;
        duration_from_millis(self.capture_per_mib_ms * mib)
    }

    /// Off-GPU `L3/L2 -> Host` staging time, including fixed I/O and delta-chain hops.
    pub fn predict_staging(&self, shape: &CacheRestoreShape) -> Duration {
        let mib = shape.staging_bytes as f64 / BYTES_PER_MIB;
        let hops = f64::from(shape.chain_depth);
        duration_from_millis(
            self.fixed_ms + self.staging_per_mib_ms * mib + self.per_chain_hop_ms * hops,
        )
    }

    /// On-GPU `Host -> Device` import time that stalls the compute lane.
    pub fn predict_import(&self, shape: &CacheRestoreShape) -> Duration {
        let mib = shape.bytes as f64 / BYTES_PER_MIB;
        duration_from_millis(self.import_fixed_ms + self.import_per_mib_ms * mib)
    }

    /// Bandwidth-only import transfer time (without `import_fixed_ms`) for
    /// pricing contention from already-in-flight bus transfers.
    pub fn predict_import_transfer_only(&self, bytes: u64) -> Duration {
        let mib = bytes as f64 / BYTES_PER_MIB;
        duration_from_millis(self.import_per_mib_ms * mib)
    }

    pub fn predict_restore(&self, shape: &CacheRestoreShape) -> Duration {
        self.predict_staging(shape)
            .saturating_add(self.predict_import(shape))
    }
}

impl Default for CacheIoCostTerms {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The tokens one native microbatch takes. A step's prompt tokens run in
/// ceil(tokens / ubatch) of them, and part of the fixed cost recurs with each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ubatch(NonZeroUsize);

impl Ubatch {
    pub const DEFAULT: Self = Self(NonZeroUsize::new(512).unwrap());

    pub const fn new(tokens: NonZeroUsize) -> Self {
        Self(tokens)
    }

    pub const fn get(self) -> usize {
        self.0.get()
    }

    /// Microbatches a step of `prompt_tokens` runs.
    pub const fn count(self, prompt_tokens: usize) -> usize {
        prompt_tokens.div_ceil(self.0.get())
    }
}

/// A step cost model. It learns in-process from the steps it observes; it
/// may also take terms from outside ([`super::SharedCostTerms`], as mesh-llm
/// will publish them) and read the host's state each step.
pub trait StepCostModel: Send {
    /// The step's wall time.
    fn predict(&self, shape: &StepShape) -> Duration;
    /// A step of `shape` took `actual`.
    fn observe(&mut self, shape: &StepShape, actual: Duration);
    /// Its linear terms as plain data, when it has them.
    fn terms(&self) -> Option<StepCostTerms>;
    /// Terms from outside replace its own; what it then learns builds on them.
    fn set_terms(&mut self, terms: StepCostTerms);
    /// The host's state as this step starts.
    fn note_host(&mut self, host: &HostSample);
    /// The microbatch its steps are packed in, when it knows one.
    fn ubatch(&self) -> Option<Ubatch> {
        None
    }
    /// How many mixed steps it has learned from, when it learns from them.
    fn mixed_observed(&self) -> Option<u64> {
        None
    }
    /// How many serial-only decode steps it has learned from, when it learns from them.
    fn decode_observed(&self) -> Option<u64> {
        None
    }
    /// Wall time of a prefix-cache capture.
    fn predict_capture(&self, shape: &CacheCaptureShape) -> Duration {
        CacheIoCostTerms::DEFAULT.predict_capture(shape)
    }
    /// Bandwidth-only capture transfer time for contending in-flight transfers.
    fn predict_capture_transfer_only(&self, bytes: u64) -> Duration {
        CacheIoCostTerms::DEFAULT.predict_capture_transfer_only(bytes)
    }
    /// A prefix-cache capture of `shape` took `actual`.
    fn observe_capture(&mut self, _shape: &CacheCaptureShape, _actual: Duration) {}
    /// Off-GPU wall time to stage a prefix-cache checkpoint into host memory.
    fn predict_staging(&self, shape: &CacheRestoreShape) -> Duration {
        CacheIoCostTerms::DEFAULT.predict_staging(shape)
    }
    /// Off-GPU staging of `shape` took `actual`.
    fn observe_staging(&mut self, _shape: &CacheRestoreShape, _actual: Duration) {}
    /// On-GPU wall time to import an already-staged checkpoint onto the device.
    fn predict_import(&self, shape: &CacheRestoreShape) -> Duration {
        CacheIoCostTerms::DEFAULT.predict_import(shape)
    }
    /// Bandwidth-only import transfer time for contending in-flight transfers.
    fn predict_import_transfer_only(&self, bytes: u64) -> Duration {
        CacheIoCostTerms::DEFAULT.predict_import_transfer_only(bytes)
    }
    /// On-GPU device import of `shape` took `actual`.
    fn observe_import(&mut self, _shape: &CacheRestoreShape, _actual: Duration) {}
    /// Wall time of a full prefix-cache restore (staging plus device import).
    fn predict_restore(&self, shape: &CacheRestoreShape) -> Duration {
        self.predict_staging(shape)
            .saturating_add(self.predict_import(shape))
    }
    /// A prefix-cache restore of `shape` took `actual` end-to-end.
    fn observe_restore(&mut self, _shape: &CacheRestoreShape, _actual: Duration) {}
    /// Record separate off-GPU `staging` and on-GPU `import` timings for one restore.
    fn observe_restore_parts(
        &mut self,
        shape: &CacheRestoreShape,
        staging: Duration,
        import: Duration,
    ) {
        self.observe_staging(shape, staging);
        self.observe_import(shape, import);
    }
    /// Marginal prefill wall time saved by reducing a prompt's remaining prefill
    /// from `baseline_prefill_tokens` down to `suffix_prefill_tokens`.
    ///
    /// Eliminating the entire prefill (`suffix_prefill_tokens == 0`) saves
    /// fixed per-step overhead as well; when a suffix still has to prefill,
    /// fixed overhead is paid either way and is subtracted out.
    fn saved_prefill_duration(
        &self,
        baseline_prefill_tokens: usize,
        suffix_prefill_tokens: usize,
        deepest_context: usize,
    ) -> Duration {
        if baseline_prefill_tokens <= suffix_prefill_tokens {
            return Duration::ZERO;
        }
        let baseline = self.predict(&StepShape::prompt_only(
            baseline_prefill_tokens,
            1,
            deepest_context,
        ));
        if suffix_prefill_tokens == 0 {
            baseline
        } else {
            let suffix = self.predict(&StepShape::prompt_only(
                suffix_prefill_tokens,
                1,
                deepest_context,
            ));
            baseline.saturating_sub(suffix)
        }
    }
    /// Whether restoring `restore` end-to-end is predicted faster than the
    /// marginal prefill wall time saved (subtracting fixed per-step overhead
    /// whenever `suffix_prefill_tokens > 0`).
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
        self.predict_restore(restore)
            < self.saved_prefill_duration(
                baseline_prefill_tokens,
                suffix_prefill_tokens,
                deepest_context,
            )
    }
    /// Whether importing an already-staged `restore` is predicted faster than
    /// the marginal prefill wall time saved.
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
        self.predict_import(restore)
            < self.saved_prefill_duration(
                baseline_prefill_tokens,
                suffix_prefill_tokens,
                deepest_context,
            )
    }
    /// Whether restoring `restore` end-to-end is predicted faster than prefilling `prefill_tokens`.
    fn restore_beats_prefill(
        &self,
        restore: &CacheRestoreShape,
        prefill_tokens: usize,
        deepest_context: usize,
    ) -> bool {
        self.restore_beats_marginal_prefill(restore, prefill_tokens, 0, deepest_context)
    }
    /// Whether importing an already-staged `restore` is predicted faster than prefilling `prefill_tokens`.
    fn import_beats_prefill(
        &self,
        restore: &CacheRestoreShape,
        prefill_tokens: usize,
        deepest_context: usize,
    ) -> bool {
        self.import_beats_marginal_prefill(restore, prefill_tokens, 0, deepest_context)
    }
}

/// The cost of a step whose generating rows share it with prompt chunks,
/// and of the same work as two steps; the cheaper is the one to run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixOrSplit {
    pub mixed: Duration,
    pub prompt_step: Duration,
    pub decode_step: Duration,
}

impl MixOrSplit {
    pub fn price(
        cost: &dyn StepCostModel,
        rows: usize,
        prompt_tokens: usize,
        prompts: usize,
        deepest: usize,
    ) -> Self {
        Self::price_with_verify(cost, rows, 0, 0, prompt_tokens, prompts, deepest)
    }

    pub fn price_with_verify(
        cost: &dyn StepCostModel,
        decode_rows: usize,
        verify_requests: usize,
        verify_rows: usize,
        prompt_tokens: usize,
        prompts: usize,
        deepest: usize,
    ) -> Self {
        Self {
            mixed: cost.predict(&StepShape {
                decode_rows,
                verify_requests,
                verify_rows,
                prompt_tokens,
                prompts,
                deepest_context: deepest,
            }),
            prompt_step: cost.predict(&StepShape::prompt_only(prompt_tokens, prompts, deepest)),
            decode_step: cost.predict(
                &StepShape::decode_only(decode_rows, deepest)
                    .with_verify(verify_requests, verify_rows),
            ),
        }
    }

    pub(super) fn split_cost(&self) -> Duration {
        self.prompt_step.saturating_add(self.decode_step)
    }

    pub fn mixing_pays(&self) -> bool {
        self.mixed < self.split_cost()
    }

    /// What the step adds to each generating request's gap: the mixed
    /// step over a decode step, or the whole prompt step it waits behind.
    pub fn stall(&self) -> Duration {
        if self.mixing_pays() {
            self.mixed.saturating_sub(self.decode_step)
        } else {
            self.prompt_step
        }
    }
}

/// The linear terms of a step's wall time, in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepCostTerms {
    pub fixed: f64,
    pub per_decode_row: f64,
    pub per_prompt_token: f64,
    pub per_prompt: f64,
    pub mixed: f64,
    pub mixed_per_decode_row: f64,
    pub mixed_per_prompt_token: f64,
    /// Per decode row, per 4,096 tokens of the deepest context.
    pub depth_per_decode_row: f64,
    /// Per prompt token, per 4,096 tokens of the deepest context.
    pub depth_per_prompt_token: f64,
    /// Per microbatch of prompt tokens beyond what `fixed` covers.
    pub per_ubatch: f64,
    /// Residual per-row cost delta for speculative verify rows relative to `per_decode_row`.
    pub per_verify_row: f64,
}

impl StepCostTerms {
    /// Fitted on 19,055 traced steps of qwen35-4b on GB10 (sched-sim §1).
    pub const GB10_QWEN35_4B: Self = Self {
        fixed: 13.609,
        per_decode_row: 0.877,
        per_prompt_token: 0.187,
        per_prompt: 4.018,
        mixed: -1.031,
        mixed_per_decode_row: 1.147,
        mixed_per_prompt_token: -0.003,
        depth_per_decode_row: 0.438,
        depth_per_prompt_token: 0.0037,
        per_ubatch: 0.0,
        per_verify_row: 0.0,
    };

    /// Conservative CPU-only cold-start seed so CPU hosts do not underprice
    /// initial prefill/decode steps by an order of magnitude before online fit.
    pub const CPU_DEFAULT: Self = Self {
        fixed: 25.0,
        per_decode_row: 12.0,
        per_prompt_token: 2.0,
        per_prompt: 10.0,
        mixed: 0.0,
        mixed_per_decode_row: 4.0,
        mixed_per_prompt_token: 0.0,
        depth_per_decode_row: 1.0,
        depth_per_prompt_token: 0.01,
        per_ubatch: 0.0,
        per_verify_row: 0.0,
    };

    pub const fn seed_for_topology(topology: BusTopology) -> Self {
        match topology {
            BusTopology::UnifiedMemory | BusTopology::DiscretePcie => Self::GB10_QWEN35_4B,
            BusTopology::CpuOnly => Self::CPU_DEFAULT,
        }
    }

    pub const COUNT: usize = 11;

    fn features(shape: &StepShape, ubatch: Ubatch) -> [f64; Self::COUNT] {
        let gen_rows = shape.total_generation_rows();
        let rows = gen_rows as f64;
        let tokens = shape.prompt_tokens as f64;
        let mixed = f64::from(u8::from(shape.is_mixed()));
        let depth = shape.depth();
        [
            1.0,
            rows,
            tokens,
            shape.prompts as f64,
            mixed,
            mixed * rows,
            mixed * tokens,
            depth * rows,
            depth * tokens,
            // A step with prompt tokens packs its decode/verify rows into the same microbatches.
            if shape.prompt_tokens > 0 {
                ubatch.count(shape.prompt_tokens + gen_rows) as f64
            } else {
                0.0
            },
            shape.verify_rows as f64,
        ]
    }

    /// Each term with its name, for traces and outside fitters.
    pub fn named(&self) -> [(&'static str, f64); Self::COUNT] {
        const NAMES: [&str; StepCostTerms::COUNT] = [
            "fixed",
            "per_decode_row",
            "per_prompt_token",
            "per_prompt",
            "mixed",
            "mixed_per_decode_row",
            "mixed_per_prompt_token",
            "depth_per_decode_row",
            "depth_per_prompt_token",
            "per_ubatch",
            "per_verify_row",
        ];
        let values = self.as_array();
        std::array::from_fn(|i| (NAMES[i], values[i]))
    }

    pub(super) fn as_array(&self) -> [f64; Self::COUNT] {
        [
            self.fixed,
            self.per_decode_row,
            self.per_prompt_token,
            self.per_prompt,
            self.mixed,
            self.mixed_per_decode_row,
            self.mixed_per_prompt_token,
            self.depth_per_decode_row,
            self.depth_per_prompt_token,
            self.per_ubatch,
            self.per_verify_row,
        ]
    }

    pub(super) fn from_array(terms: [f64; Self::COUNT]) -> Self {
        let [
            fixed,
            per_decode_row,
            per_prompt_token,
            per_prompt,
            mixed,
            mixed_per_decode_row,
            mixed_per_prompt_token,
            depth_per_decode_row,
            depth_per_prompt_token,
            per_ubatch,
            per_verify_row,
        ] = terms;
        Self {
            fixed,
            per_decode_row,
            per_prompt_token,
            per_prompt,
            mixed,
            mixed_per_decode_row,
            mixed_per_prompt_token,
            depth_per_decode_row,
            depth_per_prompt_token,
            per_ubatch,
            per_verify_row,
        }
    }

    fn millis(&self, shape: &StepShape, ubatch: Ubatch) -> f64 {
        Self::features(shape, ubatch)
            .iter()
            .zip(self.as_array())
            .map(|(feature, term)| feature * term)
            .sum()
    }
}

fn duration_from_millis(millis: f64) -> Duration {
    if millis.is_nan() || millis <= 0.0 {
        return Duration::ZERO;
    }
    Duration::try_from_secs_f64(millis / 1_000.0).unwrap_or(Duration::MAX)
}

/// What sharing a step saves over two steps, measured where the linear
/// mixing terms are wrong: short contexts at 1-15 rows, and 4k-deep ones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixGainTable {
    /// Rows 1, 2, 3, 15 at short context; columns chunk <= 16, 17-255, >= 256.
    short: [[f64; 3]; 4],
    /// At depth, the same columns.
    deep: [f64; 3],
    /// From this deepest context on, a step counts as deep.
    deep_from_tokens: usize,
}

impl MixGainTable {
    /// MEASURED medians, sched-sim §1 (sched-design "Policies for the simulator").
    pub const GB10_QWEN35_4B: Self = Self {
        short: [
            [10.0, 8.0, -1.0],
            [8.0, 8.0, -5.0],
            [5.0, 0.6, -14.0],
            [1.5, 1.5, -20.0],
        ],
        deep: [10.5, 15.0, 16.0],
        deep_from_tokens: 2_048,
    };

    /// Milliseconds a mixed step of `rows` and `chunk` prompt tokens saves.
    pub fn gain(&self, rows: usize, chunk: usize, deepest_context: usize) -> f64 {
        let column = match chunk {
            0..=16 => 0,
            17..=255 => 1,
            _ => 2,
        };
        if deepest_context >= self.deep_from_tokens {
            return self.deep[column];
        }
        const ROWS: [f64; 4] = [1.0, 2.0, 3.0, 15.0];
        let rows = (rows.max(1) as f64).min(ROWS[3]);
        let at = |index: usize| self.short[index][column];
        let upper = ROWS.iter().position(|&x| rows <= x).unwrap_or(3);
        if upper == 0 {
            return at(0);
        }
        let (x0, x1) = (ROWS[upper - 1], ROWS[upper]);
        at(upper - 1) + (at(upper) - at(upper - 1)) * (rows - x0) / (x1 - x0)
    }
}

/// A fixed table: the linear terms, and the measured mixing gains when
/// given, which then price every mixed step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedStepCost {
    pub terms: StepCostTerms,
    pub mix_gains: Option<MixGainTable>,
    /// Added to a step of one decode row alone.
    pub one_row: f64,
    pub ubatch: Ubatch,
    pub cache_io: CacheIoCostTerms,
}

impl FixedStepCost {
    /// The fit has no microbatch term: it was taken before that term was
    /// measured, so `per_ubatch` is zero and its cost sits in the others.
    pub const GB10_QWEN35_4B: Self = Self {
        terms: StepCostTerms::GB10_QWEN35_4B,
        mix_gains: Some(MixGainTable::GB10_QWEN35_4B),
        one_row: 0.947,
        ubatch: Ubatch::DEFAULT,
        cache_io: CacheIoCostTerms::DEFAULT,
    };

    pub const fn linear(terms: StepCostTerms, ubatch: Ubatch) -> Self {
        Self {
            terms,
            mix_gains: None,
            one_row: 0.0,
            ubatch,
            cache_io: CacheIoCostTerms::DEFAULT,
        }
    }

    pub const fn with_cache_io(self, cache_io: CacheIoCostTerms) -> Self {
        Self { cache_io, ..self }
    }

    fn millis(&self, shape: &StepShape) -> f64 {
        match self.mix_gains {
            Some(table) if shape.is_mixed() => {
                let decode = StepShape::decode_only(shape.decode_rows, shape.deepest_context)
                    .with_verify(shape.verify_requests, shape.verify_rows);
                let prompt = StepShape::prompt_only(
                    shape.prompt_tokens,
                    shape.prompts,
                    shape.deepest_context,
                );
                self.millis(&decode) + self.millis(&prompt)
                    - table.gain(
                        shape.total_generation_rows(),
                        shape.prompt_tokens,
                        shape.deepest_context,
                    )
            }
            _ => {
                let alone = shape.total_generation_rows() == 1 && shape.prompts == 0;
                self.terms.millis(shape, self.ubatch) + if alone { self.one_row } else { 0.0 }
            }
        }
    }
}

impl StepCostModel for FixedStepCost {
    fn predict(&self, shape: &StepShape) -> Duration {
        duration_from_millis(self.millis(shape))
    }

    fn observe(&mut self, _shape: &StepShape, _actual: Duration) {}

    fn terms(&self) -> Option<StepCostTerms> {
        Some(self.terms)
    }

    fn set_terms(&mut self, terms: StepCostTerms) {
        self.terms = terms;
    }

    fn note_host(&mut self, _host: &HostSample) {}

    fn ubatch(&self) -> Option<Ubatch> {
        Some(self.ubatch)
    }

    fn predict_capture(&self, shape: &CacheCaptureShape) -> Duration {
        self.cache_io.predict_capture(shape)
    }

    fn predict_capture_transfer_only(&self, bytes: u64) -> Duration {
        self.cache_io.predict_capture_transfer_only(bytes)
    }

    fn predict_staging(&self, shape: &CacheRestoreShape) -> Duration {
        self.cache_io.predict_staging(shape)
    }

    fn predict_import(&self, shape: &CacheRestoreShape) -> Duration {
        self.cache_io.predict_import(shape)
    }

    fn predict_import_transfer_only(&self, bytes: u64) -> Duration {
        self.cache_io.predict_import_transfer_only(bytes)
    }

    fn predict_restore(&self, shape: &CacheRestoreShape) -> Duration {
        self.cache_io.predict_restore(shape)
    }
}

#[derive(Clone, Copy)]
enum CacheIoRateKind {
    Capture,
    Staging,
    Import,
}

/// The linear terms refitted on every finished step by recursive least
/// squares with forgetting: a fixed amount of arithmetic per step, whatever
/// the queue holds.
#[derive(Clone, Debug, PartialEq)]
pub struct OnlineStepCost {
    /// Terms in scaled units (see [`OnlineStepCost::SCALE`]).
    terms: [f64; StepCostTerms::COUNT],
    covariance: [[f64; StepCostTerms::COUNT]; StepCostTerms::COUNT],
    forgetting: f64,
    observed: u64,
    mixed_observed: u64,
    decode_observed: u64,
    ubatch: Ubatch,
    cache_io: CacheIoCostTerms,
    capture_observed: u64,
    staging_observed: u64,
    import_observed: u64,
    restore_observed: u64,
}

impl OnlineStepCost {
    /// Feature scales, so every scaled feature is of order one.
    const SCALE: [f64; StepCostTerms::COUNT] = [
        1.0, 16.0, 2_048.0, 16.0, 1.0, 16.0, 512.0, 16.0, 2_048.0, 4.0, 16.0,
    ];
    const SEED_VARIANCE: f64 = 100.0;
    /// Keep intercepts tight and throughput slopes wide so early PromptOnly/DecodeOnly
    /// steps adapt slopes instead of blowing `fixed` up and driving `per_decode_row` negative.
    const FIXED_SEED_VARIANCE: f64 = 16.0;
    const SLOPE_SEED_VARIANCE: f64 = 4_900.0;
    const MIXED_FIXED_SEED_VARIANCE: f64 = 16.0;
    /// `ubatch.count(tokens)` is collinear with `tokens` on every multiple of
    /// `ubatch` (512, 1024, 2048). Keep its initial variance tighter so full-step
    /// prompt observations attribute compute cost to `per_prompt_token` instead
    /// of inflating `per_ubatch` and making small chunks look stall-capped.
    const PER_UBATCH_SEED_VARIANCE: f64 = 1.0;
    const PER_UBATCH_INDEX: usize = 9;
    const SEED_VARIANCES: [f64; StepCostTerms::COUNT] = [
        Self::FIXED_SEED_VARIANCE,
        Self::SLOPE_SEED_VARIANCE,
        Self::SLOPE_SEED_VARIANCE,
        Self::FIXED_SEED_VARIANCE,
        Self::MIXED_FIXED_SEED_VARIANCE,
        Self::MIXED_FIXED_SEED_VARIANCE,
        Self::SEED_VARIANCE,
        Self::SEED_VARIANCE,
        Self::SEED_VARIANCE,
        Self::PER_UBATCH_SEED_VARIANCE,
        Self::SLOPE_SEED_VARIANCE,
    ];
    /// Mixed warmup steps clamp innovation symmetrically across all terms so an
    /// early mixed outlier neither locks mixing out nor dumps residual into `fixed`.
    const MIXED_WARMUP_STEPS: u64 = 8;
    const MIXED_WARMUP_INNOVATION_MS: f64 = 25.0;
    const MAX_VARIANCE: f64 = 1.0e4;
    const FORGETTING: f64 = 0.995;
    const CACHE_IO_EWMA_ALPHA: f64 = 0.2;
    const CACHE_IO_MIN_RATE_BYTES: u64 = 64 * 1024;
    const CACHE_IO_MAX_SAMPLE_PER_MIB_MS: f64 = 60_000.0;
    const CACHE_IO_MAX_INNOVATION_MS: f64 = 50.0;

    pub fn seeded(seed: StepCostTerms, ubatch: Ubatch) -> Self {
        let mut terms = seed.as_array();
        terms
            .iter_mut()
            .zip(Self::SCALE)
            .for_each(|(term, scale)| *term *= scale);
        let mut covariance = [[0.0; StepCostTerms::COUNT]; StepCostTerms::COUNT];
        Self::SEED_VARIANCES
            .iter()
            .enumerate()
            .for_each(|(i, &variance)| covariance[i][i] = variance);
        Self {
            terms,
            covariance,
            forgetting: Self::FORGETTING,
            observed: 0,
            mixed_observed: 0,
            decode_observed: 0,
            ubatch,
            cache_io: CacheIoCostTerms::DEFAULT,
            capture_observed: 0,
            staging_observed: 0,
            import_observed: 0,
            restore_observed: 0,
        }
    }

    pub fn seeded_for_topology(topology: BusTopology, ubatch: Ubatch) -> Self {
        Self::seeded(StepCostTerms::seed_for_topology(topology), ubatch)
            .with_cache_io(CacheIoCostTerms::for_topology(topology))
    }

    pub fn with_cache_io(mut self, cache_io: CacheIoCostTerms) -> Self {
        self.cache_io = cache_io;
        self
    }

    pub fn cache_io(&self) -> CacheIoCostTerms {
        self.cache_io
    }

    fn update_cache_io_rate(
        &mut self,
        kind: CacheIoRateKind,
        bytes: u64,
        chain_depth: u16,
        actual: Duration,
    ) -> bool {
        if bytes < Self::CACHE_IO_MIN_RATE_BYTES {
            return false;
        }
        let actual_ms = actual.as_secs_f64() * 1_000.0;
        if !actual_ms.is_finite() || actual_ms < 0.0 {
            return false;
        }
        let mib = bytes as f64 / BYTES_PER_MIB;
        let overhead_ms = match kind {
            CacheIoRateKind::Capture => self.cache_io.fixed_ms,
            CacheIoRateKind::Staging => {
                self.cache_io.fixed_ms + self.cache_io.per_chain_hop_ms * f64::from(chain_depth)
            }
            CacheIoRateKind::Import => self.cache_io.import_fixed_ms,
        };
        let payload_ms = (actual_ms - overhead_ms).max(0.0);
        let sample = (payload_ms / mib).min(Self::CACHE_IO_MAX_SAMPLE_PER_MIB_MS);
        let (rate, count) = match kind {
            CacheIoRateKind::Capture => (
                &mut self.cache_io.capture_per_mib_ms,
                &mut self.capture_observed,
            ),
            CacheIoRateKind::Staging => (
                &mut self.cache_io.staging_per_mib_ms,
                &mut self.staging_observed,
            ),
            CacheIoRateKind::Import => (
                &mut self.cache_io.import_per_mib_ms,
                &mut self.import_observed,
            ),
        };
        let innovation = (sample - *rate).clamp(
            -Self::CACHE_IO_MAX_INNOVATION_MS,
            Self::CACHE_IO_MAX_INNOVATION_MS,
        );
        if *count == 0 && payload_ms > 0.0 {
            *rate = (*rate + innovation).max(0.0);
        } else {
            *rate = (*rate + Self::CACHE_IO_EWMA_ALPHA * innovation).max(0.0);
        }
        *count = count.saturating_add(1);
        true
    }

    fn update_combined_restore_rate(&mut self, shape: &CacheRestoreShape, actual: Duration) {
        if shape.bytes < Self::CACHE_IO_MIN_RATE_BYTES {
            return;
        }
        let actual_ms = actual.as_secs_f64() * 1_000.0;
        if !actual_ms.is_finite() || actual_ms < 0.0 {
            return;
        }
        let import_mib = shape.bytes as f64 / BYTES_PER_MIB;
        let staging_mib = shape.staging_bytes as f64 / BYTES_PER_MIB;
        let current_total = self.cache_io.restore_per_mib_ms();
        let staging_share = if current_total > 0.0 {
            (self.cache_io.staging_per_mib_ms / current_total).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let weighted_mib = staging_share * staging_mib + (1.0 - staging_share) * import_mib;
        let effective_mib = if weighted_mib > 0.0 {
            weighted_mib
        } else {
            import_mib
        };
        let hop_ms = self.cache_io.per_chain_hop_ms * f64::from(shape.chain_depth);
        let payload_ms =
            (actual_ms - self.cache_io.fixed_ms - self.cache_io.import_fixed_ms - hop_ms).max(0.0);
        let sample = (payload_ms / effective_mib).min(Self::CACHE_IO_MAX_SAMPLE_PER_MIB_MS);
        let innovation = (sample - current_total).clamp(
            -Self::CACHE_IO_MAX_INNOVATION_MS,
            Self::CACHE_IO_MAX_INNOVATION_MS,
        );
        let new_total = if self.restore_observed == 0 && payload_ms > 0.0 {
            (current_total + innovation).max(0.0)
        } else {
            (current_total + Self::CACHE_IO_EWMA_ALPHA * innovation).max(0.0)
        };
        self.cache_io.staging_per_mib_ms = new_total * staging_share;
        self.cache_io.import_per_mib_ms = new_total - self.cache_io.staging_per_mib_ms;
        self.restore_observed = self.restore_observed.saturating_add(1);
    }

    fn scaled_features(&self, shape: &StepShape) -> [f64; StepCostTerms::COUNT] {
        let mut features = StepCostTerms::features(shape, self.ubatch);
        features
            .iter_mut()
            .zip(Self::SCALE)
            .for_each(|(feature, scale)| *feature /= scale);
        features
    }

    /// The terms every price is made from, in scaled units. A step that is
    /// cheaper per token the larger it is fits as a negative `per_ubatch`; the
    /// fit keeps it, because flooring the term inside the update destabilises
    /// the fit where `tokens` and microbatch count are collinear, while a price
    /// must never reward a second microbatch.
    fn priced_terms(&self) -> [f64; StepCostTerms::COUNT] {
        let mut terms = self.terms;
        terms[2] = terms[2].max(0.0);
        terms[7] = terms[7].max(0.0);
        terms[8] = terms[8].max(0.0);
        terms[Self::PER_UBATCH_INDEX] = terms[Self::PER_UBATCH_INDEX].max(0.0);
        terms
    }

    /// The current terms, in milliseconds per unit.
    pub fn terms(&self) -> StepCostTerms {
        let mut terms = self.priced_terms();
        terms
            .iter_mut()
            .zip(Self::SCALE)
            .for_each(|(term, scale)| *term /= scale);
        StepCostTerms::from_array(terms)
    }

    pub fn observed(&self) -> u64 {
        self.observed
    }

    pub fn mixed_observed(&self) -> u64 {
        self.mixed_observed
    }

    pub fn decode_observed(&self) -> u64 {
        self.decode_observed
    }

    pub fn capture_observed(&self) -> u64 {
        self.capture_observed
    }

    pub fn staging_observed(&self) -> u64 {
        self.staging_observed
    }

    pub fn import_observed(&self) -> u64 {
        self.import_observed
    }

    pub fn restore_observed(&self) -> u64 {
        self.restore_observed
    }
}

impl StepCostModel for OnlineStepCost {
    fn predict(&self, shape: &StepShape) -> Duration {
        let millis: f64 = self
            .scaled_features(shape)
            .iter()
            .zip(self.priced_terms())
            .map(|(feature, term)| feature * term)
            .sum();
        duration_from_millis(millis)
    }

    fn observe(&mut self, shape: &StepShape, actual: Duration) {
        const N: usize = StepCostTerms::COUNT;
        let x = self.scaled_features(shape);
        let px: [f64; N] =
            std::array::from_fn(|i| (0..N).map(|j| self.covariance[i][j] * x[j]).sum());
        let denominator = self.forgetting + x.iter().zip(px).map(|(a, b)| a * b).sum::<f64>();
        if !denominator.is_finite() || denominator <= 0.0 {
            return;
        }
        let gain: [f64; N] = std::array::from_fn(|i| px[i] / denominator);
        let predicted: f64 = x.iter().zip(self.terms).map(|(a, b)| a * b).sum();
        let error = actual.as_secs_f64() * 1_000.0 - predicted;
        let warmup = shape.is_mixed() && self.mixed_observed < Self::MIXED_WARMUP_STEPS;
        let error = if warmup {
            error.clamp(
                -Self::MIXED_WARMUP_INNOVATION_MS,
                Self::MIXED_WARMUP_INNOVATION_MS,
            )
        } else {
            error
        };
        (0..N).for_each(|i| self.terms[i] += gain[i] * error);
        // Forgetting stretches only the directions the step excites. Dividing the
        // whole matrix would grow the unexcited mixed directions on every separate
        // step, until one mixed step moves its terms far on a small error.
        let stretch = (1.0 / self.forgetting).sqrt();
        let d: [f64; N] = std::array::from_fn(|i| if x[i] != 0.0 { stretch } else { 1.0 });
        let covariance = self.covariance;
        (0..N).for_each(|i| {
            (0..N).for_each(|j| {
                self.covariance[i][j] = (covariance[i][j] - gain[i] * px[j]) * d[i] * d[j];
            });
        });
        (0..N).for_each(|i| {
            (i + 1..N).for_each(|j| {
                let mean = (self.covariance[i][j] + self.covariance[j][i]) / 2.0;
                self.covariance[i][j] = mean;
                self.covariance[j][i] = mean;
            });
        });
        // A direction every step excites grows by 1/forgetting each step;
        // bound each one alone, so the excited ones keep following change.
        let shrink: [f64; N] = std::array::from_fn(|i| {
            let diagonal = self.covariance[i][i];
            if diagonal > Self::MAX_VARIANCE {
                (Self::MAX_VARIANCE / diagonal).sqrt()
            } else {
                1.0
            }
        });
        (0..N).for_each(|i| {
            (0..N).for_each(|j| self.covariance[i][j] *= shrink[i] * shrink[j]);
        });
        self.observed += 1;
        self.mixed_observed += u64::from(shape.is_mixed());
        self.decode_observed +=
            u64::from(shape.decode_rows > 0 && shape.verify_rows == 0 && shape.prompts == 0);
    }

    fn terms(&self) -> Option<StepCostTerms> {
        Some(OnlineStepCost::terms(self))
    }

    fn set_terms(&mut self, terms: StepCostTerms) {
        let raw = terms.as_array();
        if raw.iter().any(|value| !value.is_finite()) {
            return;
        }
        self.terms = raw;
        self.terms
            .iter_mut()
            .zip(Self::SCALE)
            .for_each(|(term, scale)| *term *= scale);
    }

    fn note_host(&mut self, _host: &HostSample) {}

    fn ubatch(&self) -> Option<Ubatch> {
        Some(self.ubatch)
    }

    fn mixed_observed(&self) -> Option<u64> {
        Some(self.mixed_observed)
    }

    fn decode_observed(&self) -> Option<u64> {
        Some(self.decode_observed)
    }

    fn predict_capture(&self, shape: &CacheCaptureShape) -> Duration {
        self.cache_io.predict_capture(shape)
    }

    fn predict_capture_transfer_only(&self, bytes: u64) -> Duration {
        self.cache_io.predict_capture_transfer_only(bytes)
    }

    fn observe_capture(&mut self, shape: &CacheCaptureShape, actual: Duration) {
        self.update_cache_io_rate(CacheIoRateKind::Capture, shape.bytes, 0, actual);
    }

    fn predict_staging(&self, shape: &CacheRestoreShape) -> Duration {
        self.cache_io.predict_staging(shape)
    }

    fn observe_staging(&mut self, shape: &CacheRestoreShape, actual: Duration) {
        self.update_cache_io_rate(
            CacheIoRateKind::Staging,
            shape.staging_bytes,
            shape.chain_depth,
            actual,
        );
    }

    fn predict_import(&self, shape: &CacheRestoreShape) -> Duration {
        self.cache_io.predict_import(shape)
    }

    fn predict_import_transfer_only(&self, bytes: u64) -> Duration {
        self.cache_io.predict_import_transfer_only(bytes)
    }

    fn observe_import(&mut self, shape: &CacheRestoreShape, actual: Duration) {
        self.update_cache_io_rate(CacheIoRateKind::Import, shape.bytes, 0, actual);
    }

    fn predict_restore(&self, shape: &CacheRestoreShape) -> Duration {
        self.cache_io.predict_restore(shape)
    }

    fn observe_restore(&mut self, shape: &CacheRestoreShape, actual: Duration) {
        self.update_combined_restore_rate(shape, actual);
    }

    fn observe_restore_parts(
        &mut self,
        shape: &CacheRestoreShape,
        staging: Duration,
        import: Duration,
    ) {
        let staging_ok = self.update_cache_io_rate(
            CacheIoRateKind::Staging,
            shape.staging_bytes,
            shape.chain_depth,
            staging,
        );
        let import_ok = self.update_cache_io_rate(CacheIoRateKind::Import, shape.bytes, 0, import);
        if staging_ok && import_ok {
            self.restore_observed = self.restore_observed.saturating_add(1);
        }
    }
}

/// Where a policy's step costs come from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StepCostSource {
    /// The measured table, never refitted.
    #[default]
    Fixed,
    /// Seeded from the table's linear terms and refitted on every step.
    Online,
}

impl StepCostSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Online => "online",
        }
    }

    pub fn model(self, ubatch: Ubatch) -> Box<dyn StepCostModel> {
        self.model_for_topology(ubatch, BusTopology::UnifiedMemory)
    }

    pub fn model_for_topology(
        self,
        ubatch: Ubatch,
        topology: BusTopology,
    ) -> Box<dyn StepCostModel> {
        let cache_io = CacheIoCostTerms::for_topology(topology);
        match self {
            Self::Fixed => match topology {
                BusTopology::UnifiedMemory => Box::new(FixedStepCost {
                    ubatch,
                    ..FixedStepCost::GB10_QWEN35_4B
                }),
                BusTopology::DiscretePcie | BusTopology::CpuOnly => Box::new(
                    FixedStepCost::linear(StepCostTerms::seed_for_topology(topology), ubatch)
                        .with_cache_io(cache_io),
                ),
            },
            Self::Online => Box::new(
                OnlineStepCost::seeded(StepCostTerms::seed_for_topology(topology), ubatch)
                    .with_cache_io(cache_io),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_cold_cache_restore_outlier_is_innovation_clamped_and_recovers() {
        let mut cost = OnlineStepCost::seeded(StepCostTerms::GB10_QWEN35_4B, Ubatch::DEFAULT);
        let restore = CacheRestoreShape::uniform(20 * 1_048_576, 1);
        // A 60 s cold page-cache stall (3,000 ms/MiB) must not pin restore_per_mib_ms so high
        // that long-prompt restores are permanently locked out and unable to feed warm samples.
        cost.observe_restore(&restore, Duration::from_secs(60));
        let expected_max = CacheIoCostTerms::DEFAULT.restore_per_mib_ms()
            + OnlineStepCost::CACHE_IO_MAX_INNOVATION_MS;
        assert!((cost.cache_io().restore_per_mib_ms() - expected_max).abs() < 1e-6);
        assert!(cost.restore_beats_prefill(&restore, 32_768, 32_768));

        // Subsequent warm samples at 1.0 ms/MiB converge back down cleanly.
        for _ in 0..32 {
            cost.observe_restore(&restore, Duration::from_millis(22));
        }
        assert!((cost.cache_io().restore_per_mib_ms() - 1.025).abs() < 0.1);
        assert!(cost.restore_beats_prefill(&restore, 4_096, 4_096));
    }

    #[test]
    fn split_staging_and_import_rates_learn_independently_and_price_sunk_staging() {
        assert!(CacheIoCostTerms::with_restore_split(1.0, 0.25, -0.1, 0.2, 0.5).is_none());
        assert!(CacheIoCostTerms::with_restore_split(1.0, 0.25, 0.2, f64::NAN, 0.5).is_none());

        let mut cost = OnlineStepCost::seeded(StepCostTerms::GB10_QWEN35_4B, Ubatch::DEFAULT);
        let shape = CacheRestoreShape::uniform(10 * 1_048_576, 2);
        // Staging: (42 - 1 fixed - 2*0.5 hops) / 10 = 4.0 ms/MiB.
        // Import: 5 / 10 = 0.5 ms/MiB (no chain hops or staging fixed latency).
        cost.observe_restore_parts(&shape, Duration::from_millis(42), Duration::from_millis(5));
        assert_eq!(cost.staging_observed(), 1);
        assert_eq!(cost.import_observed(), 1);
        assert_eq!(cost.restore_observed(), 1);
        assert!((cost.cache_io().staging_per_mib_ms() - 4.0).abs() < 1e-6);
        assert!((cost.cache_io().import_per_mib_ms() - 0.5).abs() < 1e-6);
        assert!((cost.cache_io().restore_per_mib_ms() - 4.5).abs() < 1e-6);
        assert_eq!(
            cost.predict_staging(&shape) + cost.predict_import(&shape),
            cost.predict_restore(&shape)
        );

        // Once staged in host RAM, slow staging must not block a fast device import.
        let big = CacheRestoreShape::uniform(100 * 1_048_576, 0);
        assert!(!cost.restore_beats_prefill(&big, 512, 512));
        assert!(cost.import_beats_prefill(&big, 512, 512));
        assert!(!cost.import_beats_prefill(&big, 0, 0));
    }

    #[test]
    fn predict_restore_equals_staging_plus_import_for_terms_and_custom_models() {
        let terms = CacheIoCostTerms::with_restore_split(0.0, 0.25, 0.1, 0.1, 0.0).unwrap();
        for bytes in [1u64, 6] {
            let shape = CacheRestoreShape::uniform(bytes, 0);
            assert_eq!(
                terms.predict_restore(&shape),
                terms
                    .predict_staging(&shape)
                    .saturating_add(terms.predict_import(&shape)),
                "bytes={bytes}"
            );
        }

        struct CustomRestoreParts;
        impl StepCostModel for CustomRestoreParts {
            fn predict(&self, _shape: &StepShape) -> Duration {
                Duration::from_millis(1)
            }
            fn observe(&mut self, _shape: &StepShape, _actual: Duration) {}
            fn terms(&self) -> Option<StepCostTerms> {
                None
            }
            fn set_terms(&mut self, _terms: StepCostTerms) {}
            fn note_host(&mut self, _host: &HostSample) {}
            fn predict_staging(&self, _shape: &CacheRestoreShape) -> Duration {
                Duration::from_micros(3_333)
            }
            fn predict_import(&self, _shape: &CacheRestoreShape) -> Duration {
                Duration::from_micros(1_111)
            }
        }

        let custom = CustomRestoreParts;
        let shape = CacheRestoreShape::uniform(1, 0);
        assert_eq!(
            custom.predict_restore(&shape),
            Duration::from_micros(3_333) + Duration::from_micros(1_111)
        );
    }

    #[test]
    fn sub_overhead_io_sample_does_not_spike_slope_and_archived_shape_splits_bytes() {
        let mut cost =
            OnlineStepCost::seeded_for_topology(BusTopology::DiscretePcie, Ubatch::DEFAULT);
        let tiny = CacheRestoreShape::uniform(64 * 1024, 0);
        let initial_import = cost.cache_io().import_per_mib_ms();
        cost.observe_import(&tiny, Duration::from_micros(240));
        assert!(
            cost.cache_io().import_per_mib_ms() <= initial_import,
            "sub-overhead sample must damp downward, not spike: {}",
            cost.cache_io().import_per_mib_ms()
        );

        assert!(
            CacheIoCostTerms::with_restore_split(0.0, 0.0, f64::MAX, f64::MAX, 0.0).is_none(),
            "combined staging + import rate overflow must be rejected"
        );
        let archived = CacheRestoreShape::archived(32 * 1_048_576, 4 * 1_048_576, 0);
        let terms = CacheIoCostTerms::with_restore_split(0.0, 0.25, 1.0, 2.0, 0.0).unwrap();
        assert_eq!(terms.predict_staging(&archived), Duration::from_millis(4));
        assert_eq!(terms.predict_import(&archived), Duration::from_millis(64));
    }

    #[test]
    fn combined_restore_observation_subtracts_import_fixed_ms_without_slope_bias() {
        let mut cost =
            OnlineStepCost::seeded_for_topology(BusTopology::DiscretePcie, Ubatch::DEFAULT);
        assert!(cost.cache_io().import_fixed_ms() > 0.0);
        let initial_rate = cost.cache_io().restore_per_mib_ms();
        let small = CacheRestoreShape::uniform(128 * 1024, 1);
        let predicted = cost.predict_restore(&small);
        for _ in 0..8 {
            cost.observe_restore(&small, predicted);
        }
        assert!(
            (cost.cache_io().restore_per_mib_ms() - initial_rate).abs() < 1e-2,
            "expected zero slope bias on DiscretePcie small restores: initial={initial_rate}, observed={}",
            cost.cache_io().restore_per_mib_ms()
        );
    }

    #[test]
    fn sub_overhead_first_restore_damps_and_archived_restore_preserves_seed_rate() {
        let mut sub_overhead =
            OnlineStepCost::seeded_for_topology(BusTopology::DiscretePcie, Ubatch::DEFAULT);
        let initial_rate = sub_overhead.cache_io().restore_per_mib_ms();
        let tiny = CacheRestoreShape::uniform(64 * 1024, 0);
        sub_overhead.observe_restore(&tiny, Duration::from_millis(1));
        assert!(
            sub_overhead.cache_io().restore_per_mib_ms() > 0.0
                && sub_overhead.cache_io().restore_per_mib_ms() < initial_rate,
            "sub-overhead first observe_restore must damp via EWMA, not snap to 0: initial={initial_rate}, observed={}",
            sub_overhead.cache_io().restore_per_mib_ms()
        );

        let mut archived_cost =
            OnlineStepCost::seeded_for_topology(BusTopology::DiscretePcie, Ubatch::DEFAULT);
        let archived_initial = archived_cost.cache_io().restore_per_mib_ms();
        let archived = CacheRestoreShape::archived(32 << 20, 4 << 20, 0);
        let predicted = archived_cost.predict_restore(&archived);
        archived_cost.observe_restore(&archived, predicted);
        assert!(
            (archived_cost.cache_io().restore_per_mib_ms() - archived_initial).abs() < 1e-3,
            "archived observe_restore at predicted time must preserve seed rate: initial={archived_initial}, observed={}",
            archived_cost.cache_io().restore_per_mib_ms()
        );
    }
}
