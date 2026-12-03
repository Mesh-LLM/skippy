//! Self-calibrating single-pass elastic dispatch telemetry, online RLS step-time
//! estimator, cached startup micro-calibration, dual-resource fluid admission gate
//! (KV + recurrent state), and interference-gated elastic wave scheduler.
//!
//! Zero external dependencies (`std` only).

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// KV pool allocation granularity in cells (64-cell aligned chunks).
pub const KV_CHUNK_CELLS: usize = 64;

/// Target execution lane / accelerator tag (keeps the door open for NPU prefill + GPU decode).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DeviceLane {
    #[default]
    Gpu,
    Npu,
    Cpu,
}

/// Clean iteration-level telemetry exposed via `/api/status` and internal metrics.
/// Intentionally excludes GPU/SM utilization percentages.
#[derive(Debug, Clone, Default)]
pub struct EngineStateSnapshot {
    pub inflight_prefill_tokens: usize,
    pub inflight_decode_tokens: usize,
    pub resident_kv_cells: usize,
    pub kv_capacity_cells: usize,
    pub resident_recurrent_cells: usize,
    pub recurrent_capacity_cells: usize,
    pub prefix_cache_ram_used_bytes: usize,
    pub prefix_cache_ram_cap_bytes: usize,
    pub rolling_hit_ratio: f64,
    pub active_slo_slack_ms: f64,
}

/// Feature vector for a single scheduled forward pass.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StepFeatures {
    /// Active decode rows (`n_decode`).
    pub n_decode: usize,
    /// Distinct prompts carrying prefill tokens (`n_prefill_prompts`).
    pub n_prefill_prompts: usize,
    /// Total uncached prefill tokens in the step.
    pub prefill_tokens: usize,
    /// Mean decode context length in thousands of tokens (`ctx / 1000.0`).
    pub avg_ctx_k: f64,
    /// Extra 512-token ubatches beyond 1 (`0` once single-pass elastic dispatch is active).
    pub extra_ubatches: usize,
}

impl StepFeatures {
    /// `[1, D, depth*D, PT, P, I_mix, I_mix*D, extra_ubatches]`
    #[inline]
    pub fn as_vec(&self) -> [f64; 8] {
        let d = self.n_decode as f64;
        let p = self.n_prefill_prompts as f64;
        let pt = self.prefill_tokens as f64;
        let mix = if self.n_decode > 0 && self.n_prefill_prompts > 0 {
            1.0
        } else {
            0.0
        };
        [
            1.0,
            d,
            self.avg_ctx_k * d,
            pt,
            p,
            mix,
            mix * d,
            self.extra_ubatches as f64,
        ]
    }
}

/// A single dummy forward-pass specification for startup micro-calibration.
#[derive(Debug, Clone, Copy)]
pub struct CalibrationProbe {
    pub label: &'static str,
    pub features: StepFeatures,
}

/// Returns the 7-probe startup micro-calibration suite (~200-400 ms total on first load).
/// Execute each dummy step once after model load, reset KV/recurrent slots, and pass the
/// measured wall times into `StepTimeEstimator::from_probes`.
pub fn startup_calibration_probes() -> [CalibrationProbe; 7] {
    [
        CalibrationProbe {
            label: "decode_d1",
            features: StepFeatures {
                n_decode: 1,
                n_prefill_prompts: 0,
                prefill_tokens: 0,
                avg_ctx_k: 0.25,
                extra_ubatches: 0,
            },
        },
        CalibrationProbe {
            label: "decode_d4",
            features: StepFeatures {
                n_decode: 4,
                n_prefill_prompts: 0,
                prefill_tokens: 0,
                avg_ctx_k: 0.25,
                extra_ubatches: 0,
            },
        },
        CalibrationProbe {
            label: "prefill_p1_pt64",
            features: StepFeatures {
                n_decode: 0,
                n_prefill_prompts: 1,
                prefill_tokens: 64,
                avg_ctx_k: 0.0,
                extra_ubatches: 0,
            },
        },
        CalibrationProbe {
            label: "prefill_p1_pt256",
            features: StepFeatures {
                n_decode: 0,
                n_prefill_prompts: 1,
                prefill_tokens: 256,
                avg_ctx_k: 0.0,
                extra_ubatches: 0,
            },
        },
        CalibrationProbe {
            label: "prefill_p2_pt64",
            features: StepFeatures {
                n_decode: 0,
                n_prefill_prompts: 2,
                prefill_tokens: 64,
                avg_ctx_k: 0.0,
                extra_ubatches: 0,
            },
        },
        CalibrationProbe {
            label: "hybrid_d1_p1_pt64",
            features: StepFeatures {
                n_decode: 1,
                n_prefill_prompts: 1,
                prefill_tokens: 64,
                avg_ctx_k: 0.25,
                extra_ubatches: 0,
            },
        },
        CalibrationProbe {
            label: "hybrid_d4_p1_pt64",
            features: StepFeatures {
                n_decode: 4,
                n_prefill_prompts: 1,
                prefill_tokens: 64,
                avg_ctx_k: 0.25,
                extra_ubatches: 0,
            },
        },
    ]
}

/// On-disk cached calibration profile keyed by `(device_id, model_sha256, kv_type)`.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationProfile {
    pub version: u32,
    pub device_id: String,
    pub model_sha256: String,
    pub kv_type: String,
    pub theta: [f64; 8],
    pub ckpt_cost_ms: f64,
}

impl CalibrationProfile {
    pub const FORMAT_VERSION: u32 = 1;

    /// Deterministic cache path: `<cache_dir>/<device>_<model_prefix>_<kv_type>.calib`
    pub fn cache_path(
        cache_dir: &Path,
        device_id: &str,
        model_sha256: &str,
        kv_type: &str,
    ) -> PathBuf {
        let sanitize = |s: &str| -> String {
            s.chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect()
        };
        let short_sha = &model_sha256[..model_sha256.len().min(16)];
        let filename = format!(
            "{}_{}_{}.calib",
            sanitize(device_id),
            sanitize(short_sha),
            sanitize(kv_type)
        );
        cache_dir.join(filename)
    }

    /// Zero-dependency plain-text serialization.
    pub fn to_cache_string(&self) -> String {
        let mut out = String::with_capacity(256);
        let _ = writeln!(out, "version={}", self.version);
        let _ = writeln!(out, "device_id={}", self.device_id);
        let _ = writeln!(out, "model_sha256={}", self.model_sha256);
        let _ = writeln!(out, "kv_type={}", self.kv_type);
        let _ = writeln!(out, "ckpt_cost_ms={:.6}", self.ckpt_cost_ms);
        let _ = write!(out, "theta=");
        for (i, v) in self.theta.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{v:.6}");
        }
        out.push('\n');
        out
    }

    /// Parse a previously saved calibration file.
    pub fn from_cache_string(s: &str) -> Result<Self, String> {
        let mut version = None;
        let mut device_id = None;
        let mut model_sha256 = None;
        let mut kv_type = None;
        let mut ckpt_cost_ms = None;
        let mut theta = None;

        for line in s.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (k, v) = line
                .split_once('=')
                .ok_or_else(|| format!("malformed calibration line: {line}"))?;
            match k {
                "version" => {
                    version = Some(
                        v.parse::<u32>()
                            .map_err(|e| format!("invalid version: {e}"))?,
                    );
                }
                "device_id" => device_id = Some(v.to_string()),
                "model_sha256" => model_sha256 = Some(v.to_string()),
                "kv_type" => kv_type = Some(v.to_string()),
                "ckpt_cost_ms" => {
                    ckpt_cost_ms = Some(
                        v.parse::<f64>()
                            .map_err(|e| format!("invalid ckpt_cost_ms: {e}"))?,
                    );
                }
                "theta" => {
                    let parts: Vec<f64> = v
                        .split(',')
                        .map(|p| {
                            p.trim()
                                .parse::<f64>()
                                .map_err(|e| format!("invalid theta entry: {e}"))
                        })
                        .collect::<Result<_, _>>()?;
                    if parts.len() != 8 {
                        return Err(format!("expected 8 theta values, got {}", parts.len()));
                    }
                    let mut arr = [0.0; 8];
                    arr.copy_from_slice(&parts);
                    theta = Some(arr);
                }
                _ => {}
            }
        }

        let ver = version.ok_or("missing version")?;
        if ver != Self::FORMAT_VERSION {
            return Err(format!("unsupported calibration version {ver}"));
        }

        Ok(Self {
            version: ver,
            device_id: device_id.ok_or("missing device_id")?,
            model_sha256: model_sha256.ok_or("missing model_sha256")?,
            kv_type: kv_type.ok_or("missing kv_type")?,
            theta: theta.ok_or("missing theta")?,
            ckpt_cost_ms: ckpt_cost_ms.ok_or("missing ckpt_cost_ms")?,
        })
    }

    pub fn save_to_file(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, self.to_cache_string())
    }

    pub fn load_from_file(path: &Path) -> io::Result<Self> {
        let raw = fs::read_to_string(path)?;
        Self::from_cache_string(&raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }
}

/// Online Recursive Least Squares (RLS) step-time predictor with exponential forgetting.
/// Hardware-agnostic: initializes either from startup micro-calibration, a disk cache,
/// or a neutral cold start that self-calibrates online.
#[derive(Debug, Clone)]
pub struct StepTimeEstimator {
    pub lane: DeviceLane,
    /// `[c0, c_dec, c_kv, c_pf, c_prompt, c_mix0, c_mixD, c_ubatch]`
    theta: [f64; 8],
    p_mat: [[f64; 8]; 8],
    lambda: f64,
    pub ckpt_cost_ms: f64,
    hybrid_samples: usize,
    total_samples: usize,
}

impl StepTimeEstimator {
    /// Hardware-agnostic cold start (zero machine-specific assumptions).
    /// Starts slightly conservative on mixing (`c_mix0 = +5.0`) with high covariance
    /// so the first ~15-20 live observations overwrite the prior.
    pub fn new_uncalibrated(lane: DeviceLane) -> Self {
        let theta = [10.0, 1.0, 0.2, 0.2, 2.0, 5.0, 1.0, 0.0];
        let mut p_mat = [[0.0; 8]; 8];
        for (i, row) in p_mat.iter_mut().enumerate() {
            row[i] = 100.0;
        }
        Self {
            lane,
            theta,
            p_mat,
            lambda: 0.995,
            ckpt_cost_ms: 1.0,
            hybrid_samples: 0,
            total_samples: 0,
        }
    }

    /// Initialize from a cached on-disk calibration profile.
    /// Uses moderate covariance (`2.0`) so live RLS still tracks thermal throttling
    /// and long-context `c_kv` drift without discarding startup calibration.
    pub fn from_calibration(lane: DeviceLane, profile: &CalibrationProfile) -> Self {
        let mut p_mat = [[0.0; 8]; 8];
        for (i, row) in p_mat.iter_mut().enumerate() {
            row[i] = if i == 2 { 10.0 } else { 2.0 }; // keep c_kv slightly looser for depth adaptation
        }
        Self {
            lane,
            theta: profile.theta,
            p_mat,
            lambda: 0.995,
            ckpt_cost_ms: profile.ckpt_cost_ms.max(0.05),
            hybrid_samples: 8, // already calibrated
            total_samples: 7,
        }
    }

    /// Fit initial coefficients directly from the 7 startup micro-calibration probes.
    /// `measured_ms` must align 1:1 with `startup_calibration_probes()`.
    pub fn from_probes(
        lane: DeviceLane,
        measured_ms: [f64; 7],
        measured_ckpt_ms: Option<f64>,
    ) -> Self {
        let t_d1 = measured_ms[0];
        let t_d4 = measured_ms[1];
        let t_p1_64 = measured_ms[2];
        let t_p1_256 = measured_ms[3];
        let t_p2_64 = measured_ms[4];
        let t_h_d1 = measured_ms[5];
        let t_h_d4 = measured_ms[6];

        // Closed-form algebraic extraction from the 7 orthogonal probes:
        let c_dec = ((t_d4 - t_d1) / 3.0).max(0.0);
        let c0 = (t_d1 - c_dec).max(1.0);
        let c_pf = ((t_p1_256 - t_p1_64) / 192.0).max(0.01);
        let c_prompt = (t_p2_64 - t_p1_64).max(0.0);

        // Hybrid residual above (c0 + c_dec*D + c_pf*64 + c_prompt*1):
        let base_h1 = c0 + c_dec * 1.0 + c_pf * 64.0 + c_prompt;
        let base_h4 = c0 + c_dec * 4.0 + c_pf * 64.0 + c_prompt;
        let res_h1 = t_h_d1 - base_h1;
        let res_h4 = t_h_d4 - base_h4;

        let c_mix_d = (res_h4 - res_h1) / 3.0;
        let c_mix0 = res_h1 - c_mix_d;

        let theta = [c0, c_dec, 0.25, c_pf, c_prompt, c_mix0, c_mix_d, 0.0];
        let mut p_mat = [[0.0; 8]; 8];
        for (i, row) in p_mat.iter_mut().enumerate() {
            // c_kv (index 2) and c_ubatch (index 7) are not varied by the 7 short probes
            row[i] = if i == 2 || i == 7 { 25.0 } else { 2.0 };
        }

        Self {
            lane,
            theta,
            p_mat,
            lambda: 0.995,
            ckpt_cost_ms: measured_ckpt_ms.unwrap_or(1.0).max(0.05),
            hybrid_samples: 8,
            total_samples: 7,
        }
    }

    /// Snapshot current coefficients into a cacheable `CalibrationProfile`.
    pub fn to_calibration(
        &self,
        device_id: impl Into<String>,
        model_sha256: impl Into<String>,
        kv_type: impl Into<String>,
    ) -> CalibrationProfile {
        CalibrationProfile {
            version: CalibrationProfile::FORMAT_VERSION,
            device_id: device_id.into(),
            model_sha256: model_sha256.into(),
            kv_type: kv_type.into(),
            theta: self.theta,
            ckpt_cost_ms: self.ckpt_cost_ms,
        }
    }

    /// Predict wall time (ms) for a candidate step.
    #[inline]
    pub fn predict_ms(&self, f: StepFeatures) -> f64 {
        let x = f.as_vec();
        let y: f64 = self.theta.iter().zip(x.iter()).map(|(t, xi)| t * xi).sum();
        y.max(1.0)
    }

    /// Fixed weight-load cost `c0` (ms).
    #[inline]
    pub fn fixed_step_cost_ms(&self) -> f64 {
        self.theta[0].max(1.0)
    }

    /// Marginal prefill token cost `c_pf` (ms/token).
    #[inline]
    pub fn prefill_ms_per_token(&self) -> f64 {
        self.theta[3].max(0.01)
    }

    /// Current parameter vector (for telemetry / diagnostics).
    #[inline]
    pub fn coefficients(&self) -> [f64; 8] {
        self.theta
    }

    /// True while hybrid interference uncertainty is still high (cold uncalibrated start).
    #[inline]
    pub fn needs_mix_exploration(&self) -> bool {
        self.hybrid_samples < 8 || self.p_mat[5][5] > 2.0 || self.p_mat[6][6] > 0.5
    }

    /// `O(1)` Sherman-Morrison RLS update on completed step wall time.
    pub fn observe(&mut self, f: StepFeatures, actual_ms: f64) {
        if !actual_ms.is_finite() || actual_ms <= 0.0 {
            return;
        }
        let x = f.as_vec();
        let mut px = [0.0; 8];
        for (i, row) in self.p_mat.iter().enumerate() {
            px[i] = row.iter().zip(x.iter()).map(|(pij, xj)| pij * xj).sum();
        }

        let xpx: f64 = x.iter().zip(px.iter()).map(|(xi, pxi)| xi * pxi).sum();
        let denom = self.lambda + xpx;
        if denom <= f64::EPSILON {
            return;
        }

        let err = actual_ms - self.predict_ms(f);
        let mut k = [0.0; 8];
        for i in 0..8 {
            k[i] = px[i] / denom;
            self.theta[i] += k[i] * err;
        }

        let inv_lambda = 1.0 / self.lambda;
        for (i, row) in self.p_mat.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = (*cell - k[i] * px[j]) * inv_lambda;
            }
        }

        self.total_samples += 1;
        if f.n_decode > 0 && f.n_prefill_prompts > 0 {
            self.hybrid_samples += 1;
        }
    }

    /// Exponential moving average update for recurrent checkpoint snapshot cost.
    pub fn observe_ckpt_ms(&mut self, actual_ckpt_ms: f64) {
        if actual_ckpt_ms.is_finite() && actual_ckpt_ms >= 0.0 {
            self.ckpt_cost_ms = 0.9 * self.ckpt_cost_ms + 0.1 * actual_ckpt_ms;
        }
    }
}

/// Configuration for the Phase 2.1 reuse-adjusted dual-resource admission gate.
#[derive(Debug, Clone, Copy)]
pub struct AdmissionConfig {
    pub fluid_safety_ratio: f64,
    pub hit_rate_thresh: f64,
    pub slo_ttft_ms: f64,
    pub recurrent_state_bytes: usize,
}

impl Default for AdmissionConfig {
    fn default() -> Self {
        Self {
            fluid_safety_ratio: 0.88,
            hit_rate_thresh: 0.50,
            slo_ttft_ms: 2_000.0,
            recurrent_state_bytes: 52_690_000,
        }
    }
}

/// Per-request resource demand computed after prompt tokenization and prefix-cache lookup.
#[derive(Debug, Clone, Copy)]
pub struct RequestDemand {
    pub prompt_tokens: usize,
    pub prefix_hit_tokens: usize,
    pub expected_decode_tokens: usize,
    pub needs_recurrent_slot: bool,
}

impl RequestDemand {
    /// Reuse-adjusted KV cell demand (64-cell chunk aligned).
    /// Avoids double-counting shared prefix cells across concurrent bursts.
    #[inline]
    pub fn uncached_kv_cells(&self) -> usize {
        let uncached = self
            .prompt_tokens
            .saturating_sub(self.prefix_hit_tokens)
            + self.expected_decode_tokens;
        uncached.div_ceil(KV_CHUNK_CELLS) * KV_CHUNK_CELLS
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmissionDecision {
    Admit,
    DeferKvSaturation,
    DeferRecurrentCap,
}

/// Dual-resource fluid admission gate checking both GPU/host recurrent state capacity
/// and reuse-adjusted KV memory saturation.
pub fn check_fluid_admission(
    snap: &EngineStateSnapshot,
    req: &RequestDemand,
    est_rwt_ms: f64,
    cfg: &AdmissionConfig,
) -> AdmissionDecision {
    if req.needs_recurrent_slot {
        let gpu_full = snap.recurrent_capacity_cells > 0
            && snap.resident_recurrent_cells >= snap.recurrent_capacity_cells;
        let no_gpu_pool = snap.recurrent_capacity_cells == 0;
        let ram_full = snap.prefix_cache_ram_used_bytes + cfg.recurrent_state_bytes
            > snap.prefix_cache_ram_cap_bytes;

        if (gpu_full || no_gpu_pool) && ram_full {
            return AdmissionDecision::DeferRecurrentCap;
        }
    }

    let projected_kv = (snap.resident_kv_cells + req.uncached_kv_cells()) as f64;
    let safe_kv_cap = cfg.fluid_safety_ratio * (snap.kv_capacity_cells as f64);

    let kv_saturated = projected_kv > safe_kv_cap;
    let congestion_or_low_reuse =
        snap.rolling_hit_ratio < cfg.hit_rate_thresh || est_rwt_ms > cfg.slo_ttft_ms;

    if kv_saturated && congestion_or_low_reuse {
        AdmissionDecision::DeferKvSaturation
    } else {
        AdmissionDecision::Admit
    }
}

/// Queued prompt waiting for prefill scheduling.
#[derive(Debug, Clone)]
pub struct QueuedPrefill {
    pub req_id: u64,
    pub remaining_tokens: usize,
    pub arrived_at: Instant,
    /// Optional high-value reuse boundary (e.g., end of system prompt or prior turn).
    pub next_reuse_boundary: Option<usize>,
}

/// Configuration for the Phase 4 interference-gated elastic wave scheduler.
#[derive(Debug, Clone, Copy)]
pub struct WaveConfig {
    /// Activation scratchpad VRAM token ceiling for a single elastic pass.
    pub max_elastic_tokens: usize,
    /// Hold window for new arrivals during an active decode wave to coalesce prompts.
    pub coalesce_window: Duration,
    /// Maximum consecutive decode steps before forcing a queued prefill wave.
    pub max_decode_streak: usize,
    /// Whether prefix caching / recurrent checkpointing is enabled.
    pub prefix_cache_enabled: bool,
    /// Safe exploration cadence (in eligible steps) when estimator is uncalibrated.
    pub explore_interval_steps: usize,
    /// Max prefill tokens allowed in an exploratory hybrid probe.
    pub explore_max_pt: usize,
    /// Max decode rows allowed in an exploratory hybrid probe.
    pub explore_max_decode: usize,
}

impl Default for WaveConfig {
    fn default() -> Self {
        Self {
            max_elastic_tokens: 2048,
            coalesce_window: Duration::from_millis(20),
            max_decode_streak: 8,
            prefix_cache_enabled: true,
            explore_interval_steps: 16,
            explore_max_pt: 64,
            explore_max_decode: 4,
        }
    }
}

/// Scheduled prefill slice for a single request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillSlice {
    pub req_id: u64,
    pub tokens: usize,
    pub emit_checkpoint_after: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepPlan {
    PureDecode,
    PurePrefill { chunks: Vec<PrefillSlice> },
    Hybrid { chunks: Vec<PrefillSlice> },
}

/// Interference-gated elastic wave scheduler with variance-gated exploration.
pub struct ElasticWaveScheduler {
    pub cfg: WaveConfig,
    decode_streak: usize,
    eligible_mix_steps: usize,
}

impl ElasticWaveScheduler {
    pub fn new(cfg: WaveConfig) -> Self {
        Self {
            cfg,
            decode_streak: 0,
            eligible_mix_steps: 0,
        }
    }

    /// Cost-gate whether to split a single-pass prefill at a reuse boundary
    /// to snapshot recurrent state.
    pub fn should_split_for_checkpoint(
        &self,
        est: &StepTimeEstimator,
        rolling_hit_ratio: f64,
        boundary_tokens: usize,
    ) -> bool {
        if !self.cfg.prefix_cache_enabled || boundary_tokens == 0 {
            return false;
        }
        let split_tax = est.fixed_step_cost_ms() + est.ckpt_cost_ms;
        let expected_saved_ms =
            rolling_hit_ratio * est.prefill_ms_per_token() * (boundary_tokens as f64);
        expected_saved_ms > split_tax
    }

    /// Decide the next step: PureDecode, PurePrefill (coalesced wave), or Hybrid.
    pub fn plan_step(
        &mut self,
        now: Instant,
        n_decode: usize,
        avg_ctx_k: f64,
        rolling_hit_ratio: f64,
        prefill_queue: &[QueuedPrefill],
        est: &StepTimeEstimator,
    ) -> StepPlan {
        if prefill_queue.is_empty() {
            self.decode_streak += 1;
            return StepPlan::PureDecode;
        }

        let budget = self.cfg.max_elastic_tokens.saturating_sub(n_decode);
        let mut chunks = Vec::new();
        let mut total_pt = 0usize;

        for q in prefill_queue {
            if total_pt >= budget {
                break;
            }
            let avail = budget - total_pt;
            let (take, ckpt) = match q.next_reuse_boundary {
                Some(b)
                    if b < q.remaining_tokens
                        && b <= avail
                        && self.should_split_for_checkpoint(est, rolling_hit_ratio, b) =>
                {
                    (b, true)
                }
                _ => {
                    let t = q.remaining_tokens.min(avail);
                    (t, t == q.remaining_tokens && self.cfg.prefix_cache_enabled)
                }
            };
            if take > 0 {
                chunks.push(PrefillSlice {
                    req_id: q.req_id,
                    tokens: take,
                    emit_checkpoint_after: ckpt,
                });
                total_pt += take;
            }
        }

        if chunks.is_empty() {
            self.decode_streak += 1;
            return StepPlan::PureDecode;
        }

        let n_prompts = chunks.len();
        if n_decode == 0 {
            self.decode_streak = 0;
            return StepPlan::PurePrefill { chunks };
        }

        // Interference gate: Delta_mix = T(hybrid) - [T(decode) + T(prefill)]
        let t_dec = est.predict_ms(StepFeatures {
            n_decode,
            n_prefill_prompts: 0,
            prefill_tokens: 0,
            avg_ctx_k,
            extra_ubatches: 0,
        });
        let t_pre = est.predict_ms(StepFeatures {
            n_decode: 0,
            n_prefill_prompts: n_prompts,
            prefill_tokens: total_pt,
            avg_ctx_k,
            extra_ubatches: 0,
        });
        let t_hyb = est.predict_ms(StepFeatures {
            n_decode,
            n_prefill_prompts: n_prompts,
            prefill_tokens: total_pt,
            avg_ctx_k,
            extra_ubatches: 0,
        });

        let delta_mix = t_hyb - (t_dec + t_pre);
        let fits_elastic = (n_decode + total_pt) <= self.cfg.max_elastic_tokens;

        // 1. Exploit: mix when predicted net-negative.
        if delta_mix < 0.0 && fits_elastic {
            self.decode_streak = 0;
            return StepPlan::Hybrid { chunks };
        }

        // 2. Safe variance-gated exploration when uncalibrated:
        //    only probe small tails at low decode concurrency so RLS can learn c_mix0/c_mixD.
        if fits_elastic
            && est.needs_mix_exploration()
            && total_pt <= self.cfg.explore_max_pt
            && n_decode <= self.cfg.explore_max_decode
        {
            self.eligible_mix_steps += 1;
            if self.eligible_mix_steps >= self.cfg.explore_interval_steps {
                self.eligible_mix_steps = 0;
                self.decode_streak = 0;
                return StepPlan::Hybrid { chunks };
            }
        }

        // 3. Separate: hold during coalescing window unless starved.
        let oldest_wait = now.saturating_duration_since(prefill_queue[0].arrived_at);
        let starved = oldest_wait >= self.cfg.coalesce_window
            || self.decode_streak >= self.cfg.max_decode_streak;

        if starved {
            self.decode_streak = 0;
            StepPlan::PurePrefill { chunks }
        } else {
            self.decode_streak += 1;
            StepPlan::PureDecode
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_eval(theta: [f64; 8], f: StepFeatures) -> f64 {
        let x = f.as_vec();
        theta.iter().zip(x.iter()).map(|(t, xi)| t * xi).sum()
    }

    #[test]
    fn startup_probes_recover_arbitrary_backend_coefficients() {
        // Test against two very different synthetic backends (CUDA-like vs Metal-like).
        let backends = [
            [13.6, 0.88, 0.0, 0.17, 3.0, -1.0, 1.15, 0.0],
            [14.0, 1.26, 0.0, 0.43, 9.0, 10.2, 0.82, 0.0],
        ];
        let probes = startup_calibration_probes();

        for truth in backends {
            let mut measured = [0.0; 7];
            for (i, p) in probes.iter().enumerate() {
                measured[i] = synthetic_eval(truth, p.features);
            }
            let est = StepTimeEstimator::from_probes(DeviceLane::Gpu, measured, Some(0.5));
            let c = est.coefficients();
            assert!((c[0] - truth[0]).abs() < 1e-6, "c0 mismatch");
            assert!((c[1] - truth[1]).abs() < 1e-6, "c_dec mismatch");
            assert!((c[3] - truth[3]).abs() < 1e-6, "c_pf mismatch");
            assert!((c[4] - truth[4]).abs() < 1e-6, "c_prompt mismatch");
            assert!((c[5] - truth[5]).abs() < 1e-6, "c_mix0 mismatch");
            assert!((c[6] - truth[6]).abs() < 1e-6, "c_mixD mismatch");
            assert!(!est.needs_mix_exploration());
        }
    }

    #[test]
    fn calibration_profile_round_trips_without_serde() {
        let est = StepTimeEstimator::new_uncalibrated(DeviceLane::Gpu);
        let prof = est.to_calibration("gpu-0", "00fe7986abcdef123456", "q8_0");
        let text = prof.to_cache_string();
        let parsed = CalibrationProfile::from_cache_string(&text).expect("valid cache text");
        assert_eq!(prof, parsed);
    }

    #[test]
    fn uncalibrated_scheduler_explores_only_small_tails_and_low_decode() {
        let est = StepTimeEstimator::new_uncalibrated(DeviceLane::Gpu);
        assert!(est.needs_mix_exploration());

        let mut cfg = WaveConfig::default();
        cfg.explore_interval_steps = 2;
        let mut sched = ElasticWaveScheduler::new(cfg);
        let now = Instant::now();

        // Large chunk (384 tok) at high decode (D=12): never explored -> PureDecode while coalescing
        let big_queue = vec![QueuedPrefill {
            req_id: 1,
            remaining_tokens: 384,
            arrived_at: now,
            next_reuse_boundary: None,
        }];
        for _ in 0..4 {
            assert_eq!(
                sched.plan_step(now, 12, 1.0, 0.5, &big_queue, &est),
                StepPlan::PureDecode
            );
        }

        // Small tail (16 tok) at low decode (D=2): explores on 2nd eligible step
        let tail_queue = vec![QueuedPrefill {
            req_id: 2,
            remaining_tokens: 16,
            arrived_at: now,
            next_reuse_boundary: None,
        }];
        assert_eq!(
            sched.plan_step(now, 2, 1.0, 0.5, &tail_queue, &est),
            StepPlan::PureDecode
        );
        assert!(matches!(
            sched.plan_step(now, 2, 1.0, 0.5, &tail_queue, &est),
            StepPlan::Hybrid { .. }
        ));
    }

    #[test]
    fn cost_gated_checkpoint_adapts_to_calibrated_costs() {
        let probes = startup_calibration_probes();
        // Fast prefill backend: c0=13.6, c_pf=0.17
        let truth = [13.6, 0.88, 0.0, 0.17, 3.0, -1.0, 1.15, 0.0];
        let mut measured = [0.0; 7];
        for (i, p) in probes.iter().enumerate() {
            measured[i] = synthetic_eval(truth, p.features);
        }
        let est = StepTimeEstimator::from_probes(DeviceLane::Gpu, measured, Some(0.65));
        let sched = ElasticWaveScheduler::new(WaveConfig::default());

        assert!(!sched.should_split_for_checkpoint(&est, 0.0, 1024));
        assert!(sched.should_split_for_checkpoint(&est, 0.8, 512));
    }

    #[test]
    fn fluid_admission_admits_shared_prefix_burst_and_enforces_recurrent_cap() {
        let cfg = AdmissionConfig::default();
        let snap = EngineStateSnapshot {
            resident_kv_cells: 24_000,
            kv_capacity_cells: 32_768,
            resident_recurrent_cells: 16,
            recurrent_capacity_cells: 64,
            prefix_cache_ram_used_bytes: 0,
            prefix_cache_ram_cap_bytes: 1_073_741_824,
            rolling_hit_ratio: 0.85,
            ..Default::default()
        };

        let req = RequestDemand {
            prompt_tokens: 4096 + 524,
            prefix_hit_tokens: 4096,
            expected_decode_tokens: 128,
            needs_recurrent_slot: true,
        };
        assert_eq!(req.uncached_kv_cells(), 704);
        assert_eq!(
            check_fluid_admission(&snap, &req, 500.0, &cfg),
            AdmissionDecision::Admit
        );

        let mut full_rec_snap = snap;
        full_rec_snap.resident_recurrent_cells = 64;
        full_rec_snap.prefix_cache_ram_used_bytes = 1_050_000_000;
        assert_eq!(
            check_fluid_admission(&full_rec_snap, &req, 500.0, &cfg),
            AdmissionDecision::DeferRecurrentCap
        );
    }
}