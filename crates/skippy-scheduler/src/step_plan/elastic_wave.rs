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

        if theta.is_some_and(|t: [f64; 8]| t.iter().any(|v| !v.is_finite()) || t[0] <= 0.0)
            || ckpt_cost_ms.is_some_and(|c: f64| !c.is_finite() || c < 0.0)
        {
            return Err("non-finite calibration value".to_string());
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
        let tmp = path.with_extension(format!("calib.tmp{}", std::process::id()));
        let mut file = fs::File::create(&tmp)?;
        io::Write::write_all(&mut file, self.to_cache_string().as_bytes())?;
        file.sync_all()?;
        fs::rename(&tmp, path).inspect_err(|_| {
            let _ = fs::remove_file(&tmp);
        })
    }

    pub fn load_from_file(path: &Path) -> io::Result<Self> {
        let raw = fs::read_to_string(path)?;
        Self::from_cache_string(&raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }
}

/// Feature scales that bring every scaled feature to order one for the 8x8 solve.
const FEATURE_SCALE: [f64; 8] = [1.0, 16.0, 64.0, 2048.0, 4.0, 1.0, 16.0, 4.0];

/// Smallest pivot the Cholesky factorisation accepts.
const PIVOT_FLOOR: f64 = 1e-14;

/// GB10 / Qwen3.5-4B terms: least squares over the 13,582 traced steps of
/// job_334myyvstdzcpjn (wall time < 500 ms). `c_kv` is ms per decode row per 1,000 context tokens.
pub const GB10_QWEN35_4B_THETA: [f64; 8] = [13.56, 0.811, 0.100, 0.190, 4.29, -2.43, 1.166, 0.0];

/// Online step-time predictor: exponentially decayed normal equations, solved by
/// Cholesky on every observation with a ridge that pulls toward the current estimate.
/// A direction that no recent step excited keeps its coefficient; nothing can wind up.
/// Hardware-agnostic: initializes either from startup micro-calibration, a disk cache,
/// or a neutral cold start that self-calibrates online.
#[derive(Debug, Clone)]
pub struct StepTimeEstimator {
    pub lane: DeviceLane,
    /// `[c0, c_dec, c_kv, c_pf, c_prompt, c_mix0, c_mixD, c_ubatch]`
    theta: [f64; 8],
    /// Decayed `sum x x^T` and `sum x y` over scaled features.
    gram: [[f64; 8]; 8],
    moment: [f64; 8],
    /// Prior variance per coefficient (coefficient units); the ridge is its inverse.
    prior_var: [f64; 8],
    /// Cholesky factor of `gram + ridge` from the last solve.
    chol: [[f64; 8]; 8],
    lambda: f64,
    pub ckpt_cost_ms: f64,
    hybrid_samples: usize,
    total_samples: usize,
}

impl StepTimeEstimator {
    fn from_parts(
        lane: DeviceLane,
        theta: [f64; 8],
        prior_var: [f64; 8],
        ckpt_cost_ms: f64,
        samples: (usize, usize),
    ) -> Self {
        let mut chol = [[0.0; 8]; 8];
        for (i, row) in chol.iter_mut().enumerate() {
            row[i] = (prior_var[i] * FEATURE_SCALE[i] * FEATURE_SCALE[i]).recip().sqrt();
        }
        Self {
            lane,
            theta,
            gram: [[0.0; 8]; 8],
            moment: [0.0; 8],
            prior_var,
            chol,
            lambda: 0.995,
            ckpt_cost_ms,
            hybrid_samples: samples.0,
            total_samples: samples.1,
        }
    }

    /// Hardware-agnostic cold start (zero machine-specific assumptions).
    /// Mixing is priced at `c_mix0 = c0`, so the gate never mixes on the prior alone;
    /// variance-gated exploration then measures it.
    pub fn new_uncalibrated(lane: DeviceLane) -> Self {
        let theta = [10.0, 1.0, 0.2, 0.2, 2.0, 10.0, 1.0, 0.0];
        Self::from_parts(lane, theta, [100.0; 8], 1.0, (0, 0))
    }

    /// Initialize from a cached on-disk calibration profile.
    /// Moderate prior variance (`2.0`) so live fitting still tracks thermal throttling
    /// and long-context `c_kv` drift without discarding startup calibration.
    pub fn from_calibration(lane: DeviceLane, profile: &CalibrationProfile) -> Self {
        let prior_var = std::array::from_fn(|i| if i == 2 { 10.0 } else { 2.0 });
        Self::from_parts(
            lane,
            profile.theta,
            prior_var,
            profile.ckpt_cost_ms.max(0.05),
            (8, 7),
        )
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

        // c_kv (index 2) and c_ubatch (index 7) are not varied by the 7 short probes
        let theta = [
            c0,
            c_dec,
            GB10_QWEN35_4B_THETA[2],
            c_pf,
            c_prompt,
            c_mix0,
            c_mix_d,
            0.0,
        ];
        // c_mix0 from one probe pass has sd ~5-8 ms on the traced steps: variance 25
        let prior_var = std::array::from_fn(|i| match i {
            2 | 7 => 25.0,
            5 => 25.0,
            _ => 2.0,
        });
        Self::from_parts(
            lane,
            theta,
            prior_var,
            measured_ckpt_ms.unwrap_or(1.0).max(0.05),
            (8, 7),
        )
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

    /// Posterior variance of coefficient `i` (coefficient units, unit noise variance).
    fn coefficient_variance(&self, i: usize) -> f64 {
        let mut w = [0.0; 8];
        for r in i..8 {
            let rhs = if r == i { 1.0 } else { 0.0 };
            let back: f64 = (i..r).map(|k| self.chol[r][k] * w[k]).sum();
            w[r] = (rhs - back) / self.chol[r][r];
        }
        w.iter().map(|v| v * v).sum::<f64>() / (FEATURE_SCALE[i] * FEATURE_SCALE[i])
    }

    /// True while hybrid interference uncertainty is still high (cold uncalibrated start).
    #[inline]
    pub fn needs_mix_exploration(&self) -> bool {
        self.hybrid_samples < 8
            || self.coefficient_variance(5) > 2.0
            || self.coefficient_variance(6) > 0.5
    }

    /// Solve `(gram + ridge) theta = moment + ridge * theta_now`; false if the factorisation fails.
    fn solve(&mut self) -> bool {
        let mut a = self.gram;
        let mut rhs = self.moment;
        for i in 0..8 {
            let s = FEATURE_SCALE[i];
            let ridge = (self.prior_var[i] * s * s).recip();
            a[i][i] += ridge;
            rhs[i] += ridge * self.theta[i] * s;
        }
        let mut l = [[0.0; 8]; 8];
        for i in 0..8 {
            for j in 0..=i {
                let s = a[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
                if i == j {
                    if s.is_nan() || s <= PIVOT_FLOOR {
                        return false;
                    }
                    l[i][i] = s.sqrt();
                } else {
                    l[i][j] = s / l[j][j];
                }
            }
        }
        let mut z = [0.0; 8];
        for i in 0..8 {
            z[i] = (rhs[i] - (0..i).map(|k| l[i][k] * z[k]).sum::<f64>()) / l[i][i];
        }
        let mut t = [0.0; 8];
        for i in (0..8).rev() {
            t[i] = (z[i] - (i + 1..8).map(|k| l[k][i] * t[k]).sum::<f64>()) / l[i][i];
        }
        if t.iter().any(|v| !v.is_finite()) {
            return false;
        }
        self.theta = std::array::from_fn(|i| t[i] / FEATURE_SCALE[i]);
        self.chol = l;
        true
    }

    /// Decayed normal-equation update on completed step wall time (fixed cost, no wind-up).
    pub fn observe(&mut self, f: StepFeatures, actual_ms: f64) {
        if !actual_ms.is_finite() || actual_ms <= 0.0 {
            return;
        }
        let x: [f64; 8] = std::array::from_fn(|i| f.as_vec()[i] / FEATURE_SCALE[i]);
        let lambda = self.lambda;
        for (row, xi) in self.gram.iter_mut().zip(x) {
            for (cell, xj) in row.iter_mut().zip(x) {
                *cell = lambda * *cell + xi * xj;
            }
        }
        for (m, xi) in self.moment.iter_mut().zip(x) {
            *m = lambda * *m + xi * actual_ms;
        }

        if self.solve() {
            self.total_samples += 1;
            if f.n_decode > 0 && f.n_prefill_prompts > 0 {
                self.hybrid_samples += 1;
            }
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
            // One measurement per probe cannot pin c_mixD (spread about 2 ms per row on the traced steps),
            // so exploration stays on until mixed steps have been observed.
            assert!(est.needs_mix_exploration());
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
    // (d_lo, d_hi, prompts, tok_lo, tok_hi, ctx_lo, ctx_hi, count, wall_p50 ms, wall_p95 ms): step groups of job_334myyvstdzcpjn
    const GROUPS_4_LANE: &[(usize, usize, usize, usize, usize, usize, usize, u32, f64, f64)] = &[
        (1, 1, 0, 0, 0, 1000, 4000, 5, 16.31, 16.5),
        (1, 1, 0, 0, 0, 300, 900, 13, 16.06, 16.29),
        (2, 4, 0, 0, 0, 1000, 4000, 4713, 17.09, 17.74),
        (2, 4, 0, 0, 0, 300, 900, 2157, 16.59, 16.94),
        (0, 0, 1, 7, 7, 300, 900, 6, 17.65, 22.96),
        (0, 0, 1, 1024, 2048, 1000, 4000, 15, 403.94, 444.24),
        (0, 0, 1, 256, 511, 1000, 4000, 1, 100.68, 100.68),
        (0, 0, 1, 256, 511, 300, 900, 5, 75.33, 100.82),
        (0, 0, 1, 64, 255, 300, 900, 5, 40.43, 40.99),
        (1, 1, 1, 7, 7, 300, 900, 6, 20.39, 27.68),
        (1, 1, 1, 256, 511, 300, 900, 5, 92.09, 94.97),
        (1, 1, 1, 64, 255, 300, 900, 5, 46.14, 47.96),
        (2, 4, 1, 7, 7, 1000, 4000, 2, 25.49, 26.81),
        (2, 4, 1, 7, 7, 300, 900, 21, 28.46, 34.79),
        (2, 4, 1, 256, 511, 1000, 4000, 3, 105.99, 107.92),
        (2, 4, 1, 256, 511, 300, 900, 20, 105.17, 109.76),
        (2, 4, 1, 64, 255, 1000, 4000, 2, 51.27, 52.49),
        (2, 4, 1, 64, 255, 300, 900, 21, 49.76, 62.48),
        (1, 1, 0, 0, 0, 300, 900, 2, 16.37, 16.6),
        (2, 4, 0, 0, 0, 300, 900, 761, 16.68, 18.89),
        (0, 0, 1, 1024, 2048, 1000, 4000, 44, 401.84, 417.93),
        (0, 0, 1, 256, 511, 1000, 4000, 2, 100.3, 100.56),
        (0, 0, 1, 256, 511, 300, 900, 2, 87.55, 99.43),
        (0, 0, 2, 7, 7, 300, 900, 1, 23.81, 23.81),
        (0, 0, 2, 256, 511, 300, 900, 3, 61.17, 61.52),
        (0, 0, 2, 512, 1023, 300, 900, 8, 165.17, 196.79),
        (0, 0, 2, 64, 255, 300, 900, 1, 46.15, 46.15),
        (0, 0, 3, 1024, 2048, 300, 900, 1, 235.55, 235.55),
        (0, 0, 3, 256, 511, 300, 900, 1, 71.95, 71.95),
        (0, 0, 3, 512, 1023, 300, 900, 4, 188.27, 208.65),
        (0, 0, 5, 1024, 2048, 300, 900, 4, 391.56, 402.81),
        (0, 0, 5, 512, 1023, 300, 900, 1, 191.31, 191.31),
        (1, 1, 1, 7, 7, 300, 900, 1, 19.85, 19.85),
        (1, 1, 2, 512, 1023, 300, 900, 1, 140.16, 140.16),
        (1, 1, 3, 256, 511, 300, 900, 1, 67.38, 67.38),
        (1, 1, 5, 1024, 2048, 300, 900, 1, 377.7, 377.7),
        (2, 4, 2, 7, 7, 300, 900, 4, 31.78, 37.95),
        (2, 4, 2, 256, 511, 300, 900, 2, 80.04, 86.44),
        (2, 4, 5, 1024, 2048, 300, 900, 2, 432.91, 442.15),
        (2, 4, 5, 64, 255, 300, 900, 1, 64.38, 64.38),
    ];

    const GROUPS_16_LANE: &[(usize, usize, usize, usize, usize, usize, usize, u32, f64, f64)] = &[
        (1, 1, 0, 0, 0, 1000, 4000, 5, 16.31, 16.5),
        (1, 1, 0, 0, 0, 300, 900, 13, 16.06, 16.29),
        (1, 1, 0, 0, 0, 4200, 5000, 158, 15.64, 16.78),
        (2, 4, 0, 0, 0, 1000, 4000, 4713, 17.09, 17.74),
        (2, 4, 0, 0, 0, 300, 900, 2157, 16.59, 16.94),
        (2, 4, 0, 0, 0, 4200, 5000, 1497, 17.51, 19.01),
        (5, 8, 0, 0, 0, 300, 900, 10, 18.81, 20.54),
        (5, 8, 0, 0, 0, 4200, 5000, 475, 21.05, 23.3),
        (9, 16, 0, 0, 0, 300, 900, 189, 26.83, 28.05),
        (0, 0, 1, 7, 7, 300, 900, 6, 17.65, 22.96),
        (0, 0, 1, 7, 7, 4200, 5000, 7, 18.45, 18.83),
        (0, 0, 1, 1024, 2048, 1000, 4000, 15, 403.94, 444.24),
        (0, 0, 1, 1024, 2048, 4200, 5000, 4, 409.99, 415.93),
        (0, 0, 1, 256, 511, 1000, 4000, 1, 100.68, 100.68),
        (0, 0, 1, 256, 511, 300, 900, 5, 75.33, 100.82),
        (0, 0, 1, 256, 511, 4200, 5000, 2, 106.5, 106.98),
        (0, 0, 1, 512, 1023, 4200, 5000, 8, 119.68, 124.8),
        (0, 0, 1, 64, 255, 300, 900, 5, 40.43, 40.99),
        (1, 1, 1, 7, 7, 300, 900, 6, 20.39, 27.68),
        (1, 1, 1, 7, 7, 4200, 5000, 35, 20.84, 23.24),
        (1, 1, 1, 256, 511, 300, 900, 5, 92.09, 94.97),
        (1, 1, 1, 256, 511, 4200, 5000, 59, 111.3, 119.48),
        (1, 1, 1, 512, 1023, 4200, 5000, 3, 126.92, 128.62),
        (1, 1, 1, 64, 255, 300, 900, 5, 46.14, 47.96),
        (2, 4, 1, 7, 7, 1000, 4000, 2, 25.49, 26.81),
        (2, 4, 1, 7, 7, 300, 900, 21, 28.46, 34.79),
        (2, 4, 1, 7, 7, 4200, 5000, 82, 25.34, 36.02),
        (2, 4, 1, 256, 511, 1000, 4000, 3, 105.99, 107.92),
        (2, 4, 1, 256, 511, 300, 900, 20, 105.17, 109.76),
        (2, 4, 1, 256, 511, 4200, 5000, 170, 112.41, 124.42),
        (2, 4, 1, 512, 1023, 4200, 5000, 2, 132.9, 134.75),
        (2, 4, 1, 64, 255, 1000, 4000, 2, 51.27, 52.49),
        (2, 4, 1, 64, 255, 300, 900, 21, 49.76, 62.48),
        (5, 8, 1, 7, 7, 300, 900, 4, 33.45, 36.56),
        (5, 8, 1, 7, 7, 4200, 5000, 42, 31.71, 39.25),
        (5, 8, 1, 256, 511, 300, 900, 4, 112.4, 115.36),
        (5, 8, 1, 256, 511, 4200, 5000, 93, 116.55, 133.11),
        (5, 8, 1, 64, 255, 300, 900, 4, 61.04, 64.76),
        (9, 16, 1, 7, 7, 300, 900, 23, 42.84, 48.35),
        (9, 16, 1, 256, 511, 300, 900, 23, 121.71, 125.87),
        (9, 16, 1, 64, 255, 300, 900, 23, 66.37, 77.2),
        (1, 1, 0, 0, 0, 300, 900, 2, 16.37, 16.6),
        (1, 1, 0, 0, 0, 4200, 5000, 150, 15.59, 16.68),
        (2, 4, 0, 0, 0, 300, 900, 761, 16.68, 18.89),
        (2, 4, 0, 0, 0, 4200, 5000, 1623, 17.46, 18.91),
        (5, 8, 0, 0, 0, 300, 900, 1, 25.61, 25.61),
        (5, 8, 0, 0, 0, 4200, 5000, 610, 21.52, 22.4),
        (9, 16, 0, 0, 0, 300, 900, 252, 26.99, 30.76),
        (0, 0, 1, 7, 7, 4200, 5000, 6, 18.25, 19.45),
        (0, 0, 1, 1024, 2048, 1000, 4000, 44, 401.84, 417.93),
        (0, 0, 1, 1024, 2048, 4200, 5000, 40, 409.84, 422.44),
        (0, 0, 1, 256, 511, 1000, 4000, 2, 100.3, 100.56),
        (0, 0, 1, 256, 511, 300, 900, 2, 87.55, 99.43),
        (0, 0, 1, 256, 511, 4200, 5000, 1, 105.59, 105.59),
        (0, 0, 1, 512, 1023, 4200, 5000, 10, 119.25, 133.23),
        (0, 0, 2, 7, 7, 300, 900, 1, 23.81, 23.81),
        (0, 0, 2, 1024, 2048, 4200, 5000, 1, 219.89, 219.89),
        (0, 0, 2, 256, 511, 300, 900, 3, 61.17, 61.52),
        (0, 0, 2, 512, 1023, 300, 900, 8, 165.17, 196.79),
        (0, 0, 2, 512, 1023, 4200, 5000, 1, 136.68, 136.68),
        (0, 0, 2, 64, 255, 300, 900, 1, 46.15, 46.15),
        (0, 0, 3, 7, 7, 4200, 5000, 2, 26.69, 29.27),
        (0, 0, 3, 1024, 2048, 300, 900, 1, 235.55, 235.55),
        (0, 0, 3, 1024, 2048, 4200, 5000, 9, 324.5, 344.31),
        (0, 0, 3, 256, 511, 300, 900, 1, 71.95, 71.95),
        (0, 0, 3, 512, 1023, 300, 900, 4, 188.27, 208.65),
        (0, 0, 3, 512, 1023, 4200, 5000, 2, 135.78, 139.43),
        (0, 0, 5, 1024, 2048, 300, 900, 4, 391.56, 402.81),
        (0, 0, 5, 1024, 2048, 4200, 5000, 1, 342.61, 342.61),
        (0, 0, 5, 512, 1023, 300, 900, 1, 191.31, 191.31),
        (1, 1, 1, 7, 7, 300, 900, 1, 19.85, 19.85),
        (1, 1, 1, 7, 7, 4200, 5000, 8, 20.62, 30.22),
        (1, 1, 1, 256, 511, 4200, 5000, 4, 116.37, 136.66),
        (1, 1, 2, 7, 7, 4200, 5000, 4, 23.23, 25.32),
        (1, 1, 2, 512, 1023, 300, 900, 1, 140.16, 140.16),
        (1, 1, 2, 512, 1023, 4200, 5000, 3, 215.68, 220.24),
        (1, 1, 3, 7, 7, 4200, 5000, 2, 31.27, 32.42),
        (1, 1, 3, 1024, 2048, 4200, 5000, 3, 343.26, 415.2),
        (1, 1, 3, 256, 511, 300, 900, 1, 67.38, 67.38),
        (1, 1, 3, 512, 1023, 4200, 5000, 2, 138.72, 143.42),
        (1, 1, 5, 1024, 2048, 300, 900, 1, 377.7, 377.7),
        (1, 1, 5, 1024, 2048, 4200, 5000, 1, 340.17, 340.17),
        (2, 4, 1, 7, 7, 4200, 5000, 13, 24.14, 33.52),
        (2, 4, 1, 256, 511, 4200, 5000, 16, 114.74, 134.07),
        (2, 4, 2, 7, 7, 300, 900, 4, 31.78, 37.95),
        (2, 4, 2, 7, 7, 4200, 5000, 2, 28.18, 30.57),
        (2, 4, 2, 256, 511, 300, 900, 2, 80.04, 86.44),
        (2, 4, 2, 512, 1023, 4200, 5000, 21, 210.32, 220.14),
        (2, 4, 2, 64, 255, 4200, 5000, 1, 37.02, 37.02),
        (2, 4, 3, 7, 7, 4200, 5000, 3, 42.63, 44.6),
        (2, 4, 3, 1024, 2048, 4200, 5000, 11, 325.34, 386.17),
        (2, 4, 3, 512, 1023, 4200, 5000, 3, 147.23, 231.39),
        (2, 4, 5, 1024, 2048, 300, 900, 2, 432.91, 442.15),
        (2, 4, 5, 64, 255, 300, 900, 1, 64.38, 64.38),
        (5, 8, 1, 7, 7, 4200, 5000, 2, 39.11, 39.28),
        (5, 8, 1, 256, 511, 4200, 5000, 2, 130.58, 133.22),
        (9, 16, 1, 256, 511, 300, 900, 1, 117.78, 117.78),
        (9, 16, 5, 7, 7, 300, 900, 1, 60.86, 60.86),
    ];

    fn xorshift(state: &mut u64) -> f64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    fn gaussian(state: &mut u64) -> f64 {
        (0..12).map(|_| xorshift(state)).sum::<f64>() - 6.0
    }

    fn decode_step(rows: usize, ctx_k: f64) -> StepFeatures {
        StepFeatures {
            n_decode: rows,
            n_prefill_prompts: 0,
            prefill_tokens: 0,
            avg_ctx_k: ctx_k,
            extra_ubatches: 0,
        }
    }

    fn gb10_estimator() -> StepTimeEstimator {
        let profile = CalibrationProfile {
            version: CalibrationProfile::FORMAT_VERSION,
            device_id: "gb10".into(),
            model_sha256: "00fe7986abcdef123456".into(),
            kv_type: "q8_0".into(),
            theta: GB10_QWEN35_4B_THETA,
            ckpt_cost_ms: 0.65,
        };
        StepTimeEstimator::from_calibration(DeviceLane::Gpu, &profile)
    }

    /// The step stream of the original break: 1-4 decode rows, one 2048-token prefill step and
    /// one 7-token hybrid step in every 50; truth 15 + 0.9 D ms, noise +-0.3 ms.
    fn coordinator_stream_step(i: usize, state: &mut u64) -> (StepFeatures, f64) {
        let noise = (xorshift(state) - 0.5) * 0.6;
        match i % 50 {
            0 => (
                StepFeatures {
                    n_decode: 0,
                    n_prefill_prompts: 4,
                    prefill_tokens: 2048,
                    avg_ctx_k: 0.0,
                    extra_ubatches: 0,
                },
                13.6 + 0.17 * 2048.0 + 12.0 + noise,
            ),
            1 => (
                StepFeatures {
                    n_decode: 3,
                    n_prefill_prompts: 1,
                    prefill_tokens: 7,
                    avg_ctx_k: 0.6,
                    extra_ubatches: 0,
                },
                25.0 + noise,
            ),
            k => (
                decode_step(1 + k % 4, 0.6 + (k % 3) as f64),
                15.0 + 0.9 * (1 + k % 4) as f64 + noise,
            ),
        }
    }

    /// Steps drawn from measured groups: group by count, rows and tokens uniform in the bucket,
    /// wall time p50 + N(0, (p95 - p50) / 1.645).
    fn measured_stream_step(
        groups: &[(usize, usize, usize, usize, usize, usize, usize, u32, f64, f64)],
        state: &mut u64,
    ) -> (StepFeatures, f64) {
        let total: f64 = groups.iter().map(|g| f64::from(g.7)).sum();
        let mut pick = xorshift(state) * total;
        let g = groups
            .iter()
            .find(|g| {
                pick -= f64::from(g.7);
                pick < 0.0
            })
            .unwrap_or(&groups[groups.len() - 1]);
        let span = |lo: usize, hi: usize, state: &mut u64| lo + (xorshift(state) * (hi - lo + 1) as f64) as usize;
        let rows = if g.1 == 0 { 0 } else { span(g.0, g.1, state) };
        let tokens = if g.3 == g.4 { g.3 } else { span(g.3, g.4, state) };
        let ctx_k = (g.5 as f64 + xorshift(state) * (g.6 - g.5) as f64) / 1000.0;
        let wall = (g.8 + gaussian(state) * (g.9 - g.8) / 1.645).max(0.5 * g.8);
        (
            StepFeatures {
                n_decode: rows,
                n_prefill_prompts: g.2,
                prefill_tokens: tokens,
                avg_ctx_k: ctx_k,
                extra_ubatches: 0,
            },
            wall,
        )
    }

    fn one_step_rmse(
        est: &mut StepTimeEstimator,
        steps: usize,
        mut next: impl FnMut(usize) -> (StepFeatures, f64),
    ) -> f64 {
        let tail = steps - 5_000;
        let mut squares = 0.0;
        for i in 0..steps {
            let (f, ms) = next(i);
            if i >= tail {
                squares += (ms - est.predict_ms(f)).powi(2);
            }
            est.observe(f, ms);
        }
        (squares / 5_000.0).sqrt()
    }

    #[test]
    fn needs_mix_exploration_clears_on_mixed_data_and_returns_when_it_goes_stale() {
        let truth = GB10_QWEN35_4B_THETA;
        let eval = |f: StepFeatures| synthetic_eval(truth, f);
        let probes = startup_calibration_probes();
        let mut measured = [0.0; 7];
        for (i, p) in probes.iter().enumerate() {
            measured[i] = eval(p.features);
        }
        let mut est = StepTimeEstimator::from_probes(DeviceLane::Gpu, measured, Some(0.65));
        // one measurement per probe leaves c_mixD uncertain (measured spread: sd 2 ms per row)
        assert!(est.needs_mix_exploration());
        for i in 1..=100usize {
            let f = match i % 10 {
                9 => StepFeatures {
                    n_decode: 0,
                    n_prefill_prompts: 1 + i % 2,
                    prefill_tokens: 64 + 40 * (i % 4),
                    avg_ctx_k: 0.0,
                    extra_ubatches: 0,
                },
                0 | 5 => StepFeatures {
                    n_decode: 1 + i % 4,
                    n_prefill_prompts: 1,
                    prefill_tokens: 16 + 8 * (i % 5),
                    avg_ctx_k: 0.6,
                    extra_ubatches: 0,
                },
                _ => decode_step(1 + i % 4, 0.6),
            };
            est.observe(f, eval(f));
        }
        assert!(!est.needs_mix_exploration());
        for _ in 0..3_000 {
            est.observe(decode_step(3, 0.6), eval(decode_step(3, 0.6)));
        }
        assert!(est.needs_mix_exploration());
    }

    #[test]
    fn coordinator_stream_stays_stable_past_the_old_break_at_5064_steps() {
        let mut est = gb10_estimator();
        let mut state = 88172645463325252u64;
        let rmse = one_step_rmse(&mut est, 40_000, |i| coordinator_stream_step(i + 1, &mut state));
        assert!(est.coefficients().iter().all(|c| c.is_finite()));
        assert!(rmse < 0.5, "one-step rmse {rmse} ms");
        let pred = est.predict_ms(decode_step(4, 0.6));
        assert!((pred - 18.6).abs() < 0.5, "4 rows predicted {pred} ms, truth 18.6");
    }

    #[test]
    fn measured_four_lane_mix_stays_stable_job_334myyvstdzcpjn() {
        let mut est = gb10_estimator();
        let mut state = 0x9E3779B97F4A7C15u64;
        let rmse = one_step_rmse(&mut est, 40_000, |_| {
            measured_stream_step(GROUPS_4_LANE, &mut state)
        });
        assert!(est.coefficients().iter().all(|c| c.is_finite()));
        assert!(rmse < 12.0, "one-step rmse {rmse} ms");
        let pred = est.predict_ms(decode_step(4, 0.6));
        assert!((pred - 16.59).abs() < 1.5, "dec 2-4 <1k: predicted {pred} ms, measured 16.59");
    }

    #[test]
    fn measured_sixteen_lane_mix_stays_stable_job_334myyvstdzcpjn() {
        let mut est = StepTimeEstimator::new_uncalibrated(DeviceLane::Gpu);
        let mut state = 0xD1B54A32D192ED03u64;
        let rmse = one_step_rmse(&mut est, 40_000, |_| {
            measured_stream_step(GROUPS_16_LANE, &mut state)
        });
        assert!(est.coefficients().iter().all(|c| c.is_finite()));
        assert!(rmse < 14.0, "one-step rmse {rmse} ms");
        let pred = est.predict_ms(decode_step(16, 0.6));
        assert!((pred - 26.83).abs() < 3.0, "dec 9-16 <1k: predicted {pred} ms, measured 26.83");
    }

    #[test]
    fn constant_row_count_keeps_other_directions_for_any_noise() {
        // 4 rows only, 6,000 steps: the old estimator ended with c_dec between -2.4 and +4.3
        // and a 16-row step predicted between 1 and 83 ms (measured 26.83 ms).
        for seed in 1..=8u64 {
            let mut est = gb10_estimator();
            let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
            for _ in 0..6_000 {
                est.observe(decode_step(4, 0.6), 16.6 + (xorshift(&mut state) - 0.5) * 0.6);
            }
            let c = est.coefficients();
            assert!((c[1] - 0.81).abs() < 0.25, "seed {seed}: c_dec {}", c[1]);
            let pred = est.predict_ms(decode_step(16, 0.6));
            assert!((pred - 26.83).abs() < 3.0, "seed {seed}: 16 rows predicted {pred} ms");
        }
    }

    #[test]
    fn estimator_keeps_learning_after_a_long_run() {
        let mut est = gb10_estimator();
        let mut state = 5u64;
        for i in 0..100_000 {
            let (f, ms) = coordinator_stream_step(i + 1, &mut state);
            est.observe(f, ms);
        }
        // decode rows become 0.6 ms dearer (thermal throttling): 4 rows 18.6 -> 21.0 ms
        let mut steps_to_track = None;
        for i in 0..2_000 {
            let (f, ms) = coordinator_stream_step(i + 100_001, &mut state);
            est.observe(f, ms + 0.6 * f.n_decode as f64);
            if steps_to_track.is_none() && (est.predict_ms(decode_step(4, 0.6)) - 21.0).abs() < 0.3 {
                steps_to_track = Some(i);
            }
        }
        assert!(steps_to_track.is_some_and(|n| n < 1_000), "tracked after {steps_to_track:?} steps");
    }

    #[test]
    fn gb10_priors_match_measured_decode_groups_job_334myyvstdzcpjn() {
        let est = gb10_estimator();
        // (rows, context in thousands of tokens, measured wall p50 ms); tolerance 1.5 ms
        let cells = [
            (3, 0.6, 16.59),  // dec 2-4 <1k
            (3, 2.0, 17.09),  // dec 2-4 1k-4k
            (3, 4.7, 17.51),  // dec 2-4 >4k
            (6, 4.7, 21.05),  // dec 5-8 >4k
            (16, 0.6, 26.83), // dec 9-16 <1k (the group is 16 rows in 413 of 419 steps)
            (1, 4.7, 15.64),  // dec 1 >4k
        ];
        for (rows, ctx_k, measured) in cells {
            let pred = est.predict_ms(decode_step(rows, ctx_k));
            assert!((pred - measured).abs() < 1.5, "{rows} rows at {ctx_k}k: {pred} vs {measured} ms");
        }
    }

    #[test]
    fn cold_prior_never_mixes_before_exploring() {
        let est = StepTimeEstimator::new_uncalibrated(DeviceLane::Gpu);
        let f = |rows: usize| StepFeatures {
            n_decode: rows,
            n_prefill_prompts: 1,
            prefill_tokens: 16,
            avg_ctx_k: 0.5,
            extra_ubatches: 0,
        };
        for rows in 1..=16 {
            let hybrid = est.predict_ms(f(rows));
            let split = est.predict_ms(decode_step(rows, 0.5))
                + est.predict_ms(StepFeatures { n_decode: 0, ..f(rows) });
            assert!(hybrid >= split, "{rows} rows: cold prior says mixing saves {} ms", split - hybrid);
        }
    }

    #[test]
    fn cache_file_is_written_whole_and_rejects_non_finite_values() {
        let est = StepTimeEstimator::new_uncalibrated(DeviceLane::Gpu);
        let prof = est.to_calibration("gpu-0", "00fe7986abcdef123456", "q8_0");
        let dir = std::env::temp_dir().join(format!("elastic_wave_calib_{}", std::process::id()));
        let path = CalibrationProfile::cache_path(&dir, "gpu-0", "00fe7986abcdef123456", "q8_0");
        prof.save_to_file(&path).expect("save");
        assert_eq!(CalibrationProfile::load_from_file(&path).expect("load"), prof);
        let leftovers = fs::read_dir(&dir).expect("dir").count();
        assert_eq!(leftovers, 1, "a temporary file was left behind");
        let _ = fs::remove_dir_all(&dir);

        let poisoned = prof.to_cache_string().replace("theta=10.000000", "theta=NaN");
        assert!(CalibrationProfile::from_cache_string(&poisoned).is_err());
        let infinite = prof.to_cache_string().replace("ckpt_cost_ms=1.000000", "ckpt_cost_ms=inf");
        assert!(CalibrationProfile::from_cache_string(&infinite).is_err());
    }
}
