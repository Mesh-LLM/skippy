//! His [`StepTimeEstimator`] ([`super::elastic_wave`]) as a [`StepCostModel`],
//! with where its coefficients came from, a typed startup calibration and
//! the on-disk cache of what the probes measured.
//!
//! Coefficients are plain data ([`CostCoefficients`]) that can be read at any
//! time and replaced from outside; the server is not assumed to be their only
//! writer, so every telemetry report carries their [`CostOrigin`].

use super::cost::{StepCostModel, StepShape, Ubatch};
use super::elastic_wave::{
    CalibrationProbe, CalibrationProfile, DeviceLane, StepFeatures, StepTimeEstimator,
    startup_calibration_probes,
};
use std::ffi::OsString;
use std::fs;
use std::io::{self, Write as _};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Where the current coefficients came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CostOrigin {
    /// His cold start; nothing measured yet.
    Cold,
    /// The startup probes ran on this build and model.
    Probes,
    /// The disk cache, written by an earlier run of the same build.
    Cache,
    /// Handed in at run time by something outside the cost model.
    Provided,
}

impl CostOrigin {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cold => "cold",
            Self::Probes => "probes",
            Self::Cache => "cache",
            Self::Provided => "provided",
        }
    }

    const fn code(self) -> f64 {
        match self {
            Self::Cold => 0.0,
            Self::Probes => 1.0,
            Self::Cache => 2.0,
            Self::Provided => 3.0,
        }
    }
}

/// His eight coefficients and the checkpoint cost, in milliseconds, as data:
/// `[c0, c_dec, c_kv, c_pf, c_prompt, c_mix0, c_mixD, c_ubatch]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CostCoefficients {
    theta: [f64; 8],
    ckpt_cost_ms: f64,
}

impl CostCoefficients {
    /// Refuses a vector with a value that is not finite, or a negative
    /// checkpoint cost.
    pub fn new(theta: [f64; 8], ckpt_cost_ms: f64) -> Option<Self> {
        (theta.iter().all(|value| value.is_finite())
            && ckpt_cost_ms.is_finite()
            && ckpt_cost_ms >= 0.0)
            .then_some(Self {
                theta,
                ckpt_cost_ms,
            })
    }

    pub const fn theta(&self) -> [f64; 8] {
        self.theta
    }

    pub const fn ckpt_cost_ms(&self) -> f64 {
        self.ckpt_cost_ms
    }

    fn profile(self) -> CalibrationProfile {
        CalibrationProfile {
            version: CalibrationProfile::FORMAT_VERSION,
            device_id: String::new(),
            model_sha256: String::new(),
            kv_type: String::new(),
            theta: self.theta,
            ckpt_cost_ms: self.ckpt_cost_ms,
        }
    }
}

pub struct ElasticWaveCost {
    estimator: StepTimeEstimator,
    ubatch: Ubatch,
    origin: CostOrigin,
    observed: u64,
    provided: u64,
}

impl ElasticWaveCost {
    pub fn cold(ubatch: Ubatch) -> Self {
        Self::with(
            StepTimeEstimator::new_uncalibrated(DeviceLane::Gpu),
            ubatch,
            CostOrigin::Cold,
        )
    }

    pub fn from_probes(ubatch: Ubatch, measured_ms: [f64; 7], ckpt_ms: Option<f64>) -> Self {
        Self::with(
            StepTimeEstimator::from_probes(DeviceLane::Gpu, measured_ms, ckpt_ms),
            ubatch,
            CostOrigin::Probes,
        )
    }

    pub fn from_cache(ubatch: Ubatch, profile: &CalibrationProfile) -> Self {
        Self::with(
            StepTimeEstimator::from_calibration(DeviceLane::Gpu, profile),
            ubatch,
            CostOrigin::Cache,
        )
    }

    fn with(estimator: StepTimeEstimator, ubatch: Ubatch, origin: CostOrigin) -> Self {
        Self {
            estimator,
            ubatch,
            origin,
            observed: 0,
            provided: 0,
        }
    }

    pub fn origin(&self) -> CostOrigin {
        self.origin
    }

    pub fn coefficients(&self) -> CostCoefficients {
        CostCoefficients {
            theta: self.estimator.coefficients(),
            ckpt_cost_ms: self.estimator.ckpt_cost_ms,
        }
    }

    /// Replace the coefficients with ones from outside. Its learning state
    /// restarts at the moderate confidence a cached profile gets, so live
    /// steps still correct what was provided.
    pub fn provide(&mut self, coefficients: CostCoefficients) {
        self.estimator =
            StepTimeEstimator::from_calibration(DeviceLane::Gpu, &coefficients.profile());
        self.origin = CostOrigin::Provided;
        self.provided += 1;
    }

    /// The learned coefficients as a profile under `key`, for the cache.
    pub fn profile(&self, key: &CostKey) -> CalibrationProfile {
        self.estimator
            .to_calibration(&key.device_id, &key.model_sha256, &key.kv_type)
    }

    pub fn observe_checkpoint(&mut self, took: Duration) {
        self.estimator.observe_ckpt_ms(took.as_secs_f64() * 1_000.0);
    }

    /// The deepest context stands for his mean decode context: the shape
    /// carries no mean.
    fn features(&self, shape: &StepShape) -> StepFeatures {
        StepFeatures {
            n_decode: shape.decode_rows,
            n_prefill_prompts: shape.prompts,
            prefill_tokens: shape.prompt_tokens,
            avg_ctx_k: shape.deepest_context as f64 / 1_000.0,
            extra_ubatches: self.ubatch.count(shape.prompt_tokens).saturating_sub(1),
        }
    }

    pub fn telemetry(&self) -> Vec<(&'static str, f64)> {
        let [c0, c_dec, c_kv, c_pf, c_prompt, c_mix0, c_mix_d, c_ubatch] =
            self.estimator.coefficients();
        vec![
            ("cost_origin", self.origin.code()),
            ("cost_observed", self.observed as f64),
            ("cost_provided", self.provided as f64),
            ("cost_ckpt_ms", self.estimator.ckpt_cost_ms),
            ("cost_c0", c0),
            ("cost_c_dec", c_dec),
            ("cost_c_kv", c_kv),
            ("cost_c_pf", c_pf),
            ("cost_c_prompt", c_prompt),
            ("cost_c_mix0", c_mix0),
            ("cost_c_mix_d", c_mix_d),
            ("cost_c_ubatch", c_ubatch),
            (
                "cost_needs_mix_exploration",
                f64::from(u8::from(self.estimator.needs_mix_exploration())),
            ),
        ]
    }
}

impl StepCostModel for ElasticWaveCost {
    fn predict(&self, shape: &StepShape) -> Duration {
        Duration::from_secs_f64(self.estimator.predict_ms(self.features(shape)) / 1_000.0)
    }

    fn observe(&mut self, shape: &StepShape, actual: Duration) {
        self.estimator
            .observe(self.features(shape), actual.as_secs_f64() * 1_000.0);
        self.observed += 1;
    }
}

/// What a cached profile is valid for. A new build changes every cost, so
/// the build is part of the key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CostKey {
    pub device_id: String,
    pub model_sha256: String,
    pub kv_type: String,
    pub build: BuildId,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildId(String);

impl BuildId {
    pub fn new(id: impl Into<String>) -> Option<Self> {
        let id = id.into();
        (!id.trim().is_empty() && !id.contains(['\n', '\r'])).then_some(Self(id))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MissReason {
    Absent,
    Unreadable,
    Corrupt,
    KeyMismatch,
}

#[derive(Clone, Debug, PartialEq)]
pub enum CacheLoad {
    Hit(CalibrationProfile),
    Miss(MissReason),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CostCache {
    dir: PathBuf,
}

const BUILD_LINE: &str = "build=";
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

impl CostCache {
    pub fn new(dir: PathBuf) -> Self {
        Self { dir }
    }

    /// The project's data-directory convention: `SKIPPY_DATA_DIR`, else the
    /// platform's local data directory under `skippy`, else `~/.skippy`,
    /// each with a `step-cost` directory below (as the analytics state does).
    pub fn default_dir(
        skippy_data_dir: Option<OsString>,
        local_data_dir: Option<PathBuf>,
        home_dir: Option<PathBuf>,
    ) -> Option<PathBuf> {
        skippy_data_dir
            .filter(|dir| !dir.is_empty())
            .map(|dir| PathBuf::from(dir).join("step-cost"))
            .or_else(|| local_data_dir.map(|dir| dir.join("skippy").join("step-cost")))
            .or_else(|| home_dir.map(|dir| dir.join(".skippy").join("step-cost")))
    }

    pub fn path(&self, key: &CostKey) -> PathBuf {
        let clean = |text: &str, limit: usize| -> String {
            text.chars()
                .take(limit)
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect()
        };
        self.dir.join(format!(
            "{}_{}_{}_{}.calib",
            clean(&key.device_id, 40),
            clean(&key.model_sha256, 16),
            clean(&key.kv_type, 16),
            clean(key.build.as_str(), 40),
        ))
    }

    /// A file that is absent, unreadable, corrupt, or written for another
    /// key is a miss, never an error.
    pub fn load(&self, key: &CostKey) -> CacheLoad {
        let raw = match fs::read_to_string(self.path(key)) {
            Ok(raw) => raw,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return CacheLoad::Miss(MissReason::Absent);
            }
            Err(_) => return CacheLoad::Miss(MissReason::Unreadable),
        };
        let Ok(profile) = CalibrationProfile::from_cache_string(&raw) else {
            return CacheLoad::Miss(MissReason::Corrupt);
        };
        if CostCoefficients::new(profile.theta, profile.ckpt_cost_ms).is_none() {
            return CacheLoad::Miss(MissReason::Corrupt);
        }
        let build = raw
            .lines()
            .find_map(|line| line.trim().strip_prefix(BUILD_LINE));
        let same = profile.device_id == key.device_id
            && profile.model_sha256 == key.model_sha256
            && profile.kv_type == key.kv_type
            && build == Some(key.build.as_str());
        if same {
            CacheLoad::Hit(profile)
        } else {
            CacheLoad::Miss(MissReason::KeyMismatch)
        }
    }

    /// Writes to a temporary file in the same directory, then renames it
    /// over the target, so a reader sees the old file or the new one.
    pub fn store(&self, key: &CostKey, profile: &CalibrationProfile) -> io::Result<()> {
        fs::create_dir_all(&self.dir)?;
        let target = self.path(key);
        let temp = self.dir.join(format!(
            ".{}.{}.{}.tmp",
            target
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("cost"),
            std::process::id(),
            TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed),
        ));
        let write = |temp: &Path| -> io::Result<()> {
            let mut file = fs::File::create(temp)?;
            file.write_all(profile.to_cache_string().as_bytes())?;
            writeln!(file, "{BUILD_LINE}{}", key.build.as_str())?;
            file.sync_all()?;
            fs::rename(temp, &target)
        };
        write(&temp).inspect_err(|_| {
            let _ = fs::remove_file(&temp);
        })
    }
}

/// How many times each startup probe runs, and which runs count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbePlan {
    /// Runs of each probe that are thrown away first.
    pub warmup: usize,
    /// Runs that are timed; the median of them is the probe's measurement.
    pub repeats: NonZeroUsize,
}

impl Default for ProbePlan {
    /// Provisional: one warm-up and the median of five, until the
    /// measurement study fixes them.
    fn default() -> Self {
        Self {
            warmup: 1,
            repeats: NonZeroUsize::new(5).unwrap_or(NonZeroUsize::MIN),
        }
    }
}

/// Whether the startup probes run, and whether their result is cached. The
/// probes run dummy forward passes and the cache writes a file, so `Off` is
/// the default.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum CostCalibration {
    #[default]
    Off,
    Probes(ProbePlan),
    ProbesCached {
        plan: ProbePlan,
        cache: CostCache,
        key: CostKey,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheOutcome {
    NotUsed,
    Hit,
    Miss(MissReason),
    /// The probes ran and the profile was written.
    Stored,
    /// The probes ran and writing the profile failed.
    NotStored,
}

pub struct Calibrated {
    pub cost: ElasticWaveCost,
    pub cache: CacheOutcome,
}

impl CostCalibration {
    /// Builds the cost model. `run` times one probe as a dummy forward pass
    /// on the loaded model and must leave the KV and recurrent slots as it
    /// found them; it returns `None` when the pass cannot run, which leaves
    /// the cost model cold.
    pub fn calibrate<F>(&self, ubatch: Ubatch, mut run: F) -> Calibrated
    where
        F: FnMut(&CalibrationProbe) -> Option<Duration>,
    {
        let cold = |cache| Calibrated {
            cost: ElasticWaveCost::cold(ubatch),
            cache,
        };
        match self {
            Self::Off => cold(CacheOutcome::NotUsed),
            Self::Probes(plan) => match measure(*plan, &mut run) {
                Some(measured) => Calibrated {
                    cost: ElasticWaveCost::from_probes(ubatch, measured, None),
                    cache: CacheOutcome::NotUsed,
                },
                None => cold(CacheOutcome::NotUsed),
            },
            Self::ProbesCached { plan, cache, key } => match cache.load(key) {
                CacheLoad::Hit(profile) => Calibrated {
                    cost: ElasticWaveCost::from_cache(ubatch, &profile),
                    cache: CacheOutcome::Hit,
                },
                CacheLoad::Miss(reason) => match measure(*plan, &mut run) {
                    Some(measured) => {
                        let cost = ElasticWaveCost::from_probes(ubatch, measured, None);
                        let stored = cache.store(key, &cost.profile(key)).is_ok();
                        Calibrated {
                            cost,
                            cache: if stored {
                                CacheOutcome::Stored
                            } else {
                                CacheOutcome::NotStored
                            },
                        }
                    }
                    None => cold(CacheOutcome::Miss(reason)),
                },
            },
        }
    }
}

fn measure<F>(plan: ProbePlan, run: &mut F) -> Option<[f64; 7]>
where
    F: FnMut(&CalibrationProbe) -> Option<Duration>,
{
    let probes = startup_calibration_probes();
    let medians: Vec<f64> = probes
        .iter()
        .map(|probe| {
            (0..plan.warmup).try_for_each(|_| run(probe).map(drop))?;
            let mut times: Vec<f64> = (0..plan.repeats.get())
                .map(|_| run(probe).map(|took| took.as_secs_f64() * 1_000.0))
                .collect::<Option<_>>()?;
            times.sort_by(f64::total_cmp);
            let median = times[times.len() / 2];
            (median.is_finite() && median > 0.0).then_some(median)
        })
        .collect::<Option<_>>()?;
    medians.try_into().ok()
}

#[cfg(test)]
mod tests;
