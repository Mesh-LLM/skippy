//! His [`StepTimeEstimator`] ([`super::elastic_wave`]) as a [`StepCostModel`],
//! with where its coefficients came from, a typed startup calibration and
//! the on-disk cache of what the probes measured.
//!
//! Coefficients are plain data ([`CostCoefficients`]) that can be read at any
//! time and replaced from outside; the server is not assumed to be their only
//! writer, so every telemetry report carries their [`CostOrigin`].

use super::cost::{StepCostModel, StepCostTerms, StepShape, Ubatch};
use super::elastic_wave::{
    CalibrationProbe, CalibrationProfile, DeviceLane, StepFeatures, StepTimeEstimator,
    startup_calibration_probes,
};
use super::sources::HostSample;
use super::view::Share;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Write as _};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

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

/// Tokens per seam depth unit over tokens per unit of his context feature.
const CONTEXT_UNIT_RATIO: f64 = 4_096.0 / 1_000.0;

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

    /// His coefficients as the seam's terms. Its depth term is per row per
    /// 1,000 tokens of context and the seam's per 4,096; the two terms of
    /// the seam's that depend on prompt tokens and depth or mixing have no
    /// counterpart in his model and are zero. His `c_ubatch` counts
    /// microbatches beyond the first and the seam's counts all of them, so
    /// the two differ by one `per_ubatch` on a step with prompt tokens.
    pub fn terms(&self) -> StepCostTerms {
        let [c0, c_dec, c_kv, c_pf, c_prompt, c_mix0, c_mix_d, c_ubatch] = self.theta;
        StepCostTerms {
            fixed: c0,
            per_decode_row: c_dec,
            per_prompt_token: c_pf,
            per_prompt: c_prompt,
            mixed: c_mix0,
            mixed_per_decode_row: c_mix_d,
            mixed_per_prompt_token: 0.0,
            depth_per_decode_row: c_kv * CONTEXT_UNIT_RATIO,
            depth_per_prompt_token: 0.0,
            per_ubatch: c_ubatch,
        }
    }

    /// The inverse of [`CostCoefficients::terms`]; the two terms he has no
    /// counterpart for are dropped.
    pub fn from_terms(terms: &StepCostTerms, ckpt_cost_ms: f64) -> Option<Self> {
        Self::new(
            [
                terms.fixed,
                terms.per_decode_row,
                terms.depth_per_decode_row / CONTEXT_UNIT_RATIO,
                terms.per_prompt_token,
                terms.per_prompt,
                terms.mixed,
                terms.mixed_per_decode_row,
                terms.per_ubatch,
            ],
            ckpt_cost_ms,
        )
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
    rejected: u64,
    check: Option<CacheCheck>,
    host: HostSample,
}

/// A cached profile on trial: the first decode-only steps it prices, with
/// the coefficients as loaded and not as steps have refitted them since.
struct CacheCheck {
    loaded: StepTimeEstimator,
    errors_ms: Vec<f64>,
    actual_ms: Vec<f64>,
}

impl CacheCheck {
    const STEPS: usize = 32;

    fn new(loaded: StepTimeEstimator) -> Self {
        Self {
            loaded,
            errors_ms: Vec::new(),
            actual_ms: Vec::new(),
        }
    }
    const FLOOR_MS: f64 = 2.0;
    const SHARE: f64 = 0.15;

    fn median(values: &mut [f64]) -> f64 {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    }

    /// `Some(trusted)` once the trial is over.
    fn record(&mut self, error_ms: f64, actual_ms: f64) -> Option<bool> {
        self.errors_ms.push(error_ms);
        self.actual_ms.push(actual_ms);
        (self.errors_ms.len() == Self::STEPS).then(|| {
            let error = Self::median(&mut self.errors_ms);
            let actual = Self::median(&mut self.actual_ms);
            error <= Self::FLOOR_MS.max(Self::SHARE * actual)
        })
    }
}

impl ElasticWaveCost {
    pub fn cold(ubatch: Ubatch) -> Self {
        Self::with(
            StepTimeEstimator::new_uncalibrated(DeviceLane::Gpu),
            ubatch,
            CostOrigin::Cold,
        )
    }

    /// The probes fix `c0`, `c_dec`, `c_prompt` and `c_pf`. One pass of them
    /// cannot fix the two mixing terms, so those start from the cold prior
    /// (`c_mix0` = the measured `c0`) and exploration measures them: the two
    /// hybrid probe times are replaced by what that prior predicts, which
    /// makes his `from_probes` return the prior for them.
    pub fn from_probes(ubatch: Ubatch, measured_ms: [f64; 7], ckpt_ms: Option<f64>) -> Self {
        let first = StepTimeEstimator::from_probes(DeviceLane::Gpu, measured_ms, ckpt_ms);
        let [c0, c_dec, _, c_pf, c_prompt, ..] = first.coefficients();
        let cold_mix_d = StepTimeEstimator::new_uncalibrated(DeviceLane::Gpu).coefficients()[6];
        let hybrid =
            |rows: f64| c0 + c_dec * rows + c_pf * 64.0 + c_prompt + c0 + cold_mix_d * rows;
        let mut measured = measured_ms;
        measured[5] = hybrid(1.0);
        measured[6] = hybrid(4.0);
        Self::with(
            StepTimeEstimator::from_probes(DeviceLane::Gpu, measured, ckpt_ms),
            ubatch,
            CostOrigin::Probes,
        )
    }

    /// A cached profile is on trial for its first decode-only steps and is
    /// dropped for the cold start when it prices them badly.
    pub fn from_cache(ubatch: Ubatch, profile: &CalibrationProfile) -> Self {
        let estimator = StepTimeEstimator::from_calibration(DeviceLane::Gpu, profile);
        let mut cost = Self::with(estimator.clone(), ubatch, CostOrigin::Cache);
        cost.check = Some(CacheCheck::new(estimator));
        cost
    }

    fn with(estimator: StepTimeEstimator, ubatch: Ubatch, origin: CostOrigin) -> Self {
        Self {
            estimator,
            ubatch,
            origin,
            observed: 0,
            provided: 0,
            rejected: 0,
            check: None,
            host: HostSample::default(),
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

    /// Replace the coefficients with ones from outside. They become a new
    /// prior of moderate weight (variance 2.0 per coefficient, 10.0 for the
    /// depth term, as for a cached profile) and what was learned before is
    /// dropped; learning goes on from there, so live steps still correct
    /// what was provided.
    pub fn provide(&mut self, coefficients: CostCoefficients) {
        self.estimator =
            StepTimeEstimator::from_calibration(DeviceLane::Gpu, &coefficients.profile());
        self.origin = CostOrigin::Provided;
        self.check = None;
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
        let mut entries = vec![
            ("cost_origin", self.origin.code()),
            ("cost_observed", self.observed as f64),
            ("cost_provided", self.provided as f64),
            ("cost_cache_rejected", self.rejected as f64),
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
        ];
        let host = [
            (
                "cost_host_memory_pressure",
                self.host.memory_pressure.map(Share::get),
            ),
            (
                "cost_host_device_temperature_c",
                self.host.device_temperature_c.map(f64::from),
            ),
            (
                "cost_host_device_clock_share",
                self.host.device_clock_share.map(Share::get),
            ),
        ];
        entries.extend(
            host.into_iter()
                .filter_map(|(name, value)| Some((name, value?))),
        );
        entries
    }
}

impl StepCostModel for ElasticWaveCost {
    fn predict(&self, shape: &StepShape) -> Duration {
        Duration::from_secs_f64(self.estimator.predict_ms(self.features(shape)) / 1_000.0)
    }

    fn observe(&mut self, shape: &StepShape, actual: Duration) {
        let actual_ms = actual.as_secs_f64() * 1_000.0;
        if shape.decode_rows > 0 && shape.prompts == 0 {
            let features = self.features(shape);
            let verdict = self.check.as_mut().and_then(|check| {
                let error_ms = (check.loaded.predict_ms(features) - actual_ms).abs();
                check.record(error_ms, actual_ms)
            });
            if let Some(trusted) = verdict {
                self.check = None;
                if !trusted {
                    self.estimator = StepTimeEstimator::new_uncalibrated(DeviceLane::Gpu);
                    self.origin = CostOrigin::Cold;
                    self.rejected += 1;
                }
            }
        }
        self.estimator.observe(self.features(shape), actual_ms);
        self.observed += 1;
    }

    fn terms(&self) -> Option<StepCostTerms> {
        Some(self.coefficients().terms())
    }

    fn set_terms(&mut self, terms: StepCostTerms) {
        if let Some(coefficients) =
            CostCoefficients::from_terms(&terms, self.estimator.ckpt_cost_ms)
        {
            self.provide(coefficients);
        }
    }

    fn note_host(&mut self, host: &HostSample) {
        self.host = *host;
    }
}

/// One non-empty line of text that names something: a build, a driver.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Label(String);

pub type BuildId = Label;

impl Label {
    pub fn new(text: impl Into<String>) -> Option<Self> {
        let text = text.into();
        (!text.trim().is_empty() && !text.contains(['\n', '\r'])).then_some(Self(text))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// What a cached profile is valid for: everything that changes what a step
/// costs. A field the server cannot supply is `None` and then stands for
/// every value of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CostKey {
    pub device_id: String,
    /// Driver or firmware version and power mode.
    pub device_state: Option<Label>,
    /// The whole model sha; the file name carries only its start.
    pub model_sha256: String,
    pub kv_type: String,
    /// The server build.
    pub build: BuildId,
    /// The llama.cpp commit and patch queue the native runtime was built from.
    pub runtime_source: Option<Label>,
    pub lanes: NonZeroUsize,
    pub n_ubatch: Ubatch,
    pub n_batch: Option<NonZeroUsize>,
    pub pool_tokens: Option<NonZeroUsize>,
    pub flash_attention: Option<Label>,
}

impl CostKey {
    /// The key as one line, which the cache file repeats and a load compares.
    fn line(&self) -> String {
        let text = |label: &Option<Label>| label.as_ref().map_or("-", Label::as_str).to_owned();
        let number = |value: Option<NonZeroUsize>| value.map_or("-".to_owned(), |v| v.to_string());
        format!(
            "v1;device={};state={};model={};kv={};build={};runtime={};lanes={};ubatch={};batch={};pool={};flash={}",
            self.device_id,
            text(&self.device_state),
            self.model_sha256,
            self.kv_type,
            self.build.as_str(),
            text(&self.runtime_source),
            self.lanes,
            self.n_ubatch.get(),
            number(self.n_batch),
            number(self.pool_tokens),
            text(&self.flash_attention),
        )
    }
}

fn fnv1a(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MissReason {
    Absent,
    Unreadable,
    Corrupt,
    KeyMismatch,
    /// Older than the cache keeps a profile.
    Stale,
}

#[derive(Clone, Debug, PartialEq)]
pub enum CacheLoad {
    Hit(CalibrationProfile),
    Miss(MissReason),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CostCache {
    dir: PathBuf,
    max_age: Duration,
}

const KEY_LINE: &str = "key=";
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

impl CostCache {
    /// Thirty days.
    pub const MAX_AGE: Duration = Duration::from_secs(30 * 24 * 60 * 60);

    pub fn new(dir: PathBuf) -> Self {
        Self {
            dir,
            max_age: Self::MAX_AGE,
        }
    }

    pub fn with_max_age(self, max_age: Duration) -> Self {
        Self { max_age, ..self }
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
            "{}_{}_{:016x}.calib",
            clean(&key.device_id, 40),
            clean(&key.model_sha256, 16),
            fnv1a(&key.line()),
        ))
    }

    /// A file that is absent, unreadable, corrupt, stale, or written for
    /// another key is a miss, never an error.
    pub fn load(&self, key: &CostKey, now: SystemTime) -> CacheLoad {
        let path = self.path(key);
        let raw = match fs::read_to_string(&path) {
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
        let line = raw
            .lines()
            .find_map(|line| line.trim().strip_prefix(KEY_LINE));
        let same = line == Some(key.line().as_str())
            && profile.device_id == key.device_id
            && profile.model_sha256 == key.model_sha256
            && profile.kv_type == key.kv_type;
        if !same {
            return CacheLoad::Miss(MissReason::KeyMismatch);
        }
        let written = fs::metadata(&path).and_then(|meta| meta.modified());
        match written {
            Ok(written) if now.duration_since(written).unwrap_or_default() > self.max_age => {
                CacheLoad::Miss(MissReason::Stale)
            }
            Ok(_) => CacheLoad::Hit(profile),
            Err(_) => CacheLoad::Miss(MissReason::Unreadable),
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
            writeln!(file, "{KEY_LINE}{}", key.line())?;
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
    /// Passes over the whole suite that are timed by no one: graph build and
    /// allocator warm-up.
    pub untimed_passes: usize,
    /// Runs of each probe, in its turn, that are thrown away first.
    pub warmup: usize,
    /// Runs that are timed; the median of them is the probe's measurement.
    pub repeats: NonZeroUsize,
}

impl Default for ProbePlan {
    /// One untimed pass of the suite, then two warm-up runs and the median
    /// of five timed runs of each probe (the measurement study's advice).
    fn default() -> Self {
        Self {
            untimed_passes: 1,
            warmup: 2,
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
    ProbesCached(Box<CachedProbes>),
}

/// The probes, and where their result is kept and under which key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedProbes {
    pub plan: ProbePlan,
    pub cache: CostCache,
    pub key: CostKey,
}

impl CostCalibration {
    pub fn probes_cached(plan: ProbePlan, cache: CostCache, key: CostKey) -> Self {
        Self::ProbesCached(Box::new(CachedProbes { plan, cache, key }))
    }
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
    pub fn calibrate<F>(&self, ubatch: Ubatch, now: SystemTime, mut run: F) -> Calibrated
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
            Self::ProbesCached(cached) => cached.calibrate(ubatch, now, &mut run),
        }
    }
}

impl CachedProbes {
    fn calibrate<F>(&self, ubatch: Ubatch, now: SystemTime, run: &mut F) -> Calibrated
    where
        F: FnMut(&CalibrationProbe) -> Option<Duration>,
    {
        let Self { plan, cache, key } = self;
        match cache.load(key, now) {
            CacheLoad::Hit(profile) => Calibrated {
                cost: ElasticWaveCost::from_cache(ubatch, &profile),
                cache: CacheOutcome::Hit,
            },
            CacheLoad::Miss(reason) => match measure(*plan, run) {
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
                None => Calibrated {
                    cost: ElasticWaveCost::cold(ubatch),
                    cache: CacheOutcome::Miss(reason),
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
    (0..plan.untimed_passes)
        .try_for_each(|_| probes.iter().try_for_each(|probe| run(probe).map(drop)))?;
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
