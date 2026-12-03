use super::super::elastic_wave::{
    CalibrationProbe, DeviceLane, StepFeatures, StepTimeEstimator, startup_calibration_probes,
};
use super::super::*;
use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

fn n(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

const TRUTH: [f64; 8] = [13.6, 0.88, 0.0, 0.17, 3.0, -1.0, 1.15, 0.0];

fn truth_ms(probe: &CalibrationProbe) -> f64 {
    probe
        .features
        .as_vec()
        .iter()
        .zip(TRUTH)
        .map(|(x, t)| x * t)
        .sum()
}

fn key(build: &str) -> CostKey {
    CostKey {
        device_id: "gpu-0".into(),
        device_state: Label::new("driver 580.1 maxn"),
        model_sha256: "00fe7986abcdef123456".into(),
        kv_type: "q8_0".into(),
        build: BuildId::new(build).unwrap(),
        runtime_source: Label::new("llama.cpp 918fe468 + 41 patches"),
        lanes: n(4),
        n_ubatch: Ubatch::DEFAULT,
        n_batch: Some(n(2_048)),
        pool_tokens: Some(n(32_768)),
        flash_attention: Label::new("auto"),
    }
}

fn now() -> SystemTime {
    SystemTime::now()
}

fn scratch_dir() -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "elastic-cost-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn shape(rows: usize, tokens: usize, prompts: usize, deepest: usize) -> StepShape {
    StepShape {
        decode_rows: rows,
        prompt_tokens: tokens,
        prompts,
        deepest_context: deepest,
    }
}

#[test]
fn the_step_shape_maps_to_his_features() {
    let cost = ElasticWaveCost::cold(Ubatch::DEFAULT);
    let twin = StepTimeEstimator::new_uncalibrated(DeviceLane::Gpu);
    let step = shape(3, 1_500, 2, 4_200);
    let features = StepFeatures {
        n_decode: 3,
        n_prefill_prompts: 2,
        prefill_tokens: 1_500,
        avg_ctx_k: 4.2,
        extra_ubatches: 2,
    };
    assert_eq!(
        cost.predict(&step),
        Duration::from_secs_f64(twin.predict_ms(features) / 1_000.0)
    );
    assert_eq!(cost.origin(), CostOrigin::Cold);
}

#[test]
fn completed_steps_refit_it_like_his_estimator() {
    let mut cost = ElasticWaveCost::cold(Ubatch::DEFAULT);
    let mut twin = StepTimeEstimator::new_uncalibrated(DeviceLane::Gpu);
    let step = shape(3, 1_500, 1, 4_000);
    cost.observe(&step, Duration::from_millis(400));
    twin.observe(
        StepFeatures {
            n_decode: 3,
            n_prefill_prompts: 1,
            prefill_tokens: 1_500,
            avg_ctx_k: 4.0,
            extra_ubatches: 2,
        },
        400.0,
    );
    assert_eq!(cost.coefficients().theta(), twin.coefficients());
    assert_eq!(cost.origin(), CostOrigin::Cold);
    let observed = cost
        .telemetry()
        .into_iter()
        .find(|(name, _)| *name == "cost_observed")
        .unwrap();
    assert_eq!(observed.1, 1.0);
}

#[test]
fn coefficients_are_plain_data_that_can_be_replaced_at_run_time() {
    assert!(CostCoefficients::new([f64::NAN; 8], 1.0).is_none());
    assert!(CostCoefficients::new(TRUTH, -1.0).is_none());
    let provided = CostCoefficients::new(TRUTH, 0.65).unwrap();
    let mut cost = ElasticWaveCost::cold(Ubatch::DEFAULT);
    cost.provide(provided);
    assert_eq!(cost.origin(), CostOrigin::Provided);
    assert_eq!(cost.coefficients(), provided);
    let ms = cost.predict(&shape(4, 0, 0, 0)).as_secs_f64() * 1_000.0;
    assert!((ms - (13.6 + 4.0 * 0.88)).abs() < 1e-6);
    let origin = cost
        .telemetry()
        .into_iter()
        .find(|(name, _)| *name == "cost_origin")
        .unwrap();
    assert_eq!(origin.1, 3.0);
}

#[test]
fn it_prices_steps_for_a_policy_through_the_trait_object() {
    let cost: Box<dyn StepCostModel> = Box::new(ElasticWaveCost::cold(Ubatch::DEFAULT));
    let gens = [GeneratingRequest {
        produced: 1,
        since_last_token: Duration::from_millis(1),
        output_bound: None,
        context_tokens: 600,
    }];
    let waiting = [WaitingPrompt {
        order: 0,
        remaining: n(524),
        done: 0,
        waited: Duration::from_millis(1),
        offer: Some(ChunkOffer::whole_or_part(n(524))),
        capture: CaptureMode::Snapshot,
        output_bound: None,
        prefix: None,
        next_checkpoint: None,
    }];
    let limits = StepLimits {
        lanes: n(4),
        step_tokens: StepTokens::new(n(2_048)),
        grid: ChunkGrid::DEFAULT,
        min_chunk: MinChunk::DEFAULT,
        pool_room_tokens: None,
    };
    let view = StepView::new(&gens, &waiting, limits).unwrap();
    let mut policy = SetupAwarePartition::new(PartitionParams::shortest_first());
    let decision = policy.plan(&view, cost.as_ref()).unwrap();
    assert!(decision.predicted > Duration::ZERO);
}

#[test]
fn probes_recover_the_backend_and_the_runs_are_counted() {
    let plan = ProbePlan {
        untimed_passes: 1,
        warmup: 2,
        repeats: n(3),
    };
    let mut runs = 0;
    let calibrated = CostCalibration::Probes(plan).calibrate(Ubatch::DEFAULT, now(), |probe| {
        runs += 1;
        Some(Duration::from_secs_f64(truth_ms(probe) / 1_000.0))
    });
    assert_eq!(runs, 7 + 7 * (2 + 3));
    assert_eq!(calibrated.cost.origin(), CostOrigin::Probes);
    assert!((calibrated.cost.coefficients().theta()[0] - 13.6).abs() < 1e-6);
    assert_eq!(calibrated.cache, CacheOutcome::NotUsed);
}

#[test]
fn the_median_of_the_repeats_ignores_one_slow_run() {
    let plan = ProbePlan {
        untimed_passes: 0,
        warmup: 0,
        repeats: n(5),
    };
    let mut calls = 0;
    let calibrated = CostCalibration::Probes(plan).calibrate(Ubatch::DEFAULT, now(), |probe| {
        calls += 1;
        let spike = if calls % 5 == 0 { 50.0 } else { 0.0 };
        Some(Duration::from_secs_f64((truth_ms(probe) + spike) / 1_000.0))
    });
    assert!((calibrated.cost.coefficients().theta()[0] - 13.6).abs() < 1e-6);
}

#[test]
fn calibration_is_off_unless_switched_on() {
    assert_eq!(CostCalibration::default(), CostCalibration::Off);
    let mut runs = 0;
    let calibrated = CostCalibration::Off.calibrate(Ubatch::DEFAULT, now(), |_| {
        runs += 1;
        None
    });
    assert_eq!(runs, 0);
    assert_eq!(calibrated.cost.origin(), CostOrigin::Cold);
}

#[test]
fn a_probe_that_cannot_run_leaves_the_cost_cold() {
    let calibrated =
        CostCalibration::Probes(ProbePlan::default()).calibrate(Ubatch::DEFAULT, now(), |_| None);
    assert_eq!(calibrated.cost.origin(), CostOrigin::Cold);
}

fn cached(dir: &Path, build: &str) -> CostCalibration {
    CostCalibration::ProbesCached {
        plan: ProbePlan {
            untimed_passes: 0,
            warmup: 0,
            repeats: n(1),
        },
        cache: CostCache::new(dir.to_path_buf()),
        key: key(build),
    }
}

fn truthful(probe: &CalibrationProbe) -> Option<Duration> {
    Some(Duration::from_secs_f64(truth_ms(probe) / 1_000.0))
}

#[test]
fn the_cache_is_written_once_and_read_back_without_running_a_probe() {
    let dir = scratch_dir();
    let first = cached(&dir, "build-a").calibrate(Ubatch::DEFAULT, now(), truthful);
    assert_eq!(first.cache, CacheOutcome::Stored);
    let mut runs = 0;
    let second = cached(&dir, "build-a").calibrate(Ubatch::DEFAULT, now(), |probe| {
        runs += 1;
        truthful(probe)
    });
    assert_eq!(runs, 0);
    assert_eq!(second.cache, CacheOutcome::Hit);
    assert_eq!(second.cost.origin(), CostOrigin::Cache);
    assert!((second.cost.coefficients().theta()[3] - 0.17).abs() < 1e-5);
    let leftovers: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(leftovers.is_empty());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn another_build_does_not_read_the_file_of_this_one() {
    let dir = scratch_dir();
    cached(&dir, "build-a").calibrate(Ubatch::DEFAULT, now(), truthful);
    let cache = CostCache::new(dir.clone());
    let mut other = key("build-b");
    assert_eq!(
        cache.load(&other, now()),
        CacheLoad::Miss(MissReason::Absent)
    );
    // Same file name, different build line: a mismatch, not a hit.
    fs::copy(cache.path(&key("build-a")), cache.path(&other)).unwrap();
    assert_eq!(
        cache.load(&other, now()),
        CacheLoad::Miss(MissReason::KeyMismatch)
    );
    other.build = BuildId::new("build-a").unwrap();
    assert!(matches!(cache.load(&other, now()), CacheLoad::Hit(_)));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_corrupt_file_falls_back_to_the_probes_and_is_replaced() {
    let dir = scratch_dir();
    let cache = CostCache::new(dir.clone());
    fs::create_dir_all(&dir).unwrap();
    let path = cache.path(&key("build-a"));
    let garbage: [&str; 4] = [
        "not a profile",
        "version=1\ndevice_id=gpu-0\nmodel_sha256=00fe7986abcdef123456\nkv_type=q8_0\nckpt_cost_ms=1\ntheta=NaN,1,1,1,1,1,1,1\nbuild=build-a\n",
        "version=1\n",
        "",
    ];
    garbage.iter().for_each(|text| {
        fs::write(&path, text).unwrap();
        assert_eq!(
            cache.load(&key("build-a"), now()),
            CacheLoad::Miss(MissReason::Corrupt)
        );
        let calibrated = cached(&dir, "build-a").calibrate(Ubatch::DEFAULT, now(), truthful);
        assert_eq!(calibrated.cost.origin(), CostOrigin::Probes);
        assert_eq!(calibrated.cache, CacheOutcome::Stored);
        assert!(matches!(
            cache.load(&key("build-a"), now()),
            CacheLoad::Hit(_)
        ));
    });
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_cache_that_cannot_be_written_is_not_an_error() {
    let dir = scratch_dir();
    fs::create_dir_all(&dir).unwrap();
    let blocker = dir.join("file");
    fs::write(&blocker, "x").unwrap();
    let under_a_file = CostCalibration::ProbesCached {
        plan: ProbePlan::default(),
        cache: CostCache::new(blocker.join("below")),
        key: key("build-a"),
    };
    let calibrated = under_a_file.calibrate(Ubatch::DEFAULT, now(), truthful);
    assert_eq!(calibrated.cache, CacheOutcome::NotStored);
    assert_eq!(calibrated.cost.origin(), CostOrigin::Probes);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_cache_directory_follows_the_data_directory_convention() {
    let dir = |env: Option<&str>, local: Option<&str>, home: Option<&str>| {
        CostCache::default_dir(
            env.map(OsString::from),
            local.map(PathBuf::from),
            home.map(PathBuf::from),
        )
    };
    assert_eq!(
        dir(Some("/data"), Some("/local"), Some("/home/u")),
        Some(PathBuf::from("/data/step-cost"))
    );
    assert_eq!(
        dir(Some(""), Some("/local"), Some("/home/u")),
        Some(PathBuf::from("/local/skippy/step-cost"))
    );
    assert_eq!(
        dir(None, None, Some("/home/u")),
        Some(PathBuf::from("/home/u/.skippy/step-cost"))
    );
    assert_eq!(dir(None, None, None), None);
}

#[test]
fn a_build_id_is_one_non_empty_line() {
    assert!(BuildId::new("").is_none());
    assert!(BuildId::new("a\nb").is_none());
    assert_eq!(
        BuildId::new("0.80.0+927e296c").unwrap().as_str(),
        "0.80.0+927e296c"
    );
}

#[test]
fn the_probe_suite_is_his_seven() {
    assert_eq!(startup_calibration_probes().len(), 7);
}

#[test]
fn every_field_of_the_key_decides_which_file_is_read() {
    let dir = scratch_dir();
    let cache = CostCache::new(dir.clone());
    let base = key("build-a");
    cache
        .store(
            &base,
            &ElasticWaveCost::cold(Ubatch::DEFAULT).profile(&base),
        )
        .unwrap();
    assert!(matches!(cache.load(&base, now()), CacheLoad::Hit(_)));
    let changed = [
        CostKey {
            device_state: Label::new("driver 581.0 maxn"),
            ..base.clone()
        },
        CostKey {
            device_state: None,
            ..base.clone()
        },
        CostKey {
            model_sha256: "00fe7986abcdef1234ff".into(),
            ..base.clone()
        },
        CostKey {
            runtime_source: Label::new("llama.cpp 918fe468 + 42 patches"),
            ..base.clone()
        },
        CostKey {
            lanes: n(16),
            ..base.clone()
        },
        CostKey {
            n_ubatch: Ubatch::new(n(256)),
            ..base.clone()
        },
        CostKey {
            n_batch: Some(n(4_096)),
            ..base.clone()
        },
        CostKey {
            pool_tokens: None,
            ..base.clone()
        },
        CostKey {
            flash_attention: Label::new("off"),
            ..base.clone()
        },
        CostKey {
            kv_type: "f16".into(),
            ..base.clone()
        },
    ];
    changed.iter().for_each(|other| {
        assert_ne!(cache.path(other), cache.path(&base));
        assert_eq!(
            cache.load(other, now()),
            CacheLoad::Miss(MissReason::Absent)
        );
    });
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_profile_older_than_the_cache_keeps_is_a_miss() {
    let dir = scratch_dir();
    let cache = CostCache::new(dir.clone());
    let base = key("build-a");
    cache
        .store(
            &base,
            &ElasticWaveCost::cold(Ubatch::DEFAULT).profile(&base),
        )
        .unwrap();
    let later = now() + CostCache::MAX_AGE + Duration::from_secs(60);
    assert_eq!(cache.load(&base, later), CacheLoad::Miss(MissReason::Stale));
    assert!(matches!(
        cache.load(&base, now() + CostCache::MAX_AGE - Duration::from_secs(60)),
        CacheLoad::Hit(_)
    ));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_probes_fix_four_terms_and_the_mixing_terms_start_from_the_cold_prior() {
    let calibrated =
        CostCalibration::Probes(ProbePlan::default()).calibrate(Ubatch::DEFAULT, now(), truthful);
    let theta = calibrated.cost.coefficients().theta();
    let cold = ElasticWaveCost::cold(Ubatch::DEFAULT)
        .coefficients()
        .theta();
    assert!((theta[0] - 13.6).abs() < 1e-6);
    assert!((theta[1] - 0.88).abs() < 1e-6);
    assert!((theta[3] - 0.17).abs() < 1e-6);
    assert!((theta[4] - 3.0).abs() < 1e-6);
    assert!((theta[5] - theta[0]).abs() < 1e-6, "{theta:?}");
    assert!((theta[6] - cold[6]).abs() < 1e-6);
    assert!(
        calibrated
            .cost
            .telemetry()
            .iter()
            .any(|&(name, value)| { name == "cost_needs_mix_exploration" && value == 1.0 })
    );
}

fn decode_steps(cost: &mut ElasticWaveCost, count: usize, actual_ms: f64) {
    (0..count).for_each(|_| {
        cost.observe(
            &shape(4, 0, 0, 600),
            Duration::from_secs_f64(actual_ms / 1_000.0),
        );
    });
}

fn cached_cost() -> ElasticWaveCost {
    let base = key("build-a");
    let mut source = ElasticWaveCost::cold(Ubatch::DEFAULT);
    source.provide(CostCoefficients::new(TRUTH, 0.5).unwrap());
    ElasticWaveCost::from_cache(Ubatch::DEFAULT, &source.profile(&base))
}

#[test]
fn a_cached_profile_that_prices_its_first_decode_steps_well_is_kept() {
    let mut cost = cached_cost();
    let predicted = cost.predict(&shape(4, 0, 0, 600)).as_secs_f64() * 1_000.0;
    decode_steps(&mut cost, 40, predicted);
    assert_eq!(cost.origin(), CostOrigin::Cache);
}

#[test]
fn a_cached_profile_that_prices_them_badly_is_dropped_for_the_cold_start() {
    let mut cost = cached_cost();
    let predicted = cost.predict(&shape(4, 0, 0, 600)).as_secs_f64() * 1_000.0;
    decode_steps(&mut cost, 32, predicted + 10.0);
    assert_eq!(cost.origin(), CostOrigin::Cold);
    let rejected = cost
        .telemetry()
        .into_iter()
        .find(|(name, _)| *name == "cost_cache_rejected")
        .unwrap();
    assert_eq!(rejected.1, 1.0);
}

#[test]
fn his_coefficients_map_onto_the_seams_terms_and_back() {
    let coefficients =
        CostCoefficients::new([13.6, 0.88, 0.1, 0.17, 3.0, -1.0, 1.15, 0.5], 0.7).unwrap();
    let terms = coefficients.terms();
    assert_eq!(terms.fixed, 13.6);
    assert_eq!(terms.mixed, -1.0);
    assert!((terms.depth_per_decode_row - 0.1 * 4.096).abs() < 1e-12);
    assert_eq!(terms.mixed_per_prompt_token, 0.0);
    assert_eq!(terms.depth_per_prompt_token, 0.0);
    assert_eq!(terms.per_ubatch, 0.5);
    let back = CostCoefficients::from_terms(&terms, 0.7).unwrap();
    back.theta()
        .iter()
        .zip(coefficients.theta())
        .for_each(|(a, b)| assert!((a - b).abs() < 1e-12));
}

#[test]
fn through_the_trait_it_prices_like_the_seams_linear_model_of_its_terms() {
    let cost: Box<dyn StepCostModel> = Box::new(ElasticWaveCost::cold(Ubatch::DEFAULT));
    let terms = cost.terms().unwrap();
    let linear = FixedStepCost::linear(terms, Ubatch::DEFAULT);
    [
        shape(4, 0, 0, 4_096),
        shape(0, 1_000, 2, 0),
        shape(3, 400, 1, 2_500),
        shape(16, 2_048, 3, 6_000),
    ]
    .iter()
    .for_each(|step| {
        let ours = cost.predict(step).as_secs_f64();
        let theirs = linear.predict(step).as_secs_f64();
        assert!((ours - theirs).abs() < 1e-9, "{step:?}: {ours} vs {theirs}");
    });
}

#[test]
fn terms_from_outside_become_a_prior_and_learning_goes_on() {
    let mut cost: Box<dyn StepCostModel> = Box::new(ElasticWaveCost::cold(Ubatch::DEFAULT));
    let provided = StepCostTerms::GB10_QWEN35_4B;
    cost.set_terms(provided);
    let decode = shape(4, 0, 0, 600);
    let expected = 13.609 + 4.0 * 0.877 + 4.0 * 0.438 * 600.0 / 4_096.0;
    let ms = |cost: &dyn StepCostModel| cost.predict(&decode).as_secs_f64() * 1_000.0;
    assert!((ms(cost.as_ref()) - expected).abs() < 1e-6);
    // The host now runs 6 ms slower; the provided terms are only a prior.
    (0..400)
        .for_each(|_| cost.observe(&decode, Duration::from_secs_f64((expected + 6.0) / 1_000.0)));
    let learned = ms(cost.as_ref());
    assert!((learned - (expected + 6.0)).abs() < 1.0, "{learned}");
}

#[test]
fn terms_that_are_not_finite_are_ignored() {
    let mut cost = ElasticWaveCost::cold(Ubatch::DEFAULT);
    let before = cost.coefficients();
    let mut terms = StepCostTerms::GB10_QWEN35_4B;
    terms.fixed = f64::NAN;
    cost.set_terms(terms);
    assert_eq!(cost.coefficients(), before);
    assert_eq!(cost.origin(), CostOrigin::Cold);
}

#[test]
fn the_host_sample_is_kept_for_the_trace() {
    let mut cost = ElasticWaveCost::cold(Ubatch::DEFAULT);
    cost.note_host(&HostSample {
        memory_pressure: Share::new(0.5),
        device_temperature_c: Some(71.0),
        device_clock_share: None,
    });
    let telemetry = cost.telemetry();
    let find = |name: &str| {
        telemetry
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, v)| *v)
    };
    assert_eq!(find("cost_host_memory_pressure"), Some(0.5));
    assert_eq!(find("cost_host_device_temperature_c"), Some(71.0));
    assert_eq!(find("cost_host_device_clock_share"), None);
}

#[test]
fn a_setting_selects_it() {
    assert_eq!(StepCostSource::ElasticWave.as_str(), "elastic_wave");
    let model = StepCostSource::ElasticWave.model(Ubatch::DEFAULT);
    assert!(model.terms().is_some());
    let cold = ElasticWaveCost::cold(Ubatch::DEFAULT);
    assert_eq!(
        model.predict(&shape(4, 0, 0, 0)),
        cold.predict(&shape(4, 0, 0, 0))
    );
}
