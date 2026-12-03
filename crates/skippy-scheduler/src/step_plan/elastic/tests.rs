use super::super::elastic_wave::{
    CalibrationProfile, StepFeatures, WaveConfig, startup_calibration_probes,
};
use super::super::*;
use super::{Calibration, Conformed, PrefixCache, WaveOptions, WaveVariant};
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::{Duration, Instant};

/// sha256 of his file as handed over; a different file is a different scheduler.
const VENDORED_SHA256: &str = "55997033865a048e28eb1972064078a11260e64781cf4e9a2eeb53d209c2df6d";
const VENDORED_SOURCE: &str = include_str!("../elastic_wave.rs");
/// His own tests that fail as handed over: (name, assert line in his file).
const KNOWN_FAILING: [(&str, usize); 2] = [
    ("startup_probes_recover_arbitrary_backend_coefficients", 830),
    (
        "uncalibrated_scheduler_explores_only_small_tails_and_low_decode",
        874,
    ),
];

fn n(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

fn limits() -> StepLimits {
    StepLimits {
        lanes: n(16),
        step_tokens: StepTokens::new(n(2_048)),
        grid: ChunkGrid::DEFAULT,
        min_chunk: MinChunk::DEFAULT,
        pool_room_tokens: None,
    }
}

fn generating(count: usize, context: usize) -> Vec<GeneratingRequest> {
    (0..count)
        .map(|_| GeneratingRequest {
            produced: 1,
            since_last_token: Duration::from_millis(1),
            output_bound: None,
            context_tokens: context,
        })
        .collect()
}

fn prompt(order: u64, remaining: usize, offer: usize) -> WaitingPrompt {
    WaitingPrompt {
        order,
        remaining: n(remaining),
        done: 0,
        waited: Duration::from_millis(1),
        offer: Some(ChunkOffer::whole_or_part(n(offer))),
        capture: CaptureMode::Snapshot,
        output_bound: NonZeroU32::new(128),
        prefix: None,
        next_checkpoint: None,
    }
}

fn policy(base: Instant) -> ElasticWave {
    ElasticWave::new(
        WaveOptions::default(),
        &Calibration::Off,
        Ubatch::DEFAULT,
        base,
    )
}

fn plan_with(
    policy: &mut ElasticWave,
    gens: &[GeneratingRequest],
    waiting: &[WaitingPrompt],
) -> Result<StepDecision, PlanError> {
    let view = StepView::new(gens, waiting, limits()).unwrap();
    policy.plan(&view, &FixedStepCost::GB10_QWEN35_4B)
}

fn value(policy: &ElasticWave, key: &str) -> f64 {
    policy
        .telemetry()
        .into_iter()
        .find(|(name, _)| *name == key)
        .unwrap()
        .1
}

fn sha256_hex(bytes: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut message = bytes.to_vec();
    message.push(0x80);
    message.resize(
        message.len().div_ceil(64) * 64 + if message.len() % 64 > 56 { 64 } else { 0 },
        0,
    );
    let end = message.len();
    message[end - 8..].copy_from_slice(&(bytes.len() as u64 * 8).to_be_bytes());
    message.chunks(64).for_each(|block| {
        let mut w = [0u32; 64];
        block.chunks(4).enumerate().for_each(|(i, word)| {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        });
        (16..64).for_each(|i| {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        });
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        (0..64).for_each(|i| {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        });
        let added = [a, b, c, d, e, f, g, h];
        state
            .iter_mut()
            .zip(added)
            .for_each(|(s, v)| *s = s.wrapping_add(v));
    });
    state.iter().map(|word| format!("{word:08x}")).collect()
}

#[test]
fn his_file_is_the_one_that_was_handed_over() {
    assert_eq!(sha256_hex(VENDORED_SOURCE.as_bytes()), VENDORED_SHA256);
}

#[test]
fn his_known_failing_tests_are_still_where_the_notes_say() {
    let lines: Vec<&str> = VENDORED_SOURCE.lines().collect();
    KNOWN_FAILING.iter().for_each(|&(name, line)| {
        assert!(
            lines
                .iter()
                .any(|text| text.contains(&format!("fn {name}"))),
            "{name}"
        );
        assert!(lines[line - 1].contains("assert"), "{name} line {line}");
    });
}

#[test]
fn the_sha256_helper_matches_known_digests() {
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(&[b'a'; 119]),
        "31eba51c313a5c08226adf18d4a359cfdfd8d2e816b13f4af952f7ea6584dcfb",
    );
}

#[test]
fn his_defaults_are_the_default_options() {
    let options = WaveOptions::default();
    let cfg = WaveConfig::default();
    let back = options.config();
    assert_eq!(back.max_elastic_tokens, cfg.max_elastic_tokens);
    assert_eq!(back.coalesce_window, cfg.coalesce_window);
    assert_eq!(back.max_decode_streak, cfg.max_decode_streak);
    assert_eq!(back.prefix_cache_enabled, cfg.prefix_cache_enabled);
    assert_eq!(back.explore_interval_steps, cfg.explore_interval_steps);
    assert_eq!(back.explore_max_pt, cfg.explore_max_pt);
    assert_eq!(back.explore_max_decode, cfg.explore_max_decode);
    let off = WaveOptions {
        prefix_cache: PrefixCache::Disabled,
        max_elastic_tokens: n(512),
        ..options
    }
    .config();
    assert!(!off.prefix_cache_enabled);
    assert_eq!(off.max_elastic_tokens, 512);
}

#[test]
fn calibration_is_off_unless_it_is_handed_in() {
    assert_eq!(Calibration::default(), Calibration::Off);
    let cold = policy(Instant::now());
    assert!(cold.estimator().needs_mix_exploration());

    let truth = [13.6, 0.88, 0.0, 0.17, 3.0, -1.0, 1.15, 0.0];
    let measured: Vec<f64> = startup_calibration_probes()
        .iter()
        .map(|probe| {
            probe
                .features
                .as_vec()
                .iter()
                .zip(truth)
                .map(|(x, t)| x * t)
                .sum()
        })
        .collect();
    let probes = Calibration::Probes {
        measured_ms: measured.try_into().unwrap(),
        ckpt_ms: Some(0.5),
    };
    let warm = ElasticWave::new(
        WaveOptions::default(),
        &probes,
        Ubatch::DEFAULT,
        Instant::now(),
    );
    assert!((warm.estimator().coefficients()[0] - 13.6).abs() < 1e-6);
    let profile = warm.profile("gpu-0", "00fe7986abcdef123456", "q8_0");
    let reloaded = ElasticWave::new(
        WaveOptions::default(),
        &Calibration::Profile(
            CalibrationProfile::from_cache_string(&profile.to_cache_string()).unwrap(),
        ),
        Ubatch::DEFAULT,
        Instant::now(),
    );
    assert!((reloaded.estimator().coefficients()[3] - 0.17).abs() < 1e-5);
}

#[test]
fn each_variant_becomes_its_step_plan() {
    let mut wave = policy(Instant::now());
    let hybrid = plan_with(&mut wave, &generating(1, 600), &[prompt(0, 524, 524)]).unwrap();
    assert_eq!(hybrid.class, StepClass::Mixed);
    assert_eq!(hybrid.plan.prompt_tokens(), 524);
    assert_eq!(wave.last_decision().unwrap().variant, WaveVariant::Hybrid);

    let decode = plan_with(&mut wave, &generating(13, 600), &[prompt(0, 524, 524)]).unwrap();
    assert_eq!(decode.class, StepClass::DecodeOnly);
    assert_eq!(
        decode.plan.held(),
        &[Held {
            prompt: 0,
            reason: HoldReason::NotChosen
        }]
    );
    assert_eq!(
        wave.last_decision().unwrap().variant,
        WaveVariant::PureDecode
    );

    let waited = WaitingPrompt {
        waited: Duration::from_millis(25),
        ..prompt(0, 524, 524)
    };
    let separate = plan_with(&mut wave, &generating(13, 600), &[waited]).unwrap();
    assert_eq!(separate.class, StepClass::Separate);
    assert_eq!(separate.plan.decode(), DecodeRows::None);
    assert_eq!(
        wave.last_decision().unwrap().variant,
        WaveVariant::PurePrefill
    );
    assert!(separate.predicted_stall > Duration::ZERO);

    let alone = plan_with(&mut wave, &[], &[prompt(0, 524, 524)]).unwrap();
    assert_eq!(alone.class, StepClass::PromptOnly);
}

#[test]
fn with_nothing_generating_it_prefills_every_prompt_that_fits_on_the_grid() {
    let mut wave = policy(Instant::now());
    let waiting = [
        prompt(0, 524, 524),
        prompt(1, 524, 524),
        prompt(2, 4_620, 2_048),
    ];
    let decision = plan_with(&mut wave, &[], &waiting).unwrap();
    assert_eq!(decision.plan.prompt_tokens(), 524 + 524 + 960);
    assert!(decision.shrunk);
    let (step, total) = wave.conformed();
    assert_eq!(
        step,
        Conformed {
            cut_to_offer: 0,
            snapped_to_grid: 1,
            checkpoints_asked: 2,
            ..Conformed::default()
        }
    );
    assert_eq!(step, total);
    assert_eq!(value(&wave, "total_snapped_to_grid"), 1.0);
}

#[test]
fn a_slice_longer_than_the_offer_is_cut_to_it() {
    let mut wave = policy(Instant::now());
    let decision = plan_with(&mut wave, &[], &[prompt(0, 4_620, 1_024)]).unwrap();
    assert_eq!(decision.plan.prompt_tokens(), 1_024);
    assert_eq!(wave.conformed().0.cut_to_offer, 1);
}

#[test]
fn a_partial_slice_under_the_minimum_chunk_is_dropped_and_its_decode_rows_run() {
    let tight = StepLimits {
        step_tokens: StepTokens::new(n(120)),
        ..limits()
    };
    let gens = generating(13, 600);
    let waiting = [WaitingPrompt {
        waited: Duration::from_millis(25),
        ..prompt(0, 4_000, 4_000)
    }];
    let view = StepView::new(&gens, &waiting, tight).unwrap();
    let mut wave = policy(Instant::now());
    let decision = wave.plan(&view, &FixedStepCost::GB10_QWEN35_4B).unwrap();
    assert_eq!(decision.class, StepClass::DecodeOnly);
    let (step, _) = wave.conformed();
    assert_eq!(step.dropped_below_min, 1);
    assert_eq!(step.decode_forced, 1);
}

#[test]
fn a_pure_decode_step_with_nothing_generating_is_counted_and_refused() {
    let tight = StepLimits {
        step_tokens: StepTokens::new(n(120)),
        ..limits()
    };
    let waiting = [prompt(0, 4_000, 4_000)];
    let view = StepView::new(&[], &waiting, tight).unwrap();
    let mut wave = policy(Instant::now());
    assert_eq!(
        wave.plan(&view, &FixedStepCost::GB10_QWEN35_4B).err(),
        Some(PlanError::Empty)
    );
    assert_eq!(wave.conformed().0.empty_fallbacks, 1);
}

#[test]
fn slices_past_the_rows_of_a_step_are_dropped() {
    let two = StepLimits {
        lanes: n(2),
        ..limits()
    };
    let waiting = [
        prompt(0, 300, 300),
        prompt(1, 300, 300),
        prompt(2, 300, 300),
    ];
    let view = StepView::new(&[], &waiting, two).unwrap();
    let mut wave = policy(Instant::now());
    let decision = wave.plan(&view, &FixedStepCost::GB10_QWEN35_4B).unwrap();
    assert_eq!(decision.plan.chunks().len(), 2);
    assert_eq!(wave.conformed().0.dropped_over_lanes, 1);
}

#[test]
fn time_comes_from_the_view_and_the_injected_base_only() {
    let waiting = |waited_ms| {
        [WaitingPrompt {
            waited: Duration::from_millis(waited_ms),
            ..prompt(0, 524, 524)
        }]
    };
    let gens = generating(13, 600);
    let class_at = |base: Instant, waited_ms| {
        let mut wave = policy(base);
        plan_with(&mut wave, &gens, &waiting(waited_ms))
            .unwrap()
            .class
    };
    let early = Instant::now();
    let late = early + Duration::from_secs(1_000_000);
    [early, late].into_iter().for_each(|base| {
        assert_eq!(class_at(base, 19), StepClass::DecodeOnly);
        assert_eq!(class_at(base, 20), StepClass::Separate);
        assert_eq!(class_at(base, 90_000_000), StepClass::Separate);
    });
}

#[test]
fn the_hit_ratio_and_the_next_checkpoint_reach_his_split_gate() {
    let waiting = [WaitingPrompt {
        next_checkpoint: NonZeroUsize::new(512),
        ..prompt(0, 2_000, 2_000)
    }];
    let split = |ratio: f64| {
        let gens: [GeneratingRequest; 0] = [];
        let view = StepView::new(&gens, &waiting, limits())
            .unwrap()
            .with_engine(EngineFacts {
                prefix_hit_ratio: Share::new(ratio),
            });
        let mut wave = policy(Instant::now());
        wave.plan(&view, &FixedStepCost::GB10_QWEN35_4B)
            .unwrap()
            .plan
            .prompt_tokens()
    };
    assert_eq!(split(0.0), 2_000);
    assert_eq!(split(0.9), 512);
}

#[test]
fn the_steps_that_ran_refit_his_estimator_with_real_step_facts() {
    let mut wave = policy(Instant::now());
    plan_with(&mut wave, &generating(3, 4_000), &[prompt(0, 1_500, 1_500)]).unwrap();
    let before = wave.estimator().coefficients();
    let shape = StepShape {
        decode_rows: 3,
        prompt_tokens: 1_500,
        prompts: 1,
        deepest_context: 4_000,
    };
    wave.observe(&shape, Duration::from_millis(400));
    let after = wave.estimator().coefficients();
    assert_ne!(before, after);
    assert_ne!(before[2], after[2]);
    assert_ne!(before[7], after[7]);

    let mut reference = policy(Instant::now());
    plan_with(
        &mut reference,
        &generating(3, 4_000),
        &[prompt(0, 1_500, 1_500)],
    )
    .unwrap();
    let mut twin = super::super::elastic_wave::StepTimeEstimator::new_uncalibrated(
        super::super::elastic_wave::DeviceLane::Gpu,
    );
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
    assert_eq!(twin.coefficients(), after);
}

#[test]
fn each_decision_is_recorded_as_plain_data() {
    let mut wave = policy(Instant::now());
    plan_with(&mut wave, &generating(2, 600), &[prompt(0, 524, 524)]).unwrap();
    let last = wave.last_decision().unwrap();
    let gate = last.gate.unwrap();
    assert!(gate.delta_mix_ms() < 0.0);
    assert_eq!(last.asked_tokens, 524);
    assert!(last.wave_predicted_ms > 0.0 && last.seam_predicted_ms > 0.0);
    assert!(value(&wave, "est_c0") > 0.0);
    assert_eq!(value(&wave, "variant"), 2.0);
    assert_eq!(value(&wave, "gate_delta_mix_ms"), gate.delta_mix_ms());
}

#[test]
fn every_plan_it_makes_is_a_valid_step_plan() {
    let mut x: u64 = 0x9e37_79b9;
    let mut next = |bound: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % bound as u64) as usize
    };
    let mut wave = policy(Instant::now());
    let mut ran = 0usize;
    (0..4_000).for_each(|_| {
        let g = next(16);
        let gens = generating(g, 100 + next(6_000));
        let bound = StepLimits {
            lanes: n(g.max(1) + next(17 - g.max(1))),
            step_tokens: StepTokens::new(n(64 + next(4_096))),
            grid: ChunkGrid::new(n([16, 64, 128][next(3)])),
            min_chunk: MinChunk::new(n(1 + next(512))),
            pool_room_tokens: (next(2) == 0).then(|| 64 + next(8_000)),
        };
        let waiting: Vec<WaitingPrompt> = (0..next(9))
            .map(|order| {
                let remaining = 1 + next(6_000);
                let offer = 1 + next(remaining);
                WaitingPrompt {
                    done: next(5_000),
                    waited: Duration::from_millis(next(60) as u64),
                    next_checkpoint: NonZeroUsize::new(next(remaining)),
                    offer: (next(5) != 0).then(|| ChunkOffer::whole_or_part(n(offer))),
                    ..prompt(order as u64, remaining, offer)
                }
            })
            .collect();
        let hit = Share::new(next(101) as f64 / 100.0);
        let Ok(view) = StepView::new(&gens, &waiting, bound) else {
            return;
        };
        let view = view.with_engine(EngineFacts {
            prefix_hit_ratio: hit,
        });
        match wave.plan(&view, &FixedStepCost::GB10_QWEN35_4B) {
            Ok(decision) => {
                ran += 1;
                let plan = &decision.plan;
                assert_eq!(
                    StepPlan::new(
                        &view,
                        plan.decode(),
                        plan.chunks().to_vec(),
                        plan.held().to_vec()
                    )
                    .as_ref(),
                    Ok(plan)
                );
                let shape = StepShape {
                    decode_rows: if plan.decode() == DecodeRows::All {
                        g
                    } else {
                        0
                    },
                    prompt_tokens: plan.prompt_tokens(),
                    prompts: plan.chunks().len(),
                    deepest_context: view.deepest_context(),
                };
                wave.observe(&shape, Duration::from_millis(5 + next(50) as u64));
            }
            Err(error) => {
                let (pool_small, empty) = (
                    bound.pool_room_tokens.is_some_and(|room| room < g),
                    error == PlanError::Empty,
                );
                assert!(empty || pool_small, "{error:?} g={g}");
            }
        }
    });
    assert!(ran > 1_000, "{ran}");
    assert!(wave.telemetry().iter().all(|(_, v)| v.is_finite()));
}
