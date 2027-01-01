use std::collections::BTreeMap;
use std::hint::black_box;
use std::num::{NonZeroU8, NonZeroU64, NonZeroUsize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::json;
use skippy_cache::cachegen::archive::{
    ComponentLayout, PageLayout, ValueType, decode_page as decode_cachegen_page,
    encode_page as encode_cachegen_page,
};
use skippy_cache::turboquant::{
    decode_page as decode_turboquant_page, encode_page as encode_turboquant_page,
};
use skippy_cache::{
    ExactStatePayload, FillAcquireOutcome, FillWaitStatus, InflightFillTable, L3CacheManager,
    ModelLimits, StoreLimits,
};
use skippy_inference_api::CancellationToken;

use super::clock::{MonotonicClock, SampleRing};
use super::counters::HardwareCounterSession;
use super::metrics::{ArmReport, BenchmarkReport, DeltaSummary, ThresholdSpec};
use super::platform::{CacheTopology, ScopedTempDir, ThreadRole, apply_thread_placement};

const MODEL_ID: &str = "perf-gaps-bench-model";
const STATE_ID: &str = "perf-gaps-bench-state";
const NAMESPACE: &str = "perf-gaps-bench-ns";
const DEFAULT_FUZZ_SEED: u64 = 0x534B_4950_5059_B519;
const SIBLING_TIERS: [usize; 3] = [4, 8, 16];

pub(crate) struct PerfGapsScale {
    pub(crate) mode: &'static str,
    pub(crate) sweep_waves: usize,
    pub(crate) codec_tokens: u64,
    pub(crate) codec_layers: u32,
    pub(crate) codec_iters: usize,
    pub(crate) l3_entry_bytes: usize,
    pub(crate) l3_seg_bytes: usize,
    pub(crate) l3_budget_entries: usize,
    pub(crate) l3_churn_waves: usize,
    pub(crate) l3_low_water_pct: u8,
}

impl PerfGapsScale {
    pub(crate) fn ci_smoke() -> Self {
        Self {
            mode: "ci-smoke",
            sweep_waves: 8,
            codec_tokens: 128,
            codec_layers: 4,
            codec_iters: 2,
            l3_entry_bytes: 32 * 1024,
            l3_seg_bytes: 8 * 1024,
            l3_budget_entries: 4,
            l3_churn_waves: 16,
            l3_low_water_pct: 75,
        }
    }

    pub(crate) fn full_hardware() -> Self {
        Self {
            mode: "full-hardware",
            sweep_waves: 64,
            codec_tokens: 2048,
            codec_layers: 4,
            codec_iters: 8,
            l3_entry_bytes: 256 * 1024,
            l3_seg_bytes: 64 * 1024,
            l3_budget_entries: 8,
            l3_churn_waves: 96,
            l3_low_water_pct: 75,
        }
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() % (bound as u64)) as usize
        }
    }
}

fn resolve_fuzz_seed() -> u64 {
    let Ok(raw) = std::env::var("SKIPPY_BENCH_FUZZ_SEED") else {
        return DEFAULT_FUZZ_SEED;
    };
    let trimmed = raw.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).unwrap_or(DEFAULT_FUZZ_SEED)
    } else {
        trimmed.parse::<u64>().unwrap_or(DEFAULT_FUZZ_SEED)
    }
}

fn resolve_fuzz_iters(default_iters: usize) -> usize {
    std::env::var("SKIPPY_BENCH_FUZZ_ITERS")
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(default_iters)
}

fn nz(v: usize) -> NonZeroUsize {
    NonZeroUsize::new(v).expect("non-zero usize")
}

fn percentile_ns(ring: &SampleRing, fraction: f64) -> u64 {
    let mut sorted = ring.as_ordered_vec();
    if sorted.is_empty() {
        return 0;
    }
    sorted.sort_unstable();
    let rank = ((sorted.len() as f64) * fraction).ceil() as usize;
    let index = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[index]
}

pub(crate) fn run_inflight_fill_sibling_sweep(scale: &PerfGapsScale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();
    let waves = resolve_fuzz_iters(scale.sweep_waves);

    let mut coalesce_arms = Vec::with_capacity(SIBLING_TIERS.len());
    let mut cancel_arms = Vec::with_capacity(SIBLING_TIERS.len());

    let mut base_coalesce_p50 = 0u64;
    let mut base_coalesce_p99 = 0u64;
    let mut base_cancel_p50 = 0u64;
    let mut base_cancel_p99 = 0u64;

    for siblings in SIBLING_TIERS {
        let mut c_arm = measure_sibling_coalesce_tier(&clock, siblings, waves);
        if siblings == SIBLING_TIERS[0] {
            base_coalesce_p50 = c_arm.latency.p50_ns.max(1);
            base_coalesce_p99 = c_arm.latency.p99_ns.max(1);
        }
        if let Some(map) = c_arm.detail.as_object_mut() {
            map.insert(
                "scaling_vs_4_p50".to_string(),
                json!((c_arm.latency.p50_ns as f64) / (base_coalesce_p50 as f64)),
            );
            map.insert(
                "scaling_vs_4_p99".to_string(),
                json!((c_arm.latency.p99_ns as f64) / (base_coalesce_p99 as f64)),
            );
        }
        coalesce_arms.push(c_arm);

        let mut x_arm = measure_sibling_cancel_fanout_tier(&clock, siblings, waves);
        if siblings == SIBLING_TIERS[0] {
            base_cancel_p50 = x_arm.latency.p50_ns.max(1);
            base_cancel_p99 = x_arm.latency.p99_ns.max(1);
        }
        if let Some(map) = x_arm.detail.as_object_mut() {
            map.insert(
                "scaling_vs_4_p50".to_string(),
                json!((x_arm.latency.p50_ns as f64) / (base_cancel_p50 as f64)),
            );
            map.insert(
                "scaling_vs_4_p99".to_string(),
                json!((x_arm.latency.p99_ns as f64) / (base_cancel_p99 as f64)),
            );
        }
        assert!(
            x_arm.latency.p50_ns < 5_000_000,
            "reactive cancel fanout ({siblings} siblings) p50 exceeded 5ms: {} ns",
            x_arm.latency.p50_ns
        );
        cancel_arms.push(x_arm);
    }

    let deltas = vec![
        DeltaSummary::compare(&coalesce_arms[0], &coalesce_arms[1]),
        DeltaSummary::compare(&coalesce_arms[0], &coalesce_arms[2]),
        DeltaSummary::compare(&cancel_arms[0], &cancel_arms[1]),
        DeltaSummary::compare(&cancel_arms[0], &cancel_arms[2]),
    ];

    let mut arms = coalesce_arms;
    arms.extend(cancel_arms);

    let thresholds = ThresholdSpec {
        max_p99_p50_ratio: None,
        max_p99_inflation_pct: None,
        min_throughput_delta_pct: None,
        strict_enforcement: false,
    }
    .with_env_overrides();
    let violations: Vec<String> = deltas
        .iter()
        .flat_map(|delta| thresholds.evaluate(delta))
        .collect();
    let passed = violations.is_empty();

    let report = BenchmarkReport {
        schema: 1,
        test: "inflight_fill_sibling_sweep".to_string(),
        mode: scale.mode.to_string(),
        topology,
        arms,
        deltas,
        thresholds,
        violations,
        passed,
    };
    report.emit();
    report
}

fn measure_sibling_coalesce_tier(
    clock: &MonotonicClock,
    siblings: usize,
    waves: usize,
) -> ArmReport {
    let table = Arc::new(InflightFillTable::default());
    let mut ring = SampleRing::new(nz((waves * siblings).max(1)));
    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    let mut completed_waiters = 0u64;

    for wave in 0..waves {
        let key = format!("sweep-coalesce-{siblings}-{wave}");
        let FillAcquireOutcome::Claimed(leader) = table.acquire_or_subscribe(&key) else {
            panic!("leader must claim key");
        };
        let subscribed = Arc::new(Barrier::new(siblings + 1));
        let mut wake_ns = vec![0u64; siblings];

        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(siblings);
            for _ in 0..siblings {
                let table = Arc::clone(&table);
                let subscribed = Arc::clone(&subscribed);
                let key = key.clone();
                handles.push(scope.spawn(move || {
                    let FillAcquireOutcome::InFlight(waiter) = table.acquire_or_subscribe(&key)
                    else {
                        panic!("sibling must subscribe to in-flight leader");
                    };
                    subscribed.wait();
                    let status =
                        waiter.wait_until(Some(Instant::now() + Duration::from_secs(5)), None);
                    let done = clock.now();
                    assert_eq!(status, FillWaitStatus::Completed);
                    done
                }));
            }
            subscribed.wait();
            assert_eq!(table.waiter_count(&key), siblings);
            let t0 = clock.now();
            leader.complete();
            for (slot, handle) in wake_ns.iter_mut().zip(handles) {
                let done = handle.join().expect("sibling waiter thread");
                *slot = clock.delta_ns(t0, done);
            }
        });

        for elapsed in wake_ns {
            ring.record(elapsed);
            completed_waiters += 1;
        }
        assert!(table.is_empty(), "coalesced wave must drain table entry");
    }

    let wall_ns = clock.delta_ns(wall_start, clock.now());
    let p95_ns = percentile_ns(&ring, 0.95);
    ArmReport {
        arm: format!("coalesce_{siblings}_siblings"),
        working_set_bytes: waves * siblings * 64,
        latency: ring.summarize(wall_ns, completed_waiters),
        counters: counters.finish(completed_waiters, wall_ns),
        detail: json!({
            "siblings": siblings,
            "waves": waves,
            "completed_waiters": completed_waiters,
            "p95_ns": p95_ns,
        }),
    }
}

fn measure_sibling_cancel_fanout_tier(
    clock: &MonotonicClock,
    siblings: usize,
    waves: usize,
) -> ArmReport {
    let table = Arc::new(InflightFillTable::default());
    let mut ring = SampleRing::new(nz((waves * siblings).max(1)));
    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    let mut cancelled_waiters = 0u64;

    for wave in 0..waves {
        let key = format!("sweep-cancel-{siblings}-{wave}");
        let FillAcquireOutcome::Claimed(leader) = table.acquire_or_subscribe(&key) else {
            panic!("cancel leader must claim key");
        };
        let token = CancellationToken::new();
        let ready = Arc::new(Barrier::new(siblings + 1));
        let mut wake_ns = vec![0u64; siblings];

        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(siblings);
            for _ in 0..siblings {
                let table = Arc::clone(&table);
                let ready = Arc::clone(&ready);
                let token = token.clone();
                let key = key.clone();
                handles.push(scope.spawn(move || {
                    let FillAcquireOutcome::InFlight(waiter) = table.acquire_or_subscribe(&key)
                    else {
                        panic!("cancel sibling must subscribe to leader");
                    };
                    let cancel_flag = Arc::new(AtomicBool::new(false));
                    let wake = waiter.wake_handle();
                    let flag = Arc::clone(&cancel_flag);
                    let _guard = token
                        .register_sync_wakeup(move || {
                            flag.store(true, Ordering::Release);
                            wake.wake();
                        })
                        .expect("fresh token registers sync wakeup");
                    ready.wait();
                    let status = waiter.wait_until(
                        Some(Instant::now() + Duration::from_secs(5)),
                        Some(&cancel_flag),
                    );
                    let done = clock.now();
                    assert_eq!(status, FillWaitStatus::Cancelled);
                    done
                }));
            }
            ready.wait();
            thread::sleep(Duration::from_micros(50));
            let t0 = clock.now();
            token.cancel();
            for (slot, handle) in wake_ns.iter_mut().zip(handles) {
                let done = handle.join().expect("cancel sibling waiter thread");
                *slot = clock.delta_ns(t0, done);
            }
        });

        leader.abort();
        assert!(table.is_empty(), "aborted leader must drain table entry");
        for elapsed in wake_ns {
            ring.record(elapsed);
            cancelled_waiters += 1;
        }
    }

    let wall_ns = clock.delta_ns(wall_start, clock.now());
    let p95_ns = percentile_ns(&ring, 0.95);
    ArmReport {
        arm: format!("cancel_fanout_{siblings}_siblings"),
        working_set_bytes: waves * siblings * 64,
        latency: ring.summarize(wall_ns, cancelled_waiters),
        counters: counters.finish(cancelled_waiters, wall_ns),
        detail: json!({
            "siblings": siblings,
            "waves": waves,
            "cancelled_waiters": cancelled_waiters,
            "p95_ns": p95_ns,
        }),
    }
}

fn build_kv_page_layout(tokens: u64, layers: u32) -> PageLayout {
    const CHANNELS: u32 = 128;
    const F16_BYTES: u32 = 2;
    let row_bytes = CHANNELS * F16_BYTES;
    let k_bytes = u64::from(layers) * tokens * u64::from(row_bytes);
    let v_bytes = u64::from(layers) * tokens * u64::from(row_bytes);
    let payload_bytes = k_bytes + v_bytes;
    PageLayout {
        payload_bytes,
        components: vec![ComponentLayout {
            token_count: tokens,
            layer_count: layers,
            k_type: ValueType::F16,
            v_type: ValueType::F16,
            k_row_bytes: row_bytes,
            v_row_bytes: row_bytes,
            v_element_bytes: F16_BYTES,
            k_idx_row_bytes: 0,
            payload_offset: 0,
            payload_bytes,
            v_transposed: false,
        }],
    }
}

fn build_compressible_kv_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::with_capacity(len);
    let half_count = len / 2;
    let mut phase = (rng.next_u64() & 0xFF) as u16;
    for idx in 0..half_count {
        let lane = (idx % 128) as u16;
        let token_band = ((idx / 128) % 16) as u16;
        if idx.is_multiple_of(1024) {
            phase = (rng.next_u64() & 0x3F) as u16;
        }
        let sign = ((lane + token_band) & 1) << 15;
        let exp: u16 = 14 + ((lane / 64) & 1);
        let mantissa = ((lane * 3 + token_band * 5 + phase) & 0x03FF) & 0x03F0;
        let bits = sign | (exp << 10) | mantissa;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn build_incompressible_kv_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = SplitMix64::new(seed ^ 0xA5A5_5A5A_1234_5678);
    let mut out = Vec::with_capacity(len);
    let half_count = len / 2;
    for _ in 0..half_count {
        let raw = rng.next_u64();
        let sign = ((raw >> 63) as u16) << 15;
        let exp = (8u16 + ((raw >> 52) as u16 % 14)) << 10;
        let mantissa = (raw as u16) & 0x03FF;
        let bits = sign | exp | mantissa;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn throughput_mb_s(total_bytes: usize, wall_ns: u64) -> f64 {
    let secs = (wall_ns.max(1) as f64) / 1_000_000_000.0;
    (total_bytes as f64) / (1_048_576.0 * secs)
}

pub(crate) fn run_codec_throughput_and_crossover(scale: &PerfGapsScale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();
    let seed = resolve_fuzz_seed();
    let iters = resolve_fuzz_iters(scale.codec_iters);

    let layout = build_kv_page_layout(scale.codec_tokens, scale.codec_layers);
    let raw_len = usize::try_from(layout.payload_bytes).expect("page fits usize");
    let compressible = build_compressible_kv_bytes(raw_len, seed);
    let incompressible = build_incompressible_kv_bytes(raw_len, seed);

    let (tq_comp_enc, tq_comp_dec) =
        measure_turboquant_pair(&clock, "compressible", &layout, &compressible, iters);
    let (tq_incomp_enc, tq_incomp_dec) =
        measure_turboquant_pair(&clock, "incompressible", &layout, &incompressible, iters);
    let (cg_comp_enc, cg_comp_dec) =
        measure_cachegen_pair(&clock, "compressible", &layout, &compressible, iters);
    let (cg_incomp_enc, cg_incomp_dec) =
        measure_cachegen_pair(&clock, "incompressible", &layout, &incompressible, iters);

    let deltas = vec![
        DeltaSummary::compare(&tq_comp_enc, &cg_comp_enc),
        DeltaSummary::compare(&tq_comp_dec, &cg_comp_dec),
        DeltaSummary::compare(&tq_incomp_enc, &cg_incomp_enc),
        DeltaSummary::compare(&tq_incomp_dec, &cg_incomp_dec),
    ];

    let arms = vec![
        tq_comp_enc,
        tq_comp_dec,
        tq_incomp_enc,
        tq_incomp_dec,
        cg_comp_enc,
        cg_comp_dec,
        cg_incomp_enc,
        cg_incomp_dec,
    ];

    let thresholds = ThresholdSpec {
        max_p99_p50_ratio: None,
        max_p99_inflation_pct: None,
        min_throughput_delta_pct: None,
        strict_enforcement: false,
    }
    .with_env_overrides();
    let violations: Vec<String> = deltas
        .iter()
        .flat_map(|delta| thresholds.evaluate(delta))
        .collect();
    let passed = violations.is_empty();

    let report = BenchmarkReport {
        schema: 1,
        test: "codec_throughput_and_crossover".to_string(),
        mode: scale.mode.to_string(),
        topology,
        arms,
        deltas,
        thresholds,
        violations,
        passed,
    };
    report.emit();
    report
}

fn measure_turboquant_pair(
    clock: &MonotonicClock,
    pattern: &str,
    layout: &PageLayout,
    raw: &[u8],
    iters: usize,
) -> (ArmReport, ArmReport) {
    let mut enc_ring = SampleRing::new(nz(iters.max(1)));
    let enc_counters = HardwareCounterSession::start();
    let enc_wall_start = clock.now();
    let mut last_archive = Vec::new();
    for _ in 0..iters {
        let t0 = clock.now();
        let archive = encode_turboquant_page(layout, raw).expect("turboquant encode");
        enc_ring.record(clock.delta_ns(t0, clock.now()));
        last_archive = archive.bytes;
    }
    let enc_wall_ns = clock.delta_ns(enc_wall_start, clock.now());
    let wire_bytes = last_archive.len();
    let decoded_bytes = raw.len();
    let ratio = (wire_bytes as f64) / (decoded_bytes.max(1) as f64);
    let total_raw = decoded_bytes.saturating_mul(iters);

    let enc_report = ArmReport {
        arm: format!("turboquant_{pattern}_encode"),
        working_set_bytes: decoded_bytes,
        latency: enc_ring.summarize(enc_wall_ns, iters as u64),
        counters: enc_counters.finish(total_raw as u64, enc_wall_ns),
        detail: json!({
            "codec": "turboquant",
            "pattern": pattern,
            "direction": "encode",
            "iters": iters,
            "wire_bytes": wire_bytes,
            "decoded_bytes": decoded_bytes,
            "compression_ratio": ratio,
            "throughput_mb_s": throughput_mb_s(total_raw, enc_wall_ns),
            "p95_ns": percentile_ns(&enc_ring, 0.95),
        }),
    };

    let mut dec_ring = SampleRing::new(nz(iters.max(1)));
    let dec_counters = HardwareCounterSession::start();
    let dec_wall_start = clock.now();
    for _ in 0..iters {
        let t0 = clock.now();
        let decoded =
            decode_turboquant_page(&last_archive, decoded_bytes).expect("turboquant decode");
        dec_ring.record(clock.delta_ns(t0, clock.now()));
        assert_eq!(decoded.len(), decoded_bytes);
        black_box(&decoded);
    }
    let dec_wall_ns = clock.delta_ns(dec_wall_start, clock.now());

    let dec_report = ArmReport {
        arm: format!("turboquant_{pattern}_decode"),
        working_set_bytes: decoded_bytes,
        latency: dec_ring.summarize(dec_wall_ns, iters as u64),
        counters: dec_counters.finish(total_raw as u64, dec_wall_ns),
        detail: json!({
            "codec": "turboquant",
            "pattern": pattern,
            "direction": "decode",
            "iters": iters,
            "wire_bytes": wire_bytes,
            "decoded_bytes": decoded_bytes,
            "compression_ratio": ratio,
            "throughput_mb_s": throughput_mb_s(total_raw, dec_wall_ns),
            "p95_ns": percentile_ns(&dec_ring, 0.95),
        }),
    };

    (enc_report, dec_report)
}

fn measure_cachegen_pair(
    clock: &MonotonicClock,
    pattern: &str,
    layout: &PageLayout,
    raw: &[u8],
    iters: usize,
) -> (ArmReport, ArmReport) {
    let mut enc_ring = SampleRing::new(nz(iters.max(1)));
    let enc_counters = HardwareCounterSession::start();
    let enc_wall_start = clock.now();
    let mut last_archive = Vec::new();
    let mut tile_count = 0usize;
    for _ in 0..iters {
        let t0 = clock.now();
        let archive = encode_cachegen_page(layout, raw).expect("cachegen encode");
        enc_ring.record(clock.delta_ns(t0, clock.now()));
        tile_count = archive.tile_count;
        last_archive = archive.bytes;
    }
    let enc_wall_ns = clock.delta_ns(enc_wall_start, clock.now());
    let wire_bytes = last_archive.len();
    let decoded_bytes = raw.len();
    let ratio = (wire_bytes as f64) / (decoded_bytes.max(1) as f64);
    let total_raw = decoded_bytes.saturating_mul(iters);

    let enc_report = ArmReport {
        arm: format!("cachegen_{pattern}_encode"),
        working_set_bytes: decoded_bytes,
        latency: enc_ring.summarize(enc_wall_ns, iters as u64),
        counters: enc_counters.finish(total_raw as u64, enc_wall_ns),
        detail: json!({
            "codec": "cachegen",
            "pattern": pattern,
            "direction": "encode",
            "iters": iters,
            "tile_count": tile_count,
            "wire_bytes": wire_bytes,
            "decoded_bytes": decoded_bytes,
            "compression_ratio": ratio,
            "throughput_mb_s": throughput_mb_s(total_raw, enc_wall_ns),
            "p95_ns": percentile_ns(&enc_ring, 0.95),
        }),
    };

    let mut dec_ring = SampleRing::new(nz(iters.max(1)));
    let dec_counters = HardwareCounterSession::start();
    let dec_wall_start = clock.now();
    for _ in 0..iters {
        let t0 = clock.now();
        let decoded = decode_cachegen_page(&last_archive, decoded_bytes).expect("cachegen decode");
        dec_ring.record(clock.delta_ns(t0, clock.now()));
        assert_eq!(decoded.len(), decoded_bytes);
        black_box(&decoded);
    }
    let dec_wall_ns = clock.delta_ns(dec_wall_start, clock.now());

    let dec_report = ArmReport {
        arm: format!("cachegen_{pattern}_decode"),
        working_set_bytes: decoded_bytes,
        latency: dec_ring.summarize(dec_wall_ns, iters as u64),
        counters: dec_counters.finish(total_raw as u64, dec_wall_ns),
        detail: json!({
            "codec": "cachegen",
            "pattern": pattern,
            "direction": "decode",
            "iters": iters,
            "tile_count": tile_count,
            "wire_bytes": wire_bytes,
            "decoded_bytes": decoded_bytes,
            "compression_ratio": ratio,
            "throughput_mb_s": throughput_mb_s(total_raw, dec_wall_ns),
            "p95_ns": percentile_ns(&dec_ring, 0.95),
        }),
    };

    (enc_report, dec_report)
}

pub(crate) fn run_l3_tight_budget_eviction_churn(scale: &PerfGapsScale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();
    let seed = resolve_fuzz_seed();
    let waves = resolve_fuzz_iters(scale.l3_churn_waves);

    let (spill_arm, restore_arm) = measure_l3_tight_budget_churn(&clock, scale, waves, seed);
    let delta = DeltaSummary::compare(&spill_arm, &restore_arm);

    let thresholds = ThresholdSpec {
        max_p99_p50_ratio: None,
        max_p99_inflation_pct: None,
        min_throughput_delta_pct: None,
        strict_enforcement: false,
    }
    .with_env_overrides();
    let violations = thresholds.evaluate(&delta);
    let passed = violations.is_empty();

    let report = BenchmarkReport {
        schema: 1,
        test: "l3_tight_budget_eviction_churn".to_string(),
        mode: scale.mode.to_string(),
        topology,
        arms: vec![spill_arm, restore_arm],
        deltas: vec![delta],
        thresholds,
        violations,
        passed,
    };
    report.emit();
    report
}

fn measure_l3_tight_budget_churn(
    clock: &MonotonicClock,
    scale: &PerfGapsScale,
    waves: usize,
    seed: u64,
) -> (ArmReport, ArmReport) {
    let tempdir = ScopedTempDir::new("perf-gaps-l3-churn");
    let entry_bytes = scale.l3_entry_bytes;
    let cap_bytes = (scale.l3_budget_entries * entry_bytes) as u64;
    let store_budget = cap_bytes.saturating_mul(4);

    let manager = L3CacheManager::acquire(tempdir.path(), StoreLimits::new(store_budget, 0))
        .expect("acquire L3CacheManager");
    manager
        .update_model_limits(
            MODEL_ID,
            ModelLimits {
                budget_bytes: NonZeroU64::new(cap_bytes),
                low_water_percent: NonZeroU8::new(scale.l3_low_water_pct),
            },
        )
        .expect("apply tight per-model limits");
    let tier = manager.tier_for_model(
        MODEL_ID.to_string(),
        STATE_ID.to_string(),
        scale.l3_seg_bytes,
    );

    let mut rng = SplitMix64::new(seed);
    let mut oracle: BTreeMap<i32, Vec<u8>> = BTreeMap::new();
    let mut recent_ids: Vec<i32> = Vec::new();
    let mut next_id: i32 = 1;

    for _ in 0..scale.l3_budget_entries {
        let id = next_id;
        next_id += 1;
        let bytes = seeded_payload(&mut rng, entry_bytes);
        let payload = ExactStatePayload::full_state(bytes.clone());
        tier.spill(NAMESPACE, &[10, id], &payload, None, None)
            .expect("prefill tight L3");
        oracle.insert(id, bytes);
        recent_ids.push(id);
    }

    let usage_before = tier.store().usage().expect("usage before churn");
    let mut spill_ring = SampleRing::new(nz(waves.max(1)));
    let mut restore_ring = SampleRing::new(nz(waves.max(1)));
    let spill_counters = HardwareCounterSession::start();
    let wall_start = clock.now();

    let mut restore_hits = 0u64;
    let mut restore_misses = 0u64;
    let mut restore_wall_ns = 0u64;
    let mut spill_wall_ns = 0u64;

    for _ in 0..waves {
        let id = next_id;
        next_id += 1;
        let bytes = seeded_payload(&mut rng, entry_bytes);
        let payload = ExactStatePayload::full_state(bytes.clone());

        let t0 = clock.now();
        tier.spill(NAMESPACE, &[10, id], &payload, None, None)
            .expect("churn spill L3");
        let dt = clock.delta_ns(t0, clock.now());
        spill_ring.record(dt);
        spill_wall_ns = spill_wall_ns.saturating_add(dt);

        oracle.insert(id, bytes);
        recent_ids.push(id);
        if recent_ids.len() > scale.l3_budget_entries * 2 {
            recent_ids.remove(0);
        }

        let probe_idx = recent_ids.len().saturating_sub(1 + rng.next_usize(2));
        let probe_id = recent_ids[probe_idx];
        let r0 = clock.now();
        let located = tier
            .locate_longest(NAMESPACE, &[10, probe_id], 4)
            .expect("locate longest");
        if let Some(location) = located {
            let fill = tier.load(&location).expect("load live L3 entry");
            let rdt = clock.delta_ns(r0, clock.now());
            restore_ring.record(rdt);
            restore_wall_ns = restore_wall_ns.saturating_add(rdt);
            restore_hits += 1;
            let expected = oracle.get(&probe_id).expect("oracle has spilled id");
            let (actual, _) = fill
                .payload
                .full_state_bytes_timed()
                .expect("full state bytes");
            assert_eq!(
                actual.as_ref(),
                expected.as_slice(),
                "restored L3 bytes corrupted"
            );
        } else {
            let rdt = clock.delta_ns(r0, clock.now());
            restore_ring.record(rdt);
            restore_wall_ns = restore_wall_ns.saturating_add(rdt);
            restore_misses += 1;
        }
    }

    let total_wall_ns = clock.delta_ns(wall_start, clock.now());
    let usage_after = tier.store().usage().expect("usage after churn");
    let evicted_manifests = usage_after
        .evicted_manifests
        .saturating_sub(usage_before.evicted_manifests);
    assert!(
        evicted_manifests > 0,
        "tight budget churn must force real L3 evictions (cap={cap_bytes}, used={})",
        usage_after.used_bytes
    );
    assert!(
        restore_hits > 0,
        "tight budget churn must observe surviving hot restores"
    );

    let evictions_per_sec =
        (evicted_manifests as f64) / ((total_wall_ns.max(1) as f64) / 1_000_000_000.0);
    let bytes_spilled = (entry_bytes as u64).saturating_mul(waves as u64);
    let bytes_restored = (entry_bytes as u64).saturating_mul(restore_hits);

    let spill_report = ArmReport {
        arm: "l3_tight_budget_spill_evict".to_string(),
        working_set_bytes: cap_bytes as usize,
        latency: spill_ring.summarize(spill_wall_ns.max(1), waves as u64),
        counters: spill_counters.finish(bytes_spilled, spill_wall_ns.max(1)),
        detail: json!({
            "waves": waves,
            "entry_bytes": entry_bytes,
            "budget_bytes": cap_bytes,
            "low_water_pct": scale.l3_low_water_pct,
            "used_bytes_after": usage_after.used_bytes,
            "evicted_manifests": evicted_manifests,
            "evictions_per_sec": evictions_per_sec,
            "spill_mb_s": throughput_mb_s(bytes_spilled as usize, spill_wall_ns.max(1)),
            "p95_ns": percentile_ns(&spill_ring, 0.95),
        }),
    };

    let restore_counters = HardwareCounterSession::start();
    let restore_report = ArmReport {
        arm: "l3_tight_budget_restore_hot".to_string(),
        working_set_bytes: cap_bytes as usize,
        latency: restore_ring.summarize(
            restore_wall_ns.max(1),
            (restore_hits + restore_misses).max(1),
        ),
        counters: restore_counters.finish(bytes_restored, restore_wall_ns.max(1)),
        detail: json!({
            "waves": waves,
            "restore_hits": restore_hits,
            "restore_misses": restore_misses,
            "restore_mb_s": throughput_mb_s(bytes_restored as usize, restore_wall_ns.max(1)),
            "p95_ns": percentile_ns(&restore_ring, 0.95),
        }),
    };

    (spill_report, restore_report)
}

fn seeded_payload(rng: &mut SplitMix64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let (chunks, rem) = out.as_chunks_mut::<8>();
    for chunk in chunks {
        *chunk = rng.next_u64().to_le_bytes();
    }
    if !rem.is_empty() {
        let tail = rng.next_u64().to_le_bytes();
        rem.copy_from_slice(&tail[..rem.len()]);
    }
    out
}
