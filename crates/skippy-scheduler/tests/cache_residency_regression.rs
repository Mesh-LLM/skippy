//! Permanent L3/SLC cache-residency, L2/L3 tier, and tail-latency regression suite.
//!
//! Fast CI-safe smoke tests run by default under `just test` / `cargo test`.
//! Full hardware-scale microbenchmarks are gated behind `#[ignore]` so shared
//! CI runners stay flake-free while remaining one command away via
//! `just cache-residency-bench` (or `just cache-residency-bench-counters`).

#[path = "cache_residency/cache_hierarchy_fuzz.rs"]
mod cache_hierarchy_fuzz;
#[path = "cache_residency/clock.rs"]
mod clock;
#[path = "cache_residency/concurrency_fuzz.rs"]
mod concurrency_fuzz;
#[path = "cache_residency/correctness_fuzz.rs"]
mod correctness_fuzz;
#[path = "cache_residency/counters.rs"]
mod counters;
#[path = "cache_residency/l2_tier.rs"]
mod l2_tier;
#[path = "cache_residency/l3_external_deletion_chaos.rs"]
mod l3_external_deletion_chaos;
#[path = "cache_residency/l3_tier.rs"]
mod l3_tier;
#[path = "cache_residency/metrics.rs"]
mod metrics;
#[path = "cache_residency/model_families_fuzz.rs"]
mod model_families_fuzz;
#[path = "cache_residency/mooncake_trace.rs"]
mod mooncake_trace;
#[path = "cache_residency/noisy_neighbor.rs"]
mod noisy_neighbor;
#[path = "cache_residency/perf_gaps_bench.rs"]
mod perf_gaps_bench;
#[path = "cache_residency/platform.rs"]
mod platform;
#[path = "cache_residency/residency_dispatch.rs"]
mod residency_dispatch;
#[path = "cache_residency/restore_v2.rs"]
mod restore_v2;
#[path = "cache_residency/security_fuzz.rs"]
mod security_fuzz;
#[path = "cache_residency/set_aliasing.rs"]
mod set_aliasing;

use std::num::NonZeroUsize;

use cache_hierarchy_fuzz::HierarchyFuzzScale;
use clock::{MonotonicClock, SampleRing};
use concurrency_fuzz::ConcurrencyFuzzScale;
use correctness_fuzz::CorrectnessFuzzScale;
use l2_tier::L2TierScale;
use l3_external_deletion_chaos::ExternalDeletionChaosScale;
use l3_tier::L3TierScale;
use metrics::{DeltaSummary, ThresholdSpec};
use model_families_fuzz::ModelFamilyFuzzScale;
use perf_gaps_bench::PerfGapsScale;
use platform::CacheTopology;
use restore_v2::RestoreV2Scale;
use security_fuzz::SecurityFuzzScale;

#[test]
fn ring_buffer_records_percentiles_and_enforces_thresholds() {
    let clock = MonotonicClock::new();
    let t0 = clock.now();
    let t1 = clock.now();
    assert!(clock.delta_ns(t0, t1) < 1_000_000_000);

    let mut ring = SampleRing::new(NonZeroUsize::new(100).expect("non-zero"));
    for i in 1..=120u64 {
        ring.record(i * 10);
    }
    assert_eq!(ring.len(), 100);
    let summary = ring.summarize(1_000_000, 100);
    assert_eq!(summary.samples, 100);
    assert_eq!(summary.min_ns, 210);
    assert_eq!(summary.max_ns, 1200);
    assert_eq!(summary.p50_ns, 700);
    assert_eq!(summary.p99_ns, 1190);
    assert_eq!(summary.p999_ns, 1200);
    assert!(summary.p99_p50_ratio > 1.6 && summary.p99_p50_ratio < 1.8);

    ring.reset();
    assert_eq!(ring.len(), 0);

    let delta = DeltaSummary {
        baseline_arm: "base".into(),
        candidate_arm: "cand".into(),
        p50_inflation_pct: 10.0,
        p99_inflation_pct: 45.0,
        throughput_delta_pct: -20.0,
        p99_p50_ratio_baseline: 1.2,
        p99_p50_ratio_candidate: 4.0,
    };
    let strict = ThresholdSpec {
        max_p99_p50_ratio: Some(3.0),
        max_p99_inflation_pct: Some(30.0),
        min_throughput_delta_pct: Some(-10.0),
        strict_enforcement: true,
    };
    let violations = strict.evaluate(&delta);
    assert_eq!(violations.len(), 3);
}

#[test]
fn noisy_neighbor_eviction_ci_smoke() {
    let report = noisy_neighbor::run(noisy_neighbor::NoisyNeighborParams::ci_smoke());
    assert_eq!(report.arms.len(), 2);
    assert_eq!(report.deltas.len(), 1);
    assert!(report.arms.iter().all(|arm| arm.latency.samples == 32));
    assert!(
        report.arms[1].detail["neighbor_spill_waves"]
            .as_u64()
            .unwrap_or(0)
            >= 1
    );
}

#[test]
fn cache_set_aliasing_ci_smoke() {
    let report = set_aliasing::run(set_aliasing::SetAliasingParams::ci_smoke());
    assert_eq!(report.arms.len(), 6);
    assert_eq!(report.deltas.len(), 3);
    assert!(report.arms.iter().all(|arm| arm.latency.samples == 16));
}

#[test]
fn residency_blind_dispatch_ci_smoke() {
    let report = residency_dispatch::run(residency_dispatch::ResidencyDispatchParams::ci_smoke());
    assert_eq!(report.arms.len(), 2);
    assert_eq!(report.deltas.len(), 1);
    for arm in &report.arms {
        assert!(arm.latency.samples > 0);
        assert!(arm.detail["cold_tasks_completed"].as_u64().unwrap_or(0) >= 1);
    }
}

#[test]
fn l2_tier_microbenchmarks_ci_smoke() {
    let scale = L2TierScale::ci_smoke();
    assert_eq!(
        l2_tier::run_admit_payload_prefix_sharing(&scale).arms.len(),
        2
    );
    assert_eq!(l2_tier::run_evict_churn_under_budget(&scale).arms.len(), 2);
    assert_eq!(l2_tier::run_hit_to_payload_and_as_cow(&scale).arms.len(), 3);
    assert_eq!(
        l2_tier::run_concurrent_get_vs_admit_contention(&scale)
            .arms
            .len(),
        2
    );
}

#[test]
fn l3_tier_microbenchmarks_ci_smoke() {
    let scale = L3TierScale::ci_smoke();
    assert_eq!(l3_tier::run_chained_commit_and_index(&scale).arms.len(), 2);
    assert_eq!(l3_tier::run_eviction_low_water_and_gc(&scale).arms.len(), 2);
    assert_eq!(l3_tier::run_packed_restore_assemble(&scale).arms.len(), 2);
    assert_eq!(
        l3_tier::run_shutdown_flush_rank_and_budget(&scale)
            .arms
            .len(),
        4
    );
}

#[test]
fn mooncake_trace_replay_ci_smoke() {
    let report = mooncake_trace::run(mooncake_trace::MooncakeReplayParams::ci_smoke());
    assert_eq!(report.arms.len(), 2);
    assert_eq!(report.deltas.len(), 1);
    assert_eq!(
        report.arms[0].detail["requests_replayed"]
            .as_u64()
            .unwrap_or(0),
        20
    );
}

#[test]
fn restore_v2_microbenchmarks_ci_smoke() {
    let scale = RestoreV2Scale::ci_smoke();
    assert_eq!(
        restore_v2::run_inflight_fill_sibling_coalescing_and_cancel(&scale)
            .arms
            .len(),
        3
    );
    assert_eq!(
        restore_v2::run_step_plan_import_bus_topology_pacing(&scale)
            .arms
            .len(),
        3
    );
    assert_eq!(
        restore_v2::run_l3_invalidate_manifest_latency(&scale)
            .arms
            .len(),
        2
    );
}

#[test]
fn l3_disk_auto_fuzz_ci_smoke() {
    let report = restore_v2::run_l3_disk_auto_fuzz(&RestoreV2Scale::ci_smoke());
    assert_eq!(report.arms.len(), 1);
    assert!(report.passed);
}

#[test]
fn cache_hierarchy_fuzz_ci_smoke() {
    let scale = HierarchyFuzzScale::ci_smoke();
    assert!(cache_hierarchy_fuzz::run_l1_radix_blob_activation_fuzz(&scale).passed);
    assert!(cache_hierarchy_fuzz::run_l2_tier_concurrent_fuzz(&scale).passed);
    assert!(cache_hierarchy_fuzz::run_l3_disk_auto_lifecycle_fuzz(&scale).passed);
    assert!(cache_hierarchy_fuzz::run_l1_l2_l3_hierarchy_fuzz(&scale).passed);
}

#[test]
fn l3_external_deletion_chaos_ci_smoke() {
    let report = l3_external_deletion_chaos::run_l3_external_deletion_chaos(
        &ExternalDeletionChaosScale::ci_smoke(),
    );
    assert_eq!(report.arms.len(), 1);
    assert!(report.passed);
}

#[test]
fn security_fuzz_ci_smoke() {
    let report = security_fuzz::run_security_fuzz(&SecurityFuzzScale::ci_smoke());
    assert_eq!(report.arms.len(), 1);
    assert!(report.passed);
}

#[test]
fn correctness_fuzz_ci_smoke() {
    let report = correctness_fuzz::run_correctness_fuzz(&CorrectnessFuzzScale::ci_smoke());
    assert_eq!(report.arms.len(), 1);
    assert!(report.passed);
}

#[test]
fn concurrency_fuzz_ci_smoke() {
    let report = concurrency_fuzz::run_concurrency_fuzz(&ConcurrencyFuzzScale::ci_smoke());
    assert_eq!(report.arms.len(), 1);
    assert!(report.passed);
}

#[test]
fn model_families_fuzz_ci_smoke() {
    let report = model_families_fuzz::run_model_families_fuzz(&ModelFamilyFuzzScale::ci_smoke());
    assert_eq!(report.arms.len(), 1);
    assert!(report.passed);
}

#[test]
fn model_families_perf_ci_smoke() {
    let report =
        model_families_fuzz::run_model_families_perf_bench(&ModelFamilyFuzzScale::ci_smoke());
    assert_eq!(report.arms.len(), 8);
    assert!(report.passed);
}

#[test]
fn inflight_fill_sibling_sweep_ci_smoke() {
    let report = perf_gaps_bench::run_inflight_fill_sibling_sweep(&PerfGapsScale::ci_smoke());
    assert_eq!(report.arms.len(), 6);
    assert_eq!(report.deltas.len(), 4);
    assert!(report.passed);
}

#[test]
fn codec_throughput_and_crossover_ci_smoke() {
    let report = perf_gaps_bench::run_codec_throughput_and_crossover(&PerfGapsScale::ci_smoke());
    assert_eq!(report.arms.len(), 8);
    assert_eq!(report.deltas.len(), 4);
    assert!(report.passed);
}

#[test]
fn l3_tight_budget_eviction_churn_ci_smoke() {
    let report = perf_gaps_bench::run_l3_tight_budget_eviction_churn(&PerfGapsScale::ci_smoke());
    assert_eq!(report.arms.len(), 2);
    assert_eq!(report.deltas.len(), 1);
    assert!(report.passed);
}

#[test]
#[ignore = "Mooncake trace replay benchmark; override via SKIPPY_BENCH_MOONCAKE_TRACE"]
fn bench_mooncake_trace_replay() {
    let report = mooncake_trace::run(mooncake_trace::MooncakeReplayParams::full_hardware());
    assert_eq!(report.arms.len(), 2);
    report.assert_thresholds();
}

#[test]
#[ignore = "hardware L3/SLC microbenchmark; run via `just cache-residency-bench`"]
fn bench_noisy_neighbor_eviction() {
    let topology = CacheTopology::detect();
    let report = noisy_neighbor::run(noisy_neighbor::NoisyNeighborParams::full_hardware(
        &topology,
    ));
    assert_eq!(report.arms.len(), 2);
    assert!(
        report.arms[1].detail["neighbor_bytes_streamed"]
            .as_u64()
            .unwrap_or(0)
            >= report.topology.llc_bytes as u64,
        "noisy neighbor must stream >100% of LLC"
    );
    report.assert_thresholds();
}

#[test]
#[ignore = "hardware L3/SLC microbenchmark; run via `just cache-residency-bench`"]
fn bench_cache_set_aliasing() {
    let topology = CacheTopology::detect();
    let report = set_aliasing::run(set_aliasing::SetAliasingParams::full_hardware(&topology));
    assert_eq!(report.arms.len(), 6);
    assert_eq!(report.deltas.len(), 3);
    report.assert_thresholds();
}

#[test]
#[ignore = "hardware L3/SLC microbenchmark; run via `just cache-residency-bench`"]
fn bench_residency_blind_dispatch() {
    let topology = CacheTopology::detect();
    let report = residency_dispatch::run(
        residency_dispatch::ResidencyDispatchParams::full_hardware(&topology),
    );
    assert_eq!(report.arms.len(), 2);
    assert!(
        report.arms[1].detail["cold_tasks_completed"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "residency-aware async staging must drain cold tasks without starvation"
    );
    report.assert_thresholds();
}

#[test]
#[ignore = "L2 host-RAM microbenchmark; run via `just cache-residency-bench`"]
fn bench_l2_admit_payload_prefix_sharing() {
    let report = l2_tier::run_admit_payload_prefix_sharing(&L2TierScale::full_hardware());
    assert_eq!(report.arms.len(), 2);
    report.assert_thresholds();
}

#[test]
#[ignore = "L2 host-RAM microbenchmark; run via `just cache-residency-bench`"]
fn bench_l2_evict_churn_under_budget() {
    let report = l2_tier::run_evict_churn_under_budget(&L2TierScale::full_hardware());
    assert_eq!(report.arms.len(), 2);
    report.assert_thresholds();
}

#[test]
#[ignore = "L2 host-RAM microbenchmark; run via `just cache-residency-bench`"]
fn bench_l2_hit_to_payload_and_as_cow() {
    let report = l2_tier::run_hit_to_payload_and_as_cow(&L2TierScale::full_hardware());
    assert_eq!(report.arms.len(), 3);
    report.assert_thresholds();
}

#[test]
#[ignore = "L2 host-RAM microbenchmark; run via `just cache-residency-bench`"]
fn bench_l2_concurrent_get_vs_admit_contention() {
    let report = l2_tier::run_concurrent_get_vs_admit_contention(&L2TierScale::full_hardware());
    assert_eq!(report.arms.len(), 2);
    report.assert_thresholds();
}

#[test]
#[ignore = "L3 disk-tier microbenchmark; run via `just cache-residency-bench`"]
fn bench_l3_chained_commit_and_index() {
    let report = l3_tier::run_chained_commit_and_index(&L3TierScale::full_hardware());
    assert_eq!(report.arms.len(), 2);
    report.assert_thresholds();
}

#[test]
#[ignore = "L3 disk-tier microbenchmark; run via `just cache-residency-bench`"]
fn bench_l3_eviction_low_water_and_gc() {
    let report = l3_tier::run_eviction_low_water_and_gc(&L3TierScale::full_hardware());
    assert_eq!(report.arms.len(), 2);
    report.assert_thresholds();
}

#[test]
#[ignore = "L3 disk-tier microbenchmark; run via `just cache-residency-bench`"]
fn bench_l3_packed_restore_assemble() {
    let report = l3_tier::run_packed_restore_assemble(&L3TierScale::full_hardware());
    assert_eq!(report.arms.len(), 2);
    report.assert_thresholds();
}

#[test]
#[ignore = "L3 disk-tier microbenchmark; run via `just cache-residency-bench`"]
fn bench_l3_shutdown_flush_rank_and_budget() {
    let report = l3_tier::run_shutdown_flush_rank_and_budget(&L3TierScale::full_hardware());
    assert_eq!(report.arms.len(), 4);
    report.assert_thresholds();
}

#[test]
#[ignore = "scheduler-restore-v2 concurrency microbenchmark; run via `just cache-residency-bench`"]
fn bench_inflight_fill_sibling_coalescing_and_cancel() {
    let report = restore_v2::run_inflight_fill_sibling_coalescing_and_cancel(
        &RestoreV2Scale::full_hardware(),
    );
    assert_eq!(report.arms.len(), 3);
    report.assert_thresholds();
}

#[test]
#[ignore = "scheduler-restore-v2 bus-topology pacing microbenchmark; run via `just cache-residency-bench`"]
fn bench_step_plan_import_bus_topology_pacing() {
    let report =
        restore_v2::run_step_plan_import_bus_topology_pacing(&RestoreV2Scale::full_hardware());
    assert_eq!(report.arms.len(), 3);
    report.assert_thresholds();
}

#[test]
#[ignore = "scheduler-restore-v2 L3 invalidation microbenchmark; run via `just cache-residency-bench`"]
fn bench_l3_invalidate_manifest_latency() {
    let report = restore_v2::run_l3_invalidate_manifest_latency(&RestoreV2Scale::full_hardware());
    assert_eq!(report.arms.len(), 2);
    report.assert_thresholds();
}

#[test]
#[ignore = "seeded --kv-cache-disk auto fuzz microbenchmark; override seed via SKIPPY_BENCH_FUZZ_SEED"]
fn bench_l3_disk_auto_fuzz() {
    let report = restore_v2::run_l3_disk_auto_fuzz(&RestoreV2Scale::full_hardware());
    assert_eq!(report.arms.len(), 1);
    report.assert_thresholds();
}

#[test]
#[ignore = "seeded L1 radix + blob + activation cache fuzz; override via SKIPPY_BENCH_FUZZ_SEED / SKIPPY_BENCH_FUZZ_ITERS"]
fn bench_l1_radix_blob_activation_fuzz() {
    let report = cache_hierarchy_fuzz::run_l1_radix_blob_activation_fuzz(
        &HierarchyFuzzScale::full_hardware(),
    );
    assert_eq!(report.arms.len(), 1);
    report.assert_thresholds();
}

#[test]
#[ignore = "seeded L2 concurrent tier fuzz; override via SKIPPY_BENCH_FUZZ_SEED / SKIPPY_BENCH_FUZZ_ITERS"]
fn bench_l2_tier_concurrent_fuzz() {
    let report =
        cache_hierarchy_fuzz::run_l2_tier_concurrent_fuzz(&HierarchyFuzzScale::full_hardware());
    assert_eq!(report.arms.len(), 1);
    report.assert_thresholds();
}

#[test]
#[ignore = "seeded L3 disk-auto lifecycle fuzz; override via SKIPPY_BENCH_FUZZ_SEED / SKIPPY_BENCH_FUZZ_ITERS"]
fn bench_l3_disk_auto_lifecycle_fuzz() {
    let report =
        cache_hierarchy_fuzz::run_l3_disk_auto_lifecycle_fuzz(&HierarchyFuzzScale::full_hardware());
    assert_eq!(report.arms.len(), 1);
    report.assert_thresholds();
}

#[test]
#[ignore = "seeded L1<->L2<->L3 oracle state-machine fuzz; override via SKIPPY_BENCH_FUZZ_SEED / SKIPPY_BENCH_FUZZ_ITERS"]
fn bench_l1_l2_l3_hierarchy_fuzz() {
    let report =
        cache_hierarchy_fuzz::run_l1_l2_l3_hierarchy_fuzz(&HierarchyFuzzScale::full_hardware());
    assert_eq!(report.arms.len(), 1);
    report.assert_thresholds();
}

#[test]
#[ignore = "seeded L3 external deletion chaos/fuzz (Cases A-F); override via SKIPPY_BENCH_FUZZ_SEED / SKIPPY_BENCH_FUZZ_ITERS"]
fn bench_l3_external_deletion_chaos_fuzz() {
    let report = l3_external_deletion_chaos::run_l3_external_deletion_chaos(
        &ExternalDeletionChaosScale::full_hardware(),
    );
    assert_eq!(report.arms.len(), 1);
    report.assert_thresholds();
}

#[test]
#[ignore = "seeded security fuzzer (traversal, OOM/overflow, symlink TOCTOU, collisions); override via SKIPPY_BENCH_FUZZ_SEED / SKIPPY_BENCH_FUZZ_ITERS"]
fn bench_security_fuzz() {
    let report = security_fuzz::run_security_fuzz(&SecurityFuzzScale::full_hardware());
    assert_eq!(report.arms.len(), 1);
    report.assert_thresholds();
}

#[test]
#[ignore = "seeded correctness oracle fuzzer (StepPlan, codecs, L2/L3 coherence, disk_policy); override via SKIPPY_BENCH_FUZZ_SEED / SKIPPY_BENCH_FUZZ_ITERS"]
fn bench_correctness_fuzz() {
    let report = correctness_fuzz::run_correctness_fuzz(&CorrectnessFuzzScale::full_hardware());
    assert_eq!(report.arms.len(), 1);
    report.assert_thresholds();
}

#[test]
#[ignore = "seeded multi-thread concurrency fuzzer (L3 invalidate/spill GC, CancellationToken, InflightFillTable); override via SKIPPY_BENCH_FUZZ_SEED / SKIPPY_BENCH_FUZZ_ITERS"]
fn bench_concurrency_fuzz() {
    let report = concurrency_fuzz::run_concurrency_fuzz(&ConcurrencyFuzzScale::full_hardware());
    assert_eq!(report.arms.len(), 1);
    report.assert_thresholds();
}

#[test]
#[ignore = "seeded model-family behaviour & edge-case fuzzer; override via SKIPPY_BENCH_FUZZ_SEED / SKIPPY_BENCH_FUZZ_ITERS"]
fn bench_model_families_fuzz() {
    let report =
        model_families_fuzz::run_model_families_fuzz(&ModelFamilyFuzzScale::full_hardware());
    assert_eq!(report.arms.len(), 1);
    report.assert_thresholds();
}

#[test]
#[ignore = "full-scale model-family performance suite (8 families); run via `just cache-residency-bench`"]
fn bench_model_families_perf() {
    let report =
        model_families_fuzz::run_model_families_perf_bench(&ModelFamilyFuzzScale::full_hardware());
    assert_eq!(report.arms.len(), 8);
    report.assert_thresholds();
}

#[test]
#[ignore = "full hardware-scale 4/8/16-sibling coalescing & cancel sweep; run via `just cache-residency-bench`"]
fn bench_inflight_fill_sibling_sweep() {
    let report = perf_gaps_bench::run_inflight_fill_sibling_sweep(&PerfGapsScale::full_hardware());
    assert_eq!(report.arms.len(), 6);
    report.assert_thresholds();
}

#[test]
#[ignore = "full hardware-scale TurboQuant vs CacheGen multi-MiB crossover benchmark; run via `just cache-residency-bench`"]
fn bench_codec_throughput_and_crossover() {
    let report =
        perf_gaps_bench::run_codec_throughput_and_crossover(&PerfGapsScale::full_hardware());
    assert_eq!(report.arms.len(), 8);
    report.assert_thresholds();
}

#[test]
#[ignore = "full hardware-scale L3 tight-budget eviction & GC churn benchmark; run via `just cache-residency-bench`"]
fn bench_l3_tight_budget_eviction_churn() {
    let report =
        perf_gaps_bench::run_l3_tight_budget_eviction_churn(&PerfGapsScale::full_hardware());
    assert_eq!(report.arms.len(), 2);
    report.assert_thresholds();
}
