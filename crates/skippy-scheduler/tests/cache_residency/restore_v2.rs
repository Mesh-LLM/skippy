use std::hint::black_box;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::json;
use skippy_cache::cachegen::archive::{
    ComponentLayout, PageLayout, ValueType, encode_page as encode_cachegen_page,
};
use skippy_cache::disk_policy::{
    DiskCacheBudget, acquire_disk_cache, auto_budget_from_space, parse_disk_budget,
};
use skippy_cache::{
    ChainRef, ChainedDelta, ExactStatePayload, FillAcquireOutcome, FillWaitStatus, GeometryBlock,
    GeometryKind, InflightFillTable, KvArchiveCodec, KvArchivePayload, L3CacheManager,
    PayloadGeometry, StoreLimits, segment_digest,
};
use skippy_inference_api::CancellationToken;
use skippy_scheduler::step_plan::{
    ActiveBusTransfer, BusTopology, CacheCapturePolicy, CacheIoCostTerms, CacheRestoreShape,
    ChunkGrid, DeviceImportOffer, DurableCandidate, FixedStepCost, GeneratingRequest,
    GenerationMode, MinChunk, PrefixKey, RestoreCandidateView, RestorePolicy, RestorePricingPhase,
    StallCap, StepCostTerms, StepImportOutcome, StepLimits, StepPlan, StepTokens, StepView,
    TransferDirection, TransferHoldReason, Ubatch, plan_restore_candidates,
};

use super::clock::{MonotonicClock, SampleRing};
use super::counters::HardwareCounterSession;
use super::metrics::{ArmReport, BenchmarkReport, DeltaSummary, ThresholdSpec};
use super::platform::{
    CacheTopology, ScopedTempDir, ThreadRole, apply_thread_placement, deterministic_bytes,
};

const MODEL_ID: &str = "restore-v2-bench-model";
const STATE_ID: &str = "restore-v2-bench-state";
const NAMESPACE: &str = "restore-v2-bench-ns";
const DEFAULT_FUZZ_SEED: u64 = 0x534B_4950_5059_A070;
const AUTO_MAX_BUDGET_BYTES: u64 = 64 * 1024 * 1024 * 1024;
const MIB: u64 = 1_048_576;
const GIB: u64 = 1024 * 1024 * 1024;

pub(crate) struct RestoreV2Scale {
    pub(crate) mode: &'static str,
    pub(crate) uncontended_iters: usize,
    pub(crate) coalescing_waves: usize,
    pub(crate) cancel_waves: usize,
    pub(crate) plan_iters: usize,
    pub(crate) populated_manifests: usize,
    pub(crate) invalidate_iters: usize,
    pub(crate) payload_bytes: usize,
    pub(crate) fuzz_steps: usize,
}

impl RestoreV2Scale {
    pub(crate) fn ci_smoke() -> Self {
        Self {
            mode: "ci-smoke",
            uncontended_iters: 256,
            coalescing_waves: 16,
            cancel_waves: 16,
            plan_iters: 256,
            populated_manifests: 16,
            invalidate_iters: 8,
            payload_bytes: 16 * 1024,
            fuzz_steps: 48,
        }
    }

    pub(crate) fn full_hardware() -> Self {
        Self {
            mode: "full-hardware",
            uncontended_iters: 4096,
            coalescing_waves: 128,
            cancel_waves: 128,
            plan_iters: 4096,
            populated_manifests: 64,
            invalidate_iters: 32,
            payload_bytes: 64 * 1024,
            fuzz_steps: 256,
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

fn nz(v: usize) -> NonZeroUsize {
    NonZeroUsize::new(v).expect("non-zero usize")
}

fn default_step_limits(pool_room_tokens: Option<usize>) -> StepLimits {
    StepLimits {
        lanes: nz(4),
        step_tokens: StepTokens::new(nz(2048)),
        grid: ChunkGrid::new(nz(512)),
        min_chunk: MinChunk::new(nz(64)),
        pool_room_tokens,
        max_prompts: Some(nz(4)),
        verify_batch: None,
    }
}

fn generating_lanes(count: usize, context_tokens: usize) -> Vec<GeneratingRequest> {
    (0..count)
        .map(|_| GeneratingRequest {
            produced: 32,
            since_last_token: Duration::from_millis(12),
            output_bound: None,
            context_tokens,
            mode: GenerationMode::Serial,
        })
        .collect()
}

fn import_offer(order: u64, prefix: u64, mib: u64, kv_room_tokens: usize) -> DeviceImportOffer {
    DeviceImportOffer {
        order,
        prefix: PrefixKey(prefix),
        tokens: nz(4096),
        kv_room_tokens,
        shape: CacheRestoreShape::uniform(mib * MIB, 0),
    }
}

fn wait_with_reactive_cancel(
    waiter: skippy_cache::FillWaiter,
    token: &CancellationToken,
    deadline: Instant,
) -> FillWaitStatus {
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let wake = waiter.wake_handle();
    let flag = Arc::clone(&cancel_flag);
    let _guard = match token.register_sync_wakeup(move || {
        flag.store(true, Ordering::Release);
        wake.wake();
    }) {
        Some(guard) => guard,
        None => return FillWaitStatus::Cancelled,
    };
    waiter.wait_until(Some(deadline), Some(&cancel_flag))
}

pub(crate) fn run_inflight_fill_sibling_coalescing_and_cancel(
    scale: &RestoreV2Scale,
) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();

    let uncontended = measure_uncontended_fill(&clock, scale.uncontended_iters);
    let coalesced = measure_sibling_coalescing(&clock, scale.coalescing_waves);
    let cancelled = measure_reactive_cancel(&clock, scale.cancel_waves);

    assert!(
        cancelled.latency.p50_ns < 5_000_000,
        "reactive cancellation p50 must stay well below 10ms polling (got {} ns)",
        cancelled.latency.p50_ns
    );

    let delta_coalesce = DeltaSummary::compare(&uncontended, &coalesced);
    let delta_cancel = DeltaSummary::compare(&uncontended, &cancelled);
    let thresholds = ThresholdSpec {
        max_p99_p50_ratio: None,
        max_p99_inflation_pct: None,
        min_throughput_delta_pct: None,
        strict_enforcement: false,
    }
    .with_env_overrides();
    let mut violations = thresholds.evaluate(&delta_coalesce);
    violations.extend(thresholds.evaluate(&delta_cancel));
    let passed = violations.is_empty();

    let report = BenchmarkReport {
        schema: 1,
        test: "inflight_fill_sibling_coalescing_and_cancel".to_string(),
        mode: scale.mode.to_string(),
        topology,
        arms: vec![uncontended, coalesced, cancelled],
        deltas: vec![delta_coalesce, delta_cancel],
        thresholds,
        violations,
        passed,
    };
    report.emit();
    report
}

fn measure_uncontended_fill(clock: &MonotonicClock, iters: usize) -> ArmReport {
    let table = Arc::new(InflightFillTable::default());
    let mut ring = SampleRing::new(nz(iters.max(1)));
    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    for i in 0..iters {
        let key = format!("manifest-uncontended-{i}");
        let t0 = clock.now();
        let FillAcquireOutcome::Claimed(leader) = table.acquire_or_subscribe(&key) else {
            panic!("uncontended key must claim leadership");
        };
        leader.complete();
        ring.record(clock.delta_ns(t0, clock.now()));
    }
    let wall_ns = clock.delta_ns(wall_start, clock.now());
    assert!(table.is_empty(), "uncontended fills must leave table empty");

    ArmReport {
        arm: "uncontended_claim_complete".to_string(),
        working_set_bytes: iters * 64,
        latency: ring.summarize(wall_ns, iters as u64),
        counters: counters.finish(iters as u64, wall_ns),
        detail: json!({
            "iters": iters,
            "saturated_count": table.saturated_count(),
        }),
    }
}

fn measure_sibling_coalescing(clock: &MonotonicClock, waves: usize) -> ArmReport {
    const SIBLINGS: usize = 4;
    let table = Arc::new(InflightFillTable::default());
    let mut ring = SampleRing::new(nz((waves * SIBLINGS).max(1)));
    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    let mut completed_waiters = 0u64;

    for wave in 0..waves {
        let key = format!("manifest-coalesce-{wave}");
        let FillAcquireOutcome::Claimed(leader) = table.acquire_or_subscribe(&key) else {
            panic!("wave leader must claim leadership");
        };
        let subscribed = Arc::new(Barrier::new(SIBLINGS + 1));
        let mut wake_ns = [0u64; SIBLINGS];

        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(SIBLINGS);
            for _ in 0..SIBLINGS {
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
            assert_eq!(table.waiter_count(&key), SIBLINGS);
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
    ArmReport {
        arm: "contended_4sibling_coalescing".to_string(),
        working_set_bytes: waves * SIBLINGS * 64,
        latency: ring.summarize(wall_ns, completed_waiters),
        counters: counters.finish(completed_waiters, wall_ns),
        detail: json!({
            "waves": waves,
            "siblings_per_wave": SIBLINGS,
            "completed_waiters": completed_waiters,
        }),
    }
}

fn measure_reactive_cancel(clock: &MonotonicClock, waves: usize) -> ArmReport {
    let table = Arc::new(InflightFillTable::default());
    let mut ring = SampleRing::new(nz(waves.max(1)));
    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    let mut cancelled_count = 0u64;

    for wave in 0..waves {
        let key = format!("manifest-cancel-{wave}");
        let FillAcquireOutcome::Claimed(leader) = table.acquire_or_subscribe(&key) else {
            panic!("cancel wave leader must claim leadership");
        };
        let token = CancellationToken::new();
        let ready = Arc::new(Barrier::new(2));

        let elapsed = thread::scope(|scope| {
            let table = Arc::clone(&table);
            let ready_waiter = Arc::clone(&ready);
            let token_waiter = token.clone();
            let key_waiter = key.clone();
            let handle = scope.spawn(move || {
                let FillAcquireOutcome::InFlight(waiter) = table.acquire_or_subscribe(&key_waiter)
                else {
                    panic!("waiter must subscribe to active leader");
                };
                let cancel_flag = Arc::new(AtomicBool::new(false));
                let wake = waiter.wake_handle();
                let flag = Arc::clone(&cancel_flag);
                let _guard = token_waiter
                    .register_sync_wakeup(move || {
                        flag.store(true, Ordering::Release);
                        wake.wake();
                    })
                    .expect("fresh token registers sync wakeup");
                ready_waiter.wait();
                let status = waiter.wait_until(
                    Some(Instant::now() + Duration::from_secs(5)),
                    Some(&cancel_flag),
                );
                let woke = clock.now();
                assert_eq!(status, FillWaitStatus::Cancelled);
                woke
            });

            ready.wait();
            // Give the waiter thread a brief moment to enter condvar::wait before firing cancel.
            thread::sleep(Duration::from_micros(50));
            let t0 = clock.now();
            token.cancel();
            let woke = handle.join().expect("cancel waiter thread");
            clock.delta_ns(t0, woke)
        });

        leader.abort();
        assert!(table.is_empty(), "aborted leader must remove entry");
        ring.record(elapsed);
        cancelled_count += 1;
    }

    let wall_ns = clock.delta_ns(wall_start, clock.now());
    ArmReport {
        arm: "reactive_cancel_wakeup".to_string(),
        working_set_bytes: waves * 64,
        latency: ring.summarize(wall_ns, cancelled_count),
        counters: counters.finish(cancelled_count, wall_ns),
        detail: json!({
            "waves": waves,
            "cancelled_waiters": cancelled_count,
        }),
    }
}

pub(crate) fn run_step_plan_import_bus_topology_pacing(scale: &RestoreV2Scale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();

    let uma = measure_bus_topology_arm(
        &clock,
        "unified_memory_import_pacing",
        BusTopology::UnifiedMemory,
        scale.plan_iters,
    );
    let pcie = measure_bus_topology_arm(
        &clock,
        "discrete_pcie_import_pacing",
        BusTopology::DiscretePcie,
        scale.plan_iters,
    );
    let cpu = measure_bus_topology_arm(
        &clock,
        "cpu_only_import_pacing",
        BusTopology::CpuOnly,
        scale.plan_iters,
    );

    let delta_pcie = DeltaSummary::compare(&uma, &pcie);
    let delta_cpu = DeltaSummary::compare(&uma, &cpu);
    let thresholds = ThresholdSpec {
        max_p99_p50_ratio: None,
        max_p99_inflation_pct: None,
        min_throughput_delta_pct: None,
        strict_enforcement: false,
    }
    .with_env_overrides();
    let mut violations = thresholds.evaluate(&delta_pcie);
    violations.extend(thresholds.evaluate(&delta_cpu));
    let passed = violations.is_empty();

    let report = BenchmarkReport {
        schema: 1,
        test: "step_plan_import_bus_topology_pacing".to_string(),
        mode: scale.mode.to_string(),
        topology,
        arms: vec![uma, pcie, cpu],
        deltas: vec![delta_pcie, delta_cpu],
        thresholds,
        violations,
        passed,
    };
    report.emit();
    report
}

fn measure_bus_topology_arm(
    clock: &MonotonicClock,
    arm: &str,
    bus_topology: BusTopology,
    iters: usize,
) -> ArmReport {
    let io_terms = CacheIoCostTerms::with_restore_split(1.0, 0.5, 1.0, 1.0, 0.5)
        .expect("valid io terms")
        .with_import_fixed_ms(CacheIoCostTerms::for_topology(bus_topology).import_fixed_ms())
        .expect("valid import fixed ms");
    let cost = FixedStepCost::linear(
        StepCostTerms::seed_for_topology(bus_topology),
        Ubatch::DEFAULT,
    )
    .with_cache_io(io_terms);

    let gens = generating_lanes(2, 4096);
    let limits = default_step_limits(Some(8192));
    let offers = [
        import_offer(1, 1001, 12, 4096),
        import_offer(2, 1002, 40, 4096),
    ];
    let l3_active = [ActiveBusTransfer {
        bytes_remaining: NonZeroU64::new(32 * MIB).expect("non-zero"),
        direction: TransferDirection::L3ToHost,
        prefix: Some(PrefixKey(77)),
    }];
    let d2h_active = [ActiveBusTransfer {
        bytes_remaining: NonZeroU64::new(24 * MIB).expect("non-zero"),
        direction: TransferDirection::DeviceToHost,
        prefix: Some(PrefixKey(88)),
    }];
    let h2d_active = [ActiveBusTransfer {
        bytes_remaining: NonZeroU64::new(24 * MIB).expect("non-zero"),
        direction: TransferDirection::HostToDevice,
        prefix: Some(PrefixKey(99)),
    }];

    let view_l3 = StepView::new_with_transfers(&gens, &[], &[], &[], &offers, &l3_active, limits)
        .expect("valid l3 view")
        .with_bus_topology(bus_topology);
    let view_d2h = StepView::new_with_transfers(&gens, &[], &[], &[], &offers, &d2h_active, limits)
        .expect("valid d2h view")
        .with_bus_topology(bus_topology);
    let view_h2d = StepView::new_with_transfers(&gens, &[], &[], &[], &offers, &h2d_active, limits)
        .expect("valid h2d view")
        .with_bus_topology(bus_topology);

    let candidates = [
        RestoreCandidateView {
            index: 0,
            prompt_tokens: 4608,
            radix_tokens: 512,
            resident_tokens: 0,
            durable: Some(DurableCandidate {
                token_count: nz(4096),
                shape: CacheRestoreShape::archived(64 * MIB, 16 * MIB, 1),
            }),
        },
        RestoreCandidateView {
            index: 1,
            prompt_tokens: 4608,
            radix_tokens: 0,
            resident_tokens: 0,
            durable: Some(DurableCandidate {
                token_count: nz(4608),
                shape: CacheRestoreShape::archived(72 * MIB, 18 * MIB, 0),
            }),
        },
    ];

    let mut ring = SampleRing::new(nz(iters.max(1)));
    let mut admitted_l3 = 0u64;
    let mut admitted_d2h = 0u64;
    let mut held_d2h = 0u64;
    let mut held_h2d = 0u64;
    let mut restore_plans_checked = 0u64;

    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    for i in 0..iters {
        let t0 = clock.now();
        let mut policy =
            CacheCapturePolicy::new(StallCap::Fixed(NonZeroU32::new(25).expect("non-zero")));

        // L3ToHost stays off the compute H2D bus on UnifiedMemory and DiscretePcie,
        // while CpuOnly shares host DRAM across all three directions.
        let l3_outcome = policy
            .plan_import_detailed(&view_l3, &cost)
            .expect("plan l3 import")
            .expect("l3 outcome");
        match (bus_topology, l3_outcome) {
            (
                BusTopology::UnifiedMemory | BusTopology::DiscretePcie,
                StepImportOutcome::Admitted(decision),
            ) => {
                assert_eq!(decision.plan.imports().len(), 1);
                admitted_l3 += 1;
            }
            (BusTopology::CpuOnly, StepImportOutcome::AllHeld(held)) => {
                assert!(
                    held.iter()
                        .any(|item| item.reason == TransferHoldReason::StallCap)
                );
            }
            (topo, other) => panic!("unexpected L3ToHost import pacing for {topo:?}: {other:?}"),
        }

        policy.note_compute_step(false);
        let d2h_outcome = policy
            .plan_import_detailed(&view_d2h, &cost)
            .expect("plan d2h import")
            .expect("d2h outcome");
        match (bus_topology, d2h_outcome) {
            (BusTopology::DiscretePcie, StepImportOutcome::Admitted(decision)) => {
                assert_eq!(decision.plan.imports().len(), 1);
                admitted_d2h += 1;
            }
            (
                BusTopology::UnifiedMemory | BusTopology::CpuOnly,
                StepImportOutcome::AllHeld(held),
            ) => {
                assert!(
                    held.iter()
                        .any(|item| item.reason == TransferHoldReason::StallCap)
                );
                held_d2h += 1;
            }
            (topo, other) => panic!("unexpected D2H import pacing for {topo:?}: {other:?}"),
        }

        policy.note_compute_step(false);
        let h2d_outcome = policy
            .plan_import_detailed(&view_h2d, &cost)
            .expect("plan h2d import")
            .expect("h2d outcome");
        match h2d_outcome {
            StepImportOutcome::AllHeld(held) => {
                assert!(
                    held.iter()
                        .any(|item| item.reason == TransferHoldReason::StallCap)
                );
                held_h2d += 1;
            }
            StepImportOutcome::Admitted(_) => {
                panic!("active 24 MiB H2D transfer must hold 12 MiB import past 25ms stall cap");
            }
        }

        let policy_variant = match i % 3 {
            0 => RestorePolicy::LocalExtend {
                stride_tokens: nz(512),
            },
            1 => RestorePolicy::SplitBoundary,
            _ => RestorePolicy::SplitExactBoundary,
        };
        let phase = if i % 2 == 0 {
            RestorePricingPhase::PreStage
        } else {
            RestorePricingPhase::PreImport
        };
        let plan = plan_restore_candidates(&candidates, policy_variant, phase, 4608, &cost);
        assert!(plan.primary.is_some());
        black_box(plan);
        restore_plans_checked += 1;

        ring.record(clock.delta_ns(t0, clock.now()));
    }
    let wall_ns = clock.delta_ns(wall_start, clock.now());

    // Direct StepPlan::import validation on the active topology view.
    let direct_plan = StepPlan::import(
        &view_l3,
        vec![skippy_scheduler::step_plan::PlannedImport { import: 0 }],
        Vec::new(),
    )
    .expect("StepPlan::import builds valid plan");
    assert_eq!(direct_plan.imports().len(), 1);

    ArmReport {
        arm: arm.to_string(),
        working_set_bytes: offers.len() * std::mem::size_of::<DeviceImportOffer>(),
        latency: ring.summarize(wall_ns, iters as u64),
        counters: counters.finish(iters as u64, wall_ns),
        detail: json!({
            "bus_topology": format!("{bus_topology:?}"),
            "admitted_under_l3_to_host": admitted_l3,
            "admitted_under_d2h": admitted_d2h,
            "held_under_d2h": held_d2h,
            "held_under_h2d": held_h2d,
            "restore_plans_checked": restore_plans_checked,
        }),
    }
}

fn build_valid_cachegen_archive(seed: u64, rows: u64) -> (Vec<u8>, KvArchivePayload) {
    // 16 F32 key channels + 16 F32 value channels per token (128 bytes/token).
    let channels_per_row = 32usize;
    let total_floats = rows as usize * channels_per_row;
    let mut raw = Vec::with_capacity(total_floats * 4);
    for idx in 0..total_floats {
        let bucket = ((idx as u64).wrapping_add(seed) % 8) as f32;
        let val = (bucket - 3.5) * 0.125;
        raw.extend_from_slice(&val.to_le_bytes());
    }
    let layout = PageLayout {
        payload_bytes: raw.len() as u64,
        components: vec![ComponentLayout {
            token_count: rows,
            layer_count: 1,
            k_type: ValueType::F32,
            v_type: ValueType::F32,
            k_row_bytes: 64,
            v_row_bytes: 64,
            v_element_bytes: 4,
            k_idx_row_bytes: 0,
            payload_offset: 0,
            payload_bytes: raw.len() as u64,
            v_transposed: false,
        }],
    };
    let encoded = encode_cachegen_page(&layout, &raw)
        .expect("encode CacheGen page")
        .bytes;
    let payload = KvArchivePayload {
        codec: KvArchiveCodec::CacheGen,
        calibration_digest: segment_digest(&encoded),
        decoded_len: raw.len() as u64,
        archive: encoded,
    };
    (raw, payload)
}

pub(crate) fn run_l3_invalidate_manifest_latency(scale: &RestoreV2Scale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();

    let tempdir = ScopedTempDir::new("l3-invalidate-manifest");
    let budget = ((scale.populated_manifests + 8) * scale.payload_bytes * 4) as u64;
    let manager =
        L3CacheManager::acquire(tempdir.path(), StoreLimits::new(budget.max(16 * MIB), 0))
            .expect("acquire L3CacheManager");
    let tier = manager.tier_for_model(MODEL_ID.to_string(), STATE_ID.to_string(), 16 * 1024);

    let mut raw_keys = Vec::with_capacity(scale.populated_manifests);
    let mut archived_keys = Vec::with_capacity(scale.invalidate_iters);

    for i in 0..scale.populated_manifests {
        let tokens = vec![10_000 + i as i32, 20_000 + i as i32, 30_000 + i as i32];
        let payload =
            ExactStatePayload::full_state(deterministic_bytes((i as u64) + 1, scale.payload_bytes));
        let key = tier
            .spill(NAMESPACE, &tokens, &payload, None, None)
            .expect("spill raw entry");
        let loc = tier
            .locate_longest(NAMESPACE, &tokens, 8)
            .expect("locate raw")
            .expect("raw entry present");
        let shape = tier.restore_shape(&loc).expect("raw restore_shape");
        assert_eq!(shape.wire_bytes, shape.bytes);
        raw_keys.push((tokens, key));
    }

    for i in 0..scale.invalidate_iters {
        let tokens = vec![50_000 + i as i32, 60_000 + i as i32, 70_000 + i as i32];
        let (kv, archive) = build_valid_cachegen_archive(7000 + i as u64, 64);
        let recurrent = deterministic_bytes(9000 + i as u64, 512);
        let payload = ExactStatePayload::kv_recurrent(kv, recurrent);
        let key = tier
            .spill_kv_archive_with_cost(
                NAMESPACE,
                &tokens,
                &payload,
                r#"{"kind":"bench"}"#.to_string(),
                archive,
                None,
            )
            .expect("spill archived entry")
            .expect("archived entry admitted");
        let loc = tier
            .locate_longest(NAMESPACE, &tokens, 8)
            .expect("locate archived")
            .expect("archived entry present");
        let shape = tier.restore_shape(&loc).expect("archived restore_shape");
        assert!(
            shape.wire_bytes < shape.bytes,
            "compressed archive wire_bytes ({}) must be strictly smaller than decoded bytes ({})",
            shape.wire_bytes,
            shape.bytes
        );
        archived_keys.push((tokens, key, shape.wire_bytes, shape.bytes));
    }

    let mut ring_unlink = SampleRing::new(nz(archived_keys.len().max(1)));
    let mut ring_shape = SampleRing::new(nz(raw_keys.len().max(1)));
    let counters_shape = HardwareCounterSession::start();
    let shape_start = clock.now();
    for (tokens, _) in &raw_keys {
        let t0 = clock.now();
        let loc = tier
            .locate_longest(NAMESPACE, tokens, 8)
            .expect("locate raw")
            .expect("present");
        let shape = tier.restore_shape(&loc).expect("shape");
        black_box(shape);
        ring_shape.record(clock.delta_ns(t0, clock.now()));
    }
    let shape_wall_ns = clock.delta_ns(shape_start, clock.now());
    let shape_arm = ArmReport {
        arm: "restore_shape_manifest_probe".to_string(),
        working_set_bytes: raw_keys.len() * scale.payload_bytes,
        latency: ring_shape.summarize(shape_wall_ns, raw_keys.len() as u64),
        counters: counters_shape.finish(raw_keys.len() as u64, shape_wall_ns),
        detail: json!({
            "populated_manifests": raw_keys.len() + archived_keys.len(),
        }),
    };

    let counters_unlink = HardwareCounterSession::start();
    let unlink_start = clock.now();
    for (tokens, key, _, _) in &archived_keys {
        let t0 = clock.now();
        let removed = tier.invalidate_manifest(key).expect("invalidate_manifest");
        ring_unlink.record(clock.delta_ns(t0, clock.now()));
        assert!(removed, "first invalidate_manifest must unlink");
        assert!(
            !tier
                .invalidate_manifest(key)
                .expect("second invalidate_manifest"),
            "second invalidate_manifest must be idempotent false"
        );
        assert!(
            tier.locate_longest(NAMESPACE, tokens, 8)
                .expect("locate after invalidate")
                .is_none(),
            "invalidated manifest must not be locatable"
        );
    }
    let unlink_wall_ns = clock.delta_ns(unlink_start, clock.now());

    // Remaining healthy entries must remain intact after targeted unlinks.
    for (tokens, _) in raw_keys.iter().take(4) {
        assert!(
            tier.locate_longest(NAMESPACE, tokens, 8)
                .expect("healthy locate")
                .is_some()
        );
    }

    let sample_wire = archived_keys.first().map_or(0, |item| item.2);
    let sample_decoded = archived_keys.first().map_or(0, |item| item.3);
    let unlink_arm = ArmReport {
        arm: "lock_minimal_invalidate_manifest".to_string(),
        working_set_bytes: archived_keys.len() * scale.payload_bytes,
        latency: ring_unlink.summarize(unlink_wall_ns, archived_keys.len() as u64),
        counters: counters_unlink.finish(archived_keys.len() as u64, unlink_wall_ns),
        detail: json!({
            "invalidated_manifests": archived_keys.len(),
            "surviving_manifests": raw_keys.len(),
            "sample_archive_wire_bytes": sample_wire,
            "sample_archive_decoded_bytes": sample_decoded,
        }),
    };

    let delta = DeltaSummary::compare(&shape_arm, &unlink_arm);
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
        test: "l3_invalidate_manifest_latency".to_string(),
        mode: scale.mode.to_string(),
        topology,
        arms: vec![shape_arm, unlink_arm],
        deltas: vec![delta],
        thresholds,
        violations,
        passed,
    };
    report.emit();
    report
}

fn verify_disk_auto_policy_boundaries(rng: &mut SplitMix64) -> u64 {
    assert_eq!(
        parse_disk_budget("auto").expect("auto"),
        DiskCacheBudget::Auto
    );
    assert_eq!(parse_disk_budget("off").expect("off"), DiskCacheBudget::Off);
    assert!(parse_disk_budget("0GiB").is_err());

    let cases = [
        (0, 0, 16 * GIB, 0),
        (16 * GIB - 1, 0, 16 * GIB, 0),
        (16 * GIB, 0, 16 * GIB, 0),
        (16 * GIB + 4096, 0, 16 * GIB, 4096),
        (100 * GIB, 0, 16 * GIB, 20 * GIB),
        (84 * GIB, 16 * GIB, 16 * GIB, 20 * GIB),
        (500 * GIB, 0, 16 * GIB, AUTO_MAX_BUDGET_BYTES),
        (u64::MAX, 0, 16 * GIB, AUTO_MAX_BUDGET_BYTES),
        (u64::MAX, u64::MAX, 0, AUTO_MAX_BUDGET_BYTES),
        (0, 10 * GIB, 16 * GIB, 2 * GIB),
    ];
    for (available, managed, min_free, expected) in cases {
        assert_eq!(
            auto_budget_from_space(available, managed, min_free),
            expected,
            "auto_budget_from_space({available}, {managed}, {min_free})"
        );
    }

    let mut checks = cases.len() as u64;
    for _ in 0..256 {
        let available = rng.next_u64();
        let managed = rng.next_u64();
        let min_free = rng.next_u64();
        let budget = auto_budget_from_space(available, managed, min_free);
        assert!(budget <= AUTO_MAX_BUDGET_BYTES);
        let allocatable = available.saturating_sub(min_free).saturating_add(managed);
        assert!(budget <= allocatable);
        if available <= min_free && managed == 0 {
            assert_eq!(budget, 0);
        }
        // Monotonicity in available space (holding managed and min_free constant).
        let bumped = auto_budget_from_space(available.saturating_add(4096), managed, min_free);
        assert!(bumped >= budget);
        checks += 1;
    }

    // Exercise acquire_disk_cache(..., DiskCacheBudget::Auto, ...) on both disabled and live floors.
    let disabled_dir = ScopedTempDir::new("l3-auto-disabled");
    let disabled = acquire_disk_cache(disabled_dir.path(), DiskCacheBudget::Auto, u64::MAX)
        .expect("impossible free floor must not error");
    assert!(
        disabled.is_none(),
        "DiskCacheBudget::Auto below minimum_free_bytes must return None"
    );
    checks
}

struct AutoFuzzCtx<'a> {
    tier: &'a skippy_cache::L3Tier,
    inflight: &'a Arc<InflightFillTable>,
    tempdir: &'a ScopedTempDir,
    known_entries: Vec<(Vec<i32>, String, bool)>,
    gens: Vec<GeneratingRequest>,
    step_limits: StepLimits,
}

impl AutoFuzzCtx<'_> {
    fn step_spill(&mut self, rng: &mut SplitMix64, step: usize) {
        let prefix_id = (rng.next_usize(8) + 1) as i32;
        let suffix = (step as i32) + 100;
        let tokens = vec![prefix_id, prefix_id * 10, suffix];
        if rng.next_u64() & 1 == 1 {
            let (kv, archive) = build_valid_cachegen_archive(rng.next_u64(), 64);
            let rec = deterministic_bytes(rng.next_u64(), 256);
            let payload = ExactStatePayload::kv_recurrent(kv, rec);
            if let Ok(Some(key)) = self.tier.spill_kv_archive_with_cost(
                NAMESPACE,
                &tokens,
                &payload,
                r#"{"kind":"fuzz"}"#.to_string(),
                archive,
                None,
            ) {
                self.known_entries.push((tokens, key, true));
            }
            return;
        }
        let geom = PayloadGeometry {
            blocks: vec![GeometryBlock {
                stride: 256,
                kind: GeometryKind::Key,
                layer: 0,
                column: 0,
            }],
            rows: 4,
            window_rows: 4,
            tail_bytes: 256,
        };
        let payload = ExactStatePayload::kv_recurrent(
            deterministic_bytes(rng.next_u64(), 1024),
            deterministic_bytes(rng.next_u64(), 256),
        );
        let geom_tokens = vec![prefix_id, prefix_id + 1, prefix_id + 2, prefix_id + 3];
        if let Ok(Some(key)) = self.tier.spill_with_cost(
            NAMESPACE,
            &geom_tokens,
            &payload,
            Some(r#"{"kind":"fuzz-geom"}"#.to_string()),
            Some(&geom),
            None,
        ) {
            self.known_entries.push((geom_tokens, key, false));
        }
    }

    fn step_chained(&mut self, rng: &mut SplitMix64, step: usize) {
        let Some((parent_tokens, _, false)) = self
            .known_entries
            .iter()
            .find(|(toks, _, archived)| !archived && toks.len() == 4)
            .cloned()
        else {
            return;
        };
        let Ok(Some(parent_loc)) = self.tier.locate_longest(NAMESPACE, &parent_tokens, 8) else {
            return;
        };
        let parent_ref = ChainRef::for_ancestor(&parent_loc);
        let mut child_tokens = parent_tokens;
        child_tokens.extend_from_slice(&[
            1000 + step as i32,
            2000 + step as i32,
            3000 + step as i32,
            4000 + step as i32,
        ]);
        let payload = ExactStatePayload::kv_recurrent(
            deterministic_bytes(rng.next_u64(), 1024),
            deterministic_bytes(rng.next_u64(), 256),
        );
        let delta_geom = PayloadGeometry {
            blocks: vec![GeometryBlock {
                stride: 256,
                kind: GeometryKind::Key,
                layer: 0,
                column: 0,
            }],
            rows: 4,
            window_rows: 4,
            tail_bytes: 256,
        };
        let chained = ChainedDelta {
            delta: &delta_geom,
            parent: &parent_ref,
        };
        if let Ok(Some(key)) = self.tier.spill_chained_with_cost(
            NAMESPACE,
            &child_tokens,
            &payload,
            r#"{"kind":"fuzz-geom"}"#.to_string(),
            chained,
            None,
        ) {
            self.known_entries.push((child_tokens, key, false));
        }
    }

    fn step_locate_load(&self, rng: &mut SplitMix64) {
        if self.known_entries.is_empty() {
            return;
        }
        let (tokens, _, archived) = &self.known_entries[rng.next_usize(self.known_entries.len())];
        let min_tokens = (rng.next_usize(tokens.len()) + 1) as u64;
        let Ok(Some(loc)) = self
            .tier
            .locate_longest_at_least(NAMESPACE, tokens, 8, min_tokens)
        else {
            return;
        };
        assert!(loc.token_count >= min_tokens);
        let Ok(shape) = self.tier.restore_shape(&loc) else {
            return;
        };
        if *archived {
            assert!(shape.wire_bytes <= shape.bytes);
        } else {
            assert_eq!(shape.wire_bytes, shape.bytes);
        }
        if shape.bytes > 1 {
            assert!(
                self.tier
                    .load_bounded_for_restore(&loc, shape.bytes - 1)
                    .is_err()
            );
        }
        if let Ok((fill, benefit)) = self
            .tier
            .load_bounded_for_restore(&loc, shape.bytes.saturating_add(64))
        {
            assert_eq!(fill.token_count, loc.token_count);
            benefit.observe(Some(12.0), Duration::from_micros(200));
        }
    }

    fn step_invalidate(&mut self, rng: &mut SplitMix64, step: usize) {
        let sub = rng.next_usize(3);
        if sub == 0 || self.known_entries.is_empty() {
            let missing = format!("blake3:missing-{step:08x}");
            assert!(
                !self
                    .tier
                    .invalidate_manifest(&missing)
                    .expect("missing unlink")
            );
            return;
        }
        let idx = rng.next_usize(self.known_entries.len());
        let (_, key, _) = self.known_entries.swap_remove(idx);
        if sub == 1 {
            let manifest_file = self
                .tempdir
                .path()
                .join("manifests")
                .join(format!("{key}.json"));
            if manifest_file.exists() {
                let _ = std::fs::write(&manifest_file, b"{truncated");
            }
        }
        let _ = self
            .tier
            .invalidate_manifest(&key)
            .expect("invalidate_manifest");
    }

    fn step_inflight(&self, rng: &mut SplitMix64, step: usize) {
        let key = format!("fuzz-inflight-{}", step % 7);
        let FillAcquireOutcome::Claimed(leader) = self.inflight.acquire_or_subscribe(&key) else {
            panic!("fuzz wave leader must claim");
        };
        let cancel_sibling = rng.next_u64() & 1 == 1;
        let token = CancellationToken::new();
        let ready = Arc::new(Barrier::new(2));
        thread::scope(|scope| {
            let table = Arc::clone(self.inflight);
            let ready_w = Arc::clone(&ready);
            let token_w = token.clone();
            let key_w = key.clone();
            let handle = scope.spawn(move || {
                let FillAcquireOutcome::InFlight(waiter) = table.acquire_or_subscribe(&key_w)
                else {
                    panic!("sibling must subscribe");
                };
                ready_w.wait();
                wait_with_reactive_cancel(waiter, &token_w, Instant::now() + Duration::from_secs(2))
            });
            ready.wait();
            if cancel_sibling {
                token.cancel();
                let status = handle.join().expect("cancel sibling");
                assert!(matches!(
                    status,
                    FillWaitStatus::Cancelled | FillWaitStatus::Aborted
                ));
                leader.abort();
            } else {
                leader.complete();
                let status = handle.join().expect("complete sibling");
                assert_eq!(status, FillWaitStatus::Completed);
            }
        });
        assert!(
            self.inflight.is_empty(),
            "fuzz inflight wave must leave zero leaked claims"
        );
    }

    fn step_plan_import(&self, rng: &mut SplitMix64, step: usize) {
        let topologies = [
            BusTopology::UnifiedMemory,
            BusTopology::DiscretePcie,
            BusTopology::CpuOnly,
        ];
        let bus = topologies[rng.next_usize(topologies.len())];
        let cost = FixedStepCost::linear(StepCostTerms::seed_for_topology(bus), Ubatch::DEFAULT)
            .with_cache_io(CacheIoCostTerms::for_topology(bus));
        let mib = (rng.next_usize(48) + 1) as u64;
        let offers = [import_offer(1, (step as u64) + 1, mib, 4096)];
        let dir = match rng.next_usize(3) {
            0 => TransferDirection::L3ToHost,
            1 => TransferDirection::DeviceToHost,
            _ => TransferDirection::HostToDevice,
        };
        let active = [ActiveBusTransfer {
            bytes_remaining: NonZeroU64::new(((rng.next_usize(32) + 1) as u64) * MIB)
                .expect("non-zero"),
            direction: dir,
            prefix: Some(PrefixKey(step as u64)),
        }];
        let view = StepView::new_with_transfers(
            &self.gens,
            &[],
            &[],
            &[],
            &offers,
            &active,
            self.step_limits,
        )
        .expect("valid fuzz step view")
        .with_bus_topology(bus);
        let mut policy =
            CacheCapturePolicy::new(StallCap::Fixed(NonZeroU32::new(25).expect("non-zero")));
        let outcome = policy
            .plan_import_detailed(&view, &cost)
            .expect("plan_import_detailed")
            .expect("non-empty offer outcome");
        if let StepImportOutcome::Admitted(decision) = outcome {
            assert_eq!(decision.plan.imports().len(), 1);
        }
    }
}

pub(crate) fn run_l3_disk_auto_fuzz(scale: &RestoreV2Scale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();
    let seed = resolve_fuzz_seed();
    let mut rng = SplitMix64::new(seed);

    let policy_checks = verify_disk_auto_policy_boundaries(&mut rng);

    let tempdir = ScopedTempDir::new("l3-disk-auto-fuzz");
    let manager = acquire_disk_cache(tempdir.path(), DiskCacheBudget::Auto, 0)
        .expect("acquire auto disk cache")
        .expect("temp filesystem must have free space for DiskCacheBudget::Auto");
    let tight_budget = (scale.payload_bytes * 12).max(256 * 1024) as u64;
    manager
        .update_limits(StoreLimits::new(tight_budget, 0))
        .expect("clamp auto owner budget");
    let reattached = acquire_disk_cache(tempdir.path(), DiskCacheBudget::Auto, 0)
        .expect("reacquire auto disk cache")
        .expect("live auto owner");
    assert_eq!(reattached.limits().budget_bytes, tight_budget);
    drop(reattached);

    let tier = manager.tier_for_model(MODEL_ID.to_string(), STATE_ID.to_string(), 4096);
    let inflight = Arc::new(InflightFillTable::default());
    let mut ctx = AutoFuzzCtx {
        tier: &tier,
        inflight: &inflight,
        tempdir: &tempdir,
        known_entries: Vec::new(),
        gens: generating_lanes(2, 4096),
        step_limits: default_step_limits(Some(8192)),
    };

    let mut ring = SampleRing::new(nz(scale.fuzz_steps.max(1)));
    let mut op_counts = [0u64; 6];
    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    for step in 0..scale.fuzz_steps {
        let t0 = clock.now();
        let op = rng.next_usize(6);
        match op {
            0 => ctx.step_spill(&mut rng, step),
            1 => ctx.step_chained(&mut rng, step),
            2 => ctx.step_locate_load(&mut rng),
            3 => ctx.step_invalidate(&mut rng, step),
            4 => ctx.step_inflight(&mut rng, step),
            _ => ctx.step_plan_import(&mut rng, step),
        }
        op_counts[op] += 1;
        ring.record(clock.delta_ns(t0, clock.now()));
    }
    let wall_ns = clock.delta_ns(wall_start, clock.now());

    assert!(inflight.is_empty());
    let (restorable_manifests, restorable_tokens, footprint_bytes) = tier
        .restorable_summary()
        .expect("restorable_summary after fuzz");
    assert!(
        footprint_bytes <= tight_budget.saturating_mul(2),
        "footprint ({footprint_bytes}) exceeded bounded headroom over tight_budget ({tight_budget})"
    );

    let arm = ArmReport {
        arm: "disk_auto_seeded_fuzz".to_string(),
        working_set_bytes: tight_budget as usize,
        latency: ring.summarize(wall_ns, scale.fuzz_steps as u64),
        counters: counters.finish(scale.fuzz_steps as u64, wall_ns),
        detail: json!({
            "seed": format!("0x{seed:016x}"),
            "policy_boundary_checks": policy_checks,
            "fuzz_steps": scale.fuzz_steps,
            "op_spills": op_counts[0],
            "op_chained_deltas": op_counts[1],
            "op_locate_load": op_counts[2],
            "op_invalidations": op_counts[3],
            "op_inflight_cancel": op_counts[4],
            "op_step_plan_import": op_counts[5],
            "restorable_manifests": restorable_manifests,
            "restorable_tokens": restorable_tokens,
            "footprint_bytes": footprint_bytes,
            "tight_budget_bytes": tight_budget,
        }),
    };

    let thresholds = ThresholdSpec {
        max_p99_p50_ratio: None,
        max_p99_inflation_pct: None,
        min_throughput_delta_pct: None,
        strict_enforcement: false,
    }
    .with_env_overrides();
    let report = BenchmarkReport {
        schema: 1,
        test: "l3_disk_auto_fuzz".to_string(),
        mode: scale.mode.to_string(),
        topology,
        arms: vec![arm],
        deltas: Vec::new(),
        thresholds,
        violations: Vec::new(),
        passed: true,
    };
    report.emit();
    report
}
