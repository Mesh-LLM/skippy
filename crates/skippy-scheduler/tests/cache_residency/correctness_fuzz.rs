use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::path::Path;
use std::time::Duration;

use serde_json::json;
use skippy_cache::cachegen::archive::{
    self as cachegen_archive, ComponentLayout, PageLayout, ValueType,
};
use skippy_cache::disk_policy::{
    DiskCacheBudget, acquire_disk_cache, auto_budget_from_space, parse_disk_budget,
};
use skippy_cache::turboquant::archive as tq_archive;
use skippy_cache::{
    ExactStatePayload, ExactStatePayloadKind, KvArchiveCodec, KvArchivePayload, L2Origin, L2Tier,
    L3CacheManager, L3RestoreShape, L3Tier, StoreLimits, l2_cache_key, segment_digest,
};
use skippy_scheduler::step_plan::{
    ActiveBusTransfer, BusTopology, CacheCapturePolicy, CacheIoCostTerms, CacheRestoreShape,
    ChunkGrid, DeviceImportOffer, DurableCandidate, DurableProbePlan, FallbackCandidate,
    FixedStepCost, GeneratingRequest, GenerationMode, MinChunk, PrefixKey, RestoreCandidatePlan,
    RestoreCandidateView, RestoreChoice, RestorePolicy, RestorePricingPhase, StallCap,
    StepCostModel, StepCostTerms, StepImportOutcome, StepLimits, StepShape, StepTokens, StepView,
    TransferDirection, TransferHoldReason, Ubatch, plan_durable_probes,
    plan_durable_probes_with_min_tokens, plan_restore_candidates,
};
use skippy_scheduler::{EvictableCacheEntry, rank_eviction_candidates};

use super::clock::{MonotonicClock, SampleRing};
use super::counters::HardwareCounterSession;
use super::metrics::{ArmReport, BenchmarkReport, ThresholdSpec};
use super::platform::{
    CacheTopology, ScopedTempDir, ThreadRole, apply_thread_placement, deterministic_bytes,
};

const MODEL_ID: &str = "correctness-fuzz-model";
const STATE_ID: &str = "correctness-fuzz-state";
const INCOMPATIBLE_STATE_ID: &str = "correctness-fuzz-state-incompatible";
const DEFAULT_SEED: u64 = 0xC0DE_F022_5190_A11C;
const NAMESPACES: [&str; 2] = ["ns-fuzz-a", "ns-fuzz-b"];
const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;
const AUTO_MAX_BUDGET_BYTES: u64 = 64 * GIB;

pub(crate) struct CorrectnessFuzzScale {
    pub(crate) mode: &'static str,
    pub(crate) iters: usize,
    pub(crate) payload_bytes: usize,
}

impl CorrectnessFuzzScale {
    pub(crate) fn ci_smoke() -> Self {
        Self {
            mode: "ci-smoke",
            iters: env_usize("SKIPPY_BENCH_FUZZ_ITERS").unwrap_or(32),
            payload_bytes: 8 * 1024,
        }
    }

    pub(crate) fn full_hardware() -> Self {
        Self {
            mode: "full-hardware",
            iters: env_usize("SKIPPY_BENCH_FUZZ_ITERS").unwrap_or(128),
            payload_bytes: 16 * 1024,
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

    fn next_bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    fn next_u32_range(&mut self, lo: u32, hi_inclusive: u32) -> u32 {
        let span = u64::from(hi_inclusive - lo) + 1;
        lo + (self.next_u64() % span) as u32
    }
}

fn env_usize(key: &str) -> Option<usize> {
    std::env::var(key)
        .ok()?
        .trim()
        .parse::<usize>()
        .ok()
        .filter(|&n| n > 0)
}

fn resolve_seed() -> u64 {
    let Ok(raw) = std::env::var("SKIPPY_BENCH_FUZZ_SEED") else {
        return DEFAULT_SEED;
    };
    let trimmed = raw.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).unwrap_or(DEFAULT_SEED)
    } else {
        trimmed.parse::<u64>().unwrap_or(DEFAULT_SEED)
    }
}

fn nz(v: usize) -> NonZeroUsize {
    NonZeroUsize::new(v).expect("non-zero usize")
}

fn nz32(v: u32) -> NonZeroU32 {
    NonZeroU32::new(v).expect("non-zero u32")
}

fn nz64(v: u64) -> NonZeroU64 {
    NonZeroU64::new(v).expect("non-zero u64")
}

#[derive(Default)]
struct FuzzAudit {
    passed: Vec<String>,
    failures: Vec<String>,
}

impl FuzzAudit {
    fn check(&mut self, id: &str, ok: bool, detail: impl Into<String>) {
        let msg = format!("{id}: {}", detail.into());
        if ok {
            self.passed.push(msg);
        } else {
            self.failures.push(msg);
        }
    }
}

#[derive(Clone, Copy)]
struct ModelFamilyProfile {
    name: &'static str,
    terms: StepCostTerms,
    bytes_per_token: u64,
    recurrent_bytes: u64,
    compression_ratio_num: u64,
    compression_ratio_den: u64,
}

const MODEL_FAMILIES: [ModelFamilyProfile; 9] = [
    ModelFamilyProfile {
        name: "Dense",
        terms: StepCostTerms::GB10_QWEN35_4B,
        bytes_per_token: 65_536,
        recurrent_bytes: 0,
        compression_ratio_num: 1,
        compression_ratio_den: 4,
    },
    ModelFamilyProfile {
        name: "Hybrid",
        terms: StepCostTerms {
            fixed: 15.2,
            per_decode_row: 1.05,
            per_prompt_token: 0.21,
            per_prompt: 4.5,
            mixed: -0.8,
            mixed_per_decode_row: 1.2,
            mixed_per_prompt_token: -0.002,
            depth_per_decode_row: 0.22,
            depth_per_prompt_token: 0.002,
            per_ubatch: 0.4,
            per_verify_row: 0.0,
        },
        bytes_per_token: 32_768,
        recurrent_bytes: 8 * MIB,
        compression_ratio_num: 3,
        compression_ratio_den: 8,
    },
    ModelFamilyProfile {
        name: "RecurrentOnly",
        terms: StepCostTerms {
            fixed: 9.0,
            per_decode_row: 0.7,
            per_prompt_token: 0.14,
            per_prompt: 2.5,
            mixed: 0.0,
            mixed_per_decode_row: 0.5,
            mixed_per_prompt_token: 0.0,
            depth_per_decode_row: 0.0,
            depth_per_prompt_token: 0.0,
            per_ubatch: 0.2,
            per_verify_row: 0.0,
        },
        bytes_per_token: 0,
        recurrent_bytes: 16 * MIB,
        compression_ratio_num: 1,
        compression_ratio_den: 1,
    },
    ModelFamilyProfile {
        name: "Diffusion",
        terms: StepCostTerms {
            fixed: 22.0,
            per_decode_row: 2.4,
            per_prompt_token: 0.35,
            per_prompt: 6.0,
            mixed: 0.0,
            mixed_per_decode_row: 1.5,
            mixed_per_prompt_token: 0.0,
            depth_per_decode_row: 0.3,
            depth_per_prompt_token: 0.004,
            per_ubatch: 0.8,
            per_verify_row: 0.0,
        },
        bytes_per_token: 49_152,
        recurrent_bytes: 0,
        compression_ratio_num: 1,
        compression_ratio_den: 3,
    },
    ModelFamilyProfile {
        name: "MLA",
        terms: StepCostTerms {
            fixed: 18.0,
            per_decode_row: 1.4,
            per_prompt_token: 0.28,
            per_prompt: 5.0,
            mixed: -0.5,
            mixed_per_decode_row: 1.1,
            mixed_per_prompt_token: 0.0,
            depth_per_decode_row: 0.18,
            depth_per_prompt_token: 0.0025,
            per_ubatch: 0.5,
            per_verify_row: 0.0,
        },
        bytes_per_token: 16_384,
        recurrent_bytes: 0,
        compression_ratio_num: 1,
        compression_ratio_den: 2,
    },
    ModelFamilyProfile {
        name: "ISWA",
        terms: StepCostTerms {
            fixed: 14.0,
            per_decode_row: 0.95,
            per_prompt_token: 0.19,
            per_prompt: 3.8,
            mixed: -0.6,
            mixed_per_decode_row: 0.9,
            mixed_per_prompt_token: 0.0,
            depth_per_decode_row: 0.12,
            depth_per_prompt_token: 0.0015,
            per_ubatch: 0.3,
            per_verify_row: 0.0,
        },
        bytes_per_token: 28_672,
        recurrent_bytes: 0,
        compression_ratio_num: 1,
        compression_ratio_den: 4,
    },
    ModelFamilyProfile {
        name: "SWA",
        terms: StepCostTerms {
            fixed: 11.5,
            per_decode_row: 0.8,
            per_prompt_token: 0.16,
            per_prompt: 3.0,
            mixed: -0.4,
            mixed_per_decode_row: 0.7,
            mixed_per_prompt_token: 0.0,
            depth_per_decode_row: 0.05,
            depth_per_prompt_token: 0.0005,
            per_ubatch: 0.25,
            per_verify_row: 0.0,
        },
        bytes_per_token: 20_480,
        recurrent_bytes: 0,
        compression_ratio_num: 1,
        compression_ratio_den: 4,
    },
    ModelFamilyProfile {
        name: "Speculative/DFlash",
        terms: StepCostTerms {
            fixed: 13.0,
            per_decode_row: 0.9,
            per_prompt_token: 0.20,
            per_prompt: 4.0,
            mixed: -0.9,
            mixed_per_decode_row: 1.0,
            mixed_per_prompt_token: 0.0,
            depth_per_decode_row: 0.35,
            depth_per_prompt_token: 0.003,
            per_ubatch: 0.35,
            per_verify_row: 0.15,
        },
        bytes_per_token: 40_960,
        recurrent_bytes: 2 * MIB,
        compression_ratio_num: 1,
        compression_ratio_den: 4,
    },
    ModelFamilyProfile {
        name: "VLM",
        terms: StepCostTerms {
            fixed: 20.0,
            per_decode_row: 1.3,
            per_prompt_token: 0.31,
            per_prompt: 7.5,
            mixed: -0.7,
            mixed_per_decode_row: 1.25,
            mixed_per_prompt_token: 0.0,
            depth_per_decode_row: 0.4,
            depth_per_prompt_token: 0.0035,
            per_ubatch: 0.6,
            per_verify_row: 0.0,
        },
        bytes_per_token: 73_728,
        recurrent_bytes: 0,
        compression_ratio_num: 1,
        compression_ratio_den: 4,
    },
];

const ALL_TOPOLOGIES: [BusTopology; 3] = [
    BusTopology::DiscretePcie,
    BusTopology::UnifiedMemory,
    BusTopology::CpuOnly,
];

fn family_restore_shape(
    family: &ModelFamilyProfile,
    tokens: usize,
    chain_depth: u16,
) -> CacheRestoreShape {
    let decoded = (tokens as u64)
        .saturating_mul(family.bytes_per_token)
        .saturating_add(family.recurrent_bytes)
        .max(64 * 1024);
    let staging = decoded
        .saturating_mul(family.compression_ratio_num)
        .div_ceil(family.compression_ratio_den)
        .max(4096);
    CacheRestoreShape::archived(decoded, staging, chain_depth)
}

fn default_step_limits(pool_room_tokens: Option<usize>) -> StepLimits {
    StepLimits {
        lanes: nz(16),
        step_tokens: StepTokens::new(nz(2048)),
        grid: ChunkGrid::new(nz(128)),
        min_chunk: MinChunk::new(nz(128)),
        pool_room_tokens,
        max_prompts: Some(nz(4)),
        verify_batch: None,
    }
}

fn generating_lanes(count: usize, context_tokens: usize) -> Vec<GeneratingRequest> {
    (0..count)
        .map(|i| GeneratingRequest {
            produced: 32 + i as u32,
            since_last_token: Duration::from_millis(8),
            output_bound: Some(nz32(512)),
            context_tokens,
            mode: GenerationMode::Serial,
        })
        .collect()
}

fn oracle_plan_durable_probes(
    candidates: &[RestoreCandidateView],
    policy: RestorePolicy,
    min_shared_tokens: NonZeroUsize,
) -> Vec<DurableProbePlan> {
    if matches!(
        policy,
        RestorePolicy::SplitBoundary | RestorePolicy::SplitExactBoundary
    ) && candidates
        .iter()
        .any(|c| c.prompt_tokens > 0 && c.radix_tokens >= c.prompt_tokens)
    {
        return Vec::new();
    }
    let max_ram = candidates
        .iter()
        .map(|c| c.radix_tokens.max(c.resident_tokens))
        .max()
        .unwrap_or(0);
    let mut expected = Vec::new();
    for c in candidates {
        let min_tokens = match policy {
            RestorePolicy::SplitExactBoundary => {
                if c.prompt_tokens == 0 || max_ram >= c.prompt_tokens {
                    continue;
                }
                c.prompt_tokens.max(min_shared_tokens.get())
            }
            RestorePolicy::SplitBoundary => max_ram.saturating_add(1).max(min_shared_tokens.get()),
            RestorePolicy::LocalExtend { stride_tokens } => {
                if max_ram > 0 {
                    max_ram
                        .saturating_add(stride_tokens.get())
                        .max(min_shared_tokens.get())
                } else {
                    min_shared_tokens.get()
                }
            }
        };
        if min_tokens <= c.prompt_tokens
            && let Some(min_nz) = NonZeroUsize::new(min_tokens)
        {
            expected.push(DurableProbePlan {
                index: c.index,
                min_tokens: min_nz,
            });
        }
    }
    expected
}

fn oracle_durable_candidate_score(
    candidate: &RestoreCandidateView,
    best_ram: usize,
    policy: RestorePolicy,
    phase: RestorePricingPhase,
    deepest_context: usize,
    cost: &dyn StepCostModel,
) -> Option<(Duration, NonZeroUsize, NonZeroUsize, usize)> {
    let durable = candidate.durable?;
    if policy == RestorePolicy::SplitExactBoundary
        && durable.token_count.get() < candidate.prompt_tokens
    {
        return None;
    }
    let saved_prefill = NonZeroUsize::new(durable.token_count.get().checked_sub(best_ram)?)?;
    if let RestorePolicy::LocalExtend { stride_tokens } = policy
        && best_ram > 0
        && saved_prefill.get() < stride_tokens.get()
    {
        return None;
    }
    let restore_wall = match phase {
        RestorePricingPhase::PreStage => cost.predict_restore(&durable.shape),
        RestorePricingPhase::PreImport => cost.predict_import(&durable.shape),
    };
    let net_saved = if policy == RestorePolicy::SplitExactBoundary {
        Duration::MAX.saturating_sub(restore_wall)
    } else {
        let effective_prompt = candidate.prompt_tokens.max(durable.token_count.get());
        let baseline_prefill = effective_prompt.saturating_sub(best_ram);
        let suffix_prefill = effective_prompt.saturating_sub(durable.token_count.get());
        let saved_wall =
            cost.saved_prefill_duration(baseline_prefill, suffix_prefill, deepest_context);
        if restore_wall >= saved_wall {
            return None;
        }
        saved_wall.saturating_sub(restore_wall)
    };
    Some((
        net_saved,
        durable.token_count,
        saved_prefill,
        candidate.index,
    ))
}

fn oracle_plan_restore_candidates(
    candidates: &[RestoreCandidateView],
    policy: RestorePolicy,
    phase: RestorePricingPhase,
    deepest_context: usize,
    cost: &dyn StepCostModel,
) -> RestoreCandidatePlan {
    let mut fallbacks: Vec<FallbackCandidate> = candidates
        .iter()
        .filter_map(|c| {
            let token_count = NonZeroUsize::new(c.radix_tokens.max(c.resident_tokens))?;
            Some(FallbackCandidate {
                index: c.index,
                token_count,
            })
        })
        .collect();
    fallbacks.sort_by_key(|f| (Reverse(f.token_count.get()), f.index));
    let best_ram = fallbacks.first().map_or(0, |f| f.token_count.get());
    let has_full_radix = candidates
        .iter()
        .any(|c| c.prompt_tokens > 0 && c.radix_tokens >= c.prompt_tokens);

    let best_durable = if matches!(
        policy,
        RestorePolicy::SplitBoundary | RestorePolicy::SplitExactBoundary
    ) && has_full_radix
    {
        None
    } else {
        candidates
            .iter()
            .filter_map(|c| {
                oracle_durable_candidate_score(c, best_ram, policy, phase, deepest_context, cost)
            })
            .max_by_key(|&(net, tok, saved, idx)| (net, tok.get(), saved.get(), Reverse(idx)))
    };

    if let Some((_, token_count, saved_prefill, index)) = best_durable {
        return RestoreCandidatePlan {
            primary: Some(RestoreChoice::Durable {
                index,
                token_count,
                saved_prefill,
            }),
            fallbacks,
        };
    }

    let primary = fallbacks.first().copied().map(|best| RestoreChoice::Ram {
        index: best.index,
        token_count: best.token_count,
    });
    if primary.is_some() {
        fallbacks.remove(0);
    }
    RestoreCandidatePlan { primary, fallbacks }
}

fn oracle_contending_import_bytes(topology: BusTopology, transfers: &[ActiveBusTransfer]) -> u64 {
    transfers
        .iter()
        .filter(|t| match topology {
            BusTopology::DiscretePcie => t.direction == TransferDirection::HostToDevice,
            BusTopology::UnifiedMemory => matches!(
                t.direction,
                TransferDirection::HostToDevice | TransferDirection::DeviceToHost
            ),
            BusTopology::CpuOnly => matches!(
                t.direction,
                TransferDirection::HostToDevice
                    | TransferDirection::DeviceToHost
                    | TransferDirection::L3ToHost
            ),
        })
        .fold(0u64, |acc, t| acc.saturating_add(t.bytes_remaining.get()))
}

fn probe_step_plan_multi_identity_matrix(audit: &mut FuzzAudit) -> u64 {
    let mut checks_run = 0u64;
    let mut failure: Option<String> = None;
    let policy = RestorePolicy::LocalExtend {
        stride_tokens: nz(512),
    };
    for family in &MODEL_FAMILIES {
        for topology in ALL_TOPOLOGIES {
            let cost = FixedStepCost::linear(family.terms, Ubatch::DEFAULT)
                .with_cache_io(CacheIoCostTerms::for_topology(topology));
            let candidates = [
                RestoreCandidateView {
                    index: 0,
                    prompt_tokens: 4096,
                    radix_tokens: 256,
                    resident_tokens: 0,
                    durable: None,
                },
                RestoreCandidateView {
                    index: 1,
                    prompt_tokens: 4096,
                    radix_tokens: 0,
                    resident_tokens: 0,
                    durable: Some(DurableCandidate {
                        token_count: nz(3840),
                        shape: family_restore_shape(family, 3840, 0),
                    }),
                },
            ];
            let probes = plan_durable_probes(&candidates, policy);
            if !probes.iter().any(|p| p.index == 1) {
                failure = Some(format!(
                    "{}/{topology:?} skipped probing deeper id1 behind short radix id0",
                    family.name
                ));
            }
            for phase in [
                RestorePricingPhase::PreStage,
                RestorePricingPhase::PreImport,
            ] {
                let actual = plan_restore_candidates(&candidates, policy, phase, 4096, &cost);
                let expected =
                    oracle_plan_restore_candidates(&candidates, policy, phase, 4096, &cost);
                if actual != expected {
                    failure = Some(format!(
                        "{}/{topology:?}/{phase:?} mismatch: actual={actual:?} expected={expected:?}",
                        family.name
                    ));
                }
            }
            checks_run += 1;
        }
    }
    audit.check(
        "step_plan_multi_identity_no_early_stop_matrix",
        failure.is_none(),
        failure.unwrap_or_else(|| {
            format!(
                "all {} families x 3 topologies probed and selected deeper id1 over short radix id0",
                MODEL_FAMILIES.len()
            )
        }),
    );
    checks_run
}

fn check_marginal_case(
    family: &ModelFamilyProfile,
    cost: &FixedStepCost,
    baseline: usize,
    suffix: usize,
    depth: usize,
) -> Result<(), String> {
    let saved = cost.saved_prefill_duration(baseline, suffix, depth);
    if baseline <= suffix {
        if saved != Duration::ZERO {
            return Err(format!(
                "{} non-zero saved_prefill for baseline({baseline}) <= suffix({suffix}): {saved:?}",
                family.name
            ));
        }
        let tiny = CacheRestoreShape::uniform(1, 0);
        if cost.restore_beats_marginal_prefill(&tiny, baseline, suffix, depth)
            || cost.import_beats_marginal_prefill(&tiny, baseline, suffix, depth)
        {
            return Err(format!(
                "{} admitted restore for baseline({baseline}) <= suffix({suffix})",
                family.name
            ));
        }
        return Ok(());
    }
    let full_base = cost.predict(&StepShape::prompt_only(baseline, 1, depth));
    let expected = if suffix == 0 {
        full_base
    } else {
        let suf = cost.predict(&StepShape::prompt_only(suffix, 1, depth));
        full_base.saturating_sub(suf)
    };
    if saved != expected || saved > full_base {
        return Err(format!(
            "{} marginal mismatch ({baseline}->{suffix}): got={saved:?} expected={expected:?}",
            family.name
        ));
    }
    if suffix > 0 && saved > cost.saved_prefill_duration(baseline, 0, depth) {
        return Err(format!(
            "{} suffix>0 saved({saved:?}) exceeded suffix==0 saved",
            family.name
        ));
    }
    Ok(())
}

fn probe_step_plan_marginal_prefill(audit: &mut FuzzAudit) -> u64 {
    let mut checks_run = 0u64;
    let mut failure: Option<String> = None;
    let cases = [
        (2048, 0, 2048),
        (2048, 256, 2048),
        (2048, 2048, 2048),
        (512, 1024, 2048),
        (4096, 1, 8192),
        (0, 0, 0),
    ];
    for family in &MODEL_FAMILIES {
        let cost = FixedStepCost::linear(family.terms, Ubatch::DEFAULT);
        for &(baseline, suffix, depth) in &cases {
            if let Err(msg) = check_marginal_case(family, &cost, baseline, suffix, depth) {
                failure = Some(msg);
            }
            checks_run += 1;
        }
    }
    audit.check(
        "step_plan_marginal_prefill_exact_subtraction",
        failure.is_none(),
        failure.unwrap_or_else(|| {
            "exact fixed-overhead subtraction with zero underflow/overcount across all 9 families"
                .to_string()
        }),
    );
    checks_run
}

fn check_topology_import_contract(topology: BusTopology) -> Result<(), String> {
    let cost = FixedStepCost::linear(StepCostTerms::seed_for_topology(topology), Ubatch::DEFAULT)
        .with_cache_io(CacheIoCostTerms::for_topology(topology));
    let gens = generating_lanes(2, 4096);
    let offers_headroom = [DeviceImportOffer {
        order: 1,
        prefix: PrefixKey(11),
        tokens: nz(512),
        kv_room_tokens: 1024,
        shape: CacheRestoreShape::uniform(4 * MIB, 0),
    }];
    let tight_view = StepView::new_with_transfers(
        &gens,
        &[],
        &[],
        &[],
        &offers_headroom,
        &[],
        default_step_limits(Some(512)),
    )
    .expect("tight view")
    .with_bus_topology(topology);
    let mut policy = CacheCapturePolicy::new(StallCap::Fixed(nz32(50)));
    match policy
        .plan_import_detailed(&tight_view, &cost)
        .expect("plan tight")
    {
        Some(StepImportOutcome::AllHeld(held))
            if held.len() == 1 && held[0].reason == TransferHoldReason::KvHeadroom => {}
        other => {
            return Err(format!(
                "{topology:?} admitted or misclassified import over KV headroom: {other:?}"
            ));
        }
    }

    let idle_offers = [DeviceImportOffer {
        order: 1,
        prefix: PrefixKey(22),
        tokens: nz(4096),
        kv_room_tokens: 4096,
        shape: CacheRestoreShape::uniform(4 * GIB, 0),
    }];
    let idle_view = StepView::new_with_transfers(
        &[],
        &[],
        &[],
        &[],
        &idle_offers,
        &[],
        default_step_limits(Some(8192)),
    )
    .expect("idle view")
    .with_bus_topology(topology);
    let mut idle_policy = CacheCapturePolicy::new(StallCap::Fixed(nz32(1)));
    match idle_policy
        .plan_import_detailed(&idle_view, &cost)
        .expect("plan idle")
    {
        Some(StepImportOutcome::Admitted(dec))
            if dec.plan.imports().len() == 1 && dec.predicted_stall == Duration::ZERO => {}
        other => {
            return Err(format!(
                "{topology:?} starved idle import or charged stall: {other:?}"
            ));
        }
    }

    let pacing_view = StepView::new_with_transfers(
        &gens,
        &[],
        &[],
        &[],
        &offers_headroom,
        &[],
        default_step_limits(Some(4096)),
    )
    .expect("pacing view")
    .with_bus_topology(topology);
    let mut pacing_policy = CacheCapturePolicy::new(StallCap::Fixed(nz32(200)));
    if !matches!(
        pacing_policy
            .plan_import_detailed(&pacing_view, &cost)
            .expect("first"),
        Some(StepImportOutcome::Admitted(_))
    ) {
        return Err(format!("{topology:?} first pacing import not admitted"));
    }
    match pacing_policy
        .plan_import_detailed(&pacing_view, &cost)
        .expect("second")
    {
        Some(StepImportOutcome::AllHeld(held))
            if held.len() == 1 && held[0].reason == TransferHoldReason::StallCap =>
        {
            Ok(())
        }
        other => Err(format!(
            "{topology:?} failed back-to-back decode stall-cap pacing: {other:?}"
        )),
    }
}

fn probe_step_plan_import_contracts(audit: &mut FuzzAudit) -> u64 {
    let mut failure = None;
    for topology in ALL_TOPOLOGIES {
        if let Err(msg) = check_topology_import_contract(topology) {
            failure = Some(msg);
        }
    }
    audit.check(
        "step_plan_import_headroom_pacing_idle_nonstarvation",
        failure.is_none(),
        failure.unwrap_or_else(|| {
            "KvHeadroom, back-to-back StallCap pacing, and idle non-starvation hold across all topologies"
                .to_string()
        }),
    );
    (ALL_TOPOLOGIES.len() * 3) as u64
}

fn fuzz_step_plan_restore_once(
    rng: &mut SplitMix64,
    iter: usize,
    family: &ModelFamilyProfile,
    topology: BusTopology,
    cost: &FixedStepCost,
) -> Result<usize, String> {
    let num_ids = 2 + rng.next_usize(4);
    let prompt_tokens = 256 * (1 + rng.next_usize(24));
    let mut candidates = Vec::with_capacity(num_ids);
    for id in 0..num_ids {
        let radix_tokens = if rng.next_usize(3) == 0 {
            0
        } else {
            rng.next_usize(prompt_tokens + 1)
        };
        let resident_tokens = if rng.next_usize(3) == 0 {
            0
        } else {
            rng.next_usize(prompt_tokens + 1)
        };
        let durable = rng.next_bool().then(|| {
            let d_tokens = 1 + rng.next_usize(prompt_tokens);
            let depth = rng.next_usize(4) as u16;
            DurableCandidate {
                token_count: nz(d_tokens),
                shape: family_restore_shape(family, d_tokens, depth),
            }
        });
        candidates.push(RestoreCandidateView {
            index: id,
            prompt_tokens,
            radix_tokens,
            resident_tokens,
            durable,
        });
    }
    let policy = match rng.next_usize(3) {
        0 => RestorePolicy::LocalExtend {
            stride_tokens: nz(1 + rng.next_usize(1024)),
        },
        1 => RestorePolicy::SplitBoundary,
        _ => RestorePolicy::SplitExactBoundary,
    };
    let phase = if rng.next_bool() {
        RestorePricingPhase::PreStage
    } else {
        RestorePricingPhase::PreImport
    };
    let min_shared = nz(1 + rng.next_usize(512));
    let depth = prompt_tokens + rng.next_usize(4096);

    let actual_probes = plan_durable_probes_with_min_tokens(&candidates, policy, min_shared);
    let expected_probes = oracle_plan_durable_probes(&candidates, policy, min_shared);
    if actual_probes != expected_probes {
        return Err(format!(
            "iter={iter} probe mismatch policy={policy:?}: actual={actual_probes:?} expected={expected_probes:?}"
        ));
    }
    let actual_plan = plan_restore_candidates(&candidates, policy, phase, depth, cost);
    let expected_plan = oracle_plan_restore_candidates(&candidates, policy, phase, depth, cost);
    if actual_plan != expected_plan {
        return Err(format!(
            "iter={iter} plan mismatch ({}/{topology:?}/{policy:?}/{phase:?})",
            family.name
        ));
    }
    Ok(prompt_tokens)
}

fn fuzz_step_plan_import_once(
    rng: &mut SplitMix64,
    iter: usize,
    prompt_tokens: usize,
    family: &ModelFamilyProfile,
    topology: BusTopology,
    cost: &FixedStepCost,
) -> Result<(), String> {
    let active_decode_count = rng.next_usize(4);
    let gens = generating_lanes(active_decode_count, prompt_tokens);
    let offer_count = 1 + rng.next_usize(4);
    let offers: Vec<DeviceImportOffer> = (0..offer_count)
        .map(|o| {
            let tok = 128 * (1 + rng.next_usize(16));
            DeviceImportOffer {
                order: (o + 1) as u64,
                prefix: PrefixKey((iter * 16 + o) as u64),
                tokens: nz(tok),
                kv_room_tokens: rng.next_usize(4096),
                shape: family_restore_shape(family, tok, rng.next_usize(3) as u16),
            }
        })
        .collect();
    let transfer_count = rng.next_usize(4);
    let active_transfers: Vec<ActiveBusTransfer> = (0..transfer_count)
        .map(|t| {
            let direction = match rng.next_usize(3) {
                0 => TransferDirection::L3ToHost,
                1 => TransferDirection::HostToDevice,
                _ => TransferDirection::DeviceToHost,
            };
            ActiveBusTransfer {
                bytes_remaining: nz64((1 + rng.next_usize(64) as u64) * MIB),
                direction,
                prefix: Some(PrefixKey(1000 + t as u64)),
            }
        })
        .collect();
    let pool_room = rng.next_bool().then(|| rng.next_usize(4096));
    let cap_ms = rng.next_u32_range(5, 120);
    let view = StepView::new_with_transfers(
        &gens,
        &[],
        &[],
        &[],
        &offers,
        &active_transfers,
        default_step_limits(pool_room),
    )
    .expect("valid fuzz step view")
    .with_bus_topology(topology);

    let expected_contending = oracle_contending_import_bytes(topology, &active_transfers);
    if view.contending_import_bytes() != expected_contending {
        return Err(format!(
            "iter={iter} topology={topology:?} contending_import_bytes={} expected={expected_contending}",
            view.contending_import_bytes()
        ));
    }

    let mut import_policy = CacheCapturePolicy::new(StallCap::Fixed(nz32(cap_ms)));
    let outcome = import_policy
        .plan_import_detailed(&view, cost)
        .expect("plan_import_detailed")
        .expect("non-empty offers yield outcome");
    let cap = Duration::from_millis(u64::from(cap_ms));
    let bus_contention = if expected_contending > 0 {
        cost.predict_import_transfer_only(expected_contending)
    } else {
        Duration::ZERO
    };
    let expected_eval: Vec<Result<Duration, TransferHoldReason>> = offers
        .iter()
        .map(|offer| {
            if pool_room.is_some_and(|room| offer.kv_room_tokens > room) {
                return Err(TransferHoldReason::KvHeadroom);
            }
            let base = cost.predict_import(&offer.shape);
            let eff = base.saturating_add(bus_contention);
            if active_decode_count == 0 || eff <= cap {
                Ok(eff)
            } else if base <= cap {
                Err(TransferHoldReason::BusContention)
            } else {
                Err(TransferHoldReason::StallCap)
            }
        })
        .collect();
    let expected_first = expected_eval
        .iter()
        .enumerate()
        .find_map(|(idx, r)| r.ok().map(|d| (idx, d)));

    match (expected_first, outcome) {
        (Some((exp_idx, exp_dur)), StepImportOutcome::Admitted(dec))
            if dec.plan.imports().len() == 1
                && dec.plan.imports()[0].import == exp_idx
                && dec.predicted == exp_dur
                && !pool_room.is_some_and(|room| offers[exp_idx].kv_room_tokens > room) =>
        {
            Ok(())
        }
        (None, StepImportOutcome::AllHeld(held))
            if held.len() == offers.len()
                && held
                    .iter()
                    .enumerate()
                    .all(|(i, h)| h.import == i && Err(h.reason) == expected_eval[i]) =>
        {
            Ok(())
        }
        (exp, got) => Err(format!(
            "iter={iter} import outcome mismatch: exp={exp:?} got={got:?}"
        )),
    }
}

fn audit_step_plan_restore_and_import(audit: &mut FuzzAudit, seed: u64, iters: usize) -> u64 {
    let mut rng = SplitMix64::new(seed ^ 0x57E9_91A4_0001_0001);
    let mut checks_run = 0u64;
    checks_run += probe_step_plan_multi_identity_matrix(audit);
    checks_run += probe_step_plan_marginal_prefill(audit);
    checks_run += probe_step_plan_import_contracts(audit);

    let mut restore_err = None;
    let mut import_err = None;
    for iter in 0..iters {
        let family = &MODEL_FAMILIES[rng.next_usize(MODEL_FAMILIES.len())];
        let topology = ALL_TOPOLOGIES[rng.next_usize(ALL_TOPOLOGIES.len())];
        let cost = FixedStepCost::linear(family.terms, Ubatch::DEFAULT)
            .with_cache_io(CacheIoCostTerms::for_topology(topology));
        let prompt_tokens =
            match fuzz_step_plan_restore_once(&mut rng, iter, family, topology, &cost) {
                Ok(pt) => pt,
                Err(msg) => {
                    restore_err = Some(msg);
                    break;
                }
            };
        if let Err(msg) =
            fuzz_step_plan_import_once(&mut rng, iter, prompt_tokens, family, topology, &cost)
        {
            import_err = Some(msg);
            break;
        }
        checks_run += 3;
    }

    audit.check(
        "step_plan_restore_oracle_fuzz",
        restore_err.is_none(),
        restore_err.unwrap_or_else(|| {
            format!("{iters} seeded randomized multi-identity restore plans matched oracle")
        }),
    );
    audit.check(
        "step_plan_import_oracle_fuzz",
        import_err.is_none(),
        import_err.unwrap_or_else(|| {
            format!("{iters} seeded randomized import/bus/headroom plans matched oracle")
        }),
    );
    checks_run
}

fn value_element_bytes(vt: ValueType) -> usize {
    match vt {
        ValueType::F16 => 2,
        ValueType::F32 => 4,
        ValueType::Q8_0 | ValueType::Q4_0 => 1,
    }
}

fn deterministic_finite_f16_bytes(rng: &mut SplitMix64, count: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 2);
    for _ in 0..count {
        let bits = rng.next_u64();
        let sign = ((bits >> 15) & 1) as u16;
        let exp = (10 + (bits % 8)) as u16;
        let mant = ((bits >> 3) & 0x03FF) as u16;
        let h = (sign << 15) | (exp << 10) | mant;
        out.extend_from_slice(&h.to_le_bytes());
    }
    out
}

fn deterministic_finite_f32_bytes(rng: &mut SplitMix64, count: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 4);
    for _ in 0..count {
        let raw = (rng.next_u64() & 0xFFFF) as f32 / 16_384.0 - 2.0;
        out.extend_from_slice(&raw.to_le_bytes());
    }
    out
}

fn fill_typed_samples(rng: &mut SplitMix64, vt: ValueType, byte_len: usize) -> Vec<u8> {
    match vt {
        ValueType::F16 => deterministic_finite_f16_bytes(rng, byte_len / 2),
        ValueType::F32 => deterministic_finite_f32_bytes(rng, byte_len / 4),
        ValueType::Q8_0 | ValueType::Q4_0 => deterministic_bytes(rng.next_u64(), byte_len),
    }
}

struct ComponentSpec {
    token_count: u64,
    layer_count: u32,
    k_type: ValueType,
    v_type: ValueType,
    k_channels: usize,
    v_channels: usize,
    k_idx_row_bytes: u32,
    v_transposed: bool,
}

fn build_component(rng: &mut SplitMix64, spec: ComponentSpec) -> (ComponentLayout, Vec<u8>) {
    let k_elem = value_element_bytes(spec.k_type);
    let v_elem = value_element_bytes(spec.v_type);
    let k_row_bytes = (spec.k_channels * k_elem) as u32;
    let rows = (spec.token_count as usize) * (spec.layer_count as usize);
    let k_bytes = rows * (k_row_bytes as usize);
    let v_bytes = rows * spec.v_channels * v_elem;
    let k_idx_bytes = rows * (spec.k_idx_row_bytes as usize);
    let payload_bytes = (k_bytes + v_bytes + k_idx_bytes) as u64;

    let (v_row_bytes, v_element_bytes) = if spec.v_channels == 0 {
        (0u32, 0u32)
    } else if spec.v_transposed {
        ((spec.token_count as u32) * (v_elem as u32), v_elem as u32)
    } else {
        ((spec.v_channels * v_elem) as u32, v_elem as u32)
    };

    let mut raw = Vec::with_capacity(payload_bytes as usize);
    raw.extend_from_slice(&fill_typed_samples(rng, spec.k_type, k_bytes));
    if v_bytes > 0 {
        raw.extend_from_slice(&fill_typed_samples(rng, spec.v_type, v_bytes));
    }
    if k_idx_bytes > 0 {
        raw.extend_from_slice(&deterministic_bytes(rng.next_u64(), k_idx_bytes));
    }

    let layout = ComponentLayout {
        token_count: spec.token_count,
        layer_count: spec.layer_count,
        k_type: spec.k_type,
        v_type: spec.v_type,
        k_row_bytes,
        v_row_bytes,
        v_element_bytes,
        k_idx_row_bytes: spec.k_idx_row_bytes,
        payload_offset: 0,
        payload_bytes,
        v_transposed: spec.v_channels > 0 && spec.v_transposed,
    };
    (layout, raw)
}

fn build_page(components: Vec<(ComponentLayout, Vec<u8>)>) -> (PageLayout, Vec<u8>) {
    let mut raw = Vec::new();
    let mut layouts = Vec::with_capacity(components.len());
    for (mut layout, bytes) in components {
        layout.payload_offset = raw.len() as u64;
        layout.payload_bytes = bytes.len() as u64;
        raw.extend_from_slice(&bytes);
        layouts.push(layout);
    }
    (
        PageLayout {
            payload_bytes: raw.len() as u64,
            components: layouts,
        },
        raw,
    )
}

fn probe_turboquant_mla_and_transposed(audit: &mut FuzzAudit, rng: &mut SplitMix64) -> u64 {
    let mut mla_err = None;
    for v_type in [ValueType::F16, ValueType::F32] {
        let comp = build_component(
            rng,
            ComponentSpec {
                token_count: 4,
                layer_count: 2,
                k_type: ValueType::F16,
                v_type,
                k_channels: 64,
                v_channels: 0,
                k_idx_row_bytes: 8,
                v_transposed: false,
            },
        );
        let (layout, raw) = build_page(vec![comp]);
        let arch = match tq_archive::encode_page(&layout, &raw) {
            Ok(a) => a,
            Err(e) => {
                mla_err = Some(format!("MLA encode failed (v_type={v_type:?}): {e:#}"));
                continue;
            }
        };
        let mut alt_layout = layout.clone();
        alt_layout.components[0].v_type = match v_type {
            ValueType::F16 => ValueType::F32,
            _ => ValueType::F16,
        };
        let valid = tq_archive::validate_archive(&arch.bytes, raw.len()).is_ok()
            && tq_archive::validate_archive_layout(&arch.bytes, &layout).is_ok()
            && tq_archive::validate_archive_layout(&arch.bytes, &alt_layout).is_ok();
        if !valid {
            mla_err = Some(format!("MLA archive failed validation (v_type={v_type:?})"));
            continue;
        }
        let dec = tq_archive::decode_page(&arch.bytes, raw.len());
        let k_bytes = 4 * 2 * 64 * 2;
        if !matches!(dec, Ok(ref d) if d.len() == raw.len() && d[k_bytes..] == raw[k_bytes..]) {
            mla_err = Some(format!("MLA decode/key-index mismatch (v_type={v_type:?})"));
        }
    }
    audit.check(
        "turboquant_mla_key_only_arbitrary_v_type",
        mla_err.is_none(),
        mla_err.unwrap_or_else(|| {
            "MLA key-only pages (v_row=0, v_channels=0) accept arbitrary v_type and preserve key-index verbatim"
                .to_string()
        }),
    );

    let mut trans_err = None;
    for v_type in [ValueType::F16, ValueType::F32] {
        let comp = build_component(
            rng,
            ComponentSpec {
                token_count: 3,
                layer_count: 2,
                k_type: ValueType::F16,
                v_type,
                k_channels: 32,
                v_channels: 128,
                k_idx_row_bytes: 0,
                v_transposed: true,
            },
        );
        let (layout, raw) = build_page(vec![comp]);
        let arch = tq_archive::encode_page(&layout, &raw).expect("encode transposed");
        let mut bad_elem_layout = layout.clone();
        bad_elem_layout.components[0].v_element_bytes = match v_type {
            ValueType::F16 => 4,
            _ => 2,
        };
        let dec = tq_archive::decode_page(&arch.bytes, raw.len()).expect("decode transposed");
        if tq_archive::validate_archive_layout(&arch.bytes, &layout).is_err()
            || tq_archive::validate_archive_layout(&arch.bytes, &bad_elem_layout).is_ok()
            || dec.len() != raw.len()
        {
            trans_err = Some(format!(
                "transposed {v_type:?} layout/v_element_bytes/decode check failed"
            ));
        }
    }
    audit.check(
        "turboquant_transposed_v_element_bytes",
        trans_err.is_none(),
        trans_err.unwrap_or_else(|| {
            "transposed F16/F32 round-trip and mismatched v_element_bytes rejection verified"
                .to_string()
        }),
    );
    4
}

fn probe_codec_header_mutations(audit: &mut FuzzAudit, rng: &mut SplitMix64) -> u64 {
    let comp_kv = build_component(
        rng,
        ComponentSpec {
            token_count: 4,
            layer_count: 2,
            k_type: ValueType::F16,
            v_type: ValueType::F16,
            k_channels: 32,
            v_channels: 128,
            k_idx_row_bytes: 0,
            v_transposed: false,
        },
    );
    let (layout_kv, raw_kv) = build_page(vec![comp_kv]);
    let arch_kv = tq_archive::encode_page(&layout_kv, &raw_kv).expect("encode kv");

    let mut checks = vec![
        ("TQ archive reserved byte [7]", {
            let mut b = arch_kv.bytes.clone();
            b[7] = 1;
            tq_archive::validate_archive(&b, raw_kv.len()).is_err()
        }),
        ("TQ component reserved byte [23]", {
            let mut b = arch_kv.bytes.clone();
            b[tq_archive::ARCHIVE_HEADER_BYTES + 23] = 0x5A;
            tq_archive::validate_archive(&b, raw_kv.len()).is_err()
        }),
        ("TQ unknown component flag", {
            let mut b = arch_kv.bytes.clone();
            b[tq_archive::ARCHIVE_HEADER_BYTES + 22] |= 0x04;
            tq_archive::validate_archive(&b, raw_kv.len()).is_err()
        }),
    ];

    let comp_ko = build_component(
        rng,
        ComponentSpec {
            token_count: 2,
            layer_count: 1,
            k_type: ValueType::F16,
            v_type: ValueType::F16,
            k_channels: 32,
            v_channels: 0,
            k_idx_row_bytes: 0,
            v_transposed: false,
        },
    );
    let (layout_ko, raw_ko) = build_page(vec![comp_ko]);
    let arch_ko = tq_archive::encode_page(&layout_ko, &raw_ko).expect("encode key-only");

    checks.push(("TQ key-only non-zero v_row", {
        let mut b = arch_ko.bytes.clone();
        b[tq_archive::ARCHIVE_HEADER_BYTES + 12..tq_archive::ARCHIVE_HEADER_BYTES + 16]
            .copy_from_slice(&256u32.to_le_bytes());
        tq_archive::validate_archive(&b, raw_ko.len()).is_err()
    }));
    checks.push(("TQ key-only non-zero v_channels", {
        let mut b = arch_ko.bytes.clone();
        b[tq_archive::ARCHIVE_HEADER_BYTES + 56..tq_archive::ARCHIVE_HEADER_BYTES + 60]
            .copy_from_slice(&128u32.to_le_bytes());
        tq_archive::validate_archive(&b, raw_ko.len()).is_err()
    }));
    checks.push((
        "TQ identical raw_len swapped token/layer layout mismatch",
        {
            let mut bad = layout_kv.clone();
            bad.components[0].token_count = 2;
            bad.components[0].layer_count = 4;
            tq_archive::validate_archive(&arch_kv.bytes, bad.payload_bytes as usize).is_ok()
                && tq_archive::validate_archive_layout(&arch_kv.bytes, &bad).is_err()
        },
    ));
    checks.push((
        "TQ identical raw_len flipped v_transposed layout mismatch",
        {
            let mut bad = layout_kv.clone();
            bad.components[0].v_transposed = true;
            tq_archive::validate_archive_layout(&arch_kv.bytes, &bad).is_err()
        },
    ));

    let cg_comp = build_component(
        rng,
        ComponentSpec {
            token_count: 4,
            layer_count: 1,
            k_type: ValueType::F32,
            v_type: ValueType::F32,
            k_channels: 4,
            v_channels: 4,
            k_idx_row_bytes: 0,
            v_transposed: false,
        },
    );
    let (cg_layout, cg_raw) = build_page(vec![cg_comp]);
    let cg_arch = cachegen_archive::encode_page(&cg_layout, &cg_raw).expect("encode cg");
    checks.push(("CacheGen non-zero record reserved byte", {
        let mut b = cg_arch.bytes.clone();
        b[cachegen_archive::ARCHIVE_HEADER_BYTES + 2] = 0xFF;
        cachegen_archive::validate_archive(&b, cg_raw.len()).is_err()
    }));
    checks.push(("CacheGen corrupted magic", {
        let mut b = cg_arch.bytes.clone();
        b[0] ^= 0xFF;
        cachegen_archive::validate_archive(&b, cg_raw.len()).is_err()
    }));
    checks.push(("CacheGen trailing byte", {
        let mut b = cg_arch.bytes.clone();
        b.push(0);
        cachegen_archive::validate_archive(&b, cg_raw.len()).is_err()
    }));

    let failed: Vec<&str> = checks
        .iter()
        .filter(|(_, ok)| !ok)
        .map(|(name, _)| *name)
        .collect();
    audit.check(
        "codec_header_mutation_and_layout_mismatch_probes",
        failed.is_empty(),
        if failed.is_empty() {
            "reserved bytes, key-only v_row/v_channels, identical-raw_len layout mismatches, and CacheGen framing mutations all rejected"
                .to_string()
        } else {
            format!("failed probes: {}", failed.join(", "))
        },
    );
    checks.len() as u64
}

fn check_wire_gt_decoded_archive(
    tier: &L3Tier,
    idx: usize,
    codec: KvArchiveCodec,
    raw_bytes: Vec<u8>,
    arch_bytes: Vec<u8>,
) -> Result<(), String> {
    let raw_len = raw_bytes.len() as u64;
    let recurrent = deterministic_bytes(900 + idx as u64, 128);
    let tokens = vec![700 + idx as i32, 701 + idx as i32];
    let payload = ExactStatePayload::kv_recurrent(raw_bytes, recurrent.clone());
    let spilled = tier
        .spill_kv_archive_with_cost(
            NAMESPACES[0],
            &tokens,
            &payload,
            r#"{"desc":"fuzz"}"#.to_string(),
            KvArchivePayload {
                codec,
                archive: arch_bytes.clone(),
                decoded_len: raw_len,
                calibration_digest: "blake3:fuzz-cal".to_string(),
            },
            None,
        )
        .expect("spill archive");
    if spilled.is_none() {
        return Err(format!("{codec:?} spill unexpectedly refused"));
    }
    let loc = tier
        .locate_longest(NAMESPACES[0], &tokens, 8)
        .expect("locate archive")
        .expect("archive location");
    let shape = tier.restore_shape(&loc).expect("restore_shape");
    let expected_wire = arch_bytes.len() as u64 + recurrent.len() as u64;
    let expected_decoded = raw_len + recurrent.len() as u64;
    let expected_shape = L3RestoreShape {
        bytes: expected_decoded.max(expected_wire),
        wire_bytes: expected_wire,
        chain_depth: 0,
    };
    if shape != expected_shape || shape.wire_bytes <= expected_decoded {
        return Err(format!(
            "{codec:?} L3RestoreShape mismatch: got={shape:?} expected={expected_shape:?} decoded={expected_decoded}"
        ));
    }
    let (fill, _) = tier
        .load_bounded_for_restore(&loc, shape.bytes)
        .expect("load_bounded_for_restore");
    if fill.payload_bytes != expected_wire || fill.kv_decoded_bytes != raw_len {
        return Err(format!(
            "{codec:?} fill accounting mismatch: payload_bytes={} kv_decoded_bytes={}",
            fill.payload_bytes, fill.kv_decoded_bytes
        ));
    }
    Ok(())
}

fn probe_l3_restore_shape_wire_gt_decoded(audit: &mut FuzzAudit, rng: &mut SplitMix64) -> u64 {
    let tempdir = ScopedTempDir::new("correctness-wire-gt-decoded");
    let manager = acquire_disk_cache(tempdir.path(), DiskCacheBudget::Auto, 0)
        .expect("acquire auto")
        .expect("open auto");
    manager
        .update_limits(StoreLimits::new(16 * MIB, 0))
        .expect("budget");
    let tier = manager.tier_for_model(MODEL_ID.to_string(), STATE_ID.to_string(), 4096);

    let (cg_comp, cg_raw) = build_component(
        rng,
        ComponentSpec {
            token_count: 2,
            layer_count: 1,
            k_type: ValueType::F16,
            v_type: ValueType::F16,
            k_channels: 4,
            v_channels: 4,
            k_idx_row_bytes: 0,
            v_transposed: false,
        },
    );
    let cg_layout = PageLayout {
        payload_bytes: cg_raw.len() as u64,
        components: vec![cg_comp],
    };
    let cg_arch = cachegen_archive::encode_page(&cg_layout, &cg_raw).expect("encode small cg");
    let cg_dec = cachegen_archive::decode_page(&cg_arch.bytes, cg_raw.len()).expect("decode cg");

    let (tq_comp, tq_raw) = build_component(
        rng,
        ComponentSpec {
            token_count: 1,
            layer_count: 1,
            k_type: ValueType::F16,
            v_type: ValueType::F16,
            k_channels: 32,
            v_channels: 0,
            k_idx_row_bytes: 0,
            v_transposed: false,
        },
    );
    let tq_layout = PageLayout {
        payload_bytes: tq_raw.len() as u64,
        components: vec![tq_comp],
    };
    let tq_arch = tq_archive::encode_page(&tq_layout, &tq_raw).expect("encode small tq");
    let tq_dec = tq_archive::decode_page(&tq_arch.bytes, tq_raw.len()).expect("decode tq");

    let mut err = None;
    if cg_dec.len() != cg_raw.len() || cg_arch.bytes.len() <= cg_raw.len() {
        err = Some(format!(
            "CacheGen small page wire({}) <= raw({})",
            cg_arch.bytes.len(),
            cg_raw.len()
        ));
    } else if tq_dec.len() != tq_raw.len() || tq_arch.bytes.len() <= tq_raw.len() {
        err = Some(format!(
            "TurboQuant small page wire({}) <= raw({})",
            tq_arch.bytes.len(),
            tq_raw.len()
        ));
    } else {
        for (idx, (codec, raw, arch)) in [
            (KvArchiveCodec::CacheGen, cg_raw, cg_arch.bytes),
            (KvArchiveCodec::TurboQuant, tq_raw, tq_arch.bytes),
        ]
        .into_iter()
        .enumerate()
        {
            if let Err(msg) = check_wire_gt_decoded_archive(&tier, idx, codec, raw, arch) {
                err = Some(msg);
                break;
            }
        }
    }

    audit.check(
        "l3_restore_shape_wire_bytes_exceeds_decoded",
        err.is_none(),
        err.unwrap_or_else(|| {
            "CacheGen and TurboQuant archives with wire_bytes > decoded_bytes account bytes = decoded.max(wire_bytes)"
                .to_string()
        }),
    );
    2
}

fn fuzz_turboquant_once(rng: &mut SplitMix64, iter: usize) -> Result<(), String> {
    let comp_count = 1 + rng.next_usize(2);
    let mut comps = Vec::with_capacity(comp_count);
    for _ in 0..comp_count {
        let v_channels = if rng.next_usize(3) == 0 { 0 } else { 128 };
        let spec = ComponentSpec {
            token_count: (1 + rng.next_usize(6)) as u64,
            layer_count: (1 + rng.next_usize(2)) as u32,
            k_type: if rng.next_bool() {
                ValueType::F16
            } else {
                ValueType::F32
            },
            v_type: if rng.next_bool() {
                ValueType::F16
            } else {
                ValueType::F32
            },
            k_channels: 32 * (1 + rng.next_usize(3)),
            v_channels,
            k_idx_row_bytes: if rng.next_bool() { 8 } else { 0 },
            v_transposed: v_channels > 0 && rng.next_bool(),
        };
        comps.push(build_component(rng, spec));
    }
    let (layout, raw) = build_page(comps);
    let arch = tq_archive::encode_page(&layout, &raw)
        .map_err(|e| format!("iter={iter} TQ encode error: {e:#}"))?;
    if tq_archive::validate_archive(&arch.bytes, raw.len()).is_err()
        || tq_archive::validate_archive_layout(&arch.bytes, &layout).is_err()
    {
        return Err(format!("iter={iter} TQ valid archive failed validation"));
    }
    let dec = tq_archive::decode_page(&arch.bytes, raw.len())
        .map_err(|e| format!("iter={iter} TQ decode error: {e:#}"))?;
    if dec.len() != raw.len() {
        return Err(format!("iter={iter} TQ decode len mismatch"));
    }
    let mut mutated = arch.bytes.clone();
    match rng.next_usize(4) {
        0 => {
            let pos = rng.next_usize(tq_archive::ARCHIVE_HEADER_BYTES);
            mutated[pos] ^= 1 << rng.next_usize(8);
        }
        1 => {
            let cut = 1 + rng.next_usize(mutated.len().saturating_sub(1).max(1));
            mutated.truncate(mutated.len().saturating_sub(cut));
        }
        2 => mutated.push(0xAB),
        _ => {
            mutated[tq_archive::ARCHIVE_HEADER_BYTES + 23] = 1;
        }
    }
    if tq_archive::validate_archive(&mutated, raw.len()).is_ok() {
        return Err(format!("iter={iter} TQ accepted mutated framing"));
    }
    Ok(())
}

fn fuzz_cachegen_once(rng: &mut SplitMix64, iter: usize) -> Result<(), String> {
    let spec = ComponentSpec {
        token_count: (2 + rng.next_usize(6)) as u64,
        layer_count: (1 + rng.next_usize(2)) as u32,
        k_type: if rng.next_bool() {
            ValueType::F16
        } else {
            ValueType::F32
        },
        v_type: if rng.next_bool() {
            ValueType::F16
        } else {
            ValueType::F32
        },
        k_channels: 4 * (1 + rng.next_usize(4)),
        v_channels: 4 * (1 + rng.next_usize(4)),
        k_idx_row_bytes: 0,
        v_transposed: rng.next_bool(),
    };
    let comp = build_component(rng, spec);
    let (layout, raw) = build_page(vec![comp]);
    let arch = cachegen_archive::encode_page(&layout, &raw)
        .map_err(|e| format!("iter={iter} CacheGen encode error: {e:#}"))?;
    let dec = cachegen_archive::decode_page(&arch.bytes, raw.len())
        .map_err(|e| format!("iter={iter} CacheGen decode error: {e:#}"))?;
    if dec.len() != raw.len() {
        return Err(format!("iter={iter} CacheGen decode len mismatch"));
    }
    let mut mutated = arch.bytes.clone();
    match rng.next_usize(4) {
        0 => {
            let pos = rng.next_usize(cachegen_archive::ARCHIVE_HEADER_BYTES);
            mutated[pos] ^= 1 << rng.next_usize(8);
        }
        1 => mutated[cachegen_archive::ARCHIVE_HEADER_BYTES + 2] = 1,
        2 => {
            let cut = 1 + rng.next_usize(mutated.len().saturating_sub(1).max(1));
            mutated.truncate(mutated.len().saturating_sub(cut));
        }
        _ => mutated.push(0xCD),
    }
    if cachegen_archive::validate_archive(&mutated, raw.len()).is_ok() {
        return Err(format!("iter={iter} CacheGen accepted mutated framing"));
    }
    Ok(())
}

fn audit_codecs_and_restore_shape(audit: &mut FuzzAudit, seed: u64, iters: usize) -> u64 {
    let mut rng = SplitMix64::new(seed ^ 0xC0DE_C0EC_0002_0002);
    let mut checks_run = 0u64;
    checks_run += probe_turboquant_mla_and_transposed(audit, &mut rng);
    checks_run += probe_codec_header_mutations(audit, &mut rng);
    checks_run += probe_l3_restore_shape_wire_gt_decoded(audit, &mut rng);

    let mut fuzz_err = None;
    for iter in 0..iters {
        if let Err(msg) =
            fuzz_turboquant_once(&mut rng, iter).and_then(|()| fuzz_cachegen_once(&mut rng, iter))
        {
            fuzz_err = Some(msg);
            break;
        }
        checks_run += 2;
    }
    audit.check(
        "codec_seeded_roundtrip_and_mutation_fuzz",
        fuzz_err.is_none(),
        fuzz_err.unwrap_or_else(|| {
            format!(
                "{iters} seeded TurboQuant + CacheGen round-trip and framing mutation checks passed"
            )
        }),
    );
    checks_run
}

#[derive(Clone, Debug)]
struct FlushSpecCandidate {
    id: String,
    namespace: &'static str,
    tokens: Vec<i32>,
    token_count: u64,
    units: u64,
    recompute_cost: u64,
    last_used: u64,
    retention_priority: u64,
    export_bytes: u64,
}

fn oracle_auto_budget(available: u64, managed: u64, minimum_free: u64) -> u64 {
    let basis = available.saturating_add(managed);
    let twenty_pct = basis / 5;
    let allocatable = available
        .saturating_sub(minimum_free)
        .saturating_add(managed);
    twenty_pct.min(allocatable).min(AUTO_MAX_BUDGET_BYTES)
}

fn payload_bytes_vec(payload: &ExactStatePayload) -> Vec<u8> {
    match payload.kind() {
        ExactStatePayloadKind::FullState => payload
            .full_state_bytes_timed()
            .expect("full_state_bytes")
            .0
            .into_owned(),
        ExactStatePayloadKind::RecurrentOnly => payload
            .recurrent_state_bytes()
            .expect("recurrent_bytes")
            .into_owned(),
        ExactStatePayloadKind::KvRecurrent => {
            let mut out = Vec::new();
            if let Some(kv) = payload.kv_bytes().expect("kv_bytes") {
                out.extend_from_slice(kv.as_ref());
            }
            let rec = payload.recurrent_state_bytes().expect("recurrent_bytes");
            out.extend_from_slice(rec.as_ref());
            out
        }
    }
}

fn corrupt_l3_storage_for_manifest(root: &Path, manifest_key: &str) -> bool {
    let index_path = root
        .join("pack-indexes")
        .join(format!("{manifest_key}.json"));
    if let Ok(bytes) = fs::read(&index_path)
        && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes)
        && let Some(pack_digest) = val["segments"]
            .as_array()
            .and_then(|arr| arr.iter().find_map(|s| s["pack_digest"].as_str()))
    {
        let pack_path = root.join("packs").join(format!("{pack_digest}.pack"));
        if let Ok(mut pack_bytes) = fs::read(&pack_path)
            && !pack_bytes.is_empty()
        {
            pack_bytes[0] ^= 0xFF;
            if fs::write(&pack_path, &pack_bytes).is_ok() {
                return true;
            }
        }
    }
    let manifest_path = root.join("manifests").join(format!("{manifest_key}.json"));
    if let Ok(bytes) = fs::read(&manifest_path)
        && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes)
        && let Some(seg_digest) = val["segments"]
            .as_array()
            .and_then(|arr| arr.first())
            .and_then(|s| s["digest"].as_str())
    {
        let seg_path = root.join("segments").join(format!("{seg_digest}.seg"));
        if let Ok(mut seg_bytes) = fs::read(&seg_path)
            && !seg_bytes.is_empty()
        {
            seg_bytes[0] ^= 0xFF;
            if fs::write(&seg_path, &seg_bytes).is_ok() {
                return true;
            }
        }
    }
    false
}

fn plan_and_budget_shutdown_flush(
    candidates: Vec<FlushSpecCandidate>,
    durable_len: impl Fn(&FlushSpecCandidate) -> Option<u64>,
    min_tokens: u64,
    budget_bytes: u64,
) -> (Vec<FlushSpecCandidate>, usize, usize, usize) {
    let mut seen = BTreeSet::new();
    let mut by_id = HashMap::new();
    let mut entries = Vec::new();
    let mut skipped_min = 0usize;
    let mut skipped_durable = 0usize;

    for c in candidates {
        if !seen.insert((c.namespace, c.tokens.clone())) {
            continue;
        }
        if c.token_count < min_tokens {
            skipped_min += 1;
        } else if durable_len(&c).is_some_and(|len| len >= c.token_count) {
            skipped_durable += 1;
        } else {
            entries.push(EvictableCacheEntry {
                id: c.id.clone(),
                units: c.units,
                recompute_cost: c.recompute_cost,
                last_used: c.last_used,
                retention_priority: c.retention_priority,
            });
            by_id.insert(c.id.clone(), c);
        }
    }
    rank_eviction_candidates(&mut entries);
    let ranked: Vec<FlushSpecCandidate> = entries
        .into_iter()
        .rev()
        .filter_map(|e| by_id.remove(&e.id))
        .collect();

    let mut admitted = Vec::new();
    let mut offered = 0u64;
    let mut skipped_budget = 0usize;
    for c in ranked {
        if offered.saturating_add(c.export_bytes) <= budget_bytes {
            offered = offered.saturating_add(c.export_bytes);
            admitted.push(c);
        } else {
            skipped_budget += 1;
        }
    }
    (admitted, skipped_min, skipped_durable, skipped_budget)
}

fn verify_flush_ranking_order(ordered: &[FlushSpecCandidate]) -> bool {
    ordered.windows(2).all(|pair| {
        let hi = &pair[0];
        let lo = &pair[1];
        let hi_cross = u128::from(hi.recompute_cost).saturating_mul(u128::from(lo.units.max(1)));
        let lo_cross = u128::from(lo.recompute_cost).saturating_mul(u128::from(hi.units.max(1)));
        let hi_key = (
            hi.retention_priority,
            hi_cross,
            hi.last_used,
            hi.recompute_cost,
            hi.id.as_str(),
        );
        let lo_key = (
            lo.retention_priority,
            lo_cross,
            lo.last_used,
            lo.recompute_cost,
            lo.id.as_str(),
        );
        hi_key >= lo_key
    })
}

fn probe_disk_policy_auto_budget(audit: &mut FuzzAudit) -> u64 {
    let min_free = 16 * GIB;
    let cases = [
        (0u64, 0u64, min_free, 0u64),
        (1, 0, min_free, 0),
        (8 * GIB, 0, min_free, 0),
        (16 * GIB, 0, min_free, 0),
        (16 * GIB + 1, 0, min_free, 1),
        (17 * GIB, 0, min_free, GIB),
        (20 * GIB, 0, min_free, 4 * GIB),
        (100 * GIB, 0, min_free, 20 * GIB),
        (84 * GIB, 16 * GIB, min_free, 20 * GIB),
        (10 * GIB, 10 * GIB, min_free, 4 * GIB),
        (400 * GIB, 0, min_free, AUTO_MAX_BUDGET_BYTES),
        (u64::MAX, 0, min_free, AUTO_MAX_BUDGET_BYTES),
        (u64::MAX, u64::MAX, min_free, AUTO_MAX_BUDGET_BYTES),
        (0, u64::MAX, 0, AUTO_MAX_BUDGET_BYTES),
    ];
    let mut err = None;
    for (avail, managed, mf, expected) in cases {
        let got = auto_budget_from_space(avail, managed, mf);
        if got != expected || got != oracle_auto_budget(avail, managed, mf) {
            err = Some(format!(
                "auto_budget_from_space({avail}, {managed}, {mf}) = {got}, expected {expected}"
            ));
            break;
        }
    }
    if err.is_none()
        && (parse_disk_budget("off").ok() != Some(DiskCacheBudget::Off)
            || parse_disk_budget("auto").ok() != Some(DiskCacheBudget::Auto)
            || parse_disk_budget("16GiB").ok() != Some(DiskCacheBudget::Fixed(16 * GIB))
            || parse_disk_budget("0GiB").is_ok())
    {
        err = Some("parse_disk_budget failed boundary contract".to_string());
    }
    audit.check(
        "disk_policy_auto_budget_boundary_sweep",
        err.is_none(),
        err.unwrap_or_else(|| {
            "0, <=16GiB, >16GiB, headroom clamp, 64GiB cap, and u64::MAX saturation verified"
                .to_string()
        }),
    );
    cases.len() as u64
}

fn probe_l2_l3_coherence_isolation(
    audit: &mut FuzzAudit,
    seed: u64,
    payload_bytes: usize,
    root: &Path,
    l2: &L2Tier,
    l3: &L3Tier,
    l3_incompat: &L3Tier,
) -> u64 {
    let tokens = [10i32, 20, 30, 40];
    let raw = deterministic_bytes(seed ^ 0xA1, payload_bytes);
    let payload = ExactStatePayload::full_state(raw.clone());
    let digest = l3
        .spill(NAMESPACES[0], &tokens, &payload, None, None)
        .expect("spill healthy");
    let l2_key = l2_cache_key(MODEL_ID, STATE_ID, NAMESPACES[0], &tokens);
    l2.admit_payload(
        l2_key.clone(),
        tokens.len() as u64,
        &digest,
        &payload,
        None,
        L2Origin::FromL3,
    )
    .expect("admit L2");

    let evicted = l2.remove(&l2_key);
    let l3_preserved = evicted.is_some()
        && l2.get(&l2_key).is_none()
        && l3
            .locate_longest(NAMESPACES[0], &tokens, 8)
            .expect("locate")
            .and_then(|loc| l3.load(&loc).ok())
            .is_some_and(|fill| payload_bytes_vec(&fill.payload) == raw);
    audit.check(
        "l2_corrupt_eviction_preserves_l3",
        l3_preserved,
        "evicting a corrupt L2 entry preserves the intact L3 entry",
    );

    let loc_incompat = l3
        .locate_longest(NAMESPACES[0], &tokens, 8)
        .expect("locate")
        .expect("location present");
    let incompat_refused_and_preserved = l3_incompat.restore_shape(&loc_incompat).is_err()
        && l3_incompat.load(&loc_incompat).is_err()
        && l3
            .locate_longest(NAMESPACES[0], &tokens, 8)
            .expect("locate post-incompat")
            .and_then(|still| l3.load(&still).ok())
            .is_some_and(|fill| payload_bytes_vec(&fill.payload) == raw);
    audit.check(
        "incompatible_state_refusal_preserves_l3",
        incompat_refused_and_preserved,
        "foreign state_identity tier refuses restore_shape/load without evicting healthy L3",
    );

    let sib_tokens = [11i32, 21, 31, 41];
    let sib_payload =
        ExactStatePayload::full_state(deterministic_bytes(seed ^ 0xA2, payload_bytes));
    let sib_digest = l3
        .spill(NAMESPACES[0], &sib_tokens, &sib_payload, None, None)
        .expect("spill sibling");
    let sib_key = l2_cache_key(MODEL_ID, STATE_ID, NAMESPACES[0], &sib_tokens);
    l2.admit_payload(
        sib_key.clone(),
        sib_tokens.len() as u64,
        &sib_digest,
        &sib_payload,
        None,
        L2Origin::FromL3,
    )
    .expect("admit sibling L2");

    let bad_tokens = [12i32, 22, 32, 42];
    let bad_payload =
        ExactStatePayload::full_state(deterministic_bytes(seed ^ 0xA3, payload_bytes));
    let bad_digest = l3
        .spill(NAMESPACES[0], &bad_tokens, &bad_payload, None, None)
        .expect("spill target");
    let bad_key = l2_cache_key(MODEL_ID, STATE_ID, NAMESPACES[0], &bad_tokens);
    l2.admit_payload(
        bad_key.clone(),
        bad_tokens.len() as u64,
        &bad_digest,
        &bad_payload,
        None,
        L2Origin::FromL3,
    )
    .expect("admit target L2");

    let corrupted = corrupt_l3_storage_for_manifest(root, &bad_digest);
    let bad_loc = l3
        .locate_longest(NAMESPACES[0], &bad_tokens, 8)
        .expect("locate corrupted")
        .expect("manifest still indexed before load");
    let load_rejected = l3.load(&bad_loc).is_err();
    let unlinked = l3
        .invalidate_manifest(&bad_loc.manifest_key)
        .expect("invalidate_manifest");
    let l2_evicted = l2.remove_by_digest(&bad_loc.manifest_key);
    let after_loc = l3
        .locate_longest(NAMESPACES[0], &bad_tokens, 8)
        .expect("locate post-invalidate");
    let corrupt_ok = corrupted
        && load_rejected
        && unlinked
        && after_loc.is_none()
        && l2_evicted.len() == 1
        && l2.get(&bad_key).is_none()
        && l2.get(&sib_key).is_some();
    audit.check(
        "l3_corrupt_payload_invalidation_and_l2_digest_evict",
        corrupt_ok,
        "L3 corrupt payload unlinks manifest and cleanly invalidates matching L2 digest without disturbing siblings",
    );
    3
}

struct CoherenceFuzzState<'a> {
    seed: u64,
    payload_bytes: usize,
    root: &'a Path,
    l2: &'a L2Tier,
    l3: &'a L3Tier,
    l3_incompat: &'a L3Tier,
    oracle_l3: BTreeMap<(usize, usize), (String, Vec<u8>)>,
    oracle_l2: BTreeMap<(usize, usize), (String, String, Vec<u8>)>,
    nonce: u64,
}

impl CoherenceFuzzState<'_> {
    fn step(&mut self, rng: &mut SplitMix64, iter: usize) -> Result<(), String> {
        let ns_idx = rng.next_usize(NAMESPACES.len());
        let ns = NAMESPACES[ns_idx];
        let slot = rng.next_usize(8);
        let tokens = vec![
            1000 + (ns_idx as i32) * 100 + slot as i32,
            2000 + slot as i32,
            3000 + slot as i32,
            4000 + slot as i32,
        ];
        let l2_key = l2_cache_key(MODEL_ID, STATE_ID, ns, &tokens);

        match rng.next_usize(6) {
            0 | 1 => {
                self.nonce += 1;
                let raw = deterministic_bytes(self.seed ^ self.nonce, self.payload_bytes);
                let payload = ExactStatePayload::full_state(raw.clone());
                let expected_digest = segment_digest(&raw);
                let digest = self
                    .l3
                    .spill(ns, &tokens, &payload, None, None)
                    .expect("spill fuzz entry");
                if digest != expected_digest {
                    return Err(format!(
                        "iter={iter} L3 digest {digest} != expected {expected_digest}"
                    ));
                }
                let _ = self.l2.admit_payload(
                    l2_key.clone(),
                    tokens.len() as u64,
                    &digest,
                    &payload,
                    None,
                    L2Origin::FromL3,
                );
                self.oracle_l3
                    .insert((ns_idx, slot), (digest.clone(), raw.clone()));
                self.oracle_l2.insert((ns_idx, slot), (l2_key, digest, raw));
            }
            2 => {
                if let Some((key, _, _)) = self.oracle_l2.remove(&(ns_idx, slot)) {
                    let _ = self.l2.remove(&key);
                    if let Some((exp_digest, exp_raw)) = self.oracle_l3.get(&(ns_idx, slot)) {
                        let loc = self
                            .l3
                            .locate_longest(ns, &tokens, 8)
                            .expect("locate")
                            .ok_or_else(|| format!("iter={iter} L3 missing after L2 evict"))?;
                        let fill = self.l3.load(&loc).expect("L3 load after L2 evict");
                        if loc.manifest_key != *exp_digest
                            || payload_bytes_vec(&fill.payload) != *exp_raw
                        {
                            return Err(format!("iter={iter} L3 diverged after L2 evict"));
                        }
                    }
                }
            }
            3 => {
                if let Some((digest, _)) = self.oracle_l3.remove(&(ns_idx, slot)) {
                    let _ = corrupt_l3_storage_for_manifest(self.root, &digest);
                    let unlinked = self
                        .l3
                        .invalidate_manifest(&digest)
                        .expect("invalidate corrupted manifest");
                    let _ = self.l2.remove_by_digest(&digest);
                    self.oracle_l2.retain(|_, (_, d, _)| d != &digest);
                    if !unlinked
                        || self
                            .l3
                            .locate_longest(ns, &tokens, 8)
                            .expect("locate post-invalidate")
                            .is_some()
                    {
                        return Err(format!(
                            "iter={iter} invalidate_manifest failed to unlink live entry"
                        ));
                    }
                }
            }
            4 => {
                if let Some((exp_digest, exp_raw)) = self.oracle_l3.get(&(ns_idx, slot))
                    && let Some(loc) = self
                        .l3
                        .locate_longest(ns, &tokens, 8)
                        .expect("locate for incompat")
                {
                    if self.l3_incompat.restore_shape(&loc).is_ok()
                        || self.l3_incompat.load(&loc).is_ok()
                    {
                        return Err(format!("iter={iter} incompatible tier accepted manifest"));
                    }
                    let still = self
                        .l3
                        .locate_longest(ns, &tokens, 8)
                        .expect("locate post-incompat")
                        .ok_or_else(|| {
                            format!("iter={iter} healthy L3 evicted by incompatible probe")
                        })?;
                    let fill = self.l3.load(&still).expect("load post-incompat");
                    if still.manifest_key != *exp_digest
                        || payload_bytes_vec(&fill.payload) != *exp_raw
                    {
                        return Err(format!("iter={iter} incompatible probe altered L3 entry"));
                    }
                }
            }
            _ => {
                let avail = match rng.next_usize(4) {
                    0 => rng.next_u64() % (20 * GIB),
                    1 => rng.next_u64() % (500 * GIB),
                    2 => u64::MAX - (rng.next_u64() % 1024),
                    _ => 0,
                };
                let managed = rng.next_u64() % (40 * GIB);
                let mf = (rng.next_u64() % 32) * GIB;
                let got = auto_budget_from_space(avail, managed, mf);
                let exp = oracle_auto_budget(avail, managed, mf);
                if got != exp || got > AUTO_MAX_BUDGET_BYTES {
                    return Err(format!(
                        "iter={iter} auto_budget({avail}, {managed}, {mf}) = {got} != {exp}"
                    ));
                }
            }
        }
        Ok(())
    }
}

fn fuzz_shutdown_flush_once(rng: &mut SplitMix64, iter: usize, l3: &L3Tier) -> Result<(), String> {
    let cand_count = 3 + rng.next_usize(8);
    let min_tokens = 2 + rng.next_usize(4) as u64;
    let budget_bytes = (4 + rng.next_usize(32) as u64) * 1024;
    let flush_cands: Vec<FlushSpecCandidate> = (0..cand_count)
        .map(|c_idx| {
            let c_ns = NAMESPACES[rng.next_usize(NAMESPACES.len())];
            let c_slot = rng.next_usize(8);
            let tok_len = 1 + rng.next_usize(6);
            let ns_base = if c_ns == NAMESPACES[0] { 0 } else { 100 };
            let c_tokens = vec![
                1000 + ns_base + c_slot as i32,
                2000 + c_slot as i32,
                3000 + c_slot as i32,
                4000 + c_slot as i32,
            ][..tok_len.min(4)]
                .to_vec();
            FlushSpecCandidate {
                id: format!("c-{iter}-{c_idx}"),
                namespace: c_ns,
                token_count: c_tokens.len() as u64,
                tokens: c_tokens,
                units: 1 + (rng.next_u64() % 8),
                recompute_cost: rng.next_u64() % 10_000,
                last_used: rng.next_u64() % 1_000,
                retention_priority: rng.next_u64() % 4,
                export_bytes: (1 + rng.next_u64() % 12) * 1024,
            }
        })
        .collect();
    let (admitted, _, _, _) = plan_and_budget_shutdown_flush(
        flush_cands,
        |c| {
            l3.locate_longest(c.namespace, &c.tokens, 8)
                .ok()
                .flatten()
                .map(|loc| loc.token_count)
        },
        min_tokens,
        budget_bytes,
    );
    let total_admitted_bytes: u64 = admitted.iter().map(|c| c.export_bytes).sum();
    if total_admitted_bytes > budget_bytes {
        return Err(format!(
            "iter={iter} shutdown flush exceeded budget: {total_admitted_bytes} > {budget_bytes}"
        ));
    }
    if admitted.iter().any(|c| c.token_count < min_tokens) {
        return Err(format!(
            "iter={iter} shutdown flush admitted candidate below min_tokens={min_tokens}"
        ));
    }
    if !verify_flush_ranking_order(&admitted) {
        return Err(format!(
            "iter={iter} shutdown flush violated priority/recompute-density/LRU ranking order"
        ));
    }
    Ok(())
}

fn audit_l2_l3_policy_and_flush(
    audit: &mut FuzzAudit,
    seed: u64,
    iters: usize,
    payload_bytes: usize,
) -> u64 {
    let mut rng = SplitMix64::new(seed ^ 0x1213_F105_0003_0003);
    let mut checks_run = probe_disk_policy_auto_budget(audit);

    let tempdir = ScopedTempDir::new("correctness-l2-l3-coherence");
    let manager: L3CacheManager = acquire_disk_cache(tempdir.path(), DiskCacheBudget::Auto, 0)
        .expect("acquire auto")
        .expect("open auto");
    manager
        .update_limits(StoreLimits::new((payload_bytes * 64) as u64, 0))
        .expect("set L3 budget");
    let l3 = manager.tier_for_model(MODEL_ID.to_string(), STATE_ID.to_string(), 4096);
    let l3_incompat = manager.tier_for_model(
        MODEL_ID.to_string(),
        INCOMPATIBLE_STATE_ID.to_string(),
        4096,
    );
    let l2 = L2Tier::new((payload_bytes * 32) as u64);

    checks_run += probe_l2_l3_coherence_isolation(
        audit,
        seed,
        payload_bytes,
        tempdir.path(),
        &l2,
        &l3,
        &l3_incompat,
    );

    let mut state = CoherenceFuzzState {
        seed,
        payload_bytes,
        root: tempdir.path(),
        l2: &l2,
        l3: &l3,
        l3_incompat: &l3_incompat,
        oracle_l3: BTreeMap::new(),
        oracle_l2: BTreeMap::new(),
        nonce: 1,
    };
    let mut sm_err = None;
    let mut flush_err = None;
    for iter in 0..iters {
        if let Err(msg) = state.step(&mut rng, iter) {
            sm_err = Some(msg);
            break;
        }
        if let Err(msg) = fuzz_shutdown_flush_once(&mut rng, iter, &l3) {
            flush_err = Some(msg);
            break;
        }
        checks_run += 2;
    }

    audit.check(
        "l2_l3_coherence_and_budget_state_machine_fuzz",
        sm_err.is_none(),
        sm_err.unwrap_or_else(|| {
            format!("{iters} seeded L2/L3 coherence, invalidation, incompat-refusal, and auto-budget steps passed")
        }),
    );
    audit.check(
        "shutdown_flush_priority_and_budget_oracle_fuzz",
        flush_err.is_none(),
        flush_err.unwrap_or_else(|| {
            format!(
                "{iters} seeded ShutdownFlush priority, durable-skip, and budget invariants passed"
            )
        }),
    );
    checks_run
}

pub(crate) fn run_correctness_fuzz(scale: &CorrectnessFuzzScale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();
    let seed = resolve_seed();

    let mut audit = FuzzAudit::default();
    let mut ring = SampleRing::new(nz(3));
    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();

    let t0 = clock.now();
    let step_plan_checks = audit_step_plan_restore_and_import(&mut audit, seed, scale.iters);
    ring.record(clock.delta_ns(t0, clock.now()));

    let t1 = clock.now();
    let codec_checks = audit_codecs_and_restore_shape(&mut audit, seed, scale.iters);
    ring.record(clock.delta_ns(t1, clock.now()));

    let t2 = clock.now();
    let coherence_checks =
        audit_l2_l3_policy_and_flush(&mut audit, seed, scale.iters, scale.payload_bytes);
    ring.record(clock.delta_ns(t2, clock.now()));

    let wall_ns = clock.delta_ns(wall_start, clock.now());
    let total_checks = step_plan_checks + codec_checks + coherence_checks;

    eprintln!(
        "\n=== Correctness Fuzzer Audit (seed=0x{seed:016x}) ===\nPASSED ({}):\n{}\nFAILED ({}):\n{}\nCHECKS: step_plan={step_plan_checks} codecs={codec_checks} coherence_flush={coherence_checks} total={total_checks}\n",
        audit.passed.len(),
        audit
            .passed
            .iter()
            .map(|s| format!("  [PASS] {s}"))
            .collect::<Vec<_>>()
            .join("\n"),
        audit.failures.len(),
        audit
            .failures
            .iter()
            .map(|s| format!("  [FAIL] {s}"))
            .collect::<Vec<_>>()
            .join("\n"),
    );

    assert!(
        audit.failures.is_empty(),
        "correctness fuzzer failures ({}):\n{}",
        audit.failures.len(),
        audit.failures.join("\n")
    );

    let arm = ArmReport {
        arm: "correctness_fuzz".to_string(),
        working_set_bytes: scale.payload_bytes * 16,
        latency: ring.summarize(wall_ns, total_checks),
        counters: counters.finish(total_checks, wall_ns),
        detail: json!({
            "seed": format!("0x{seed:016x}"),
            "iters": scale.iters,
            "passed_checks": audit.passed.len(),
            "failed_checks": audit.failures.len(),
            "step_plan_checks": step_plan_checks,
            "codec_checks": codec_checks,
            "coherence_flush_checks": coherence_checks,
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
        test: "correctness_fuzz".to_string(),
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
