use std::collections::{BTreeMap, HashMap};
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::json;
use skippy_cache::cachegen::archive::{
    ComponentLayout, PageLayout, RecordKind, ValueType, decode_page as decode_cachegen_page,
    encode_page as encode_cachegen_page, validate_archive as validate_cachegen_archive,
};
use skippy_cache::disk_policy::{DiskCacheBudget, acquire_disk_cache};
use skippy_cache::turboquant::{
    decode_page as decode_turboquant_page, encode_page as encode_turboquant_page,
    validate_archive as validate_turboquant_archive,
    validate_archive_layout as validate_turboquant_layout,
};
use skippy_cache::{
    CacheBlobStore, ExactStatePayload, ExactStatePayloadKind, FillAcquireOutcome, FillWaitStatus,
    KvArchiveCodec, KvArchivePayload, L2InsertRefusal, L2Origin, L2Tier, L3CacheManager, L3Tier,
    StoreLimits, UnifiedRadixCache, l2_cache_key, l3_prefix_key, segment_digest,
};
use skippy_scheduler::step_plan::{
    ActiveBusTransfer, BusTopology, CacheCapturePolicy, CacheIoCostTerms, CacheRestoreShape,
    ChunkGrid, DeviceImportOffer, DurableCandidate, FixedStepCost, GeneratingRequest,
    GenerationMode, MinChunk, PrefixKey, RestoreCandidateView, RestoreChoice, RestorePolicy,
    RestorePricingPhase, StallCap, StepCostTerms, StepImportOutcome, StepLimits, StepTokens,
    StepView, TransferDirection, TransferHoldReason, Ubatch, plan_durable_probes,
    plan_restore_candidates,
};

use super::clock::{MonotonicClock, SampleRing};
use super::counters::HardwareCounterSession;
use super::metrics::{ArmReport, BenchmarkReport, DeltaSummary, ThresholdSpec};
use super::platform::{
    CacheTopology, ScopedTempDir, ThreadRole, apply_thread_placement, deterministic_bytes,
};

const DEFAULT_SEED: u64 = 0xFA01_1E50_BECA_0519;
const MIB: u64 = 1_048_576;
const DIFFUSION_MASK_TOKEN: i32 = 999_999;

pub(crate) struct ModelFamilyFuzzScale {
    pub(crate) mode: &'static str,
    pub(crate) iters: usize,
    pub(crate) payload_bytes: usize,
    pub(crate) perf_iters: usize,
}

impl ModelFamilyFuzzScale {
    pub(crate) fn ci_smoke() -> Self {
        Self {
            mode: "ci-smoke",
            iters: env_usize("SKIPPY_BENCH_FUZZ_ITERS").unwrap_or(64),
            payload_bytes: 8 * 1024,
            perf_iters: env_usize("SKIPPY_BENCH_FUZZ_ITERS").unwrap_or(24),
        }
    }

    pub(crate) fn full_hardware() -> Self {
        Self {
            mode: "full-hardware",
            iters: env_usize("SKIPPY_BENCH_FUZZ_ITERS").unwrap_or(256),
            payload_bytes: 32 * 1024,
            perf_iters: env_usize("SKIPPY_BENCH_FUZZ_ITERS").unwrap_or(96),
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

fn open_l3_manager(label: &str, budget_bytes: u64) -> (ScopedTempDir, L3CacheManager) {
    let tempdir = ScopedTempDir::new(label);
    let manager = acquire_disk_cache(tempdir.path(), DiskCacheBudget::Auto, 0)
        .expect("acquire auto disk cache")
        .expect("auto disk cache open");
    manager
        .update_limits(StoreLimits::new(budget_bytes, 0))
        .expect("set L3 budget");
    (tempdir, manager)
}

#[derive(Default)]
struct FamilyAudit {
    passed: Vec<String>,
    failures: Vec<String>,
    family_counts: BTreeMap<String, (usize, usize)>,
}

impl FamilyAudit {
    fn check(&mut self, family: &str, id: &str, ok: bool, detail: impl Into<String>) {
        let msg = format!("[{family}] {id}: {}", detail.into());
        let counts = self.family_counts.entry(family.to_string()).or_default();
        if ok {
            counts.0 += 1;
            self.passed.push(msg);
        } else {
            counts.1 += 1;
            self.failures.push(msg);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StagePayloadExpectation {
    DenseOnly,
    HybridComposite,
    RecurrentOnly,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StageValidationError {
    Incompatible,
    Corrupt,
}

struct StageValidator {
    expectation: StagePayloadExpectation,
    dense_without_recurrent: bool,
}

impl StageValidator {
    fn validate(&self, payload: &ExactStatePayload) -> Result<(), StageValidationError> {
        if payload.byte_len() == 0 {
            return Err(StageValidationError::Corrupt);
        }
        match (self.expectation, payload.kind()) {
            (StagePayloadExpectation::DenseOnly, ExactStatePayloadKind::FullState) => Ok(()),
            (StagePayloadExpectation::DenseOnly, ExactStatePayloadKind::KvRecurrent) => {
                let kv_len = payload
                    .kv_bytes()
                    .map_err(|_| StageValidationError::Corrupt)?
                    .map_or(0, |b| b.len());
                if kv_len == 0 {
                    return Err(StageValidationError::Incompatible);
                }
                let rec_len = payload
                    .recurrent_state_bytes()
                    .map_err(|_| StageValidationError::Corrupt)?
                    .len();
                if rec_len == 0 && !self.dense_without_recurrent {
                    return Err(StageValidationError::Incompatible);
                }
                Ok(())
            }
            (StagePayloadExpectation::DenseOnly, ExactStatePayloadKind::RecurrentOnly) => {
                Err(StageValidationError::Incompatible)
            }
            (StagePayloadExpectation::HybridComposite, ExactStatePayloadKind::KvRecurrent) => {
                let kv_len = payload
                    .kv_bytes()
                    .map_err(|_| StageValidationError::Corrupt)?
                    .map_or(0, |b| b.len());
                let rec_len = payload
                    .recurrent_state_bytes()
                    .map_err(|_| StageValidationError::Corrupt)?
                    .len();
                if kv_len == 0 || (rec_len == 0 && !self.dense_without_recurrent) {
                    return Err(StageValidationError::Incompatible);
                }
                Ok(())
            }
            (StagePayloadExpectation::HybridComposite, _) => {
                Err(StageValidationError::Incompatible)
            }
            (StagePayloadExpectation::RecurrentOnly, ExactStatePayloadKind::RecurrentOnly) => {
                Ok(())
            }
            (StagePayloadExpectation::RecurrentOnly, _) => Err(StageValidationError::Incompatible),
        }
    }
}

fn synthetic_f16_bits(rng: &mut SplitMix64) -> u16 {
    let raw = rng.next_u64();
    let sign = ((raw & 1) as u16) << 15;
    let exp = (11u16 + ((raw >> 1) % 6) as u16) << 10;
    let mant = ((raw >> 8) & 0x03FF) as u16;
    sign | exp | mant
}

fn synthetic_q8_0_row(rng: &mut SplitMix64, channels: usize) -> Vec<u8> {
    assert!(channels > 0 && channels.is_multiple_of(32));
    let blocks = channels / 32;
    let mut out = Vec::with_capacity(blocks * 34);
    for _ in 0..blocks {
        let scale_bits: u16 = 0x3400 + ((rng.next_u64() & 0x00FF) as u16);
        out.extend_from_slice(&scale_bits.to_le_bytes());
        for _ in 0..32 {
            out.push((rng.next_u64() & 0x7F) as u8);
        }
    }
    out
}

fn row_bytes_for_type(value_type: ValueType, channels: usize) -> usize {
    match value_type {
        ValueType::F32 => channels * 4,
        ValueType::F16 => channels * 2,
        ValueType::Q8_0 => (channels / 32) * 34,
        ValueType::Q4_0 => (channels / 32) * 18,
    }
}

fn fill_typed_stream(
    rng: &mut SplitMix64,
    value_type: ValueType,
    rows: usize,
    channels: usize,
) -> Vec<u8> {
    let row_bytes = row_bytes_for_type(value_type, channels);
    let mut out = Vec::with_capacity(rows * row_bytes);
    match value_type {
        ValueType::F16 => {
            for _ in 0..(rows * channels) {
                out.extend_from_slice(&synthetic_f16_bits(rng).to_le_bytes());
            }
        }
        ValueType::F32 => {
            for _ in 0..(rows * channels) {
                let v = (((rng.next_u64() % 2001) as f32) - 1000.0) / 512.0;
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        ValueType::Q8_0 => {
            for _ in 0..rows {
                out.extend_from_slice(&synthetic_q8_0_row(rng, channels));
            }
        }
        ValueType::Q4_0 => {
            let blocks = channels / 32;
            for _ in 0..(rows * blocks) {
                let scale_bits: u16 = 0x3400;
                out.extend_from_slice(&scale_bits.to_le_bytes());
                for _ in 0..16 {
                    out.push((rng.next_u64() & 0xFF) as u8);
                }
            }
        }
    }
    out
}

struct ComponentSpec {
    token_count: u64,
    layer_count: u32,
    k_type: ValueType,
    v_type: ValueType,
    k_channels: usize,
    v_channels: usize,
    k_idx_row_bytes: u32,
}

fn build_kv_page(seed: u64, specs: &[ComponentSpec]) -> (PageLayout, Vec<u8>) {
    let mut rng = SplitMix64::new(seed);
    let mut raw = Vec::new();
    let mut components = Vec::with_capacity(specs.len());
    for spec in specs {
        let offset = raw.len() as u64;
        let rows = spec.token_count as usize * spec.layer_count as usize;
        let k_row_bytes = row_bytes_for_type(spec.k_type, spec.k_channels);
        let k_stream = fill_typed_stream(&mut rng, spec.k_type, rows, spec.k_channels);
        raw.extend_from_slice(&k_stream);
        let v_row_bytes = if spec.v_channels > 0 {
            let v_stream = fill_typed_stream(&mut rng, spec.v_type, rows, spec.v_channels);
            raw.extend_from_slice(&v_stream);
            row_bytes_for_type(spec.v_type, spec.v_channels)
        } else {
            0
        };
        if spec.k_idx_row_bytes > 0 {
            let idx_len = rows * spec.k_idx_row_bytes as usize;
            raw.extend_from_slice(&deterministic_bytes(rng.next_u64(), idx_len));
        }
        let payload_bytes = (raw.len() as u64) - offset;
        components.push(ComponentLayout {
            token_count: spec.token_count,
            layer_count: spec.layer_count,
            k_type: spec.k_type,
            v_type: spec.v_type,
            k_row_bytes: k_row_bytes as u32,
            v_row_bytes: v_row_bytes as u32,
            v_element_bytes: 0,
            k_idx_row_bytes: spec.k_idx_row_bytes,
            payload_offset: offset,
            payload_bytes,
            v_transposed: false,
        });
    }
    let layout = PageLayout {
        payload_bytes: raw.len() as u64,
        components,
    };
    (layout, raw)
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

fn make_topology_cost(bus_topology: BusTopology) -> FixedStepCost {
    let io_terms = CacheIoCostTerms::with_restore_split(1.0, 0.5, 1.0, 1.0, 0.5)
        .expect("valid io terms")
        .with_import_fixed_ms(CacheIoCostTerms::for_topology(bus_topology).import_fixed_ms())
        .expect("valid import fixed ms");
    FixedStepCost::linear(
        StepCostTerms::seed_for_topology(bus_topology),
        Ubatch::DEFAULT,
    )
    .with_cache_io(io_terms)
}

fn audit_dense_codec_roundtrips(
    audit: &mut FamilyAudit,
    l3: &L3Tier,
    sys_user: &[i32],
    layout_base: &PageLayout,
    raw_base: &[u8],
    base_payload: &ExactStatePayload,
) {
    const FAMILY: &str = "dense_causal";
    let cg = encode_cachegen_page(layout_base, raw_base).expect("encode CacheGen dense");
    let cg_spill = l3
        .spill_kv_archive_with_cost(
            "ns-dense-cg",
            sys_user,
            base_payload,
            "{\"codec\":\"cachegen\"}".into(),
            KvArchivePayload {
                codec: KvArchiveCodec::CacheGen,
                archive: cg.bytes.clone(),
                decoded_len: raw_base.len() as u64,
                calibration_digest: segment_digest(&cg.bytes),
            },
            None,
        )
        .expect("spill CacheGen");
    let cg_loc = l3
        .locate_longest_at_least("ns-dense-cg", sys_user, 8, 1)
        .expect("locate CacheGen")
        .expect("CacheGen loc present");
    let (cg_fill, _) = l3
        .load_bounded_for_restore(&cg_loc, (raw_base.len() as u64) * 2)
        .expect("load CacheGen");
    let cg_kv = cg_fill
        .payload
        .kv_bytes()
        .expect("cg kv")
        .expect("cg kv some");
    let cg_valid = validate_cachegen_archive(&cg_kv, raw_base.len()).is_ok();
    let cg_decoded = decode_cachegen_page(&cg_kv, raw_base.len()).expect("decode CacheGen");
    audit.check(
        FAMILY,
        "cachegen_l3_roundtrip",
        cg_spill.is_some()
            && cg_fill.kv_archive == Some(KvArchiveCodec::CacheGen)
            && cg_valid
            && cg_decoded.len() == raw_base.len(),
        format!(
            "wire={} decoded={} raw={}",
            cg_kv.len(),
            cg_decoded.len(),
            raw_base.len()
        ),
    );

    let tq = encode_turboquant_page(layout_base, raw_base).expect("encode TurboQuant dense");
    let tq_spill = l3
        .spill_kv_archive_with_cost(
            "ns-dense-tq",
            sys_user,
            base_payload,
            "{\"codec\":\"turboquant\"}".into(),
            KvArchivePayload {
                codec: KvArchiveCodec::TurboQuant,
                archive: tq.bytes.clone(),
                decoded_len: raw_base.len() as u64,
                calibration_digest: segment_digest(&tq.bytes),
            },
            None,
        )
        .expect("spill TurboQuant");
    let tq_loc = l3
        .locate_longest_at_least("ns-dense-tq", sys_user, 8, 1)
        .expect("locate TurboQuant")
        .expect("TurboQuant loc present");
    let (tq_fill, _) = l3
        .load_bounded_for_restore(&tq_loc, (raw_base.len() as u64) * 2)
        .expect("load TurboQuant");
    let tq_kv = tq_fill
        .payload
        .kv_bytes()
        .expect("tq kv")
        .expect("tq kv some");
    let tq_layout_ok = validate_turboquant_layout(&tq_kv, layout_base).is_ok();
    let tq_decoded = decode_turboquant_page(&tq_kv, raw_base.len()).expect("decode TurboQuant");
    audit.check(
        FAMILY,
        "turboquant_l3_roundtrip",
        tq_spill.is_some()
            && tq_fill.kv_archive == Some(KvArchiveCodec::TurboQuant)
            && tq_layout_ok
            && tq_decoded.len() == raw_base.len(),
        format!(
            "wire={} decoded={} raw={}",
            tq_kv.len(),
            tq_decoded.len(),
            raw_base.len()
        ),
    );
}

fn audit_dense_causal(audit: &mut FamilyAudit, seed: u64) {
    const FAMILY: &str = "dense_causal";
    let (_tmp, manager) = open_l3_manager("fam-dense", 8 * MIB);
    let l3 = manager.tier_for_model("llama-3.1-8b".into(), "dense-f16-v1".into(), 4096);
    let l2 = L2Tier::new(2 * MIB);
    let mut l1: UnifiedRadixCache<ExactStatePayload, ()> = UnifiedRadixCache::new();
    let mut blobs = CacheBlobStore::new(512);
    let ns = "ns-dense-chat";

    let sys_user: Vec<i32> = (100..132).collect();
    let mut turn1_think = sys_user.clone();
    turn1_think.extend(9000..9064);
    turn1_think.extend(200..216);
    let mut turn2_clean = sys_user.clone();
    turn2_clean.extend(200..216);
    turn2_clean.extend(300..324);

    let (layout_base, raw_base) = build_kv_page(
        seed ^ 0x101,
        &[ComponentSpec {
            token_count: 16,
            layer_count: 2,
            k_type: ValueType::F16,
            v_type: ValueType::F16,
            k_channels: 128,
            v_channels: 128,
            k_idx_row_bytes: 0,
        }],
    );
    let base_payload = ExactStatePayload::kv_recurrent(raw_base.clone(), Vec::new());
    let (deduped_base, _) = base_payload.clone().dedupe_into(&mut blobs);
    l1.insert_resident(ns, &sys_user, base_payload.byte_len(), deduped_base)
        .expect("insert sys_user");

    let think_bytes = deterministic_bytes(seed ^ 0x102, 24 * 1024);
    let think_payload = ExactStatePayload::full_state(think_bytes.clone());
    let (deduped_think, _) = think_payload.clone().dedupe_into(&mut blobs);
    l1.insert_resident(ns, &turn1_think, think_payload.byte_len(), deduped_think)
        .expect("insert think branch");

    let partial_query = &turn1_think[..48];
    let partial_hit = l1.lookup_resident(ns, partial_query);
    audit.check(
        FAMILY,
        "partial_prefix_truncation_slice",
        partial_hit
            .as_ref()
            .is_some_and(|m| m.matched_tokens == 48 && m.stored_tokens.len() == turn1_think.len()),
        format!(
            "matched={:?} stored={:?}",
            partial_hit.as_ref().map(|m| m.matched_tokens),
            partial_hit.as_ref().map(|m| m.stored_tokens.len())
        ),
    );

    let stripped_hit = l1.lookup_resident(ns, &turn2_clean);
    audit.check(
        FAMILY,
        "thinking_trace_strip_snaps_to_shared_ancestor",
        stripped_hit
            .as_ref()
            .is_some_and(|m| m.matched_tokens == sys_user.len()),
        format!(
            "matched={} expected={}",
            stripped_hit.as_ref().map_or(0, |m| m.matched_tokens),
            sys_user.len()
        ),
    );

    let think_dead = l1.remove_resident(ns, &turn1_think);
    if let Some(ev) = think_dead {
        ev.release_from(&mut blobs).expect("release dead think");
    }
    let ancestor_alive = l1
        .peek_resident(ns, &sys_user)
        .is_some_and(|m| payload_bytes_vec(&m.value) == raw_base);
    audit.check(
        FAMILY,
        "thinking_dead_branch_eviction_preserves_ancestor",
        ancestor_alive,
        "dead <think> branch evicted while shared ancestor remains intact",
    );

    let l2_key = l2_cache_key("llama-3.1-8b", "dense-f16-v1", ns, &sys_user);
    l2.admit_payload(
        l2_key.clone(),
        sys_user.len() as u64,
        &segment_digest(&raw_base),
        &base_payload,
        Some("{\"layers\":2}".into()),
        L2Origin::Direct,
    )
    .expect("admit dense L2");
    let l2_roundtrip = l2
        .get(&l2_key)
        .is_some_and(|hit| payload_bytes_vec(&hit.to_payload()) == raw_base);
    audit.check(
        FAMILY,
        "l1_l2_exact_roundtrip",
        l2_roundtrip,
        "L2 hit matches raw KV bytes",
    );

    audit_dense_codec_roundtrips(
        audit,
        &l3,
        &sys_user,
        &layout_base,
        &raw_base,
        &base_payload,
    );

    let cost = make_topology_cost(BusTopology::DiscretePcie);
    let candidates = [RestoreCandidateView {
        index: 0,
        prompt_tokens: 4096,
        radix_tokens: 512,
        resident_tokens: 0,
        durable: Some(DurableCandidate {
            token_count: nz(3584),
            shape: CacheRestoreShape::archived(32 * MIB, 8 * MIB, 0),
        }),
    }];
    let extend_plan = plan_restore_candidates(
        &candidates,
        RestorePolicy::LocalExtend {
            stride_tokens: nz(512),
        },
        RestorePricingPhase::PreStage,
        4096,
        &cost,
    );
    audit.check(
        FAMILY,
        "step_plan_local_extend",
        matches!(
            extend_plan.primary,
            Some(RestoreChoice::Durable { token_count, .. }) if token_count.get() == 3584
        ),
        format!("primary={:?}", extend_plan.primary),
    );

    while let Some(ev) = l1.evict_lru_resident() {
        ev.value.release_from(&mut blobs).expect("drain dense L1");
    }
    audit.check(
        FAMILY,
        "zero_blob_leak",
        blobs.physical_bytes() == 0,
        format!("physical_bytes={}", blobs.physical_bytes()),
    );
}

fn audit_hybrid_ssm(audit: &mut FamilyAudit, seed: u64) {
    const FAMILY: &str = "hybrid_ssm";
    let (_tmp, manager) = open_l3_manager("fam-hybrid", 8 * MIB);
    let l3 = manager.tier_for_model("qwen3.5-hybrid".into(), "hybrid-ssm-v1".into(), 4096);
    let mut l1: UnifiedRadixCache<ExactStatePayload, ExactStatePayload> = UnifiedRadixCache::new();
    let mut blobs = CacheBlobStore::new(512);
    let ns = "ns-hybrid-qwen35";

    let mut tokens_96: Vec<i32> = (500..596).collect();
    let kv_96 = deterministic_bytes(seed ^ 0x201, 12 * 1024);
    let (deduped_kv_96, _) = ExactStatePayload::full_state(kv_96).dedupe_into(&mut blobs);
    l1.insert_resident(ns, &tokens_96, 12 * 1024, deduped_kv_96)
        .expect("insert resident KV 96");

    for stride_len in [32usize, 64usize] {
        let rec = deterministic_bytes(seed ^ (stride_len as u64), 2048);
        let kv = deterministic_bytes(seed ^ 0x210 ^ (stride_len as u64), 4096);
        let comp = ExactStatePayload::kv_recurrent(kv, rec);
        let byte_len = comp.byte_len();
        let (deduped, _) = comp.dedupe_into(&mut blobs);
        l1.insert_recurrent(ns, &tokens_96[..stride_len], byte_len, deduped)
            .expect("insert recurrent checkpoint");
    }

    let query_80 = &tokens_96[..80];
    let kv_hit = l1.lookup_resident(ns, query_80);
    let rec_hit = l1.lookup_recurrent(ns, query_80);
    audit.check(
        FAMILY,
        "checkpoint_stride_snap_back",
        kv_hit.as_ref().is_some_and(|m| m.matched_tokens == 80)
            && rec_hit.as_ref().is_some_and(|m| m.matched_tokens == 64),
        format!(
            "kv_matched={:?} rec_matched={:?} (expected 80 and 64)",
            kv_hit.as_ref().map(|m| m.matched_tokens),
            rec_hit.as_ref().map(|m| m.matched_tokens)
        ),
    );

    let query_16 = &tokens_96[..16];
    let orphan_kv_hit = l1.lookup_resident(ns, query_16);
    let orphan_rec_hit = l1.lookup_recurrent(ns, query_16);
    audit.check(
        FAMILY,
        "orphaned_kv_without_recurrent_checkpoint",
        orphan_kv_hit.is_some() && orphan_rec_hit.is_none(),
        "KV present at len 16 but recurrent checkpoint absent (<32), preventing KV-only restore",
    );

    const RECURRENT_CELL_CAP: usize = 8;
    let mut wave_evictions = 0usize;
    let mut wave_l3_spills = 0usize;
    let mut wave_l3_restores = 0usize;
    let mut pinned_protected = true;

    for wave in 0..2usize {
        for slot in 0..12usize {
            tokens_96[0] = 10_000 + (slot as i32);
            let kv = deterministic_bytes(seed ^ ((wave as u64) << 12) ^ (slot as u64 + 1), 4096);
            let rec = deterministic_bytes(seed ^ 0x999 ^ (slot as u64 + 1), 1536);
            let comp = ExactStatePayload::kv_recurrent(kv.clone(), rec.clone());
            let canonical = payload_bytes_vec(&comp);

            if wave == 0 {
                while l1.stats().recurrent_entries >= RECURRENT_CELL_CAP {
                    let Some(ev) = l1.evict_lru_recurrent() else {
                        break;
                    };
                    l3.spill(
                        &ev.namespace,
                        &ev.tokens,
                        &ev.value,
                        Some("{\"hybrid\":true}".into()),
                        None,
                    )
                    .expect("spill evicted recurrent cell");
                    ev.value.release_from(&mut blobs).expect("release evicted");
                    wave_evictions += 1;
                    wave_l3_spills += 1;
                }
                let byte_len = comp.byte_len();
                let (deduped, _) = comp.dedupe_into(&mut blobs);
                if let Some(old) = l1
                    .insert_recurrent(ns, &tokens_96[..32], byte_len, deduped)
                    .expect("insert wave cell")
                {
                    old.release_from(&mut blobs).expect("release old");
                }
                if slot == 0 {
                    let acquired = l1.acquire_recurrent(ns, &tokens_96[..32]);
                    if acquired.is_none()
                        || l1
                            .insert_recurrent(
                                ns,
                                &tokens_96[..32],
                                16,
                                ExactStatePayload::recurrent_only(vec![1; 16]),
                            )
                            .is_ok()
                    {
                        pinned_protected = false;
                    }
                    assert!(l1.release_recurrent(ns, &tokens_96[..32]));
                }
            } else if l1.lookup_recurrent(ns, &tokens_96[..32]).is_none()
                && let Some(loc) = l3
                    .locate_longest_at_least(ns, &tokens_96[..32], 8, 32)
                    .expect("locate wave2 L3")
            {
                let (fill, _) = l3
                    .load_bounded_for_restore(&loc, 64 * 1024)
                    .expect("restore wave2 L3");
                let validator = StageValidator {
                    expectation: StagePayloadExpectation::HybridComposite,
                    dense_without_recurrent: false,
                };
                if validator.validate(&fill.payload).is_ok()
                    && fill.payload.kind() == ExactStatePayloadKind::KvRecurrent
                    && payload_bytes_vec(&fill.payload).len() == canonical.len()
                {
                    wave_l3_restores += 1;
                }
            }
        }
    }
    audit.check(
        FAMILY,
        "eight_cell_recurrent_turnover_and_pin_protection",
        wave_evictions >= 4 && wave_l3_spills >= 4 && wave_l3_restores >= 4 && pinned_protected,
        format!(
            "evictions={wave_evictions} spills={wave_l3_spills} restores={wave_l3_restores} pin_ok={pinned_protected}"
        ),
    );

    audit_hybrid_compat_and_step_plan(audit, &l3, seed);

    while let Some(ev) = l1.evict_lru_resident() {
        ev.value.release_from(&mut blobs).expect("drain hybrid res");
    }
    while let Some(ev) = l1.evict_lru_recurrent() {
        ev.value.release_from(&mut blobs).expect("drain hybrid rec");
    }
    audit.check(
        FAMILY,
        "zero_blob_leak",
        blobs.physical_bytes() == 0,
        format!("physical_bytes={}", blobs.physical_bytes()),
    );
}

fn audit_hybrid_compat_and_step_plan(audit: &mut FamilyAudit, l3: &L3Tier, seed: u64) {
    const FAMILY: &str = "hybrid_ssm";
    let dense_only_tokens: Vec<i32> = (700..732).collect();
    let dense_kv = deterministic_bytes(seed ^ 0x222, 4096);
    let dense_kv_only = ExactStatePayload::kv_recurrent(dense_kv, Vec::new());
    let dense_manifest = l3
        .spill(
            "ns-shared-compat",
            &dense_only_tokens,
            &dense_kv_only,
            Some("{\"dense_only\":true}".into()),
            None,
        )
        .expect("spill dense-only kv_recurrent");
    let loc = l3
        .locate_longest_at_least("ns-shared-compat", &dense_only_tokens, 8, 32)
        .expect("locate dense_only")
        .expect("dense_only present");
    let (loaded, _) = l3
        .load_bounded_for_restore(&loc, 64 * 1024)
        .expect("load dense_only");
    let hybrid_validator = StageValidator {
        expectation: StagePayloadExpectation::HybridComposite,
        dense_without_recurrent: false,
    };
    let refused_incompatible =
        hybrid_validator.validate(&loaded.payload) == Err(StageValidationError::Incompatible);
    let still_present = l3
        .locate_longest_at_least("ns-shared-compat", &dense_only_tokens, 8, 32)
        .expect("re-locate after incompatible")
        .is_some_and(|l| l.manifest_key == dense_manifest);
    let dense_validator = StageValidator {
        expectation: StagePayloadExpectation::DenseOnly,
        dense_without_recurrent: true,
    };
    let dense_accepts = dense_validator.validate(&loaded.payload).is_ok();
    audit.check(
        FAMILY,
        "strict_dense_without_recurrent_false_preserves_l3",
        refused_incompatible && still_present && dense_accepts,
        "hybrid refused empty-recurrent payload as Incompatible without evicting valid L3 manifest",
    );

    let cost = make_topology_cost(BusTopology::UnifiedMemory);
    let partial_candidate = [RestoreCandidateView {
        index: 0,
        prompt_tokens: 2048,
        radix_tokens: 0,
        resident_tokens: 0,
        durable: Some(DurableCandidate {
            token_count: nz(1024),
            shape: CacheRestoreShape::uniform(16 * MIB, 0),
        }),
    }];
    let exact_rejected = plan_restore_candidates(
        &partial_candidate,
        RestorePolicy::SplitExactBoundary,
        RestorePricingPhase::PreStage,
        2048,
        &cost,
    );
    let local_admitted = plan_restore_candidates(
        &partial_candidate,
        RestorePolicy::LocalExtend {
            stride_tokens: nz(256),
        },
        RestorePricingPhase::PreStage,
        2048,
        &cost,
    );
    audit.check(
        FAMILY,
        "step_plan_exact_vs_partial_boundary",
        exact_rejected.primary.is_none() && local_admitted.primary.is_some(),
        format!(
            "exact={:?} local={:?}",
            exact_rejected.primary, local_admitted.primary
        ),
    );
}

fn audit_pure_recurrent(audit: &mut FamilyAudit, seed: u64) {
    const FAMILY: &str = "pure_recurrent";
    let (_tmp, manager) = open_l3_manager("fam-recurrent", 4 * MIB);
    let l3 = manager.tier_for_model("mamba-2.8b".into(), "ssm-only-v1".into(), 4096);
    let l2 = L2Tier::new(MIB);
    let mut l1: UnifiedRadixCache<(), ExactStatePayload> = UnifiedRadixCache::new();
    let mut blobs = CacheBlobStore::new(512);
    let ns = "ns-mamba-rwkv";

    let tokens_64: Vec<i32> = (1000..1064).collect();
    let state_bytes = deterministic_bytes(seed ^ 0x301, 6144);
    let payload = ExactStatePayload::recurrent_only(state_bytes.clone());
    let zero_kv = payload.kv_bytes().expect("kv_bytes").is_none();
    let (deduped, _) = payload.clone().dedupe_into(&mut blobs);
    l1.insert_recurrent(ns, &tokens_64, payload.byte_len(), deduped)
        .expect("insert recurrent_only");

    let shorter_miss = l1.lookup_recurrent(ns, &tokens_64[..40]).is_none();
    let exact_hit = l1
        .recurrent_exact(ns, &tokens_64)
        .is_some_and(|m| m.matched_tokens == 64 && payload_bytes_vec(&m.value) == state_bytes);
    audit.check(
        FAMILY,
        "exact_checkpoint_only_no_partial_slice",
        zero_kv && shorter_miss && exact_hit,
        "shorter prefix (40 < 64) missed; exact 64-token checkpoint matched byte-for-byte",
    );

    let manifest = l3
        .spill(ns, &tokens_64, &payload, None, None)
        .expect("spill recurrent_only");
    let l3_short_miss = l3
        .locate_longest_at_least(ns, &tokens_64[..40], 8, 1)
        .expect("locate short")
        .is_none();
    let l3_loc = l3
        .locate_longest_at_least(ns, &tokens_64, 8, 64)
        .expect("locate exact")
        .expect("recurrent L3 present");
    let (fill, _) = l3
        .load_bounded_for_restore(&l3_loc, 32 * 1024)
        .expect("load recurrent L3");

    let dense_validator = StageValidator {
        expectation: StagePayloadExpectation::DenseOnly,
        dense_without_recurrent: true,
    };
    let rec_validator = StageValidator {
        expectation: StagePayloadExpectation::RecurrentOnly,
        dense_without_recurrent: false,
    };
    let dense_refused =
        dense_validator.validate(&fill.payload) == Err(StageValidationError::Incompatible);
    let manifest_preserved = l3
        .locate_longest_at_least(ns, &tokens_64, 8, 64)
        .expect("re-locate")
        .is_some_and(|l| l.manifest_key == manifest);
    let rec_restored = rec_validator.validate(&fill.payload).is_ok()
        && fill.payload.kind() == ExactStatePayloadKind::RecurrentOnly
        && payload_bytes_vec(&fill.payload) == state_bytes;
    audit.check(
        FAMILY,
        "stage_incompatibility_preserves_l3_and_restores_exact",
        l3_short_miss && dense_refused && manifest_preserved && rec_restored,
        "dense stage refused RecurrentOnly without corrupting L3; recurrent stage restored exact bytes",
    );

    let archive_rejected = l3
        .spill_kv_archive_with_cost(
            ns,
            &tokens_64,
            &payload,
            "{\"bad\":true}".into(),
            KvArchivePayload {
                codec: KvArchiveCodec::TurboQuant,
                archive: vec![1, 2, 3, 4],
                decoded_len: state_bytes.len() as u64,
                calibration_digest: segment_digest(&state_bytes),
            },
            None,
        )
        .is_err();
    audit.check(
        FAMILY,
        "archive_spill_rejected_for_recurrent_only",
        archive_rejected,
        "KV archive spill cleanly refused for RecurrentOnly payload",
    );

    let l2_key = l2_cache_key("mamba-2.8b", "ssm-only-v1", ns, &tokens_64);
    l2.admit_payload(
        l2_key.clone(),
        64,
        &segment_digest(&state_bytes),
        &payload,
        None,
        L2Origin::FromL3,
    )
    .expect("admit recurrent L2");
    let l2_exact = l2.get(&l2_key).is_some_and(|h| {
        let p = h.to_payload();
        p.kind() == ExactStatePayloadKind::RecurrentOnly && payload_bytes_vec(&p) == state_bytes
    });
    audit.check(
        FAMILY,
        "l2_recurrent_only_roundtrip",
        l2_exact,
        "L2 preserved RecurrentOnly kind and exact bytes",
    );

    while let Some(ev) = l1.evict_lru_recurrent() {
        ev.value.release_from(&mut blobs).expect("drain recurrent");
    }
    audit.check(
        FAMILY,
        "zero_blob_leak",
        blobs.physical_bytes() == 0,
        format!("physical_bytes={}", blobs.physical_bytes()),
    );
}

fn audit_mla_and_asymmetric_boundaries(audit: &mut FamilyAudit, seed: u64) {
    const FAMILY: &str = "mla";
    let (_tmp, manager) = open_l3_manager("fam-mla", 8 * MIB);
    let l3 = manager.tier_for_model("deepseek-v3-mla".into(), "mla-konly-v1".into(), 4096);
    let tokens: Vec<i32> = (2000..2064).collect();

    let (mla_layout, mla_raw) = build_kv_page(
        seed ^ 0x401,
        &[ComponentSpec {
            token_count: 64,
            layer_count: 2,
            k_type: ValueType::F16,
            v_type: ValueType::F32,
            k_channels: 64,
            v_channels: 0,
            k_idx_row_bytes: 8,
        }],
    );
    let mla_payload = ExactStatePayload::kv_recurrent(mla_raw.clone(), Vec::new());

    let tq = encode_turboquant_page(&mla_layout, &mla_raw).expect("encode MLA TurboQuant");
    l3.spill_kv_archive_with_cost(
        "ns-mla-tq",
        &tokens,
        &mla_payload,
        "{\"mla\":true,\"v_channels\":0}".into(),
        KvArchivePayload {
            codec: KvArchiveCodec::TurboQuant,
            archive: tq.bytes.clone(),
            decoded_len: mla_raw.len() as u64,
            calibration_digest: segment_digest(&tq.bytes),
        },
        None,
    )
    .expect("spill MLA TQ");
    let tq_loc = l3
        .locate_longest_at_least("ns-mla-tq", &tokens, 8, 1)
        .expect("locate MLA TQ")
        .expect("MLA TQ present");
    let tq_shape = l3.restore_shape(&tq_loc).expect("MLA TQ shape");
    let (tq_fill, _) = l3
        .load_bounded_for_restore(&tq_loc, (mla_raw.len() as u64) * 2)
        .expect("load MLA TQ");
    let tq_bytes = tq_fill
        .payload
        .kv_bytes()
        .expect("tq kv")
        .expect("tq kv some");
    let mut alt_v_type_layout = mla_layout.clone();
    alt_v_type_layout.components[0].v_type = ValueType::Q8_0;
    let tq_layout_ok = validate_turboquant_layout(&tq_bytes, &alt_v_type_layout).is_ok();
    let tq_decoded = decode_turboquant_page(&tq_bytes, mla_raw.len()).expect("decode MLA TQ");
    audit.check(
        FAMILY,
        "mla_konly_turboquant_compression_and_nondefault_vtype",
        tq_shape.wire_bytes < tq_shape.bytes
            && tq_shape.bytes == mla_raw.len() as u64
            && tq_layout_ok
            && tq_decoded.len() == mla_raw.len(),
        format!(
            "wire_bytes={} decoded_bytes={} ratio={:.2}x",
            tq_shape.wire_bytes,
            tq_shape.bytes,
            (tq_shape.bytes as f64) / (tq_shape.wire_bytes.max(1) as f64)
        ),
    );

    let cg = encode_cachegen_page(&mla_layout, &mla_raw).expect("encode MLA CacheGen");
    let cg_valid = validate_cachegen_archive(&cg.bytes, mla_raw.len()).is_ok();
    let cg_decoded = decode_cachegen_page(&cg.bytes, mla_raw.len()).expect("decode MLA CacheGen");
    let mut malformed = mla_layout.clone();
    malformed.components[0].v_row_bytes = 128;
    let malformed_rejected = encode_turboquant_page(&malformed, &mla_raw).is_err()
        && encode_cachegen_page(&malformed, &mla_raw).is_err();
    audit.check(
        FAMILY,
        "mla_konly_cachegen_and_malformed_vrow_rejection",
        cg_valid && cg_decoded.len() == mla_raw.len() && malformed_rejected,
        format!(
            "cg_wire={} decoded={} malformed_rejected={malformed_rejected}",
            cg.bytes.len(),
            cg_decoded.len()
        ),
    );

    let (mixed_layout, mixed_raw) = build_kv_page(
        seed ^ 0x402,
        &[ComponentSpec {
            token_count: 8,
            layer_count: 2,
            k_type: ValueType::F16,
            v_type: ValueType::Q8_0,
            k_channels: 32,
            v_channels: 32,
            k_idx_row_bytes: 0,
        }],
    );
    let mixed_cg = encode_cachegen_page(&mixed_layout, &mixed_raw).expect("encode F16+Q8_0 CG");
    let mixed_validated =
        validate_cachegen_archive(&mixed_cg.bytes, mixed_raw.len()).expect("validate mixed CG");
    let mixed_decoded =
        decode_cachegen_page(&mixed_cg.bytes, mixed_raw.len()).expect("decode mixed CG");
    let has_f16_k_and_q8_v = mixed_validated
        .records
        .iter()
        .any(|r| r.kind == RecordKind::CacheGen)
        && mixed_validated
            .records
            .iter()
            .any(|r| r.kind == RecordKind::CacheGenQ8_0);
    let tq_rejects_q8_v = encode_turboquant_page(&mixed_layout, &mixed_raw).is_err();
    audit.check(
        FAMILY,
        "asymmetric_f16_k_q8_0_v_mixed_precision",
        has_f16_k_and_q8_v && mixed_decoded.len() == mixed_raw.len() && tq_rejects_q8_v,
        format!(
            "records={} decoded={} tq_rejected_q8={tq_rejects_q8_v}",
            mixed_validated.records.len(),
            mixed_decoded.len()
        ),
    );

    let empty_l3_refused = l3
        .spill(
            "ns-deg",
            &[1],
            &ExactStatePayload::full_state(Vec::new()),
            None,
            None,
        )
        .is_err();
    let mut radix_deg: UnifiedRadixCache<ExactStatePayload, ()> = UnifiedRadixCache::new();
    let zero_tok_refused = radix_deg
        .insert_resident(
            "ns-deg",
            &[],
            64,
            ExactStatePayload::full_state(vec![7; 64]),
        )
        .is_err();
    let one_tok_ok = l3
        .spill(
            "ns-deg",
            &[42],
            &ExactStatePayload::full_state(vec![9; 64]),
            None,
            None,
        )
        .is_ok();
    let exact_l2 = L2Tier::new(1024);
    let exact_fit_bytes = deterministic_bytes(seed ^ 0x403, 1024);
    let exact_fit_ok = exact_l2
        .admit_payload(
            l2_cache_key("m", "s", "ns", &[1]),
            1,
            &segment_digest(&exact_fit_bytes),
            &ExactStatePayload::full_state(exact_fit_bytes.clone()),
            None,
            L2Origin::Direct,
        )
        .is_ok();
    let over_fit_bytes = deterministic_bytes(seed ^ 0x404, 1025);
    let over_fit_refused = matches!(
        exact_l2.admit_payload(
            l2_cache_key("m", "s", "ns", &[2]),
            1,
            &segment_digest(&over_fit_bytes),
            &ExactStatePayload::full_state(over_fit_bytes),
            None,
            L2Origin::Direct,
        ),
        Err(L2InsertRefusal::OverBudget { .. })
    );
    let existing_intact = exact_l2
        .get(&l2_cache_key("m", "s", "ns", &[1]))
        .is_some_and(|h| payload_bytes_vec(&h.to_payload()) == exact_fit_bytes);
    audit.check(
        FAMILY,
        "degenerate_boundaries_empty_0tok_1tok_exact_budget",
        empty_l3_refused
            && zero_tok_refused
            && one_tok_ok
            && exact_fit_ok
            && over_fit_refused
            && existing_intact,
        "0-byte & 0-token refused; 1-token & exact-budget succeeded; budget+1 refused preserving live entry",
    );
}

#[derive(Clone, Copy)]
struct SwaWindowGuard {
    sink_tokens: usize,
    window_tokens: usize,
    stored_tokens: usize,
}

impl SwaWindowGuard {
    fn can_rollback_to(&self, target_pos: usize) -> bool {
        if target_pos > self.stored_tokens {
            return false;
        }
        let window_floor = self.stored_tokens.saturating_sub(self.window_tokens);
        target_pos <= self.sink_tokens || target_pos >= window_floor
    }
}

fn audit_swa_iswa(audit: &mut FamilyAudit, seed: u64) {
    const FAMILY: &str = "swa_iswa";
    let (_tmp, manager) = open_l3_manager("fam-swa", 8 * MIB);
    let l3 = manager.tier_for_model("gemma-3-12b-iswa".into(), "iswa-5to1-v1".into(), 4096);
    let ns = "ns-gemma3-iswa";
    let total_tokens = 64usize;
    let swa_window = 16usize;
    let sink_tokens = 4usize;
    let prompt: Vec<i32> = (3000..3064).collect();

    let (iswa_layout, iswa_raw) = build_kv_page(
        seed ^ 0x501,
        &[
            ComponentSpec {
                token_count: total_tokens as u64,
                layer_count: 1,
                k_type: ValueType::F16,
                v_type: ValueType::F16,
                k_channels: 128,
                v_channels: 128,
                k_idx_row_bytes: 0,
            },
            ComponentSpec {
                token_count: (sink_tokens + swa_window) as u64,
                layer_count: 5,
                k_type: ValueType::F16,
                v_type: ValueType::F16,
                k_channels: 128,
                v_channels: 128,
                k_idx_row_bytes: 0,
            },
        ],
    );
    let iswa_payload = ExactStatePayload::kv_recurrent(iswa_raw.clone(), Vec::new());

    let tq = encode_turboquant_page(&iswa_layout, &iswa_raw).expect("encode ISWA TQ");
    l3.spill_kv_archive_with_cost(
        ns,
        &prompt,
        &iswa_payload,
        "{\"iswa_ratio\":\"5:1\",\"window\":16,\"sinks\":4}".into(),
        KvArchivePayload {
            codec: KvArchiveCodec::TurboQuant,
            archive: tq.bytes.clone(),
            decoded_len: iswa_raw.len() as u64,
            calibration_digest: segment_digest(&tq.bytes),
        },
        None,
    )
    .expect("spill ISWA TQ");
    let loc = l3
        .locate_longest_at_least(ns, &prompt, 8, 1)
        .expect("locate ISWA")
        .expect("ISWA present");
    let (fill, _) = l3
        .load_bounded_for_restore(&loc, (iswa_raw.len() as u64) * 2)
        .expect("load ISWA");
    let kv_bytes = fill.payload.kv_bytes().expect("kv").expect("kv some");
    let tq_valid = validate_turboquant_layout(&kv_bytes, &iswa_layout).is_ok();
    let tq_decoded = decode_turboquant_page(&kv_bytes, iswa_raw.len()).expect("decode ISWA TQ");
    let cg = encode_cachegen_page(&iswa_layout, &iswa_raw).expect("encode ISWA CG");
    let cg_valid = validate_cachegen_archive(&cg.bytes, iswa_raw.len()).is_ok();
    audit.check(
        FAMILY,
        "iswa_5to1_multicomponent_codec_roundtrip",
        tq_valid
            && tq_decoded.len() == iswa_raw.len()
            && cg_valid
            && iswa_layout.components.len() == 2,
        format!(
            "global_layers=1 swa_layers=5 tq_wire={} cg_wire={} raw={}",
            tq.bytes.len(),
            cg.bytes.len(),
            iswa_raw.len()
        ),
    );

    let mut l1: UnifiedRadixCache<(ExactStatePayload, SwaWindowGuard), ()> =
        UnifiedRadixCache::new();
    let guard = SwaWindowGuard {
        sink_tokens,
        window_tokens: swa_window,
        stored_tokens: total_tokens,
    };
    l1.insert_resident(ns, &prompt, iswa_payload.byte_len(), (iswa_payload, guard))
        .expect("insert ISWA L1");

    let evicted_span_query = &prompt[..28];
    let raw_match = l1.lookup_resident(ns, evicted_span_query).expect("raw hit");
    let rejected_evicted_rollback = !raw_match.value.1.can_rollback_to(raw_match.matched_tokens);
    let sink_ok = raw_match.value.1.can_rollback_to(sink_tokens);
    let window_edge_ok = raw_match.value.1.can_rollback_to(total_tokens - swa_window);
    let invalid_mid_span = !raw_match.value.1.can_rollback_to(sink_tokens + 1)
        && !raw_match
            .value
            .1
            .can_rollback_to(total_tokens - swa_window - 1);
    audit.check(
        FAMILY,
        "swa_wraparound_sinks_and_invalid_rollback_rejection",
        rejected_evicted_rollback && sink_ok && window_edge_ok && invalid_mid_span,
        "evicted span (4 < pos < 48) rejected; sink (<=4) and active window (>=48) allowed",
    );

    let cost = make_topology_cost(BusTopology::DiscretePcie);
    let swa_shape = l3.restore_shape(&loc).expect("ISWA shape");
    let probes = plan_durable_probes(
        &[RestoreCandidateView {
            index: 0,
            prompt_tokens: total_tokens,
            radix_tokens: 0,
            resident_tokens: 0,
            durable: Some(DurableCandidate {
                token_count: nz(total_tokens),
                shape: CacheRestoreShape::archived(swa_shape.bytes, swa_shape.wire_bytes, 0),
            }),
        }],
        RestorePolicy::SplitBoundary,
    );
    let plan = plan_restore_candidates(
        &[RestoreCandidateView {
            index: 0,
            prompt_tokens: 4096,
            radix_tokens: 0,
            resident_tokens: 0,
            durable: Some(DurableCandidate {
                token_count: nz(4096),
                shape: CacheRestoreShape::archived(12 * MIB, 4 * MIB, 0),
            }),
        }],
        RestorePolicy::SplitBoundary,
        RestorePricingPhase::PreStage,
        4096,
        &cost,
    );
    audit.check(
        FAMILY,
        "step_plan_swa_composite_pricing",
        probes.len() == 1 && matches!(plan.primary, Some(RestoreChoice::Durable { .. })),
        format!("probes={} primary={:?}", probes.len(), plan.primary),
    );
}

fn audit_diffusion_llm(audit: &mut FamilyAudit, seed: u64) {
    const FAMILY: &str = "diffusion";
    let (_tmp, manager) = open_l3_manager("fam-diffusion", 4 * MIB);
    let l3 = manager.tier_for_model("llada-8b-diff".into(), "block-diff-b16-v1".into(), 4096);
    let l2 = L2Tier::new(MIB);
    let mut l1: UnifiedRadixCache<(), ExactStatePayload> = UnifiedRadixCache::new();
    let ns = "ns-llada-canvas";
    const BLOCK_SIZE: usize = 16;

    let mut canvas_step0: Vec<i32> = (4000..4016).collect();
    canvas_step0.extend(std::iter::repeat_n(DIFFUSION_MASK_TOKEN, 32));
    let mut canvas_step1 = canvas_step0.clone();
    canvas_step1[20] = 4501;
    canvas_step1[27] = 4502;
    let mut canvas_step2 = canvas_step1.clone();
    canvas_step2[20] = DIFFUSION_MASK_TOKEN;
    canvas_step2[35] = 4599;

    let state0 = deterministic_bytes(seed ^ 0x601, 6144);
    let state1 = deterministic_bytes(seed ^ 0x602, 6144);
    let state2 = deterministic_bytes(seed ^ 0x603, 6144);

    let payload0 = ExactStatePayload::full_state(state0.clone());
    l1.insert_recurrent(ns, &canvas_step0, payload0.byte_len(), payload0.clone())
        .expect("insert diff step0");
    let m0 = l3
        .spill(ns, &canvas_step0, &payload0, None, None)
        .expect("spill diff step0");
    let k0 = l2_cache_key("llada-8b-diff", "block-diff-b16-v1", ns, &canvas_step0);
    l2.admit_payload(
        k0.clone(),
        canvas_step0.len() as u64,
        &segment_digest(&state0),
        &payload0,
        None,
        L2Origin::Direct,
    )
    .expect("admit diff L2 step0");

    let partial_block_len = BLOCK_SIZE + 5;
    let incomplete_block_miss = l1
        .lookup_recurrent(ns, &canvas_step0[..partial_block_len])
        .is_none()
        && l3
            .locate_longest_at_least(ns, &canvas_step0[..partial_block_len], 8, 1)
            .expect("locate partial block")
            .is_none();
    audit.check(
        FAMILY,
        "block_boundary_no_partial_causal_extension",
        incomplete_block_miss,
        "incomplete block length (21) refused restore across L1 & L3",
    );

    let k1 = l2_cache_key("llada-8b-diff", "block-diff-b16-v1", ns, &canvas_step1);
    let k2 = l2_cache_key("llada-8b-diff", "block-diff-b16-v1", ns, &canvas_step2);
    let p0 = l3_prefix_key(ns, &canvas_step0);
    let p1 = l3_prefix_key(ns, &canvas_step1);
    let p2 = l3_prefix_key(ns, &canvas_step2);
    let remask_l1_miss = l1.recurrent_exact(ns, &canvas_step1).is_none()
        && l1.recurrent_exact(ns, &canvas_step2).is_none();
    let remask_l2_miss = l2.get(&k1).is_none() && l2.get(&k2).is_none();
    let remask_l3_miss = l3
        .locate_longest_at_least(ns, &canvas_step1, 8, 1)
        .expect("locate step1")
        .is_none()
        && l3
            .locate_longest_at_least(ns, &canvas_step2, 8, 1)
            .expect("locate step2")
            .is_none();
    audit.check(
        FAMILY,
        "inplace_remasking_distinct_identities_zero_false_hits",
        k0 != k1
            && k1 != k2
            && p0 != p1
            && p1 != p2
            && remask_l1_miss
            && remask_l2_miss
            && remask_l3_miss,
        "same-length canvas with mutated interior [MASK] tokens never cross-hit L1/L2/L3",
    );

    let invalidated = l3.invalidate_manifest(&m0).expect("invalidate step0");
    let step0_gone = l3
        .locate_longest_at_least(ns, &canvas_step0, 8, 1)
        .expect("locate invalidated step0")
        .is_none();
    let payload1 = ExactStatePayload::full_state(state1.clone());
    let payload2 = ExactStatePayload::full_state(state2.clone());
    l3.spill(ns, &canvas_step1, &payload1, None, None)
        .expect("spill step1");
    l3.spill(ns, &canvas_step2, &payload2, None, None)
        .expect("spill step2");
    let loc2 = l3
        .locate_longest_at_least(ns, &canvas_step2, 8, 48)
        .expect("locate step2")
        .expect("step2 present");
    let (fill2, _) = l3
        .load_bounded_for_restore(&loc2, 32 * 1024)
        .expect("load step2");
    audit.check(
        FAMILY,
        "discrete_block_invalidation_and_respill",
        invalidated && step0_gone && payload_bytes_vec(&fill2.payload) == state2,
        "superseded block invalidated cleanly and refined denoising step restored byte-for-byte",
    );
}

fn audit_speculative_dflash_lora(audit: &mut FamilyAudit, seed: u64) {
    const FAMILY: &str = "speculative";
    let (_tmp, manager) = open_l3_manager("fam-speculative", 8 * MIB);
    let target_l3 = manager.tier_for_model("qwen3-32b-target".into(), "target-f16-v1".into(), 4096);
    let draft_l3_v1 =
        manager.tier_for_model("qwen3-0.6b-draft".into(), "draft-dflash-v1".into(), 4096);
    let draft_l3_v2 =
        manager.tier_for_model("qwen3-0.6b-draft".into(), "draft-dflash-v2".into(), 4096);
    let l2 = L2Tier::new(2 * MIB);
    let mut l1: UnifiedRadixCache<ExactStatePayload, ()> = UnifiedRadixCache::new();
    let ns_target = "ns-spec-target-v1";
    let ns_draft_v1 = "ns-spec-draft-v1";
    let ns_draft_v2 = "ns-spec-draft-v2";

    let prompt: Vec<i32> = (5000..5032).collect();
    let target_bytes = deterministic_bytes(seed ^ 0x701, 8192);
    let draft_bytes = deterministic_bytes(seed ^ 0x702, 2048);
    let target_payload = ExactStatePayload::full_state(target_bytes.clone());
    let draft_payload = ExactStatePayload::full_state(draft_bytes.clone());

    target_l3
        .spill(ns_target, &prompt, &target_payload, None, None)
        .expect("spill target");
    draft_l3_v1
        .spill(ns_draft_v1, &prompt, &draft_payload, None, None)
        .expect("spill draft v1");

    let t_loc = target_l3
        .locate_longest_at_least(ns_target, &prompt, 8, 1)
        .expect("locate target")
        .expect("target loc");
    let d_loc = draft_l3_v1
        .locate_longest_at_least(ns_draft_v1, &prompt, 8, 1)
        .expect("locate draft")
        .expect("draft loc");
    let (t_fill, _) = target_l3
        .load_bounded_for_restore(&t_loc, 32 * 1024)
        .expect("load target");
    let (d_fill, _) = draft_l3_v1
        .load_bounded_for_restore(&d_loc, 32 * 1024)
        .expect("load draft");
    let cross_identity_rejected = target_l3
        .locate_longest_at_least(ns_draft_v1, &prompt, 8, 1)
        .is_err();
    audit.check(
        FAMILY,
        "dual_target_draft_identity_isolation",
        payload_bytes_vec(&t_fill.payload) == target_bytes
            && payload_bytes_vec(&d_fill.payload) == draft_bytes
            && t_loc.manifest_key != d_loc.manifest_key
            && cross_identity_rejected,
        "identical prompt tokens isolated between target and draft; cross-identity namespace probe rejected",
    );

    let mut draft_spec_8 = prompt.clone();
    draft_spec_8.extend(6000..6008);
    let mut committed_accept_3 = prompt.clone();
    committed_accept_3.extend([6000, 6001, 6002, 6999]);
    let draft_spec_bytes = deterministic_bytes(seed ^ 0x703, 2560);
    let committed_bytes = deterministic_bytes(seed ^ 0x704, 8704);
    l1.insert_resident(
        "ns-target",
        &prompt,
        target_payload.byte_len(),
        target_payload.clone(),
    )
    .expect("insert target L1");
    l1.insert_resident(
        "ns-draft",
        &draft_spec_8,
        draft_spec_bytes.len() as u64,
        ExactStatePayload::full_state(draft_spec_bytes),
    )
    .expect("insert draft speculative L1");
    let trimmed_draft = l1.remove_resident("ns-draft", &draft_spec_8).is_some();
    l1.insert_resident(
        "ns-target",
        &committed_accept_3,
        committed_bytes.len() as u64,
        ExactStatePayload::full_state(committed_bytes.clone()),
    )
    .expect("insert committed accept-3+correction");
    let target_base_intact = l1
        .peek_resident("ns-target", &prompt)
        .is_some_and(|m| payload_bytes_vec(&m.value) == target_bytes);
    let target_committed_intact = l1
        .peek_resident("ns-target", &committed_accept_3)
        .is_some_and(|m| payload_bytes_vec(&m.value) == committed_bytes);
    audit.check(
        FAMILY,
        "accept_3_of_8_trim_5_rebranch_preserves_target",
        trimmed_draft && target_base_intact && target_committed_intact,
        "rejected draft tokens trimmed cleanly without corrupting committed target prefix",
    );

    let draft_l2_key = l2_cache_key("qwen3-0.6b-draft", "draft-dflash-v1", ns_draft_v1, &prompt);
    let target_l2_key = l2_cache_key("qwen3-32b-target", "target-f16-v1", ns_target, &prompt);
    l2.admit_payload(
        draft_l2_key.clone(),
        prompt.len() as u64,
        &segment_digest(&draft_bytes),
        &draft_payload,
        None,
        L2Origin::FromL3,
    )
    .expect("admit hot draft L2");
    let hot_draft_hit = l2.get(&draft_l2_key).is_some();
    let cold_target_miss = l2.get(&target_l2_key).is_none();
    let draft_v2_miss = draft_l3_v2
        .locate_longest_at_least(ns_draft_v2, &prompt, 8, 1)
        .expect("locate draft v2")
        .is_none();
    let draft_v2_old_ns_rejected = draft_l3_v2
        .locate_longest_at_least(ns_draft_v1, &prompt, 8, 1)
        .is_err();
    let target_unaffected = target_l3
        .locate_longest_at_least(ns_target, &prompt, 8, 1)
        .expect("target after v2 bump")
        .is_some();
    audit.check(
        FAMILY,
        "hot_draft_cold_target_and_draft_version_bump",
        hot_draft_hit
            && cold_target_miss
            && draft_v2_miss
            && draft_v2_old_ns_rejected
            && target_unaffected,
        "hot draft L2 + cold target L3 independent; draft v2 bump missed on v2 ns & rejected v1 ns",
    );

    let lora_sql_bytes = deterministic_bytes(seed ^ 0x705, 4096);
    let lora_code_bytes = deterministic_bytes(seed ^ 0x706, 4096);
    target_l3
        .spill(
            "ns-base:adapter=lora-sql-v1",
            &prompt,
            &ExactStatePayload::full_state(lora_sql_bytes.clone()),
            None,
            None,
        )
        .expect("spill lora sql");
    target_l3
        .spill(
            "ns-base:adapter=lora-code-v2",
            &prompt,
            &ExactStatePayload::full_state(lora_code_bytes.clone()),
            None,
            None,
        )
        .expect("spill lora code");
    let sql_loc = target_l3
        .locate_longest_at_least("ns-base:adapter=lora-sql-v1", &prompt, 8, 1)
        .expect("loc sql")
        .expect("sql loc");
    let code_loc = target_l3
        .locate_longest_at_least("ns-base:adapter=lora-code-v2", &prompt, 8, 1)
        .expect("loc code")
        .expect("code loc");
    let (sql_fill, _) = target_l3
        .load_bounded_for_restore(&sql_loc, 16 * 1024)
        .expect("load sql");
    let (code_fill, _) = target_l3
        .load_bounded_for_restore(&code_loc, 16 * 1024)
        .expect("load code");
    audit.check(
        FAMILY,
        "mid_stream_lora_adapter_isolation",
        payload_bytes_vec(&sql_fill.payload) == lora_sql_bytes
            && payload_bytes_vec(&code_fill.payload) == lora_code_bytes
            && sql_loc.manifest_key != code_loc.manifest_key,
        "same base weights + tokens strictly isolated across LoRA adapter namespaces",
    );

    let inflight = manager.inflight_fills();
    let claim_key = format!("spec-verify-{}", t_loc.manifest_key);
    let FillAcquireOutcome::Claimed(leader) = inflight.acquire_or_subscribe(&claim_key) else {
        panic!("leader must claim speculative verification key");
    };
    const SIBLINGS: usize = 4;
    let ready = Arc::new(Barrier::new(SIBLINGS + 1));
    let mut all_completed = true;
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(SIBLINGS);
        for _ in 0..SIBLINGS {
            let table = Arc::clone(&inflight);
            let ready = Arc::clone(&ready);
            let key = claim_key.clone();
            handles.push(scope.spawn(move || {
                let FillAcquireOutcome::InFlight(waiter) = table.acquire_or_subscribe(&key) else {
                    return false;
                };
                ready.wait();
                waiter.wait_until(Some(Instant::now() + Duration::from_secs(5)), None)
                    == FillWaitStatus::Completed
            }));
        }
        ready.wait();
        let waiters_ok = inflight.waiter_count(&claim_key) == SIBLINGS;
        leader.complete();
        all_completed = waiters_ok && handles.into_iter().all(|h| h.join().unwrap_or(false));
    });
    audit.check(
        FAMILY,
        "sibling_verification_burst_coalescing",
        all_completed && inflight.is_empty(),
        "4 concurrent verification siblings coalesced on 1 leader with zero leaked claims",
    );
}

fn audit_vlm_multimodal(audit: &mut FamilyAudit, seed: u64) {
    const FAMILY: &str = "vlm_multimodal";
    let (_tmp, manager) = open_l3_manager("fam-vlm", 8 * MIB);
    let l3 = manager.tier_for_model("qwen2.5-vl-7b".into(), "vlm-mrope-v1".into(), 4096);
    let l2 = L2Tier::new(4 * MIB);
    let mut l1: UnifiedRadixCache<ExactStatePayload, ()> = UnifiedRadixCache::new();
    let inflight = manager.inflight_fills();

    let img_prefix: Vec<i32> = (7000..7048).collect();
    let mut q_a = img_prefix.clone();
    q_a.extend(8000..8016);
    let mut q_b = img_prefix.clone();
    q_b.extend(8100..8116);

    let ns_img_a = "vlm:img=sha256-aaaa:grid=1x24x24:ts=0";
    let ns_img_b = "vlm:img=sha256-bbbb:grid=1x24x24:ts=0";
    let ns_mrope_aspect = "vlm:img=sha256-aaaa:grid=1x16x36:ts=0";
    let ns_mrope_video = "vlm:img=sha256-aaaa:grid=4x12x12:ts=0,1000,2000,3000";

    let img_a_prefix_bytes = deterministic_bytes(seed ^ 0x801, 16 * 1024);
    let img_b_prefix_bytes = deterministic_bytes(seed ^ 0x802, 16 * 1024);
    let mrope_aspect_bytes = deterministic_bytes(seed ^ 0x803, 16 * 1024);
    let mrope_video_bytes = deterministic_bytes(seed ^ 0x804, 16 * 1024);

    let mut q_a_bytes = img_a_prefix_bytes.clone();
    q_a_bytes.extend_from_slice(&deterministic_bytes(seed ^ 0x805, 4096));
    let mut q_b_bytes = img_a_prefix_bytes.clone();
    q_b_bytes.extend_from_slice(&deterministic_bytes(seed ^ 0x806, 4096));

    for (ns, bytes) in [
        (ns_img_a, &img_a_prefix_bytes),
        (ns_img_b, &img_b_prefix_bytes),
        (ns_mrope_aspect, &mrope_aspect_bytes),
        (ns_mrope_video, &mrope_video_bytes),
    ] {
        let p = ExactStatePayload::full_state(bytes.clone());
        l1.insert_resident(ns, &img_prefix, p.byte_len(), p.clone())
            .expect("insert vlm L1");
        l2.admit_payload(
            l2_cache_key("qwen2.5-vl-7b", "vlm-mrope-v1", ns, &img_prefix),
            img_prefix.len() as u64,
            &segment_digest(bytes),
            &p,
            None,
            L2Origin::Direct,
        )
        .expect("admit vlm L2");
        l3.spill(ns, &img_prefix, &p, None, None)
            .expect("spill vlm L3");
    }

    let hit_qa = l1.lookup_resident(ns_img_a, &q_a);
    let hit_qb = l1.lookup_resident(ns_img_a, &q_b);
    let l3_qa = l3
        .locate_longest_at_least(ns_img_a, &q_a, 8, 1)
        .expect("locate vlm qa")
        .expect("qa loc");
    let l3_qb = l3
        .locate_longest_at_least(ns_img_a, &q_b, 8, 1)
        .expect("locate vlm qb")
        .expect("qb loc");
    audit.check(
        FAMILY,
        "shared_image_multi_turn_fanout",
        hit_qa.as_ref().is_some_and(|m| m.matched_tokens == 48)
            && hit_qb.as_ref().is_some_and(|m| m.matched_tokens == 48)
            && l3_qa.manifest_key == l3_qb.manifest_key,
        "branching follow-ups share exact 48-token visual KV prefix across L1 & L3",
    );

    let variants = [
        (ns_img_a, &img_a_prefix_bytes),
        (ns_img_b, &img_b_prefix_bytes),
        (ns_mrope_aspect, &mrope_aspect_bytes),
        (ns_mrope_video, &mrope_video_bytes),
    ];
    let mut all_isolated = true;
    let mut seen_manifests = HashMap::new();
    for (ns, expected) in variants {
        let l1_ok = l1
            .peek_resident(ns, &img_prefix)
            .is_some_and(|m| &payload_bytes_vec(&m.value) == expected);
        let l2_key = l2_cache_key("qwen2.5-vl-7b", "vlm-mrope-v1", ns, &img_prefix);
        let l2_ok = l2
            .get(&l2_key)
            .is_some_and(|h| &payload_bytes_vec(&h.to_payload()) == expected);
        let loc = l3
            .locate_longest_at_least(ns, &img_prefix, 8, 1)
            .expect("locate variant")
            .expect("variant loc");
        let (fill, _) = l3
            .load_bounded_for_restore(&loc, 64 * 1024)
            .expect("load variant");
        let l3_ok = &payload_bytes_vec(&fill.payload) == expected;
        let claim = format!("{ns}:{}", loc.manifest_key);
        let claim_ok = matches!(
            inflight.acquire_or_subscribe(&claim),
            FillAcquireOutcome::Claimed(_)
        );
        if !(l1_ok && l2_ok && l3_ok && claim_ok)
            || seen_manifests.insert(loc.manifest_key, ns).is_some()
        {
            all_isolated = false;
        }
    }
    audit.check(
        FAMILY,
        "distinct_image_and_mrope_grid_timestamp_isolation",
        all_isolated && inflight.is_empty(),
        "identical text tokens strictly isolated across image digest, (T,H,W) grid, and video timestamps",
    );
}

#[derive(Clone)]
struct CoTenantProfile {
    family: &'static str,
    model_id: &'static str,
    state_id: &'static str,
    namespace: &'static str,
    kind: ExactStatePayloadKind,
    tokens: Vec<i32>,
    payload: ExactStatePayload,
    canonical_bytes: Vec<u8>,
}

fn build_co_tenant_profiles(
    manager: &L3CacheManager,
    seed: u64,
    unit: usize,
) -> (Vec<CoTenantProfile>, Vec<L3Tier>) {
    let shared_tokens: Vec<i32> = (900..932).collect();
    let specs: [(&str, &str, &str, &str, ExactStatePayloadKind); 10] = [
        (
            "dense_causal",
            "llama-3.1",
            "dense-v1",
            "ns-dense",
            ExactStatePayloadKind::FullState,
        ),
        (
            "hybrid_ssm",
            "qwen3.5",
            "hybrid-v1",
            "ns-hybrid",
            ExactStatePayloadKind::KvRecurrent,
        ),
        (
            "pure_recurrent",
            "mamba-2",
            "ssm-v1",
            "ns-mamba",
            ExactStatePayloadKind::RecurrentOnly,
        ),
        (
            "mla",
            "deepseek-v3",
            "mla-v1",
            "ns-mla",
            ExactStatePayloadKind::KvRecurrent,
        ),
        (
            "swa_iswa",
            "gemma-3",
            "iswa-v1",
            "ns-swa",
            ExactStatePayloadKind::FullState,
        ),
        (
            "diffusion",
            "llada-8b",
            "diff-v1",
            "ns-diff",
            ExactStatePayloadKind::FullState,
        ),
        (
            "speculative_target",
            "qwen3-32b",
            "target-v1",
            "ns-spec-target",
            ExactStatePayloadKind::FullState,
        ),
        (
            "speculative_draft",
            "qwen3-0.6b",
            "draft-v1",
            "ns-spec-draft",
            ExactStatePayloadKind::FullState,
        ),
        (
            "vlm_img_a",
            "qwen2.5-vl",
            "vlm-v1",
            "ns-vlm:img=a:1x24x24",
            ExactStatePayloadKind::FullState,
        ),
        (
            "vlm_img_b",
            "qwen2.5-vl",
            "vlm-v1",
            "ns-vlm:img=b:1x16x36",
            ExactStatePayloadKind::FullState,
        ),
    ];
    let mut profiles = Vec::with_capacity(specs.len());
    let mut tiers = Vec::with_capacity(specs.len());
    for (idx, (fam, model, state, ns, kind)) in specs.iter().enumerate() {
        let salt = seed ^ ((idx as u64 + 1) * 0x10001);
        let payload = match kind {
            ExactStatePayloadKind::FullState => {
                ExactStatePayload::full_state(deterministic_bytes(salt, unit))
            }
            ExactStatePayloadKind::RecurrentOnly => {
                ExactStatePayload::recurrent_only(deterministic_bytes(salt, unit / 2))
            }
            ExactStatePayloadKind::KvRecurrent => ExactStatePayload::kv_recurrent(
                deterministic_bytes(salt, (unit * 3) / 4),
                deterministic_bytes(salt ^ 0x55AA, unit / 4),
            ),
        };
        let canonical_bytes = payload_bytes_vec(&payload);
        tiers.push(manager.tier_for_model((*model).into(), (*state).into(), 2048));
        profiles.push(CoTenantProfile {
            family: fam,
            model_id: model,
            state_id: state,
            namespace: ns,
            kind: *kind,
            tokens: shared_tokens.clone(),
            payload,
            canonical_bytes,
        });
    }
    (profiles, tiers)
}

fn run_co_tenancy_sibling_burst(
    inflight: &Arc<skippy_cache::InflightFillTable>,
    family: &str,
    step: usize,
) -> bool {
    let claim = format!("burst-{family}-{step}");
    let FillAcquireOutcome::Claimed(leader) = inflight.acquire_or_subscribe(&claim) else {
        return false;
    };
    let ready = Arc::new(Barrier::new(3));
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(2);
        for _ in 0..2 {
            let tbl = Arc::clone(inflight);
            let b = Arc::clone(&ready);
            let k = claim.clone();
            handles.push(scope.spawn(move || {
                let FillAcquireOutcome::InFlight(w) = tbl.acquire_or_subscribe(&k) else {
                    return false;
                };
                b.wait();
                w.wait_until(Some(Instant::now() + Duration::from_secs(5)), None)
                    == FillWaitStatus::Completed
            }));
        }
        ready.wait();
        leader.complete();
        handles.into_iter().all(|h| h.join().unwrap_or(false))
    })
}

fn audit_co_tenancy_step_plan_topologies(audit: &mut FamilyAudit) {
    let mut ok = true;
    let mut notes = Vec::new();
    for topo in [
        BusTopology::DiscretePcie,
        BusTopology::UnifiedMemory,
        BusTopology::CpuOnly,
    ] {
        let cost = make_topology_cost(topo);
        let gens = generating_lanes(2, 4096);
        let limits = default_step_limits(Some(8192));
        let offers = [DeviceImportOffer {
            order: 1,
            prefix: PrefixKey(101),
            tokens: nz(4096),
            kv_room_tokens: 4096,
            shape: CacheRestoreShape::uniform(12 * MIB, 0),
        }];
        let d2h_active = [ActiveBusTransfer {
            bytes_remaining: NonZeroU64::new(24 * MIB).expect("non-zero"),
            direction: TransferDirection::DeviceToHost,
            prefix: Some(PrefixKey(202)),
        }];
        let view = StepView::new_with_transfers(&gens, &[], &[], &[], &offers, &d2h_active, limits)
            .expect("valid view")
            .with_bus_topology(topo);
        let mut policy =
            CacheCapturePolicy::new(StallCap::Fixed(NonZeroU32::new(25).expect("non-zero")));
        let outcome = policy
            .plan_import_detailed(&view, &cost)
            .expect("plan import")
            .expect("outcome");
        match (topo, &outcome) {
            (BusTopology::DiscretePcie, StepImportOutcome::Admitted(_)) => {
                notes.push(format!("{topo:?}=Admitted"));
            }
            (
                BusTopology::UnifiedMemory | BusTopology::CpuOnly,
                StepImportOutcome::AllHeld(held),
            ) if held
                .iter()
                .any(|h| h.reason == TransferHoldReason::BusContention) =>
            {
                notes.push(format!("{topo:?}=AllHeld(BusContention)"));
            }
            _ => {
                notes.push(format!("{topo:?}=UNEXPECTED({outcome:?})"));
                ok = false;
            }
        }
    }
    audit.check(
        "co_tenancy_chaos",
        "step_plan_bus_topology_invariants",
        ok,
        notes.join(", "),
    );
}

#[derive(Default)]
struct ChaosCounters {
    cross_family_violations: u64,
    payload_mismatches: u64,
    budget_violations: u64,
    l1_hits: u64,
    l2_hits: u64,
    l3_hits: u64,
    invalidations: u64,
    sibling_coalesces: u64,
}

fn verify_co_tenant_read(
    p: &CoTenantProfile,
    tier: &L3Tier,
    l1: &mut UnifiedRadixCache<ExactStatePayload, ExactStatePayload>,
    l2: &L2Tier,
    inflight: &Arc<skippy_cache::InflightFillTable>,
    stats: &mut ChaosCounters,
) {
    let l1_ns = format!("{}:{}:{}", p.model_id, p.state_id, p.namespace);
    let l2_key = l2_cache_key(p.model_id, p.state_id, p.namespace, &p.tokens);
    let l1_val = match p.kind {
        ExactStatePayloadKind::RecurrentOnly | ExactStatePayloadKind::KvRecurrent => {
            l1.lookup_recurrent(&l1_ns, &p.tokens).map(|m| m.value)
        }
        ExactStatePayloadKind::FullState => l1.lookup_resident(&l1_ns, &p.tokens).map(|m| m.value),
    };
    if let Some(val) = l1_val {
        stats.l1_hits += 1;
        if val.kind() != p.kind || payload_bytes_vec(&val) != p.canonical_bytes {
            stats.payload_mismatches += 1;
            stats.cross_family_violations += 1;
        }
    }
    if let Some(hit) = l2.get(&l2_key) {
        stats.l2_hits += 1;
        let restored = hit.to_payload();
        if restored.kind() != p.kind || payload_bytes_vec(&restored) != p.canonical_bytes {
            stats.payload_mismatches += 1;
            stats.cross_family_violations += 1;
        }
    }
    if let Ok(Some(loc)) = tier.locate_longest_at_least(p.namespace, &p.tokens, 8, 1) {
        let claim = format!("{}:{}:{}", p.model_id, p.state_id, loc.manifest_key);
        if let FillAcquireOutcome::Claimed(leader) = inflight.acquire_or_subscribe(&claim) {
            if let Ok((fill, _)) =
                tier.load_bounded_for_restore(&loc, (p.canonical_bytes.len() as u64) * 2)
            {
                stats.l3_hits += 1;
                if fill.payload.kind() != p.kind
                    || payload_bytes_vec(&fill.payload) != p.canonical_bytes
                {
                    stats.payload_mismatches += 1;
                    stats.cross_family_violations += 1;
                }
                leader.complete();
            } else {
                leader.abort();
            }
        }
    }
}

fn audit_co_tenancy_chaos(
    audit: &mut FamilyAudit,
    seed: u64,
    iters: usize,
    payload_bytes: usize,
    clock: &MonotonicClock,
) -> (SampleRing, u64, serde_json::Value) {
    const FAMILY: &str = "co_tenancy_chaos";
    let (_tmp, manager) = open_l3_manager("fam-cotenant-chaos", (payload_bytes * 24) as u64);
    let l2 = L2Tier::new((payload_bytes * 10) as u64);
    let inflight = manager.inflight_fills();
    let mut l1: UnifiedRadixCache<ExactStatePayload, ExactStatePayload> = UnifiedRadixCache::new();
    let mut blobs = CacheBlobStore::new(512);
    let mut rng = SplitMix64::new(seed ^ 0xC07E_4A47);

    let unit = (payload_bytes / 2).max(1024);
    let (profiles, tiers) = build_co_tenant_profiles(&manager, seed, unit);

    let mut ring = SampleRing::new(nz(iters.max(1)));
    let wall_start = clock.now();
    let mut stats = ChaosCounters::default();

    for step in 0..iters {
        let t0 = clock.now();
        let idx = rng.next_usize(profiles.len());
        let p = &profiles[idx];
        let tier = &tiers[idx];
        let l1_ns = format!("{}:{}:{}", p.model_id, p.state_id, p.namespace);
        let l2_key = l2_cache_key(p.model_id, p.state_id, p.namespace, &p.tokens);

        match rng.next_usize(7) {
            0..=2 => {
                if l1.stats().resident_entries + l1.stats().recurrent_entries >= 6 {
                    if let Some(ev) = l1.evict_lru_resident() {
                        ev.value.release_from(&mut blobs).expect("release L1 res");
                    }
                    if let Some(ev) = l1.evict_lru_recurrent() {
                        ev.value.release_from(&mut blobs).expect("release L1 rec");
                    }
                }
                let byte_len = p.payload.byte_len();
                let (deduped, _) = p.payload.clone().dedupe_into(&mut blobs);
                let old = match p.kind {
                    ExactStatePayloadKind::RecurrentOnly | ExactStatePayloadKind::KvRecurrent => l1
                        .insert_recurrent(&l1_ns, &p.tokens, byte_len, deduped)
                        .expect("insert L1 rec"),
                    ExactStatePayloadKind::FullState => l1
                        .insert_resident(&l1_ns, &p.tokens, byte_len, deduped)
                        .expect("insert L1 res"),
                };
                if let Some(old) = old {
                    old.release_from(&mut blobs).expect("release old L1");
                }
                let _ = l2.admit_payload(
                    l2_key,
                    p.tokens.len() as u64,
                    &segment_digest(&p.canonical_bytes),
                    &p.payload,
                    None,
                    L2Origin::FromL3,
                );
                let _ = tier.spill(p.namespace, &p.tokens, &p.payload, None, None);
            }
            3 | 4 => verify_co_tenant_read(p, tier, &mut l1, &l2, &inflight, &mut stats),
            5 => {
                if let Ok(Some(loc)) = tier.locate_longest_at_least(p.namespace, &p.tokens, 8, 1) {
                    if tier.invalidate_manifest(&loc.manifest_key).unwrap_or(false) {
                        stats.invalidations += 1;
                    }
                    let _ = l2.remove(&l2_key);
                }
            }
            _ => {
                if run_co_tenancy_sibling_burst(&inflight, p.family, step) {
                    stats.sibling_coalesces += 1;
                }
                let _ = manager.prune_to((payload_bytes * 8) as u64);
            }
        }

        if l2.stats().bytes > l2.budget_bytes() {
            stats.budget_violations += 1;
        }
        ring.record(clock.delta_ns(t0, clock.now()));
    }
    let wall_ns = clock.delta_ns(wall_start, clock.now());

    audit_co_tenancy_step_plan_topologies(audit);

    while let Some(ev) = l1.evict_lru_resident() {
        ev.value.release_from(&mut blobs).expect("drain chaos res");
    }
    while let Some(ev) = l1.evict_lru_recurrent() {
        ev.value.release_from(&mut blobs).expect("drain chaos rec");
    }

    audit.check(
        FAMILY,
        "zero_cross_family_poisoning_and_exact_integrity",
        stats.cross_family_violations == 0 && stats.payload_mismatches == 0,
        format!(
            "l1_hits={} l2_hits={} l3_hits={} violations={}",
            stats.l1_hits, stats.l2_hits, stats.l3_hits, stats.cross_family_violations
        ),
    );
    audit.check(
        FAMILY,
        "zero_leaked_blobs_claims_and_budget_enforcement",
        blobs.physical_bytes() == 0 && inflight.is_empty() && stats.budget_violations == 0,
        format!(
            "blobs={} inflight_empty={} budget_violations={} invalidations={} coalesces={}",
            blobs.physical_bytes(),
            inflight.is_empty(),
            stats.budget_violations,
            stats.invalidations,
            stats.sibling_coalesces
        ),
    );

    let detail = json!({
        "l1_hits": stats.l1_hits,
        "l2_hits": stats.l2_hits,
        "l3_hits": stats.l3_hits,
        "invalidations": stats.invalidations,
        "sibling_coalesces": stats.sibling_coalesces,
        "cross_family_violations": stats.cross_family_violations,
        "budget_violations": stats.budget_violations,
    });
    (ring, wall_ns, detail)
}

pub(crate) fn run_model_families_fuzz(scale: &ModelFamilyFuzzScale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();
    let seed = resolve_seed();

    let mut audit = FamilyAudit::default();
    audit_dense_causal(&mut audit, seed);
    audit_hybrid_ssm(&mut audit, seed);
    audit_pure_recurrent(&mut audit, seed);
    audit_mla_and_asymmetric_boundaries(&mut audit, seed);
    audit_swa_iswa(&mut audit, seed);
    audit_diffusion_llm(&mut audit, seed);
    audit_speculative_dflash_lora(&mut audit, seed);
    audit_vlm_multimodal(&mut audit, seed);

    let counters = HardwareCounterSession::start();
    let (ring, wall_ns, chaos_detail) =
        audit_co_tenancy_chaos(&mut audit, seed, scale.iters, scale.payload_bytes, &clock);

    let family_summary: Vec<String> = audit
        .family_counts
        .iter()
        .map(|(fam, (p, f))| format!("  {fam}: [PASS]={p} [FAIL]={f}"))
        .collect();
    eprintln!(
        "\n=== Model-Family Behaviour Fuzz Audit (seed=0x{seed:016x}, iters={}) ===\nPER-FAMILY SUMMARY:\n{}\nPASSED ({}):\n{}\nFAILED ({}):\n{}\n",
        scale.iters,
        family_summary.join("\n"),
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
        "model-family behaviour fuzz failures ({}):\n{}",
        audit.failures.len(),
        audit.failures.join("\n")
    );

    let arm = ArmReport {
        arm: "model_families_fuzz".to_string(),
        working_set_bytes: scale.payload_bytes * 24,
        latency: ring.summarize(wall_ns, scale.iters as u64),
        counters: counters.finish((scale.iters * scale.payload_bytes) as u64, wall_ns),
        detail: json!({
            "seed": format!("0x{seed:016x}"),
            "iters": scale.iters,
            "passed_checks": audit.passed.len(),
            "failed_checks": audit.failures.len(),
            "family_counts": audit.family_counts,
            "chaos_loop": chaos_detail,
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
        test: "model_families_fuzz".to_string(),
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

struct PerfPacingStats {
    pcie_admitted: u64,
    uma_admitted: u64,
    pcie_mean_ns: f64,
    uma_mean_ns: f64,
    pcie_vs_uma_delta_pct: f64,
}

fn measure_family_step_plan_pacing(
    clock: &MonotonicClock,
    shape: CacheRestoreShape,
    tokens: usize,
    iters: usize,
) -> PerfPacingStats {
    let gens = generating_lanes(2, tokens.max(512));
    let limits = default_step_limits(Some(tokens.max(512) * 2));
    let offers = [DeviceImportOffer {
        order: 1,
        prefix: PrefixKey(42),
        tokens: nz(tokens.max(64)),
        kv_room_tokens: tokens.max(64),
        shape,
    }];
    let d2h_active = [ActiveBusTransfer {
        bytes_remaining: NonZeroU64::new(16 * MIB).expect("non-zero"),
        direction: TransferDirection::DeviceToHost,
        prefix: Some(PrefixKey(77)),
    }];

    let run_topo = |topo: BusTopology| -> (u64, f64) {
        let cost = make_topology_cost(topo);
        let view = StepView::new_with_transfers(&gens, &[], &[], &[], &offers, &d2h_active, limits)
            .expect("valid perf view")
            .with_bus_topology(topo);
        let mut admitted = 0u64;
        let t0 = clock.now();
        for _ in 0..iters {
            let mut policy =
                CacheCapturePolicy::new(StallCap::Fixed(NonZeroU32::new(25).expect("non-zero")));
            if let Ok(Some(StepImportOutcome::Admitted(_))) =
                policy.plan_import_detailed(&view, &cost)
            {
                admitted += 1;
            }
        }
        let elapsed_ns = clock.delta_ns(t0, clock.now());
        (admitted, (elapsed_ns as f64) / (iters.max(1) as f64))
    };

    let (pcie_admitted, pcie_mean_ns) = run_topo(BusTopology::DiscretePcie);
    let (uma_admitted, uma_mean_ns) = run_topo(BusTopology::UnifiedMemory);
    let delta_pct = if uma_mean_ns > 0.0 {
        ((pcie_mean_ns - uma_mean_ns) / uma_mean_ns) * 100.0
    } else {
        0.0
    };
    PerfPacingStats {
        pcie_admitted,
        uma_admitted,
        pcie_mean_ns,
        uma_mean_ns,
        pcie_vs_uma_delta_pct: delta_pct,
    }
}

struct PerfArmSpec<'a> {
    arm_name: &'a str,
    family: &'a str,
    payload_kind: ExactStatePayloadKind,
    codec_label: &'a str,
    entry_bytes: usize,
    iters: usize,
    restore_shape: CacheRestoreShape,
    use_mla_tq: bool,
    use_coalesce: bool,
    use_remask_invalidate: bool,
}

fn make_perf_payload(
    spec: &PerfArmSpec<'_>,
    rng: &mut SplitMix64,
    mla_raw: &[u8],
) -> ExactStatePayload {
    if spec.use_mla_tq {
        return ExactStatePayload::kv_recurrent(mla_raw.to_vec(), Vec::new());
    }
    match spec.payload_kind {
        ExactStatePayloadKind::FullState => {
            ExactStatePayload::full_state(deterministic_bytes(rng.next_u64(), spec.entry_bytes))
        }
        ExactStatePayloadKind::RecurrentOnly => {
            ExactStatePayload::recurrent_only(deterministic_bytes(rng.next_u64(), spec.entry_bytes))
        }
        ExactStatePayloadKind::KvRecurrent => ExactStatePayload::kv_recurrent(
            deterministic_bytes(rng.next_u64(), (spec.entry_bytes * 3) / 4),
            deterministic_bytes(rng.next_u64(), (spec.entry_bytes / 4).max(256)),
        ),
    }
}

fn restore_perf_l3(
    spec: &PerfArmSpec<'_>,
    tier: &L3Tier,
    inflight: &Arc<skippy_cache::InflightFillTable>,
    loc: &skippy_cache::L3Location,
    mla_raw_len: usize,
) -> Option<u64> {
    let claim = format!("perf-{}-{}", spec.family, loc.manifest_key);
    let restored = if spec.use_coalesce {
        let FillAcquireOutcome::Claimed(leader) = inflight.acquire_or_subscribe(&claim) else {
            return None;
        };
        let ready = Arc::new(Barrier::new(2));
        thread::scope(|scope| {
            let tbl = Arc::clone(inflight);
            let b = Arc::clone(&ready);
            let k = claim.clone();
            let h = scope.spawn(move || {
                if let FillAcquireOutcome::InFlight(w) = tbl.acquire_or_subscribe(&k) {
                    b.wait();
                    let _ = w.wait_until(Some(Instant::now() + Duration::from_secs(5)), None);
                }
            });
            ready.wait();
            let res = tier
                .load_bounded_for_restore(loc, 4 * MIB)
                .ok()
                .map(|(fill, _)| fill.payload_bytes);
            leader.complete();
            let _ = h.join();
            res
        })
    } else {
        tier.load_bounded_for_restore(loc, 4 * MIB)
            .ok()
            .map(|(fill, _)| {
                if spec.use_mla_tq
                    && fill.kv_archive == Some(KvArchiveCodec::TurboQuant)
                    && let Ok(Some(kv)) = fill.payload.kv_bytes()
                {
                    let _ = validate_turboquant_archive(&kv, mla_raw_len);
                }
                fill.payload_bytes
            })
    };
    if spec.use_remask_invalidate {
        let _ = tier.invalidate_manifest(&loc.manifest_key);
    }
    restored
}

fn bench_family_arm(clock: &MonotonicClock, seed: u64, spec: &PerfArmSpec<'_>) -> ArmReport {
    let (_tmp, manager) = open_l3_manager(spec.arm_name, (spec.entry_bytes.max(4096) * 24) as u64);
    let model_id = format!("perf-{}", spec.family);
    let state_id = format!("state-{}", spec.family);
    let tier = manager.tier_for_model(model_id.clone(), state_id.clone(), 4096);
    let l2 = L2Tier::new((spec.entry_bytes.max(4096) * 6) as u64);
    let mut l1: UnifiedRadixCache<ExactStatePayload, ExactStatePayload> = UnifiedRadixCache::new();
    let inflight = manager.inflight_fills();
    let mut rng = SplitMix64::new(seed);
    let ns = format!("ns-perf-{}", spec.family);

    let (mla_layout, mla_raw) = if spec.use_mla_tq {
        build_kv_page(
            seed ^ 0xA1A,
            &[ComponentSpec {
                token_count: 32,
                layer_count: 2,
                k_type: ValueType::F16,
                v_type: ValueType::F32,
                k_channels: 64,
                v_channels: 0,
                k_idx_row_bytes: 0,
            }],
        )
    } else {
        (
            PageLayout {
                payload_bytes: 0,
                components: Vec::new(),
            },
            Vec::new(),
        )
    };

    let mut ring = SampleRing::new(nz(spec.iters.max(1)));
    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    let mut hits = 0u64;
    let mut misses = 0u64;
    let mut evictions = 0u64;
    let mut bytes_restored = 0u64;

    for step in 0..spec.iters {
        let t0 = clock.now();
        let slot = step % 10;
        let mut tokens: Vec<i32> = (0..32).map(|i| (slot as i32) * 100 + i).collect();
        if spec.use_remask_invalidate {
            tokens[16] = if step % 2 == 0 {
                DIFFUSION_MASK_TOKEN
            } else {
                50_000 + (step as i32)
            };
        }
        let l2_key = l2_cache_key(&model_id, &state_id, &ns, &tokens);
        let hit_in_l1 = match spec.payload_kind {
            ExactStatePayloadKind::FullState => l1.lookup_resident(&ns, &tokens).is_some(),
            _ => l1.lookup_recurrent(&ns, &tokens).is_some(),
        };
        if hit_in_l1 {
            hits += 1;
            bytes_restored += spec.entry_bytes as u64;
        } else if let Some(l2_hit) = l2.get(&l2_key) {
            hits += 1;
            bytes_restored += l2_hit.to_payload().byte_len();
        } else if let Ok(Some(loc)) = tier.locate_longest_at_least(&ns, &tokens, 8, 1) {
            if let Some(n) = restore_perf_l3(spec, &tier, &inflight, &loc, mla_raw.len()) {
                hits += 1;
                bytes_restored += n;
            }
        } else {
            misses += 1;
            let payload = make_perf_payload(spec, &mut rng, &mla_raw);
            let canonical = payload_bytes_vec(&payload);
            let max_l1 = if spec.family == "hybrid_ssm" { 8 } else { 6 };
            if l1.stats().resident_entries + l1.stats().recurrent_entries >= max_l1
                && (l1.evict_lru_resident().is_some() || l1.evict_lru_recurrent().is_some())
            {
                evictions += 1;
            }
            match spec.payload_kind {
                ExactStatePayloadKind::FullState => {
                    let _ = l1.insert_resident(&ns, &tokens, payload.byte_len(), payload.clone());
                }
                _ => {
                    let _ = l1.insert_recurrent(&ns, &tokens, payload.byte_len(), payload.clone());
                }
            }
            if let Ok(ev) = l2.admit_payload(
                l2_key,
                tokens.len() as u64,
                &segment_digest(&canonical),
                &payload,
                None,
                L2Origin::Direct,
            ) {
                evictions += ev.len() as u64;
            }
            if spec.use_mla_tq {
                let tq = encode_turboquant_page(&mla_layout, &mla_raw).expect("encode perf MLA");
                let _ = tier.spill_kv_archive_with_cost(
                    &ns,
                    &tokens,
                    &payload,
                    "{\"mla\":true}".into(),
                    KvArchivePayload {
                        codec: KvArchiveCodec::TurboQuant,
                        archive: tq.bytes.clone(),
                        decoded_len: mla_raw.len() as u64,
                        calibration_digest: segment_digest(&tq.bytes),
                    },
                    None,
                );
            } else {
                let _ = tier.spill(&ns, &tokens, &payload, None, None);
            }
        }
        ring.record(clock.delta_ns(t0, clock.now()));
    }
    let wall_ns = clock.delta_ns(wall_start, clock.now());
    let wall_secs = (wall_ns.max(1) as f64) / 1_000_000_000.0;
    let effective_restore_mb_s = (bytes_restored as f64) / (MIB as f64) / wall_secs;
    let total_lookups = hits + misses;
    let hit_rate_pct = if total_lookups > 0 {
        (hits as f64) * 100.0 / (total_lookups as f64)
    } else {
        0.0
    };
    let pacing =
        measure_family_step_plan_pacing(clock, spec.restore_shape, 4096, spec.iters.clamp(4, 32));

    ArmReport {
        arm: spec.arm_name.to_string(),
        working_set_bytes: spec.entry_bytes * 10,
        latency: ring.summarize(wall_ns, spec.iters as u64),
        counters: counters.finish(bytes_restored.max(spec.iters as u64), wall_ns),
        detail: json!({
            "family": spec.family,
            "payload_kind": spec.payload_kind.as_str(),
            "codec": spec.codec_label,
            "working_bytes_per_entry": spec.entry_bytes,
            "hits": hits,
            "misses": misses,
            "evictions": evictions,
            "hit_rate_pct": hit_rate_pct,
            "bytes_restored": bytes_restored,
            "effective_restore_mb_s": effective_restore_mb_s,
            "step_plan_pcie_admitted": pacing.pcie_admitted,
            "step_plan_uma_admitted": pacing.uma_admitted,
            "step_plan_pcie_mean_ns": pacing.pcie_mean_ns,
            "step_plan_uma_mean_ns": pacing.uma_mean_ns,
            "step_plan_pcie_vs_uma_delta_pct": pacing.pcie_vs_uma_delta_pct,
        }),
    }
}

pub(crate) fn run_model_families_perf_bench(scale: &ModelFamilyFuzzScale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();
    let seed = resolve_seed();
    let base = scale.payload_bytes;

    let arms = vec![
        bench_family_arm(
            &clock,
            seed ^ 0x1,
            &PerfArmSpec {
                arm_name: "dense_causal_multi_turn",
                family: "dense_causal",
                payload_kind: ExactStatePayloadKind::FullState,
                codec_label: "native-kv",
                entry_bytes: base,
                iters: scale.perf_iters,
                restore_shape: CacheRestoreShape::uniform(12 * MIB, 0),
                use_mla_tq: false,
                use_coalesce: false,
                use_remask_invalidate: false,
            },
        ),
        bench_family_arm(
            &clock,
            seed ^ 0x2,
            &PerfArmSpec {
                arm_name: "hybrid_ssm_8cell_turnover",
                family: "hybrid_ssm",
                payload_kind: ExactStatePayloadKind::KvRecurrent,
                codec_label: "kv+recurrent",
                entry_bytes: (base * 5) / 4,
                iters: scale.perf_iters,
                restore_shape: CacheRestoreShape::uniform(10 * MIB, 0),
                use_mla_tq: false,
                use_coalesce: false,
                use_remask_invalidate: false,
            },
        ),
        bench_family_arm(
            &clock,
            seed ^ 0x3,
            &PerfArmSpec {
                arm_name: "pure_recurrent_o1_state",
                family: "pure_recurrent",
                payload_kind: ExactStatePayloadKind::RecurrentOnly,
                codec_label: "ssm-o1",
                entry_bytes: (base / 4).max(1024),
                iters: scale.perf_iters,
                restore_shape: CacheRestoreShape::uniform(2 * MIB, 0),
                use_mla_tq: false,
                use_coalesce: false,
                use_remask_invalidate: false,
            },
        ),
        bench_family_arm(
            &clock,
            seed ^ 0x4,
            &PerfArmSpec {
                arm_name: "mla_konly_deep_context",
                family: "mla",
                payload_kind: ExactStatePayloadKind::KvRecurrent,
                codec_label: "turboquant-konly",
                entry_bytes: 8192,
                iters: scale.perf_iters,
                restore_shape: CacheRestoreShape::archived(16 * MIB, 4 * MIB, 0),
                use_mla_tq: true,
                use_coalesce: false,
                use_remask_invalidate: false,
            },
        ),
        bench_family_arm(
            &clock,
            seed ^ 0x5,
            &PerfArmSpec {
                arm_name: "swa_iswa_interleaved_window",
                family: "swa_iswa",
                payload_kind: ExactStatePayloadKind::FullState,
                codec_label: "iswa-5to1",
                entry_bytes: (base * 3) / 4,
                iters: scale.perf_iters,
                restore_shape: CacheRestoreShape::uniform(8 * MIB, 0),
                use_mla_tq: false,
                use_coalesce: false,
                use_remask_invalidate: false,
            },
        ),
        bench_family_arm(
            &clock,
            seed ^ 0x6,
            &PerfArmSpec {
                arm_name: "speculative_dflash_coalesce",
                family: "speculative",
                payload_kind: ExactStatePayloadKind::FullState,
                codec_label: "draft+target",
                entry_bytes: base / 2,
                iters: scale.perf_iters,
                restore_shape: CacheRestoreShape::uniform(6 * MIB, 0),
                use_mla_tq: false,
                use_coalesce: true,
                use_remask_invalidate: false,
            },
        ),
        bench_family_arm(
            &clock,
            seed ^ 0x7,
            &PerfArmSpec {
                arm_name: "vlm_shared_image_fanout",
                family: "vlm_multimodal",
                payload_kind: ExactStatePayloadKind::FullState,
                codec_label: "vlm-mrope",
                entry_bytes: base * 2,
                iters: scale.perf_iters,
                restore_shape: CacheRestoreShape::uniform(18 * MIB, 0),
                use_mla_tq: false,
                use_coalesce: false,
                use_remask_invalidate: false,
            },
        ),
        bench_family_arm(
            &clock,
            seed ^ 0x8,
            &PerfArmSpec {
                arm_name: "diffusion_block_canvas_churn",
                family: "diffusion",
                payload_kind: ExactStatePayloadKind::FullState,
                codec_label: "block-remask",
                entry_bytes: base,
                iters: scale.perf_iters,
                restore_shape: CacheRestoreShape::uniform(12 * MIB, 0),
                use_mla_tq: false,
                use_coalesce: false,
                use_remask_invalidate: true,
            },
        ),
    ];

    let deltas: Vec<DeltaSummary> = arms[1..]
        .iter()
        .map(|cand| DeltaSummary::compare(&arms[0], cand))
        .collect();
    let thresholds = ThresholdSpec {
        max_p99_p50_ratio: None,
        max_p99_inflation_pct: None,
        min_throughput_delta_pct: None,
        strict_enforcement: false,
    }
    .with_env_overrides();
    let report = BenchmarkReport {
        schema: 1,
        test: "model_families_perf".to_string(),
        mode: scale.mode.to_string(),
        topology,
        arms,
        deltas,
        thresholds,
        violations: Vec::new(),
        passed: true,
    };
    report.emit();
    report
}
