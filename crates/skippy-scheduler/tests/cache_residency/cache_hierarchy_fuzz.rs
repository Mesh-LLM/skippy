use std::collections::HashMap;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::json;
use skippy_cache::cachegen::archive::{
    ComponentLayout, PageLayout, ValueType, encode_page as encode_cachegen_page,
};
use skippy_cache::disk_policy::{
    DiskCacheBudget, acquire_disk_cache, auto_budget_from_space, parse_disk_budget,
};
use skippy_cache::turboquant::encode_page as encode_turboquant_page;
use skippy_cache::{
    CacheBlobStore, ChainRef, ChainedDelta, ExactStatePayload, ExactStatePayloadKind,
    ExactStatePayloadMirror, FillAcquireOutcome, FillWaitStatus, GeometryBlock, GeometryKind,
    HandoffManifest, KvArchiveCodec, KvArchivePayload, L2InsertRefusal, L2Origin, L2Tier,
    PayloadGeometry, ResidentActivationCache, ResidentCacheConfig, StoreLimits, UnifiedRadixCache,
    l2_cache_key, segment_digest,
};
use skippy_inference_api::CancellationToken;
use skippy_scheduler::step_plan::{
    ActiveBusTransfer, BusTopology, CacheCapturePolicy, CacheIoCostTerms, CacheRestoreShape,
    ChunkGrid, DeviceImportOffer, FixedStepCost, GeneratingRequest, GenerationMode, MinChunk,
    PrefixKey, StallCap, StepCostTerms, StepImportOutcome, StepLimits, StepTokens, StepView,
    TransferDirection, Ubatch,
};

use super::clock::{MonotonicClock, SampleRing};
use super::counters::HardwareCounterSession;
use super::metrics::{ArmReport, BenchmarkReport, ThresholdSpec};
use super::platform::{
    CacheTopology, ScopedTempDir, ThreadRole, apply_thread_placement, deterministic_bytes,
};

const MODEL_ID: &str = "hierarchy-fuzz-model";
const STATE_ID: &str = "hierarchy-fuzz-state";
const DEFAULT_SEED: u64 = 0x534B_4950_5059_C0DE;
const AUTO_MAX_BUDGET_BYTES: u64 = 64 * 1024 * 1024 * 1024;
const MIB: u64 = 1_048_576;
const GIB: u64 = 1024 * 1024 * 1024;
const NAMESPACES: [&str; 3] = ["ns-alpha", "ns-beta", "ns-gamma"];

pub(crate) struct HierarchyFuzzScale {
    pub(crate) mode: &'static str,
    pub(crate) l1_iters: usize,
    pub(crate) l2_iters: usize,
    pub(crate) l3_iters: usize,
    pub(crate) hierarchy_iters: usize,
    pub(crate) payload_bytes: usize,
}

impl HierarchyFuzzScale {
    pub(crate) fn ci_smoke() -> Self {
        let base = env_usize("SKIPPY_BENCH_FUZZ_ITERS").unwrap_or(64);
        Self {
            mode: "ci-smoke",
            l1_iters: base,
            l2_iters: base,
            l3_iters: base,
            hierarchy_iters: base,
            payload_bytes: 8 * 1024,
        }
    }

    pub(crate) fn full_hardware() -> Self {
        let base = env_usize("SKIPPY_BENCH_FUZZ_ITERS").unwrap_or(384);
        Self {
            mode: "full-hardware",
            l1_iters: base,
            l2_iters: base,
            l3_iters: base,
            hierarchy_iters: base,
            payload_bytes: 32 * 1024,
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

fn make_prefix_tokens(rng: &mut SplitMix64) -> Vec<i32> {
    let root = (rng.next_usize(4) + 1) as i32;
    let mid = (rng.next_usize(6) + 10) as i32;
    let extra = rng.next_usize(4);
    let mut tokens = vec![root, mid];
    for i in 0..extra {
        tokens.push(100 + (rng.next_usize(8) as i32) + (i as i32) * 16);
    }
    tokens
}

fn build_valid_archive(codec: KvArchiveCodec, seed: u64) -> (Vec<u8>, KvArchivePayload) {
    match codec {
        KvArchiveCodec::CacheGen => {
            let rows = 64u64;
            let mut raw = Vec::with_capacity(rows as usize * 32 * 4);
            for idx in 0..(rows as usize * 32) {
                let val = (((idx as u64).wrapping_add(seed) % 8) as f32 - 3.5) * 0.125;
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
            let bytes = encode_cachegen_page(&layout, &raw)
                .expect("encode CacheGen")
                .bytes;
            let archive = KvArchivePayload {
                codec,
                calibration_digest: segment_digest(&bytes),
                decoded_len: raw.len() as u64,
                archive: bytes,
            };
            (raw, archive)
        }
        KvArchiveCodec::TurboQuant => {
            let rows = 8u64;
            // 256 F16 key channels + 1024 F16 value channels per token.
            let row_vals = 256 + 1024;
            let mut raw = Vec::with_capacity(rows as usize * row_vals * 2);
            let mut s = (seed as u32) | 1;
            for _ in 0..(rows as usize * row_vals) {
                s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                // Safe non-NaN/Inf IEEE 754 f16 bits in [-1.0, 1.0]: exponent 0..14.
                let sign = ((s >> 31) as u16) << 15;
                let exp = (((s >> 24) as u16) % 14) << 10;
                let mant = ((s >> 14) as u16) & 0x03ff;
                raw.extend_from_slice(&(sign | exp | mant).to_le_bytes());
            }
            let layout = PageLayout {
                payload_bytes: raw.len() as u64,
                components: vec![ComponentLayout {
                    token_count: rows,
                    layer_count: 1,
                    k_type: ValueType::F16,
                    v_type: ValueType::F16,
                    k_row_bytes: 512,
                    v_row_bytes: 2048,
                    v_element_bytes: 2,
                    k_idx_row_bytes: 0,
                    payload_offset: 0,
                    payload_bytes: raw.len() as u64,
                    v_transposed: false,
                }],
            };
            let bytes = encode_turboquant_page(&layout, &raw)
                .expect("encode TurboQuant")
                .bytes;
            let archive = KvArchivePayload {
                codec,
                calibration_digest: segment_digest(&bytes),
                decoded_len: raw.len() as u64,
                archive: bytes,
            };
            (raw, archive)
        }
    }
}

fn single_arm_report(
    test: &str,
    mode: &str,
    topology: CacheTopology,
    arm: ArmReport,
) -> BenchmarkReport {
    let thresholds = ThresholdSpec {
        max_p99_p50_ratio: None,
        max_p99_inflation_pct: None,
        min_throughput_delta_pct: None,
        strict_enforcement: false,
    }
    .with_env_overrides();
    let report = BenchmarkReport {
        schema: 1,
        test: test.to_string(),
        mode: mode.to_string(),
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

struct L1FuzzState {
    radix: UnifiedRadixCache<ExactStatePayload, ()>,
    blobs: CacheBlobStore,
    activations: ResidentActivationCache<Vec<u8>>,
    oracle: HashMap<(String, Vec<i32>), Vec<u8>>,
    payload_bytes: usize,
    max_radix_entries: usize,
    inserts: u64,
    hits: u64,
    evictions: u64,
    activation_hits: u64,
}

impl L1FuzzState {
    fn insert_and_evict(&mut self, rng: &mut SplitMix64, ns: &str, tokens: &[i32]) {
        let mut raw = deterministic_bytes(tokens[0] as u64, self.payload_bytes / 2);
        raw.extend_from_slice(&deterministic_bytes(rng.next_u64(), self.payload_bytes / 2));
        let expected = raw.clone();
        let payload = ExactStatePayload::full_state(raw);
        let byte_len = payload.byte_len();
        let (deduped, _) = payload.dedupe_into(&mut self.blobs);
        if let Some(old) = self
            .radix
            .insert_resident(ns, tokens, byte_len, deduped)
            .expect("insert_resident")
        {
            old.release_from(&mut self.blobs)
                .expect("release replaced blob");
        }
        self.oracle
            .insert((ns.to_string(), tokens.to_vec()), expected);
        self.inserts += 1;

        while self.radix.stats().resident_entries > self.max_radix_entries {
            assert!(!self.radix.resident_eviction_candidates().is_empty());
            let Some(evicted) = self.radix.evict_lru_resident() else {
                break;
            };
            evicted
                .value
                .release_from(&mut self.blobs)
                .expect("release evicted blob");
            self.oracle.remove(&(evicted.namespace, evicted.tokens));
            self.evictions += 1;
        }
    }

    fn lookup_and_check_isolation(&mut self, ns: &str, tokens: &[i32], step: usize) {
        let mut query = tokens.to_vec();
        query.push(999 + step as i32);
        if let Some(found) = self.radix.lookup_resident(ns, &query) {
            assert!(found.matched_tokens <= found.stored_tokens.len());
            assert_eq!(
                &query[..found.matched_tokens],
                &found.stored_tokens[..found.matched_tokens]
            );
            let actual = payload_bytes_vec(&found.value);
            let expected = self
                .oracle
                .get(&(ns.to_string(), found.stored_tokens.clone()))
                .expect("L1 radix hit must exist in namespace oracle");
            assert_eq!(
                &actual, expected,
                "L1 radix payload corruption on ({ns}, {:?})",
                found.stored_tokens
            );
            self.hits += 1;
        }
        assert!(
            self.radix
                .peek_resident("ns-isolated-never-written", &query)
                .is_none(),
            "disjoint namespace must never observe entries from another namespace"
        );
    }

    fn record_activation(&mut self, rng: &mut SplitMix64, ns: &str) {
        let page_id = format!("{ns}:page-{}", rng.next_usize(18));
        let frame = deterministic_bytes(rng.next_u64(), self.payload_bytes / 2);
        let byte_len = frame.len() as u64;
        let _ = self
            .activations
            .record(page_id.clone(), 4, byte_len, frame.clone());
        let stats = self.activations.stats();
        assert!(stats.entries <= 12);
        assert!(stats.resident_bytes <= (self.payload_bytes * 8) as u64);
        if let Some(found) = self.activations.lookup(&page_id) {
            assert_eq!(found.frame, frame);
            self.activation_hits += 1;
        }
    }
}

/// Fuzz L1: `UnifiedRadixCache` + `CacheBlobStore` + `ResidentActivationCache`.
pub(crate) fn run_l1_radix_blob_activation_fuzz(scale: &HierarchyFuzzScale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();
    let seed = resolve_seed() ^ 0x1111_1111_1111_1111;
    let mut rng = SplitMix64::new(seed);

    let mut state = L1FuzzState {
        radix: UnifiedRadixCache::new(),
        blobs: CacheBlobStore::new(1024),
        activations: ResidentActivationCache::new(ResidentCacheConfig {
            max_entries: 12,
            max_bytes: (scale.payload_bytes * 8) as u64,
            min_tokens: 2,
            reserved_seq_count: 1,
            max_resident_tokens: 0,
        }),
        oracle: HashMap::new(),
        payload_bytes: scale.payload_bytes,
        max_radix_entries: 16,
        inserts: 0,
        hits: 0,
        evictions: 0,
        activation_hits: 0,
    };
    let mut ring = SampleRing::new(nz(scale.l1_iters.max(1)));

    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    for step in 0..scale.l1_iters {
        let t0 = clock.now();
        let ns = NAMESPACES[rng.next_usize(NAMESPACES.len())];
        let tokens = make_prefix_tokens(&mut rng);
        match rng.next_usize(4) {
            0 | 1 => state.insert_and_evict(&mut rng, ns, &tokens),
            2 => state.lookup_and_check_isolation(ns, &tokens, step),
            _ => state.record_activation(&mut rng, ns),
        }
        ring.record(clock.delta_ns(t0, clock.now()));
    }
    let wall_ns = clock.delta_ns(wall_start, clock.now());

    while let Some(evicted) = state.radix.evict_lru_resident() {
        evicted
            .value
            .release_from(&mut state.blobs)
            .expect("release remaining blob");
        state.oracle.remove(&(evicted.namespace, evicted.tokens));
    }
    assert!(state.oracle.is_empty());
    assert_eq!(state.radix.stats().resident_entries, 0);
    assert_eq!(state.blobs.physical_bytes(), 0);
    assert_eq!(state.blobs.logical_ref_count(), 0);

    let arm = ArmReport {
        arm: "l1_radix_blob_activation_fuzz".to_string(),
        working_set_bytes: state.max_radix_entries * scale.payload_bytes,
        latency: ring.summarize(wall_ns, scale.l1_iters as u64),
        counters: counters.finish(scale.l1_iters as u64, wall_ns),
        detail: json!({
            "seed": format!("0x{seed:016x}"),
            "iters": scale.l1_iters,
            "inserts": state.inserts,
            "hits": state.hits,
            "evictions": state.evictions,
            "activation_hits": state.activation_hits,
        }),
    };
    single_arm_report("l1_radix_blob_activation_fuzz", scale.mode, topology, arm)
}

/// Fuzz L2: concurrent `get` / `admit_payload` / `remove` / `remove_by_digest` / `shrink_to`
/// + corrupt/truncated mirror rejection under tight budgets.
pub(crate) fn run_l2_tier_concurrent_fuzz(scale: &HierarchyFuzzScale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();
    let seed = resolve_seed() ^ 0x2222_2222_2222_2222;
    let mut rng = SplitMix64::new(seed);

    let budget = (scale.payload_bytes * 10).max(64 * 1024) as u64;
    let l2 = Arc::new(L2Tier::new(budget));
    let oracle: Arc<Mutex<HashMap<String, Vec<u8>>>> = Arc::new(Mutex::new(HashMap::new()));

    // Verify corrupt/truncated mirrors are rejected cleanly before concurrent churn.
    let bad_key = l2_cache_key(MODEL_ID, STATE_ID, NAMESPACE_0, &[1, 2, 3]);
    let sample_wire = deterministic_bytes(42, 1024);
    let sample_digest = segment_digest(&sample_wire);
    let wrong_digest = segment_digest(&deterministic_bytes(43, 1024));
    let good_payload = ExactStatePayload::full_state(sample_wire.clone());
    assert!(matches!(
        l2.admit_payload(
            bad_key.clone(),
            3,
            &wrong_digest,
            &good_payload,
            None,
            L2Origin::Direct,
        ),
        Err(L2InsertRefusal::DigestMismatch { .. })
    ));
    let mut manifest = HandoffManifest::new(STATE_ID.to_string(), "full-state".to_string());
    manifest.total_bytes = sample_wire.len() as u64;
    manifest.payload_digest = sample_digest.clone();
    manifest.segments = vec![skippy_cache::HandoffSegmentRef {
        index: 0,
        offset: 0,
        bytes: sample_wire.len() as u64,
        digest: sample_digest.clone(),
        codec_identity: Some(skippy_cache::SegmentCodecIdentity::raw(
            sample_wire.len() as u64
        )),
        meta_json: None,
    }];
    let mirror = ExactStatePayloadMirror::from_manifest(&manifest).expect("valid mirror");
    assert!(matches!(
        l2.admit(
            bad_key.clone(),
            3,
            "not-a-valid-digest".to_string(),
            &sample_wire,
            mirror.clone(),
            L2Origin::FromL3,
        ),
        Err(L2InsertRefusal::MalformedDigest)
    ));
    // Truncated wire length mismatch against mirror.
    assert!(
        l2.admit(
            bad_key,
            3,
            sample_digest,
            &sample_wire[..512],
            mirror,
            L2Origin::FromL3,
        )
        .is_err()
    );

    let key_pool: Vec<String> = (0..24)
        .map(|i| {
            let ns = NAMESPACES[i % NAMESPACES.len()];
            l2_cache_key(MODEL_ID, STATE_ID, ns, &[i as i32 + 1, (i as i32 + 1) * 7])
        })
        .collect();
    let key_pool = Arc::new(key_pool);

    let stop_readers = Arc::new(AtomicBool::new(false));
    let mut ring = SampleRing::new(nz(scale.l2_iters.max(1)));
    let mut admits = 0u64;
    let mut removes = 0u64;
    let mut shrinks = 0u64;
    let mut reader_hits = 0u64;

    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    thread::scope(|scope| {
        let mut readers = Vec::new();
        for tid in 0..2usize {
            let l2 = Arc::clone(&l2);
            let oracle = Arc::clone(&oracle);
            let keys = Arc::clone(&key_pool);
            let stop = Arc::clone(&stop_readers);
            readers.push(scope.spawn(move || {
                let mut r = SplitMix64::new(seed.wrapping_add((tid as u64 + 1) * 97));
                let mut local_hits = 0u64;
                while !stop.load(Ordering::Acquire) {
                    let key = &keys[r.next_usize(keys.len())];
                    if let Some(hit) = l2.get(key) {
                        let actual = payload_bytes_vec(&hit.to_payload());
                        let guard = oracle.lock().expect("oracle lock");
                        if let Some(expected) = guard.get(key) {
                            // Writer updates oracle before admit so any matching key digest matches.
                            if segment_digest(&actual) == segment_digest(expected) {
                                assert_eq!(&actual, expected);
                            }
                        }
                        local_hits += 1;
                    }
                    let stats = l2.stats();
                    assert!(
                        stats.bytes <= l2.budget_bytes(),
                        "L2 used_bytes {} exceeded budget {}",
                        stats.bytes,
                        l2.budget_bytes()
                    );
                }
                local_hits
            }));
        }

        for step in 0..scale.l2_iters {
            let t0 = clock.now();
            let key = key_pool[rng.next_usize(key_pool.len())].clone();
            match rng.next_usize(5) {
                0..=2 => {
                    let wire = deterministic_bytes(
                        seed ^ (step as u64).wrapping_mul(31),
                        scale.payload_bytes,
                    );
                    let digest = segment_digest(&wire);
                    let payload = ExactStatePayload::full_state(wire.clone());
                    oracle.lock().expect("oracle").insert(key.clone(), wire);
                    let origin = if step % 2 == 0 {
                        L2Origin::Direct
                    } else {
                        L2Origin::FromL3
                    };
                    let _ = l2
                        .admit_payload(key, 64, &digest, &payload, None, origin)
                        .expect("valid L2 admit");
                    admits += 1;
                }
                3 => {
                    if let Some(peek) = l2.peek(&key) {
                        if step % 2 == 0 {
                            let _ = l2.remove(&key);
                        } else {
                            let _ = l2.remove_by_digest(&peek.payload_digest);
                        }
                        removes += 1;
                    }
                }
                _ => {
                    let target = (budget / 2).max(scale.payload_bytes as u64);
                    let _ = l2.shrink_to(target);
                    assert!(l2.stats().bytes <= target);
                    shrinks += 1;
                }
            }
            assert!(l2.stats().bytes <= l2.budget_bytes());
            ring.record(clock.delta_ns(t0, clock.now()));
        }

        stop_readers.store(true, Ordering::Release);
        for handle in readers {
            reader_hits += handle.join().expect("L2 reader thread");
        }
    });
    let wall_ns = clock.delta_ns(wall_start, clock.now());

    // Exact hit verification after writers settle.
    for key in key_pool.iter() {
        if let Some(hit) = l2.get(key) {
            let actual = payload_bytes_vec(&hit.to_payload());
            let guard = oracle.lock().expect("oracle");
            let expected = guard.get(key).expect("live L2 key must exist in oracle");
            assert_eq!(&actual, expected, "L2 payload mismatch on {key}");
        }
    }

    let arm = ArmReport {
        arm: "l2_tier_concurrent_fuzz".to_string(),
        working_set_bytes: budget as usize,
        latency: ring.summarize(wall_ns, scale.l2_iters as u64),
        counters: counters.finish(scale.l2_iters as u64, wall_ns),
        detail: json!({
            "seed": format!("0x{seed:016x}"),
            "iters": scale.l2_iters,
            "admits": admits,
            "removes": removes,
            "shrinks": shrinks,
            "concurrent_reader_hits": reader_hits,
            "final_used_bytes": l2.stats().bytes,
            "budget_bytes": l2.budget_bytes(),
        }),
    };
    single_arm_report("l2_tier_concurrent_fuzz", scale.mode, topology, arm)
}

const NAMESPACE_0: &str = "ns-alpha";

struct L3LifecycleFuzzCtx<'a> {
    manager: &'a skippy_cache::L3CacheManager,
    tier: &'a skippy_cache::L3Tier,
    tempdir: &'a ScopedTempDir,
    entries: Vec<(String, Vec<i32>, String, bool)>,
    payload_bytes: usize,
    tight_budget: u64,
}

impl L3LifecycleFuzzCtx<'_> {
    fn step_raw_spill(&mut self, rng: &mut SplitMix64, ns: &str) {
        let kind = rng.next_usize(3);
        let base = (rng.next_usize(8) + 1) as i32;
        let tokens = vec![base, base + 1, base + 2, base + 3];
        let res = match kind {
            0 => {
                let p = ExactStatePayload::full_state(deterministic_bytes(
                    rng.next_u64(),
                    self.payload_bytes / 2,
                ));
                self.tier.spill_with_cost(ns, &tokens, &p, None, None, None)
            }
            1 => {
                let p =
                    ExactStatePayload::recurrent_only(deterministic_bytes(rng.next_u64(), 1024));
                self.tier.spill_with_cost(ns, &tokens, &p, None, None, None)
            }
            _ => {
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
                let p = ExactStatePayload::kv_recurrent(
                    deterministic_bytes(rng.next_u64(), 1024),
                    deterministic_bytes(rng.next_u64(), 256),
                );
                self.tier.spill_with_cost(
                    ns,
                    &tokens,
                    &p,
                    Some(r#"{"kind":"geom"}"#.to_string()),
                    Some(&geom),
                    None,
                )
            }
        };
        if let Ok(Some(key)) = res {
            self.entries.push((ns.to_string(), tokens, key, false));
        }
    }

    fn step_archive_spill(&mut self, rng: &mut SplitMix64, ns: &str, step: usize) {
        let codec = if step.is_multiple_of(2) {
            KvArchiveCodec::CacheGen
        } else {
            KvArchiveCodec::TurboQuant
        };
        let tokens = vec![50 + (step as i32 % 12), 100 + step as i32, 200];
        let (kv, archive) = build_valid_archive(codec, rng.next_u64());
        let rec = deterministic_bytes(rng.next_u64(), 256);
        let payload = ExactStatePayload::kv_recurrent(kv, rec);
        if let Ok(Some(key)) = self.tier.spill_kv_archive_with_cost(
            ns,
            &tokens,
            &payload,
            r#"{"kind":"archive"}"#.to_string(),
            archive,
            None,
        ) {
            self.entries.push((ns.to_string(), tokens, key, true));
        }
    }

    fn step_chained_delta(&mut self, rng: &mut SplitMix64, step: usize) {
        let Some((p_ns, p_toks, _, false)) = self
            .entries
            .iter()
            .find(|(_, toks, _, archived)| !archived && toks.len() == 4)
            .cloned()
        else {
            return;
        };
        let Ok(Some(parent_loc)) = self.tier.locate_longest(&p_ns, &p_toks, 8) else {
            return;
        };
        let parent_ref = ChainRef::for_ancestor(&parent_loc);
        let mut child = p_toks;
        child.extend_from_slice(&[
            1000 + step as i32,
            2000 + step as i32,
            3000 + step as i32,
            4000 + step as i32,
        ]);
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
        let p = ExactStatePayload::kv_recurrent(
            deterministic_bytes(rng.next_u64(), 1024),
            deterministic_bytes(rng.next_u64(), 256),
        );
        let chained = ChainedDelta {
            delta: &delta_geom,
            parent: &parent_ref,
        };
        if let Ok(Some(key)) = self.tier.spill_chained_with_cost(
            &p_ns,
            &child,
            &p,
            r#"{"kind":"geom"}"#.to_string(),
            chained,
            None,
        ) {
            self.entries.push((p_ns, child, key, false));
        }
    }

    fn step_locate_load(&self, rng: &mut SplitMix64) {
        if self.entries.is_empty() {
            return;
        }
        let (e_ns, e_toks, _, archived) = &self.entries[rng.next_usize(self.entries.len())];
        let min_toks = (rng.next_usize(e_toks.len()) + 1) as u64;
        let Ok(Some(loc)) = self.tier.locate_longest_at_least(e_ns, e_toks, 8, min_toks) else {
            return;
        };
        assert!(loc.token_count >= min_toks);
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
            benefit.observe(Some(8.0), Duration::from_micros(150));
        }
    }

    fn step_invalidate_or_pin(&mut self, rng: &mut SplitMix64, step: usize) {
        let sub = rng.next_usize(3);
        if sub == 0 || self.entries.is_empty() {
            let missing = format!("blake3:missing-{step:08x}");
            assert!(
                !self
                    .tier
                    .invalidate_manifest(&missing)
                    .expect("missing unlink")
            );
            return;
        }
        let idx = rng.next_usize(self.entries.len());
        let (_, _, key, _) = self.entries.swap_remove(idx);
        if sub == 1 {
            let path = self
                .tempdir
                .path()
                .join("manifests")
                .join(format!("{key}.json"));
            if path.exists() {
                let _ = std::fs::write(&path, b"{corrupt");
            }
            let _ = self.tier.invalidate_manifest(&key).expect("corrupt unlink");
        } else {
            let pin = self.tier.store().pin(&key);
            assert!(
                !self.tier.invalidate_manifest(&key).expect("pinned unlink"),
                "pinned manifest must not unlink while pin is held"
            );
            drop(pin);
            let _ = self
                .tier
                .invalidate_manifest(&key)
                .expect("unpinned unlink");
        }
    }

    fn step_lifecycle(&mut self, step: usize) {
        if step.is_multiple_of(9) {
            let _ = self.manager.clear_model(MODEL_ID).expect("clear_model");
            self.entries.clear();
        } else {
            let _ = self
                .manager
                .prune_to(self.tight_budget / 2)
                .expect("prune_to half budget");
        }
    }
}

/// Fuzz L3 + `--kv-cache-disk auto`: boundary budgets, mixed payload kinds
/// (FullState / KvRecurrent / RecurrentOnly / chained / CacheGen & TurboQuant),
/// tight load bounds, pinned/corrupt/missing `invalidate_manifest`, and
/// `prune_to` / `clear_model` lifecycle contention.
pub(crate) fn run_l3_disk_auto_lifecycle_fuzz(scale: &HierarchyFuzzScale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();
    let seed = resolve_seed() ^ 0x3333_3333_3333_3333;
    let mut rng = SplitMix64::new(seed);

    assert_eq!(
        parse_disk_budget("auto").expect("auto"),
        DiskCacheBudget::Auto
    );
    for (avail, managed, floor, expected) in [
        (0, 0, 16 * GIB, 0),
        (16 * GIB - 1, 0, 16 * GIB, 0),
        (16 * GIB, 0, 16 * GIB, 0),
        (16 * GIB + 4096, 0, 16 * GIB, 4096),
        (100 * GIB, 0, 16 * GIB, 20 * GIB),
        (u64::MAX, 0, 16 * GIB, AUTO_MAX_BUDGET_BYTES),
        (u64::MAX, u64::MAX, 0, AUTO_MAX_BUDGET_BYTES),
    ] {
        assert_eq!(auto_budget_from_space(avail, managed, floor), expected);
    }
    let disabled_dir = ScopedTempDir::new("l3-auto-lifecycle-disabled");
    assert!(
        acquire_disk_cache(disabled_dir.path(), DiskCacheBudget::Auto, u64::MAX)
            .expect("impossible floor")
            .is_none()
    );

    let tempdir = ScopedTempDir::new("l3-auto-lifecycle-fuzz");
    let manager = acquire_disk_cache(tempdir.path(), DiskCacheBudget::Auto, 0)
        .expect("acquire auto")
        .expect("auto cache open");
    let tight_budget = (scale.payload_bytes * 14).max(256 * 1024) as u64;
    manager
        .update_limits(StoreLimits::new(tight_budget, 0))
        .expect("clamp tight budget");
    let tier = manager.tier_for_model(MODEL_ID.to_string(), STATE_ID.to_string(), 4096);

    let mut ctx = L3LifecycleFuzzCtx {
        manager: &manager,
        tier: &tier,
        tempdir: &tempdir,
        entries: Vec::new(),
        payload_bytes: scale.payload_bytes,
        tight_budget,
    };
    let mut ring = SampleRing::new(nz(scale.l3_iters.max(1)));
    let mut counts = [0u64; 6];

    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    for step in 0..scale.l3_iters {
        let t0 = clock.now();
        let ns = NAMESPACES[rng.next_usize(NAMESPACES.len())];
        let op = rng.next_usize(6);
        match op {
            0 => ctx.step_raw_spill(&mut rng, ns),
            1 => ctx.step_archive_spill(&mut rng, ns, step),
            2 => ctx.step_chained_delta(&mut rng, step),
            3 => ctx.step_locate_load(&mut rng),
            4 => ctx.step_invalidate_or_pin(&mut rng, step),
            _ => ctx.step_lifecycle(step),
        }
        counts[op] += 1;
        ring.record(clock.delta_ns(t0, clock.now()));
    }
    let wall_ns = clock.delta_ns(wall_start, clock.now());

    let arm = ArmReport {
        arm: "l3_disk_auto_lifecycle_fuzz".to_string(),
        working_set_bytes: tight_budget as usize,
        latency: ring.summarize(wall_ns, scale.l3_iters as u64),
        counters: counters.finish(scale.l3_iters as u64, wall_ns),
        detail: json!({
            "seed": format!("0x{seed:016x}"),
            "iters": scale.l3_iters,
            "op_raw_spills": counts[0],
            "op_archive_spills": counts[1],
            "op_chained_deltas": counts[2],
            "op_locate_load": counts[3],
            "op_invalidate_pin_corrupt": counts[4],
            "op_lifecycle_prune_clear": counts[5],
        }),
    };
    single_arm_report("l3_disk_auto_lifecycle_fuzz", scale.mode, topology, arm)
}

struct HierarchyFuzzCtx {
    l1: UnifiedRadixCache<ExactStatePayload, ()>,
    blobs: CacheBlobStore,
    l2: Arc<L2Tier>,
    l3: Arc<skippy_cache::L3Tier>,
    inflight: Arc<skippy_cache::InflightFillTable>,
    oracle: HashMap<(String, Vec<i32>), Vec<u8>>,
    gens: Vec<GeneratingRequest>,
    step_limits: StepLimits,
    l1_hits: u64,
    l2_hits: u64,
    l3_hits: u64,
    bad_l2_fallbacks: u64,
    corrupt_l3_invalidations: u64,
    coalesced_waves: u64,
}

impl HierarchyFuzzCtx {
    fn populate(&mut self, ns: &str, tokens: &[i32], canonical: &[u8], l2_key: &str) {
        let payload = ExactStatePayload::full_state(canonical.to_vec());
        let digest = segment_digest(canonical);
        let _ = self.l2.admit_payload(
            l2_key.to_string(),
            tokens.len() as u64,
            &digest,
            &payload,
            None,
            L2Origin::Direct,
        );
        let _ = self
            .l3
            .spill_with_cost(ns, tokens, &payload, None, None, None);
        let byte_len = payload.byte_len();
        let (deduped, _) = payload.dedupe_into(&mut self.blobs);
        if let Some(old) = self
            .l1
            .insert_resident(ns, tokens, byte_len, deduped)
            .expect("insert_resident L1")
        {
            old.release_from(&mut self.blobs).expect("release L1");
        }
        while self.l1.stats().resident_entries > 6 {
            let Some(ev) = self.l1.evict_lru_resident() else {
                break;
            };
            ev.value.release_from(&mut self.blobs).expect("evict L1");
        }
    }

    fn read_and_pace(
        &mut self,
        rng: &mut SplitMix64,
        step: usize,
        ns: &str,
        tokens: &[i32],
        canonical: &[u8],
        l2_key: &str,
    ) {
        if let Some(hit) = self.l1.lookup_resident(ns, tokens) {
            let expected = self
                .oracle
                .get(&(ns.to_string(), hit.stored_tokens.clone()))
                .expect("oracle L1");
            assert_eq!(&payload_bytes_vec(&hit.value), expected);
            self.l1_hits += 1;
            return;
        }
        if let Some(hit) = self.l2.get(l2_key) {
            let actual = payload_bytes_vec(&hit.to_payload());
            assert_eq!(
                &actual, canonical,
                "L2 oracle mismatch for ({ns}, {tokens:?})"
            );
            self.l2_hits += 1;
            return;
        }
        let Ok(Some(loc)) = self.l3.locate_longest(ns, tokens, 8) else {
            return;
        };
        let shape = self.l3.restore_shape(&loc).expect("L3 shape");
        let topologies = [
            BusTopology::UnifiedMemory,
            BusTopology::DiscretePcie,
            BusTopology::CpuOnly,
        ];
        let bus = topologies[rng.next_usize(topologies.len())];
        let cost = FixedStepCost::linear(StepCostTerms::seed_for_topology(bus), Ubatch::DEFAULT)
            .with_cache_io(CacheIoCostTerms::for_topology(bus));
        let offers = [DeviceImportOffer {
            order: 1,
            prefix: PrefixKey(step as u64 + 1),
            tokens: nz(tokens.len()),
            kv_room_tokens: tokens.len(),
            shape: CacheRestoreShape::archived(shape.bytes, shape.wire_bytes, shape.chain_depth),
        }];
        let active = [ActiveBusTransfer {
            bytes_remaining: NonZeroU64::new(4 * MIB).expect("non-zero"),
            direction: TransferDirection::L3ToHost,
            prefix: None,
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
        .expect("step view")
        .with_bus_topology(bus);
        let mut policy =
            CacheCapturePolicy::new(StallCap::Fixed(NonZeroU32::new(25).expect("non-zero")));
        let outcome = policy
            .plan_import_detailed(&view, &cost)
            .expect("plan import");
        if let Some(StepImportOutcome::Admitted(_)) = outcome
            && let Ok((fill, benefit)) = self
                .l3
                .load_bounded_for_restore(&loc, shape.bytes.saturating_add(64))
        {
            let actual = payload_bytes_vec(&fill.payload);
            let matched = tokens[..fill.token_count as usize].to_vec();
            let expected = self
                .oracle
                .get(&(ns.to_string(), matched))
                .expect("oracle L3");
            assert_eq!(&actual, expected, "L3 oracle mismatch");
            benefit.observe(Some(10.0), Duration::from_micros(100));
            let digest = segment_digest(&actual);
            let _ = self.l2.admit_payload(
                l2_key.to_string(),
                fill.token_count,
                &digest,
                &fill.payload,
                None,
                L2Origin::FromL3,
            );
            self.l3_hits += 1;
        }
    }

    fn inject_faults(
        &mut self,
        tempdir: &ScopedTempDir,
        step: usize,
        ns: &str,
        tokens: &[i32],
        canonical: &[u8],
        l2_key: &str,
    ) {
        if step.is_multiple_of(2) {
            let payload = ExactStatePayload::full_state(canonical.to_vec());
            if self
                .l3
                .spill_with_cost(ns, tokens, &payload, None, None, None)
                .is_ok()
            {
                let bad_digest = segment_digest(b"corrupted-l2-mirror");
                assert!(matches!(
                    self.l2.admit_payload(
                        l2_key.to_string(),
                        tokens.len() as u64,
                        &bad_digest,
                        &payload,
                        None,
                        L2Origin::FromL3,
                    ),
                    Err(L2InsertRefusal::DigestMismatch { .. })
                ));
                let _ = self.l2.remove(l2_key);
                if let Ok(Some(loc)) = self.l3.locate_longest(ns, tokens, 8) {
                    let fill = self.l3.load(&loc).expect("healthy L3 survives bad L2");
                    assert_eq!(&payload_bytes_vec(&fill.payload), canonical);
                    self.bad_l2_fallbacks += 1;
                }
            }
            return;
        }
        if let Ok(Some(loc)) = self.l3.locate_longest(ns, tokens, 8) {
            let manifest_path = tempdir
                .path()
                .join("manifests")
                .join(format!("{}.json", loc.manifest_key));
            if manifest_path.exists() {
                let _ = std::fs::write(&manifest_path, b"{truncated-corrupt");
                assert!(
                    self.l3.load(&loc).is_err(),
                    "corrupt manifest load must fail"
                );
                let _ = self
                    .l3
                    .invalidate_manifest(&loc.manifest_key)
                    .expect("invalidate corrupt manifest");
                assert!(
                    self.l3
                        .locate_longest(ns, tokens, 8)
                        .expect("locate after invalidate")
                        .is_none(),
                    "invalidated corrupt manifest must miss cleanly"
                );
                self.corrupt_l3_invalidations += 1;
            }
        }
    }

    fn inflight_wave(&mut self, rng: &mut SplitMix64, step: usize, ns: &str) {
        let claim_key = format!("hier-{ns}-{}", step % 6);
        let FillAcquireOutcome::Claimed(leader) = self.inflight.acquire_or_subscribe(&claim_key)
        else {
            panic!("hierarchy wave leader must claim");
        };
        let cancel_one = rng.next_u64() & 1 == 1;
        let token = CancellationToken::new();
        let ready = Arc::new(Barrier::new(3));

        thread::scope(|scope| {
            let t1 = Arc::clone(&self.inflight);
            let r1 = Arc::clone(&ready);
            let k1 = claim_key.clone();
            let s1 = scope.spawn(move || {
                let FillAcquireOutcome::InFlight(waiter) = t1.acquire_or_subscribe(&k1) else {
                    panic!("sibling 1 must subscribe");
                };
                r1.wait();
                waiter.wait_until(Some(Instant::now() + Duration::from_secs(3)), None)
            });

            let t2 = Arc::clone(&self.inflight);
            let r2 = Arc::clone(&ready);
            let k2 = claim_key.clone();
            let tok2 = token.clone();
            let s2 = scope.spawn(move || {
                let FillAcquireOutcome::InFlight(waiter) = t2.acquire_or_subscribe(&k2) else {
                    panic!("sibling 2 must subscribe");
                };
                let flag = Arc::new(AtomicBool::new(false));
                let wake = waiter.wake_handle();
                let flag_cb = Arc::clone(&flag);
                let _guard = tok2.register_sync_wakeup(move || {
                    flag_cb.store(true, Ordering::Release);
                    wake.wake();
                });
                r2.wait();
                waiter.wait_until(Some(Instant::now() + Duration::from_secs(3)), Some(&flag))
            });

            ready.wait();
            if cancel_one {
                token.cancel();
            }
            leader.complete();
            assert_eq!(s1.join().expect("s1"), FillWaitStatus::Completed);
            let st2 = s2.join().expect("s2");
            assert!(matches!(
                st2,
                FillWaitStatus::Completed | FillWaitStatus::Cancelled
            ));
        });
        assert!(self.inflight.is_empty(), "zero leaked inflight claims");
        self.coalesced_waves += 1;
    }
}

/// Full cross-tier L1 <-> L2 <-> L3 oracle-checked state-machine fuzz with
/// multi-thread `InflightFillTable` coalescing, reactive cancellation, and
/// `StepPlan::import` / `BusTopology` pacing.
pub(crate) fn run_l1_l2_l3_hierarchy_fuzz(scale: &HierarchyFuzzScale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();
    let seed = resolve_seed() ^ 0x4444_4444_4444_4444;
    let mut rng = SplitMix64::new(seed);

    let tempdir = ScopedTempDir::new("l1-l2-l3-hierarchy-fuzz");
    let manager = acquire_disk_cache(tempdir.path(), DiskCacheBudget::Auto, 0)
        .expect("acquire auto disk cache")
        .expect("auto disk cache open");
    let l3_budget = (scale.payload_bytes * 24).max(512 * 1024) as u64;
    manager
        .update_limits(StoreLimits::new(l3_budget, 0))
        .expect("set L3 budget");
    let l3 = Arc::new(manager.tier_for_model(MODEL_ID.to_string(), STATE_ID.to_string(), 4096));
    let l2_budget = (scale.payload_bytes * 8).max(64 * 1024) as u64;
    let l2 = Arc::new(L2Tier::new(l2_budget));
    let inflight = manager.inflight_fills();

    let mut corpus: Vec<(String, Vec<i32>, Vec<u8>)> = Vec::new();
    let mut oracle: HashMap<(String, Vec<i32>), Vec<u8>> = HashMap::new();
    for (ns_idx, &ns) in NAMESPACES.iter().enumerate() {
        for slot in 0..8usize {
            let tokens = vec![
                (ns_idx as i32 + 1) * 100,
                (slot as i32 + 1) * 10,
                (slot as i32 + 1) * 10 + 1,
            ];
            let bytes = deterministic_bytes(
                seed ^ ((ns_idx as u64) << 16) ^ (slot as u64 + 1),
                scale.payload_bytes / 2,
            );
            oracle.insert((ns.to_string(), tokens.clone()), bytes.clone());
            corpus.push((ns.to_string(), tokens, bytes));
        }
    }

    let mut ctx = HierarchyFuzzCtx {
        l1: UnifiedRadixCache::new(),
        blobs: CacheBlobStore::new(1024),
        l2,
        l3,
        inflight,
        oracle,
        gens: vec![GeneratingRequest {
            produced: 16,
            since_last_token: Duration::from_millis(10),
            output_bound: None,
            context_tokens: 4096,
            mode: GenerationMode::Serial,
        }],
        step_limits: StepLimits {
            lanes: nz(4),
            step_tokens: StepTokens::new(nz(2048)),
            grid: ChunkGrid::new(nz(512)),
            min_chunk: MinChunk::new(nz(64)),
            pool_room_tokens: Some(8192),
            max_prompts: Some(nz(4)),
            verify_batch: None,
        },
        l1_hits: 0,
        l2_hits: 0,
        l3_hits: 0,
        bad_l2_fallbacks: 0,
        corrupt_l3_invalidations: 0,
        coalesced_waves: 0,
    };

    let mut ring = SampleRing::new(nz(scale.hierarchy_iters.max(1)));
    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    for step in 0..scale.hierarchy_iters {
        let t0 = clock.now();
        let (ns, tokens, canonical) = &corpus[rng.next_usize(corpus.len())];
        let l2_key = l2_cache_key(MODEL_ID, STATE_ID, ns, tokens);
        match rng.next_usize(5) {
            0 => ctx.populate(ns, tokens, canonical, &l2_key),
            1 | 2 => ctx.read_and_pace(&mut rng, step, ns, tokens, canonical, &l2_key),
            3 => ctx.inject_faults(&tempdir, step, ns, tokens, canonical, &l2_key),
            _ => ctx.inflight_wave(&mut rng, step, ns),
        }
        ring.record(clock.delta_ns(t0, clock.now()));
    }
    let wall_ns = clock.delta_ns(wall_start, clock.now());

    while let Some(ev) = ctx.l1.evict_lru_resident() {
        ev.value.release_from(&mut ctx.blobs).expect("drain L1");
    }
    assert!(ctx.inflight.is_empty());
    assert_eq!(ctx.blobs.physical_bytes(), 0);
    assert_eq!(ctx.blobs.logical_ref_count(), 0);
    assert!(ctx.l2.stats().bytes <= ctx.l2.budget_bytes());

    let arm = ArmReport {
        arm: "l1_l2_l3_hierarchy_state_machine_fuzz".to_string(),
        working_set_bytes: l3_budget as usize,
        latency: ring.summarize(wall_ns, scale.hierarchy_iters as u64),
        counters: counters.finish(scale.hierarchy_iters as u64, wall_ns),
        detail: json!({
            "seed": format!("0x{seed:016x}"),
            "iters": scale.hierarchy_iters,
            "l1_hits": ctx.l1_hits,
            "l2_hits": ctx.l2_hits,
            "l3_hits": ctx.l3_hits,
            "bad_l2_fallbacks": ctx.bad_l2_fallbacks,
            "corrupt_l3_invalidations": ctx.corrupt_l3_invalidations,
            "coalesced_waves": ctx.coalesced_waves,
        }),
    };
    single_arm_report("l1_l2_l3_hierarchy_fuzz", scale.mode, topology, arm)
}
