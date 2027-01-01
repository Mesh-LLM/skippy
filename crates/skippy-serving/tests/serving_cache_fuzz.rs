use std::io::Cursor;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

use skippy_cache::cachegen::archive::{
    ComponentLayout, PageLayout, ValueType, decode_page as decode_cachegen_page,
    encode_page as encode_cachegen_page, validate_archive as validate_cachegen_archive,
};
use skippy_cache::turboquant::{
    decode_page as decode_turboquant_page, encode_page as encode_turboquant_page,
    validate_archive as validate_turboquant_archive,
};
use skippy_cache::{
    HandoffManifest, HandoffSegmentRef, HandoffSegmentStore, L3CacheManager, L3EvictionCandidate,
    L3EvictionRanker, SegmentCodecIdentity, StoreLimits, segment_digest,
};
use skippy_protocol::binary::{
    STAGE_STATE_VERSION, StageStateHeader, StageWireMessage, WireMessageKind, read_stage_message,
    read_stage_message_with_frame_budget, write_stage_message,
};
use skippy_protocol::{StageConfig, StagePrefillAdmission};
use skippy_runtime::{MemoryCacheCapabilities, ModelStateKind};
use skippy_serving::frontend::{
    EmbeddedOpenAiRequestDefaults, default_generation_queue_capacity,
    resolve_adaptive_generation_min_concurrency,
};
use skippy_serving::kv_integration::{
    KvStageIntegration, PrefillKvIdentity, SchedulerL3EvictionRanker, StageKvMode,
    prefill_admission_override,
};
use skippy_serving::kv_proto::PageIdentity;
use skippy_serving::settings::ServingTuning;

const DEFAULT_FUZZ_SEED: u64 = 0x534B_4950_5059_5E02;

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

fn raw_wire_header(
    kind: i32,
    pos_start: i32,
    token_count: i32,
    token_sideband_count: i32,
    position_sideband_count: i32,
    activation_wire_bytes: i32,
) -> Vec<u8> {
    let mut base = StageWireMessage::stop_with_identity(7, 11);
    base.state.version = STAGE_STATE_VERSION;
    base.state.source_stage_index = -1;
    let mut buf = Vec::new();
    write_stage_message(&mut buf, &base).expect("serialize template stop message");
    assert!(buf.len() >= 20);
    buf[0..4].copy_from_slice(&kind.to_le_bytes());
    buf[4..8].copy_from_slice(&pos_start.to_le_bytes());
    buf[8..12].copy_from_slice(&token_count.to_le_bytes());
    buf[12..16].copy_from_slice(&token_sideband_count.to_le_bytes());
    buf[16..20].copy_from_slice(&position_sideband_count.to_le_bytes());
    let act_offset = buf.len() - 20;
    buf[act_offset..act_offset + 4].copy_from_slice(&activation_wire_bytes.to_le_bytes());
    buf
}

fn base_stage_config_for_kv(mode: &str) -> StageConfig {
    serde_json::from_value(serde_json::json!({
        "run_id": "serving-fuzz-run",
        "topology_id": "serving-fuzz-topo",
        "stage_id": "serving-fuzz-stage-0",
        "model_id": "serving-fuzz-model",
        "model_path": "/tmp/nonexistent-fuzz-model.gguf",
        "stage_index": 0,
        "layer_start": 0,
        "layer_end": 4,
        "ctx_size": 2048,
        "lane_count": 4,
        "execution_contract": "serving-fuzz-contract",
        "load_mode": "runtime-slice",
        "bind_addr": "127.0.0.1:0",
        "source_model_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        "kv_cache": {
            "mode": mode,
            "min_tokens": 4,
            "shared_prefix_stride_tokens": 4,
            "l2_max_bytes": 2097152
        }
    }))
    .expect("deserialize minimal StageConfig")
}

fn make_prefill_identity(page_id: &str, namespace: &str, tokens: &[i32]) -> PrefillKvIdentity {
    let identity = PageIdentity {
        model_id: "serving-fuzz-model".to_string(),
        stage_id: "serving-fuzz-stage-0".to_string(),
        prefix_hash: format!("hash-{page_id}"),
        chat_template_id: namespace.to_string(),
        token_count: tokens.len() as u64,
        ..Default::default()
    };
    PrefillKvIdentity {
        identity,
        page_id: page_id.to_string(),
        namespace: namespace.to_string(),
        token_ids: tokens.to_vec(),
    }
}

#[test]
fn fuzz_binary_transport_wire_validation_and_malformed_frames() {
    let seed = resolve_fuzz_seed();
    let iters = resolve_fuzz_iters(256);
    let mut rng = SplitMix64::new(seed);

    for bad_count in [-1i32, -64, i32::MIN] {
        let frame = raw_wire_header(WireMessageKind::TrimSession as i32, 0, bad_count, 0, 0, 0);
        let err = read_stage_message(Cursor::new(&frame), 0)
            .expect_err("TrimSession with negative token_count must be rejected");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    }

    for bad_pos in [-1i32, -4096, i32::MIN] {
        let readout_frame =
            raw_wire_header(WireMessageKind::PrefillReadout as i32, bad_pos, 4, 4, 0, 0);
        let err = read_stage_message(Cursor::new(&readout_frame), 0)
            .expect_err("PrefillReadout with negative pos_start must be rejected");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    }

    let mut negative_pos_accepted_kinds = Vec::new();
    for kind in [
        WireMessageKind::PrefillEmbd,
        WireMessageKind::DecodeEmbd,
        WireMessageKind::TrimSession,
        WireMessageKind::TryRestorePrefillDecode,
        WireMessageKind::RetireVerifyWindow,
        WireMessageKind::Stop,
    ] {
        let frame = raw_wire_header(kind as i32, i32::MIN, 0, 0, 0, 0);
        if let Ok(decoded) = read_stage_message(Cursor::new(&frame), 0) {
            assert_eq!(decoded.pos_start, i32::MIN);
            assert_eq!(
                decoded.authoritative_session_position(),
                None,
                "negative pos_start must never produce an authoritative position"
            );
            negative_pos_accepted_kinds.push(kind);
        }
    }
    assert!(
        !negative_pos_accepted_kinds.is_empty(),
        "wire probe records kinds accepting negative pos_start"
    );

    let bad_activation_ctrl = raw_wire_header(WireMessageKind::TrimSession as i32, 0, 4, 0, 0, 64);
    assert!(
        read_stage_message(Cursor::new(&bad_activation_ctrl), 0).is_err(),
        "activationless control frame with activation bytes must fail"
    );

    let over_budget = raw_wire_header(WireMessageKind::PrefillEmbd as i32, 0, 8, 1024, 1024, 0);
    let err = read_stage_message_with_frame_budget(Cursor::new(&over_budget), 512)
        .expect_err("frame declaring lengths above budget must be rejected pre-allocation");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

    let mut rejected = 0usize;
    let mut accepted = 0usize;
    for _ in 0..iters {
        let len = rng.next_usize(256);
        let mut junk = vec![0u8; len];
        for byte in &mut junk {
            *byte = (rng.next_u64() & 0xFF) as u8;
        }
        match read_stage_message_with_frame_budget(Cursor::new(&junk), 4096) {
            Ok(_) => accepted += 1,
            Err(_) => rejected += 1,
        }
    }
    assert!(
        rejected > 0,
        "random wire fuzz must reject malformed frames"
    );

    let mut valid_msg = StageWireMessage {
        kind: WireMessageKind::TrimSession,
        pos_start: 0,
        token_count: 128,
        state: StageStateHeader::default(),
        request_id: 42,
        session_id: 99,
        sampling: None,
        chat_sampling_metadata: None,
        trace_context: None,
        tokens: Vec::new(),
        positions: Vec::new(),
        activation: Vec::new(),
        raw_bytes: Vec::new(),
        readout_tokens: Vec::new(),
    };
    valid_msg.state.version = STAGE_STATE_VERSION;
    valid_msg.state.source_stage_index = -1;

    let mut wire = Vec::new();
    write_stage_message(&mut wire, &valid_msg).expect("write valid TrimSession");
    let t0 = Instant::now();
    for _ in 0..iters {
        let decoded = read_stage_message_with_frame_budget(Cursor::new(&wire), 4096)
            .expect("decode valid TrimSession");
        assert_eq!(decoded.kind, WireMessageKind::TrimSession);
        assert_eq!(decoded.token_count, 128);
    }
    let elapsed_ns = t0.elapsed().as_nanos().max(1);
    let ns_per_msg = (elapsed_ns as f64) / (iters as f64);
    println!(
        "SERVING_FUZZ_WIRE: iters={iters} rejected={rejected} accepted={accepted} neg_pos_kinds={} decode_ns_per_msg={ns_per_msg:.1}",
        negative_pos_accepted_kinds.len()
    );
}

#[test]
fn fuzz_mla_k_only_codec_qualification_and_corruption() {
    let seed = resolve_fuzz_seed();
    let iters = resolve_fuzz_iters(32);
    let mut rng = SplitMix64::new(seed ^ 0x4D4C_4100);

    for k_idx_row_bytes in [0u32, 32u32] {
        let tokens = 64u64;
        let layers = 4u32;
        let k_row_bytes = 256u32;
        let k_bytes = u64::from(layers) * tokens * u64::from(k_row_bytes);
        let k_idx_bytes = u64::from(layers) * tokens * u64::from(k_idx_row_bytes);
        let payload_bytes = k_bytes + k_idx_bytes;

        let layout = PageLayout {
            payload_bytes,
            components: vec![ComponentLayout {
                token_count: tokens,
                layer_count: layers,
                k_type: ValueType::F16,
                v_type: ValueType::F16,
                k_row_bytes,
                v_row_bytes: 0,
                v_element_bytes: 0,
                k_idx_row_bytes,
                payload_offset: 0,
                payload_bytes,
                v_transposed: false,
            }],
        };

        let raw_len = usize::try_from(payload_bytes).expect("fits usize");
        let mut raw = Vec::with_capacity(raw_len);
        for i in 0..(raw_len / 2) {
            let sign = ((i & 1) as u16) << 15;
            let exp = (13u16 + ((rng.next_u64() % 4) as u16)) << 10;
            let mant = (rng.next_u64() as u16) & 0x03F0;
            raw.extend_from_slice(&(sign | exp | mant).to_le_bytes());
        }

        let tq = encode_turboquant_page(&layout, &raw).expect("TurboQuant MLA K-only encode");
        validate_turboquant_archive(&tq.bytes, raw_len).expect("TurboQuant MLA validate");
        let tq_dec = decode_turboquant_page(&tq.bytes, raw_len).expect("TurboQuant MLA decode");
        assert_eq!(tq_dec.len(), raw_len);

        let cg = encode_cachegen_page(&layout, &raw).expect("CacheGen MLA K-only encode");
        validate_cachegen_archive(&cg.bytes, raw_len).expect("CacheGen MLA validate");
        let cg_dec = decode_cachegen_page(&cg.bytes, raw_len).expect("CacheGen MLA decode");
        assert_eq!(cg_dec.len(), raw_len);

        if k_idx_row_bytes > 0 {
            let idx_start = usize::try_from(k_bytes).expect("fits usize");
            assert_eq!(
                &tq_dec[idx_start..],
                &raw[idx_start..],
                "TurboQuant must preserve MLA indexer rows verbatim"
            );
            assert_eq!(
                &cg_dec[idx_start..],
                &raw[idx_start..],
                "CacheGen must preserve MLA indexer rows verbatim"
            );
        }

        let mut bad_layout = layout.clone();
        bad_layout.components[0].v_row_bytes = 256;
        assert!(
            encode_turboquant_page(&bad_layout, &raw).is_err(),
            "TurboQuant must reject K-only payload declaring v_row_bytes > 0"
        );
        assert!(
            encode_cachegen_page(&bad_layout, &raw).is_err(),
            "CacheGen must reject K-only payload declaring v_row_bytes > 0"
        );

        let mut tq_corrupt_rejected = 0usize;
        let mut cg_corrupt_rejected = 0usize;
        for _ in 0..iters {
            let mut mutated_tq = tq.bytes.clone();
            let pos = rng.next_usize(mutated_tq.len().min(80));
            mutated_tq[pos] ^= 0xFF;
            if validate_turboquant_archive(&mutated_tq, raw_len).is_err() {
                tq_corrupt_rejected += 1;
            }
            let mut mutated_cg = cg.bytes.clone();
            let pos = rng.next_usize(mutated_cg.len().min(80));
            mutated_cg[pos] ^= 0xFF;
            if validate_cachegen_archive(&mutated_cg, raw_len).is_err() {
                cg_corrupt_rejected += 1;
            }
        }
        assert!(tq_corrupt_rejected > 0 && cg_corrupt_rejected > 0);
        println!(
            "SERVING_FUZZ_MLA: k_idx_row={k_idx_row_bytes} raw_bytes={raw_len} tq_wire={} cg_wire={} corrupt_rej=({tq_corrupt_rejected},{cg_corrupt_rejected})",
            tq.bytes.len(),
            cg.bytes.len()
        );
    }
}

#[test]
fn fuzz_scheduler_l3_eviction_ranker_and_store_ordering() {
    let seed = resolve_fuzz_seed();
    let iters = resolve_fuzz_iters(64);
    let mut rng = SplitMix64::new(seed ^ 0xE71C_7100);

    let mut samples_ns = Vec::with_capacity(iters);
    for wave in 0..iters {
        let count = 32 + rng.next_usize(224);
        let mut candidates: Vec<L3EvictionCandidate> = (0..count)
            .map(|i| {
                let bytes = match i % 7 {
                    0 => 0,
                    1 => u64::MAX / 4,
                    _ => 4096 * (1 + (rng.next_u64() % 512)),
                };
                let tokens = match i % 5 {
                    0 => 0,
                    1 => u64::MAX / 8,
                    _ => 1 + (rng.next_u64() % 16384),
                };
                L3EvictionCandidate {
                    payload_digest: format!("digest-{wave}-{i:04}"),
                    model_identity: "serving-fuzz-model".to_string(),
                    payload_bytes: bytes,
                    token_count: tokens,
                    recency_rank: rng.next_u64() % 64,
                    chain_depth: (rng.next_u64() % 8) as u16,
                }
            })
            .collect();
        let mut clone = candidates.clone();
        let t0 = Instant::now();
        SchedulerL3EvictionRanker.rank_victims(&mut candidates);
        samples_ns.push(t0.elapsed().as_nanos() as u64);
        SchedulerL3EvictionRanker.rank_victims(&mut clone);
        assert_eq!(
            candidates.len(),
            count,
            "ranker must preserve candidate cardinality"
        );
        let order_a: Vec<&str> = candidates
            .iter()
            .map(|c| c.payload_digest.as_str())
            .collect();
        let order_b: Vec<&str> = clone.iter().map(|c| c.payload_digest.as_str()).collect();
        assert_eq!(order_a, order_b, "ranker must be deterministic");
    }

    let tmp = tempfile::tempdir().expect("tempdir for L3 ranker store");
    let store = HandoffSegmentStore::open(tmp.path(), 0)
        .expect("open store")
        .with_eviction_ranker(Arc::new(SchedulerL3EvictionRanker));

    for idx in 0..8u8 {
        let payload = vec![idx + 1; 8192];
        let stored = store.put_segment(&payload).expect("put segment");
        let mut manifest =
            HandoffManifest::new(format!("blake3:rank-test-{idx}"), "full-state".into());
        manifest.token_count = u64::from(idx + 1) * 50;
        manifest.segments.push(HandoffSegmentRef {
            index: 0,
            offset: 0,
            bytes: payload.len() as u64,
            digest: stored.digest.clone(),
            codec_identity: Some(SegmentCodecIdentity::raw(payload.len() as u64)),
            meta_json: None,
        });
        manifest.total_bytes = payload.len() as u64;
        manifest.payload_digest = segment_digest(&payload);
        store.commit(&manifest).expect("commit manifest");
    }
    let usage = store.managed_usage_bytes().expect("managed usage");
    store
        .enforce_budget_to(usage / 2)
        .expect("enforce half budget");
    let survivors = store.list_manifests().expect("list survivors");
    assert!(!survivors.is_empty() && survivors.len() < 8);
    let densest_digest = segment_digest(&[8u8; 8192]);
    assert!(
        survivors.contains(&densest_digest),
        "densest tokens/byte entry must survive tight eviction"
    );

    samples_ns.sort_unstable();
    let p50 = samples_ns[samples_ns.len() / 2];
    let p99 = samples_ns[(samples_ns.len() * 99) / 100];
    println!(
        "SERVING_FUZZ_RANKER: iters={iters} p50_ns={p50} p99_ns={p99} survivors={}",
        survivors.len()
    );
}

#[test]
fn fuzz_kv_integration_public_surface_and_contention() {
    let tmp = tempfile::tempdir().expect("tempdir for KvStageIntegration");
    let manager = L3CacheManager::acquire(tmp.path(), StoreLimits::new(8 * 1024 * 1024, 0))
        .expect("acquire L3CacheManager");
    let config = base_stage_config_for_kv("lookup-record");

    let diffusion_none = KvStageIntegration::from_loaded_model_with_l3_manager(
        &config,
        Some(ModelStateKind::Diffusion),
        Some(MemoryCacheCapabilities {
            resident: true,
            kv_recurrent: true,
            full_state: true,
            ..MemoryCacheCapabilities::default()
        }),
        Some(manager.clone()),
        None,
    )
    .expect("diffusion init must succeed with None");
    assert!(diffusion_none.is_none());

    let kv = KvStageIntegration::from_loaded_model_with_l3_manager(
        &config,
        Some(ModelStateKind::Dense),
        Some(MemoryCacheCapabilities {
            resident: true,
            resident_attention: true,
            kv_recurrent: true,
            full_state: true,
            ..MemoryCacheCapabilities::default()
        }),
        Some(manager),
        None,
    )
    .expect("dense KvStageIntegration init")
    .expect("LookupRecord dense stage must construct");
    assert_eq!(kv.mode(), StageKvMode::LookupRecord);
    assert!(kv.should_lookup());
    assert!(kv.should_record());
    assert!(kv.l3().is_some());

    const THREADS: usize = 8;
    const ROUNDS: usize = 64;
    let kv = Arc::new(kv);
    let barrier = Arc::new(Barrier::new(THREADS));
    let active_holders = Arc::new(AtomicUsize::new(0));
    let total_wins = Arc::new(AtomicUsize::new(0));

    thread::scope(|scope| {
        for tid in 0..THREADS {
            let kv = Arc::clone(&kv);
            let barrier = Arc::clone(&barrier);
            let active_holders = Arc::clone(&active_holders);
            let total_wins = Arc::clone(&total_wins);
            scope.spawn(move || {
                barrier.wait();
                for round in 0..ROUNDS {
                    let shared_page = format!("contended-page-{}", round % 4);
                    if kv.try_begin_record(&shared_page) {
                        let prev = active_holders.fetch_add(1, Ordering::AcqRel);
                        assert!(prev < 4, "at most 4 distinct pages active");
                        total_wins.fetch_add(1, Ordering::Relaxed);
                        active_holders.fetch_sub(1, Ordering::AcqRel);
                        kv.finish_record(&shared_page);
                    }

                    let page = format!("tok-page-{tid}-{round}");
                    let tokens = vec![100 + (tid as i32), 200, 300, 400, (round as i32) + 1];
                    let id = make_prefill_identity(&page, "ns-default", &tokens);
                    let predicted = (tid as i32) * 1000 + (round as i32);
                    assert_eq!(
                        kv.record_cached_replay_tokens(&page, &id, &[], predicted, 4),
                        Some(1)
                    );
                    assert_eq!(
                        kv.record_cached_replay_tokens(&page, &id, &[predicted], predicted + 1, 4),
                        Some(2)
                    );
                    let got = kv.lookup_cached_replay_tokens(&page, 4);
                    assert!(
                        got.is_empty() || got == vec![predicted, predicted + 1],
                        "concurrent output-token cache must never tear or mix across threads: got {got:?}"
                    );
                }
            });
        }
    });
    assert!(total_wins.load(Ordering::Relaxed) >= ROUNDS);
    assert_eq!(active_holders.load(Ordering::Acquire), 0);

    let check_id = make_prefill_identity("tok-page-final", "ns-default", &[1, 2, 3, 4, 5]);
    assert_eq!(
        kv.record_cached_replay_tokens("tok-page-final", &check_id, &[], 77, 4),
        Some(1)
    );
    assert_eq!(
        kv.record_cached_replay_tokens("tok-page-final", &check_id, &[77], 78, 4),
        Some(2)
    );
    assert_eq!(
        kv.lookup_cached_replay_tokens("tok-page-final", 4),
        vec![77, 78]
    );

    for (raw, expected) in [
        (Some("serialized"), Some(StagePrefillAdmission::Serialized)),
        (
            Some(" COOPERATIVE \n"),
            Some(StagePrefillAdmission::Cooperative),
        ),
        (Some("invalid-policy"), None),
        (Some(""), None),
        (None, None),
    ] {
        assert_eq!(prefill_admission_override(raw), expected);
    }
}

#[test]
fn fuzz_serving_tuning_and_frontend_settings_validation() {
    let bad_threads = ServingTuning {
        n_threads: Some(0),
        ..Default::default()
    };
    assert!(bad_threads.validate().is_err());

    let bad_batch = ServingTuning {
        n_threads_batch: Some(0),
        ..Default::default()
    };
    assert!(bad_batch.validate().is_err());

    let bad_groups = ServingTuning {
        pipeline_decode_groups: Some(0),
        ..Default::default()
    };
    assert!(bad_groups.validate().is_err());

    let valid = ServingTuning {
        n_threads: Some(4),
        n_threads_batch: Some(4),
        pipeline_decode_groups: Some(2),
        request_defaults: EmbeddedOpenAiRequestDefaults::default(),
        ..Default::default()
    };
    assert!(valid.validate().is_ok());

    for lanes in [1usize, 2, 4, 16, 64, 256] {
        let cap = default_generation_queue_capacity(lanes);
        assert!(cap >= lanes);
        assert_eq!(
            resolve_adaptive_generation_min_concurrency(false, None, lanes, "--min")
                .expect("disabled without min"),
            None
        );
        assert!(
            resolve_adaptive_generation_min_concurrency(false, Some(1), lanes, "--min").is_err()
        );
        assert!(
            resolve_adaptive_generation_min_concurrency(true, Some(0), lanes, "--min").is_err()
        );
        assert!(
            resolve_adaptive_generation_min_concurrency(true, Some(lanes + 1), lanes, "--min")
                .is_err()
        );
        assert_eq!(
            resolve_adaptive_generation_min_concurrency(true, Some(1), lanes, "--min")
                .expect("valid adaptive min"),
            Some(1)
        );
    }
}
