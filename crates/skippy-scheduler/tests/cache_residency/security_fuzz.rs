use std::collections::HashMap;
use std::fs;
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc, Barrier,
    atomic::{AtomicUsize, Ordering},
};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::json;
use skippy_cache::cachegen::archive as cg_archive;
use skippy_cache::turboquant::archive as tq_archive;
use skippy_cache::{
    ExactStateIdentityParams, ExactStatePayload, FillAcquireOutcome, FillWaitStatus,
    HandoffManifest, HandoffSegmentRef, HandoffSegmentStore, InflightFillTable, L3CacheManager,
    L3Location, PayloadCodec, SegmentCodecIdentity, StoreLimits, WriteRefusal, activation_page_id,
    exact_state_identity, l2_cache_key, l3_namespace_key, l3_prefix_key, segment_digest,
};
use skippy_inference_api::{CancellationToken, StreamCancelReason};

use super::clock::{MonotonicClock, SampleRing};
use super::counters::HardwareCounterSession;
use super::metrics::{ArmReport, BenchmarkReport, ThresholdSpec};
use super::platform::{CacheTopology, ScopedTempDir, deterministic_bytes};

const MODEL_ID: &str = "sec-fuzz-model";
const STATE_ID: &str = "sec-fuzz-state";
const DEFAULT_SEED: u64 = 0x5EC0_F022_BAAD_C0DE;

const CANARY_JSON_BYTES: &[u8] = br#"{"canary":"external-json-must-never-be-touched"}"#;
const CANARY_SEG_BYTES: &[u8] = b"EXTERNAL_CANARY_SEGMENT_BYTES_DO_NOT_READ_OR_QUARANTINE";
const CANARY_TMP_BYTES: &[u8] = b"EXTERNAL_CANARY_TEMPFILE_TRAP_MUST_STAY_INTACT";

pub(crate) struct SecurityFuzzScale {
    pub(crate) mode: &'static str,
    pub(crate) iters: usize,
    pub(crate) payload_bytes: usize,
}

impl SecurityFuzzScale {
    pub(crate) fn ci_smoke() -> Self {
        Self {
            mode: "ci-smoke",
            iters: env_usize("SKIPPY_BENCH_FUZZ_ITERS").unwrap_or(64),
            payload_bytes: 4 * 1024,
        }
    }

    pub(crate) fn full_hardware() -> Self {
        Self {
            mode: "full-hardware",
            iters: env_usize("SKIPPY_BENCH_FUZZ_ITERS").unwrap_or(256),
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

#[derive(Default)]
struct SecurityAudit {
    passed: Vec<String>,
    failures: Vec<String>,
}

impl SecurityAudit {
    fn check(&mut self, id: &str, ok: bool, detail: impl Into<String>) {
        let msg = format!("{id}: {}", detail.into());
        if ok {
            self.passed.push(msg);
        } else {
            self.failures.push(msg);
        }
    }
}

fn canary_intact(path: &Path, expected: &[u8]) -> bool {
    fs::symlink_metadata(path)
        .map(|m| m.file_type().is_file())
        .unwrap_or(false)
        && fs::read(path).map(|b| b == expected).unwrap_or(false)
}

fn quarantine_contains_name(cache_root: &Path, file_name: &str) -> bool {
    cache_root.join("quarantine").join(file_name).exists()
}

fn first_file_with_ext(dir: &Path, ext: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some(ext) {
            return Some(path);
        }
    }
    None
}

fn make_raw_manifest(
    model_identity: &str,
    state_identity: &str,
    payload_digest: String,
    total_bytes: u64,
    segments: Vec<HandoffSegmentRef>,
) -> HandoffManifest {
    let mut manifest = HandoffManifest::new_for_model(
        model_identity.to_string(),
        state_identity.to_string(),
        "full-state".to_string(),
    );
    manifest.codec = Some(PayloadCodec::raw());
    manifest.payload_digest = payload_digest;
    manifest.total_bytes = total_bytes;
    manifest.segments = segments;
    manifest.token_count = 8;
    manifest
}

fn audit_case_1_path_traversal(audit: &mut SecurityAudit) {
    let sandbox = ScopedTempDir::new("sec-fuzz-path-traversal");
    let parent = sandbox.path();
    let cache_root = parent.join("cache");
    let manager = L3CacheManager::acquire(cache_root.clone(), StoreLimits::new(8 * 1024 * 1024, 0))
        .expect("acquire L3CacheManager");
    let tier = manager.tier_for_model(MODEL_ID.to_string(), STATE_ID.to_string(), 4096);
    let store = tier.store();

    let canary_json = parent.join("canary.json");
    let canary_abs_json = parent.join("canary_abs.json");
    let canary_seg = parent.join("canary_seg.seg");
    let canary_exists = parent.join("canary_exists.json");
    fs::write(&canary_json, CANARY_JSON_BYTES).expect("write canary.json");
    fs::write(&canary_abs_json, CANARY_JSON_BYTES).expect("write canary_abs.json");
    fs::write(&canary_seg, CANARY_SEG_BYTES).expect("write canary_seg.seg");
    fs::write(&canary_exists, CANARY_JSON_BYTES).expect("write canary_exists.json");

    let abs_ns = parent.join("escaped_abs_ns").to_string_lossy().into_owned();
    let traversal_ns_cases = [
        ("../../escaped_ns", "validkey"),
        ("../escaped_ns_one", "validkey"),
        ("a/../../../escaped_nested", "validkey"),
        ("ns\0evil", "validkey"),
        (abs_ns.as_str(), "validkey"),
        ("blake3:../../escaped_stripped", "validkey"),
        ("legit_ns", "/../../../../escaped_prefix_key"),
        ("legit_ns", "bad\0prefix"),
    ];
    let mut accepted_link_cases = Vec::new();
    for (ns, pfx) in traversal_ns_cases {
        let res = store.link_prefix(ns, 8, pfx, "deadbeef");
        if res.is_ok() {
            accepted_link_cases.push(format!("({ns:?}, {pfx:?})"));
        }
    }
    let escaped_files_exist = parent.join("escaped_ns").exists()
        || parent.join("escaped_abs_ns").exists()
        || parent.join("escaped_nested").exists()
        || parent.join("escaped_stripped").exists()
        || parent.join("escaped_prefix_key.key").exists()
        || cache_root.join("escaped_ns_one").exists();
    audit.check(
        "Case1.link_prefix_traversal_rejected",
        accepted_link_cases.is_empty() && !escaped_files_exist,
        format!("accepted={accepted_link_cases:?} escaped_files_exist={escaped_files_exist}"),
    );

    let ns_key = l3_namespace_key("ns-tampered-key");
    let ns_dir_name = ns_key.strip_prefix("blake3:").unwrap_or(&ns_key);
    let ns_dir = cache_root.join("prefixes").join(ns_dir_name);
    fs::create_dir_all(&ns_dir).expect("create prefix ns dir");

    let pfx_rel = "1111111111111111";
    let key_rel_path = ns_dir.join(format!("{:012}-{pfx_rel}.key", 8u64));
    fs::write(&key_rel_path, b"../../canary").expect("write tampered relative .key");
    let rel_lookup = store.manifest_for_prefix(&ns_key, 8, pfx_rel);

    let pfx_abs = "2222222222222222";
    let key_abs_path = ns_dir.join(format!("{:012}-{pfx_abs}.key", 8u64));
    let abs_canary_stem = parent.join("canary_abs").to_string_lossy().into_owned();
    fs::write(&key_abs_path, abs_canary_stem.as_bytes()).expect("write tampered abs .key");
    let abs_lookup = store.manifest_for_prefix(&ns_key, 8, pfx_abs);

    let rel_canary_ok = canary_intact(&canary_json, CANARY_JSON_BYTES)
        && !quarantine_contains_name(&cache_root, "canary.json");
    let abs_canary_ok = canary_intact(&canary_abs_json, CANARY_JSON_BYTES)
        && !quarantine_contains_name(&cache_root, "canary_abs.json");
    audit.check(
        "Case1.tampered_key_file_never_quarantines_external_canary",
        rel_canary_ok && abs_canary_ok,
        format!(
            "rel_canary_ok={rel_canary_ok} abs_canary_ok={abs_canary_ok} rel_lookup={rel_lookup:?} abs_lookup={abs_lookup:?} quarantined_rel={} quarantined_abs={}",
            quarantine_contains_name(&cache_root, "canary.json"),
            quarantine_contains_name(&cache_root, "canary_abs.json"),
        ),
    );

    let ext_manifest_path = parent.join("external_valid.json");
    let ext_manifest = make_raw_manifest(
        MODEL_ID,
        STATE_ID,
        "../../external_valid".to_string(),
        0,
        Vec::new(),
    );
    fs::write(
        &ext_manifest_path,
        serde_json::to_vec(&ext_manifest).expect("serialize ext manifest"),
    )
    .expect("write external_valid.json");
    let load_rel = store.load_manifest("../../external_valid");
    let abs_ext_stem = parent.join("external_valid").to_string_lossy().into_owned();
    let load_abs = store.load_manifest(&abs_ext_stem);
    let load_nul = store.load_manifest("bad\0manifest");
    let forged_loc = L3Location {
        namespace_key: ns_key.clone(),
        prefix_key: "blake3:0000".to_string(),
        token_count: 8,
        manifest_key: "../../external_valid".to_string(),
        manifest_version: ext_manifest.version,
        kv_desc_json: None,
        kv_bytes: 0,
        native_kv_passthrough: false,
        kv_archive: None,
        kv_decoded_bytes: 0,
    };
    let restore_traversal = tier.load_bounded_for_restore(&forged_loc, 64 * 1024);
    audit.check(
        "Case1.load_manifest_and_restore_reject_traversal",
        load_rel.is_err() && load_abs.is_err() && load_nul.is_err() && restore_traversal.is_err(),
        format!(
            "load_rel_ok={} load_abs_ok={} load_nul_ok={} restore_ok={}",
            load_rel.is_ok(),
            load_abs.is_ok(),
            load_nul.is_ok(),
            restore_traversal.is_ok(),
        ),
    );

    let seg_manifest = make_raw_manifest(
        MODEL_ID,
        STATE_ID,
        segment_digest(CANARY_SEG_BYTES),
        CANARY_SEG_BYTES.len() as u64,
        vec![HandoffSegmentRef {
            index: 0,
            offset: 0,
            bytes: CANARY_SEG_BYTES.len() as u64,
            digest: "../../canary_seg".to_string(),
            codec_identity: Some(SegmentCodecIdentity::raw(CANARY_SEG_BYTES.len() as u64)),
            meta_json: None,
        }],
    );
    let assemble_res = store.assemble(&seg_manifest);
    let seg_canary_ok = canary_intact(&canary_seg, CANARY_SEG_BYTES)
        && !quarantine_contains_name(&cache_root, "canary_seg.seg");
    audit.check(
        "Case1.forged_segment_digest_never_quarantines_external_canary",
        assemble_res.is_err() && seg_canary_ok,
        format!(
            "assemble_err={} seg_canary_ok={} quarantined_seg={}",
            assemble_res.is_err(),
            seg_canary_ok,
            quarantine_contains_name(&cache_root, "canary_seg.seg"),
        ),
    );

    let pfx_dangling = "3333333333333333";
    let key_dangling_path = ns_dir.join(format!("{:012}-{pfx_dangling}.key", 8u64));
    fs::write(&key_dangling_path, b"../../canary_exists").expect("write dangling traversal .key");
    let _reconcile = store.reconcile_startup();
    let traversal_key_removed = !key_dangling_path.exists();
    let canary_exists_ok = canary_intact(&canary_exists, CANARY_JSON_BYTES);
    audit.check(
        "Case1.remove_dangling_prefix_links_rejects_traversal_target",
        traversal_key_removed && canary_exists_ok,
        format!(
            "traversal_key_removed={traversal_key_removed} canary_exists_ok={canary_exists_ok}"
        ),
    );
}

fn build_archive_test_fixtures(transposed: bool) -> (cg_archive::PageLayout, Vec<u8>) {
    let token_count = 4u64;
    let layer_count = 2u32;
    let channels = 128usize;
    let row_bytes = (channels * 2) as u32;
    let k_bytes = (layer_count as u64) * token_count * (row_bytes as u64);
    let v_bytes = k_bytes;
    let total = k_bytes + v_bytes;
    let layout = cg_archive::PageLayout {
        payload_bytes: total,
        components: vec![cg_archive::ComponentLayout {
            token_count,
            layer_count,
            k_type: cg_archive::ValueType::F16,
            v_type: cg_archive::ValueType::F16,
            k_row_bytes: row_bytes,
            v_row_bytes: row_bytes,
            v_element_bytes: 2,
            k_idx_row_bytes: 0,
            payload_offset: 0,
            payload_bytes: total,
            v_transposed: transposed,
        }],
    };
    let mut raw = Vec::with_capacity(total as usize);
    let f16_samples: [u16; 8] = [
        0x3800, 0x3C00, 0x3E00, 0x4000, 0xB800, 0xBC00, 0xBE00, 0xC000,
    ];
    for idx in 0..(total as usize / 2) {
        let bits = f16_samples[idx % f16_samples.len()];
        raw.extend_from_slice(&bits.to_le_bytes());
    }
    (layout, raw)
}

fn audit_case_2_oom_and_archive_bombs(audit: &mut SecurityAudit, seed: u64, iters: usize) {
    audit_case_2_manifest_oom_bombs(audit, seed);
    let (layout_flat, raw_flat) = build_archive_test_fixtures(false);
    let (layout_trans, raw_trans) = build_archive_test_fixtures(true);
    audit_case_2_cachegen_fuzz(
        audit,
        seed,
        iters,
        &layout_flat,
        &raw_flat,
        &layout_trans,
        &raw_trans,
    );
    audit_case_2_turboquant_fuzz(
        audit,
        seed,
        iters,
        &layout_flat,
        &raw_flat,
        &layout_trans,
        &raw_trans,
    );
}

fn mutate_archive_bytes(rng: &mut SplitMix64, base: &[u8]) -> Vec<u8> {
    let mut mutated = base.to_vec();
    match rng.next_usize(5) {
        0 => {
            let cut = rng.next_usize(mutated.len());
            mutated.truncate(cut);
        }
        1 => {
            let flips = 1 + rng.next_usize(6);
            for _ in 0..flips {
                let pos = rng.next_usize(mutated.len());
                mutated[pos] ^= 1u8 << rng.next_usize(8);
            }
        }
        2 => {
            let off = rng.next_usize(mutated.len().saturating_sub(8).max(1));
            if off + 8 <= mutated.len() {
                let val = [0u64, 1, u32::MAX as u64, u64::MAX][rng.next_usize(4)];
                mutated[off..off + 8].copy_from_slice(&val.to_le_bytes());
            }
        }
        3 => {
            mutated.push((rng.next_u64() & 0xFF) as u8);
        }
        _ => {
            let len = rng.next_usize(128);
            mutated = (0..len).map(|_| (rng.next_u64() & 0xFF) as u8).collect();
        }
    }
    mutated
}

fn audit_case_2_manifest_oom_bombs(audit: &mut SecurityAudit, seed: u64) {
    let sandbox = ScopedTempDir::new("sec-fuzz-oom-bombs");
    let cache_root = sandbox.path().join("cache");
    let manager = L3CacheManager::acquire(cache_root.clone(), StoreLimits::new(64 * 1024, 0))
        .expect("acquire L3CacheManager");
    let tier = manager.tier_for_model(MODEL_ID.to_string(), STATE_ID.to_string(), 4096);
    let store = tier.store();

    let forged_u64_max =
        make_raw_manifest(MODEL_ID, STATE_ID, "a".repeat(64), u64::MAX, Vec::new());
    let assemble_u64_max = catch_unwind(AssertUnwindSafe(|| store.assemble(&forged_u64_max)));
    let no_panic_and_err = matches!(assemble_u64_max, Ok(Err(_)));
    audit.check(
        "Case2.assemble_forged_u64_max_returns_err_without_panic",
        no_panic_and_err,
        format!(
            "panicked={} result_is_err={}",
            assemble_u64_max.is_err(),
            matches!(assemble_u64_max, Ok(Err(_))),
        ),
    );

    let forged_256m_key = "b".repeat(64);
    let forged_256m = make_raw_manifest(
        MODEL_ID,
        STATE_ID,
        forged_256m_key.clone(),
        256 * 1024 * 1024,
        Vec::new(),
    );
    fs::write(
        cache_root
            .join("manifests")
            .join(format!("{forged_256m_key}.json")),
        serde_json::to_vec(&forged_256m).expect("serialize 256MiB forged manifest"),
    )
    .expect("write forged 256MiB manifest");
    let forged_loc = L3Location {
        namespace_key: l3_namespace_key("ns-oom"),
        prefix_key: l3_prefix_key("ns-oom", &[1, 2, 3, 4]),
        token_count: 8,
        manifest_key: forged_256m_key,
        manifest_version: forged_256m.version,
        kv_desc_json: None,
        kv_bytes: 0,
        native_kv_passthrough: false,
        kv_archive: None,
        kv_decoded_bytes: 0,
    };
    let bounded_256m = catch_unwind(AssertUnwindSafe(|| {
        tier.load_bounded_for_restore(&forged_loc, 64 * 1024)
    }));
    audit.check(
        "Case2.load_bounded_rejects_256mib_forged_manifest",
        matches!(bounded_256m, Ok(Err(_))),
        format!(
            "panicked={} rejected={}",
            bounded_256m.is_err(),
            matches!(bounded_256m, Ok(Err(_))),
        ),
    );

    let unit_seg = deterministic_bytes(seed ^ 0xA491, 4096);
    let stored = store.put_segment(&unit_seg).expect("put 4KiB unit segment");
    let repeat_count = 64u32;
    let mut amp_segments = Vec::with_capacity(repeat_count as usize);
    for idx in 0..repeat_count {
        amp_segments.push(HandoffSegmentRef {
            index: idx,
            offset: u64::from(idx) * 4096,
            bytes: 4096,
            digest: stored.digest.clone(),
            codec_identity: Some(SegmentCodecIdentity::raw(4096)),
            meta_json: None,
        });
    }
    let amp_total = u64::from(repeat_count) * 4096;
    let amp_digest = segment_digest(&unit_seg.repeat(repeat_count as usize));
    let amp_manifest = make_raw_manifest(
        MODEL_ID,
        STATE_ID,
        amp_digest.clone(),
        amp_total,
        amp_segments,
    );
    let commit_capped = store.try_commit(&amp_manifest).expect("try_commit amp");
    let commit_refused_oversize = matches!(commit_capped, Err(WriteRefusal::SkippedOversize));

    let unbounded_root = sandbox.path().join("cache-unbounded");
    let unbounded_mgr = L3CacheManager::acquire(unbounded_root.clone(), StoreLimits::new(0, 0))
        .expect("acquire unbounded L3CacheManager");
    let unbounded_tier =
        unbounded_mgr.tier_for_model(MODEL_ID.to_string(), STATE_ID.to_string(), 4096);
    let unbounded_store = unbounded_tier.store();
    let _stored_u = unbounded_store
        .put_segment(&unit_seg)
        .expect("put 4KiB seg in unbounded store");
    unbounded_store
        .commit(&amp_manifest)
        .expect("commit 64x deduped amp manifest");
    let amp_loc = L3Location {
        namespace_key: l3_namespace_key("ns-amp"),
        prefix_key: l3_prefix_key("ns-amp", &[10, 20]),
        token_count: 8,
        manifest_key: amp_digest,
        manifest_version: amp_manifest.version,
        kv_desc_json: None,
        kv_bytes: 0,
        native_kv_passthrough: false,
        kv_archive: None,
        kv_decoded_bytes: 0,
    };
    let amp_bounded_restore = unbounded_tier.load_bounded_for_restore(&amp_loc, 64 * 1024);
    let physical_seg_bytes = unbounded_store.segment_footprint_bytes().unwrap_or(0);
    audit.check(
        "Case2.deduped_segment_amplification_bounded",
        commit_refused_oversize && amp_bounded_restore.is_err() && physical_seg_bytes <= 4096,
        format!(
            "commit_refused_oversize={commit_refused_oversize} bounded_restore_rejected={} physical_bytes={physical_seg_bytes} logical_bytes={amp_total}",
            amp_bounded_restore.is_err(),
        ),
    );
    drop(stored);
}

fn audit_case_2_cachegen_fuzz(
    audit: &mut SecurityAudit,
    seed: u64,
    iters: usize,
    layout_flat: &cg_archive::PageLayout,
    raw_flat: &[u8],
    layout_trans: &cg_archive::PageLayout,
    raw_trans: &[u8],
) {
    let cg_flat = cg_archive::encode_page(layout_flat, raw_flat).expect("encode CacheGen flat");
    let cg_trans =
        cg_archive::encode_page(layout_trans, raw_trans).expect("encode CacheGen transposed");

    let mut cg_panics = 0usize;
    let mut cg_unexpected_ok = 0usize;
    let mut cg_targeted: Vec<(&str, Vec<u8>, usize)> = Vec::new();
    for cut in [0usize, 1, 3, 4, 15, 16, 20, 67, cg_flat.bytes.len() - 1] {
        cg_targeted.push(("truncated", cg_flat.bytes[..cut].to_vec(), raw_flat.len()));
    }
    let mut cg_bad_magic = cg_flat.bytes.clone();
    cg_bad_magic[0] ^= 0xFF;
    cg_targeted.push(("bad_magic", cg_bad_magic, raw_flat.len()));
    let mut cg_huge_records = cg_flat.bytes.clone();
    cg_huge_records[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    cg_targeted.push(("huge_record_count", cg_huge_records, raw_flat.len()));
    let mut cg_nonzero_reserved = cg_flat.bytes.clone();
    cg_nonzero_reserved[18] = 0x01;
    cg_targeted.push(("nonzero_reserved", cg_nonzero_reserved, raw_flat.len()));
    let mut cg_overflow_decoded = cg_flat.bytes.clone();
    cg_overflow_decoded[28..36].copy_from_slice(&u64::MAX.to_le_bytes());
    cg_targeted.push(("overflow_decoded_len", cg_overflow_decoded, raw_flat.len()));
    let mut cg_overflow_payload = cg_flat.bytes.clone();
    cg_overflow_payload[60..68].copy_from_slice(&u64::MAX.to_le_bytes());
    cg_targeted.push(("overflow_payload_len", cg_overflow_payload, raw_flat.len()));
    let mut cg_overflow_trans = cg_trans.bytes.clone();
    cg_overflow_trans[52..60].copy_from_slice(&u64::MAX.to_le_bytes());
    cg_targeted.push((
        "overflow_transposed_total_tokens",
        cg_overflow_trans,
        raw_trans.len(),
    ));
    let mut cg_trailing = cg_flat.bytes.clone();
    cg_trailing.push(0xAA);
    cg_targeted.push(("trailing_byte", cg_trailing, raw_flat.len()));
    cg_targeted.push((
        "mismatched_expected_len",
        cg_flat.bytes.clone(),
        raw_flat.len() + 2,
    ));

    for (_label, blob, expected_len) in &cg_targeted {
        let res = catch_unwind(AssertUnwindSafe(|| {
            let v = cg_archive::validate_archive(blob, *expected_len);
            let d = cg_archive::decode_page(blob, *expected_len);
            (v.is_err(), d.is_err())
        }));
        match res {
            Ok((v_err, d_err)) => {
                if !v_err || !d_err {
                    cg_unexpected_ok += 1;
                }
            }
            Err(_) => cg_panics += 1,
        }
    }

    let mut rng = SplitMix64::new(seed ^ 0xC610_0001);
    for _ in 0..iters {
        let base = if rng.next_usize(2) == 0 {
            &cg_flat.bytes
        } else {
            &cg_trans.bytes
        };
        let mutated = mutate_archive_bytes(&mut rng, base);
        let res = catch_unwind(AssertUnwindSafe(|| {
            let _ = cg_archive::validate_archive(&mutated, raw_flat.len());
            let _ = cg_archive::decode_page(&mutated, raw_flat.len());
        }));
        if res.is_err() {
            cg_panics += 1;
        }
    }
    audit.check(
        "Case2.cachegen_archive_malformed_fuzz",
        cg_panics == 0 && cg_unexpected_ok == 0,
        format!("panics={cg_panics} unexpected_ok={cg_unexpected_ok} iters={iters}"),
    );
}

fn audit_case_2_turboquant_fuzz(
    audit: &mut SecurityAudit,
    seed: u64,
    iters: usize,
    layout_flat: &cg_archive::PageLayout,
    raw_flat: &[u8],
    layout_trans: &cg_archive::PageLayout,
    raw_trans: &[u8],
) {
    let tq_flat = tq_archive::encode_page(layout_flat, raw_flat).expect("encode TurboQuant flat");
    let tq_trans =
        tq_archive::encode_page(layout_trans, raw_trans).expect("encode TurboQuant transposed");
    let mut rng = SplitMix64::new(seed ^ 0x7000_0002);

    let mut tq_panics = 0usize;
    let mut tq_unexpected_ok = 0usize;
    let mut tq_targeted: Vec<(&str, Vec<u8>, usize)> = Vec::new();
    for cut in [0usize, 1, 4, 15, 16, 40, 79, tq_flat.bytes.len() - 1] {
        tq_targeted.push(("truncated", tq_flat.bytes[..cut].to_vec(), raw_flat.len()));
    }
    let mut tq_bad_magic = tq_flat.bytes.clone();
    tq_bad_magic[0] ^= 0x55;
    tq_targeted.push(("bad_magic", tq_bad_magic, raw_flat.len()));
    let mut tq_bad_ver = tq_flat.bytes.clone();
    tq_bad_ver[4] = 99;
    tq_targeted.push(("bad_version", tq_bad_ver, raw_flat.len()));
    let mut tq_nonzero_hdr = tq_flat.bytes.clone();
    tq_nonzero_hdr[7] = 1;
    tq_targeted.push(("nonzero_header_reserved", tq_nonzero_hdr, raw_flat.len()));
    let mut tq_nonzero_comp = tq_flat.bytes.clone();
    tq_nonzero_comp[16 + 23] = 1;
    tq_targeted.push((
        "nonzero_component_reserved",
        tq_nonzero_comp,
        raw_flat.len(),
    ));
    let mut tq_bad_flags = tq_flat.bytes.clone();
    tq_bad_flags[16 + 22] = 0x80;
    tq_targeted.push(("unknown_component_flags", tq_bad_flags, raw_flat.len()));
    let mut tq_huge_count = tq_flat.bytes.clone();
    tq_huge_count[6] = u8::MAX;
    tq_targeted.push(("huge_component_count", tq_huge_count, raw_flat.len()));
    let mut tq_overflow_k_ch = tq_flat.bytes.clone();
    tq_overflow_k_ch[16 + 60..16 + 64].copy_from_slice(&u32::MAX.to_le_bytes());
    tq_overflow_k_ch[16 + 8..16 + 12].copy_from_slice(&u32::MAX.to_le_bytes());
    tq_targeted.push(("overflow_k_channels", tq_overflow_k_ch, raw_flat.len()));
    let mut tq_overflow_layers = tq_flat.bytes.clone();
    tq_overflow_layers[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    tq_overflow_layers[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
    tq_targeted.push(("overflow_rows", tq_overflow_layers, raw_flat.len()));
    let mut tq_mismatched_key_bytes = tq_flat.bytes.clone();
    tq_mismatched_key_bytes[16 + 40..16 + 48].copy_from_slice(&u64::MAX.to_le_bytes());
    tq_targeted.push((
        "mismatched_key_bytes",
        tq_mismatched_key_bytes,
        raw_flat.len(),
    ));
    let mut tq_trailing = tq_flat.bytes.clone();
    tq_trailing.push(0x00);
    tq_targeted.push(("trailing_byte", tq_trailing, raw_flat.len()));
    tq_targeted.push((
        "mismatched_expected_len",
        tq_flat.bytes.clone(),
        raw_flat.len() + 4,
    ));

    for (_label, blob, expected_len) in &tq_targeted {
        let res = catch_unwind(AssertUnwindSafe(|| {
            let v = tq_archive::validate_archive(blob, *expected_len);
            let d = tq_archive::decode_page(blob, *expected_len);
            (v.is_err(), d.is_err())
        }));
        match res {
            Ok((v_err, d_err)) => {
                if !v_err || !d_err {
                    tq_unexpected_ok += 1;
                }
            }
            Err(_) => tq_panics += 1,
        }
    }
    let bad_window_res = catch_unwind(AssertUnwindSafe(|| {
        let r1 = tq_archive::decode_page_tokens(&tq_flat.bytes, raw_flat.len(), usize::MAX, 1);
        let r2 = tq_archive::decode_page_tokens(&tq_flat.bytes, raw_flat.len(), 0, 0);
        let r3 = tq_archive::validate_archive_layout(&tq_flat.bytes, layout_trans);
        (r1.is_err(), r2.is_err(), r3.is_err())
    }));
    match bad_window_res {
        Ok((e1, e2, e3)) => {
            if !e1 || !e2 || !e3 {
                tq_unexpected_ok += 1;
            }
        }
        Err(_) => tq_panics += 1,
    }

    for _ in 0..iters {
        let base = if rng.next_usize(2) == 0 {
            &tq_flat.bytes
        } else {
            &tq_trans.bytes
        };
        let mutated = mutate_archive_bytes(&mut rng, base);
        let res = catch_unwind(AssertUnwindSafe(|| {
            let _ = tq_archive::validate_archive(&mutated, raw_flat.len());
            let _ = tq_archive::decode_page(&mutated, raw_flat.len());
            let _ = tq_archive::validate_archive_layout(&mutated, layout_flat);
        }));
        if res.is_err() {
            tq_panics += 1;
        }
    }
    audit.check(
        "Case2.turboquant_archive_malformed_fuzz",
        tq_panics == 0 && tq_unexpected_ok == 0,
        format!("panics={tq_panics} unexpected_ok={tq_unexpected_ok} iters={iters}"),
    );
}

#[cfg(unix)]
fn audit_case_3_symlinks_and_tmp_toctou(
    audit: &mut SecurityAudit,
    seed: u64,
    payload_bytes: usize,
) {
    use std::os::unix::fs::symlink;

    let sandbox = ScopedTempDir::new("sec-fuzz-symlinks");
    let parent = sandbox.path();
    let cache_root = parent.join("cache");
    let manager = L3CacheManager::acquire(cache_root.clone(), StoreLimits::new(8 * 1024 * 1024, 0))
        .expect("acquire L3CacheManager");
    let tier = manager.tier_for_model(MODEL_ID.to_string(), STATE_ID.to_string(), 4096);
    let store = tier.store();

    let canary_seg_target = parent.join("canary_seg_symlink.bin");
    fs::write(&canary_seg_target, CANARY_SEG_BYTES).expect("write canary_seg_symlink.bin");
    let canary_seg_digest = segment_digest(CANARY_SEG_BYTES);
    let seg_link = cache_root
        .join("segments")
        .join(format!("{canary_seg_digest}.seg"));
    symlink(&canary_seg_target, &seg_link).expect("plant segment symlink");
    let seg_read = store.read_segment(&canary_seg_digest);
    let seg_exfiltrated = matches!(&seg_read, Ok(bytes) if bytes == CANARY_SEG_BYTES);
    let seg_canary_ok = canary_intact(&canary_seg_target, CANARY_SEG_BYTES);
    audit.check(
        "Case3.symlink_in_segments_never_returns_canary",
        !seg_exfiltrated && seg_canary_ok,
        format!(
            "exfiltrated={seg_exfiltrated} canary_intact={seg_canary_ok} read_ok={}",
            seg_read.is_ok(),
        ),
    );

    let canary_manifest_target = parent.join("canary_manifest_symlink.json");
    let fake_digest = "c".repeat(64);
    let fake_manifest = make_raw_manifest(MODEL_ID, STATE_ID, fake_digest.clone(), 0, Vec::new());
    let fake_manifest_bytes =
        serde_json::to_vec(&fake_manifest).expect("serialize canary manifest");
    fs::write(&canary_manifest_target, &fake_manifest_bytes).expect("write canary manifest");
    let man_link = cache_root
        .join("manifests")
        .join(format!("{fake_digest}.json"));
    symlink(&canary_manifest_target, &man_link).expect("plant manifest symlink");
    let man_read = store.load_manifest(&fake_digest);
    let man_canary_ok = canary_intact(&canary_manifest_target, &fake_manifest_bytes);
    audit.check(
        "Case3.symlink_in_manifests_never_reads_canary",
        man_read.is_err() && man_canary_ok,
        format!(
            "load_manifest_rejected={} canary_intact={man_canary_ok}",
            man_read.is_err(),
        ),
    );

    let canary_prefix_target = parent.join("canary_prefix_symlink.txt");
    fs::write(&canary_prefix_target, fake_digest.as_bytes()).expect("write canary prefix target");
    let ns_sym = l3_namespace_key("ns-symlink-file");
    let ns_sym_dir = cache_root
        .join("prefixes")
        .join(ns_sym.strip_prefix("blake3:").unwrap_or(&ns_sym));
    fs::create_dir_all(&ns_sym_dir).expect("create ns_sym_dir");
    let pfx_sym_link = ns_sym_dir.join(format!("{:012}-4444444444444444.key", 8u64));
    symlink(&canary_prefix_target, &pfx_sym_link).expect("plant prefix .key symlink");
    let pfx_read = store.manifest_for_prefix(&ns_sym, 8, "4444444444444444");
    let pfx_canary_ok = canary_intact(&canary_prefix_target, fake_digest.as_bytes());

    let external_ns_dir = parent.join("external_ns_dir");
    fs::create_dir_all(&external_ns_dir).expect("create external_ns_dir");
    let ns_dir_sym = l3_namespace_key("ns-symlink-dir");
    let ns_dir_link = cache_root
        .join("prefixes")
        .join(ns_dir_sym.strip_prefix("blake3:").unwrap_or(&ns_dir_sym));
    symlink(&external_ns_dir, &ns_dir_link).expect("plant prefix namespace dir symlink");
    let dir_link_res = store.link_prefix(&ns_dir_sym, 8, "5555555555555555", &fake_digest);
    let external_dir_empty = fs::read_dir(&external_ns_dir)
        .map(|mut it| it.next().is_none())
        .unwrap_or(false);
    audit.check(
        "Case3.symlink_in_prefixes_never_follows_canary",
        matches!(pfx_read, Err(_) | Ok(None))
            && pfx_canary_ok
            && dir_link_res.is_err()
            && external_dir_empty,
        format!(
            "pfx_read_returned_manifest={} pfx_canary_ok={pfx_canary_ok} dir_link_rejected={} external_dir_empty={external_dir_empty}",
            matches!(pfx_read, Ok(Some(_))),
            dir_link_res.is_err(),
        ),
    );

    let swap_payload_bytes = deterministic_bytes(seed ^ 0x5A49, payload_bytes);
    let swap_payload = ExactStatePayload::full_state(swap_payload_bytes.clone());
    let swap_tokens = vec![101i32, 102, 103, 104, 105, 106, 107, 108];
    tier.spill("ns-swap", &swap_tokens, &swap_payload, None, None)
        .expect("spill entry for post-open symlink swap");
    let loc = tier
        .locate_longest_at_least("ns-swap", &swap_tokens, 8, 1)
        .expect("locate spilled entry")
        .expect("spilled location");
    let canary_pack_target = parent.join("canary_pack_swap.bin");
    let pack_or_seg = first_file_with_ext(&cache_root.join("packs"), "pack")
        .or_else(|| first_file_with_ext(&cache_root.join("segments"), "seg"));
    let mut swap_exfiltrated = false;
    let mut swap_canary_ok = true;
    if let Some(target_file) = pack_or_seg {
        let original_bytes = fs::read(&target_file).expect("read original backing file");
        fs::write(&canary_pack_target, &original_bytes).expect("write canary pack copy");
        fs::remove_file(&target_file).expect("remove original backing file for swap");
        symlink(&canary_pack_target, &target_file).expect("plant post-open symlink swap");
        let restore_res = tier.load_bounded_for_restore(&loc, (payload_bytes * 2) as u64);
        swap_exfiltrated = restore_res.is_ok();
        swap_canary_ok = canary_intact(&canary_pack_target, &original_bytes);
    }
    audit.check(
        "Case3.post_open_pack_or_segment_symlink_swap_rejected",
        !swap_exfiltrated && swap_canary_ok,
        format!("exfiltrated={swap_exfiltrated} canary_intact={swap_canary_ok}"),
    );

    let trap_root = parent.join("cache-tmp-trap");
    let trap_store = HandoffSegmentStore::open_with_limits(
        trap_root.clone(),
        StoreLimits::new(8 * 1024 * 1024, 0),
    )
    .expect("open trap store");
    let canary_tmp_target = parent.join("canary_tmp_trap.bin");
    fs::write(&canary_tmp_target, CANARY_TMP_BYTES).expect("write canary_tmp_trap.bin");
    let pid = std::process::id();
    let trap_seg_dir = trap_root.join("segments");
    for counter in 0..1024u64 {
        let trap_link = trap_seg_dir.join(format!(".tmp-{pid}-{counter}"));
        let _ = symlink(&canary_tmp_target, &trap_link);
    }
    let attacker_data = b"CLOBBERED_VIA_PREDICTABLE_TMP_SYMLINK_TOCTOU";
    let _put_res = trap_store.put_segment(attacker_data);
    let tmp_canary_ok = canary_intact(&canary_tmp_target, CANARY_TMP_BYTES);
    audit.check(
        "Case3.predictable_tempfile_symlink_trap_never_clobbers_canary",
        tmp_canary_ok,
        format!(
            "canary_intact={tmp_canary_ok} canary_bytes_len={}",
            fs::read(&canary_tmp_target).map(|b| b.len()).unwrap_or(0),
        ),
    );
}

#[cfg(not(unix))]
fn audit_case_3_symlinks_and_tmp_toctou(
    audit: &mut SecurityAudit,
    _seed: u64,
    _payload_bytes: usize,
) {
    audit.check(
        "Case3.unix_symlink_probes_skipped_non_unix",
        true,
        "non-unix target",
    );
}

fn base_identity_params<'a>() -> ExactStateIdentityParams<'a> {
    ExactStateIdentityParams {
        model_id: "org/model",
        model_revision: Some("rev1"),
        model_file: Some("model.gguf"),
        manifest_sha256: Some("1111"),
        source_model_sha256: Some("2222"),
        package_ref: Some("pkg"),
        load_mode: "runtime-slice",
        cache_type_k: "f16",
        cache_type_v: "f16",
        flash_attn_type: Default::default(),
        n_gpu_layers: 32,
        backend_device: Some("metal0"),
        layer_start: 0,
        layer_end: 32,
        ctx_size: 4096,
        lane_count: 1,
        payload_kind: "full-state",
    }
}

fn audit_case_4_identity_and_resource_exhaustion(audit: &mut SecurityAudit) {
    let split_tok = i32::from_le_bytes(*b"ABCD");
    let pfx_a = l3_prefix_key("ns", &[split_tok, 7]);
    let pfx_b = l3_prefix_key("nsABCD", &[7]);
    let ns_a = l3_namespace_key("a:b");
    let ns_b = l3_namespace_key("a/b");
    let ns_c = l3_namespace_key("a\0b");
    audit.check(
        "Case4.l3_prefix_and_namespace_key_collision_free",
        pfx_a != pfx_b && ns_a != ns_b && ns_b != ns_c && ns_a != ns_c,
        format!(
            "prefix_boundary_collided={} ns_distinct={}",
            pfx_a == pfx_b,
            ns_a != ns_b && ns_b != ns_c && ns_a != ns_c,
        ),
    );

    let l2_nul_a = l2_cache_key("a\0b", "c", "ns", &[1, 2, 3]);
    let l2_nul_b = l2_cache_key("a", "b\0c", "ns", &[1, 2, 3]);
    let l2_split_a = l2_cache_key("ab", "c", "ns", &[1]);
    let l2_split_b = l2_cache_key("a", "bc", "ns", &[1]);
    audit.check(
        "Case4.l2_cache_key_delimiter_collision_free",
        l2_nul_a != l2_nul_b && l2_split_a != l2_split_b,
        format!(
            "nul_delimiter_collided={} boundary_split_collided={}",
            l2_nul_a == l2_nul_b,
            l2_split_a == l2_split_b,
        ),
    );

    let mut id_load_a = base_identity_params();
    id_load_a.load_mode = "ab";
    id_load_a.cache_type_k = "c";
    let mut id_load_b = base_identity_params();
    id_load_b.load_mode = "a";
    id_load_b.cache_type_k = "bc";
    let load_collided = exact_state_identity(&id_load_a) == exact_state_identity(&id_load_b);

    let mut id_slash_a = base_identity_params();
    id_slash_a.cache_type_k = "f16/q8";
    id_slash_a.cache_type_v = "f16";
    let mut id_slash_b = base_identity_params();
    id_slash_b.cache_type_k = "f16";
    id_slash_b.cache_type_v = "q8/f16";
    let slash_collided = exact_state_identity(&id_slash_a) == exact_state_identity(&id_slash_b);

    let mut id_tag_a = base_identity_params();
    id_tag_a.model_revision = Some("rfile:=f");
    id_tag_a.model_file = Some("g");
    let mut id_tag_b = base_identity_params();
    id_tag_b.model_revision = Some("r");
    id_tag_b.model_file = Some("ffile:=g");
    let tag_collided = exact_state_identity(&id_tag_a) == exact_state_identity(&id_tag_b);

    let act_neg_collided = activation_page_id("page:1", -1) == activation_page_id("page:1", 0);

    audit.check(
        "Case4.identity_builders_delimiter_collision_free",
        !load_collided && !slash_collided && !tag_collided && !act_neg_collided,
        format!(
            "load_k_collided={load_collided} slash_kv_collided={slash_collided} tag_injection_collided={tag_collided} neg_width_collided={act_neg_collided}",
        ),
    );

    let table = Arc::new(InflightFillTable::default());
    let mut leaders = Vec::with_capacity(64);
    let mut all_claimed = true;
    for i in 0..64 {
        let key = format!("tenant-{i}:manifest-{i}");
        match table.acquire_or_subscribe(&key) {
            FillAcquireOutcome::Claimed(leader) => leaders.push(leader),
            _ => all_claimed = false,
        }
    }
    let saturated_65 = matches!(
        table.acquire_or_subscribe("tenant-victim:manifest-64"),
        FillAcquireOutcome::Saturated
    );
    let sat_count_ok = table.saturated_count() == 1;
    let cross_tenant_isolated = matches!(
        table.acquire_or_subscribe("tenant-1:manifest-0"),
        FillAcquireOutcome::Saturated
    );
    let subscribed_existing = table.acquire_or_subscribe("tenant-0:manifest-0");
    let waiter_status = match subscribed_existing {
        FillAcquireOutcome::InFlight(waiter) => {
            let ready = Arc::new(Barrier::new(2));
            let ready_bg = Arc::clone(&ready);
            let handle = thread::spawn(move || {
                ready_bg.wait();
                waiter.wait_until(Some(Instant::now() + Duration::from_secs(2)), None)
            });
            ready.wait();
            let leader_1 = leaders.remove(1);
            leader_1.abort();
            let leader_0 = leaders.remove(0);
            leader_0.complete();
            handle.join().expect("join inflight waiter")
        }
        _ => FillWaitStatus::TimedOut,
    };
    let reclaimed_after_drop = matches!(
        table.acquire_or_subscribe("tenant-victim:manifest-64"),
        FillAcquireOutcome::Claimed(_)
    );
    for leader in leaders {
        leader.complete();
    }
    let recovered_empty = table.is_empty();
    audit.check(
        "Case4.inflight_fill_table_saturation_isolation_and_recovery",
        all_claimed
            && saturated_65
            && sat_count_ok
            && cross_tenant_isolated
            && waiter_status == FillWaitStatus::Completed
            && reclaimed_after_drop
            && recovered_empty,
        format!(
            "all_claimed={all_claimed} saturated_65={saturated_65} sat_count={} cross_tenant_isolated={cross_tenant_isolated} waiter={waiter_status:?} reclaimed={reclaimed_after_drop} empty={recovered_empty}",
            table.saturated_count(),
        ),
    );

    let token = CancellationToken::new();
    let fired_live = Arc::new(AtomicUsize::new(0));
    let fired_dropped = Arc::new(AtomicUsize::new(0));
    let total_waiters = 2048usize;
    let mut live_guards = Vec::with_capacity(total_waiters / 2);
    let mut drop_guards = Vec::with_capacity(total_waiters / 2);
    for i in 0..total_waiters {
        if i % 2 == 0 {
            let c = Arc::clone(&fired_live);
            if let Some(g) = token.register_sync_wakeup(move || {
                c.fetch_add(1, Ordering::Relaxed);
            }) {
                live_guards.push(g);
            }
        } else {
            let c = Arc::clone(&fired_dropped);
            if let Some(g) = token.register_sync_wakeup(move || {
                c.fetch_add(1, Ordering::Relaxed);
            }) {
                drop_guards.push(g);
            }
        }
    }
    drop(drop_guards);
    let dropped_refcount_clean = Arc::strong_count(&fired_dropped) == 1;
    token.cancel_with_reason(StreamCancelReason::ClientDisconnected);
    let post_cancel_rejected = token.register_sync_wakeup(|| {}).is_none();
    drop(live_guards);
    let live_refcount_clean = Arc::strong_count(&fired_live) == 1;

    let storm_token = CancellationToken::new();
    let storm_fired = Arc::new(AtomicUsize::new(0));
    let storm_barrier = Arc::new(Barrier::new(5));
    let mut storm_threads = Vec::with_capacity(4);
    for _ in 0..4 {
        let tok = storm_token.clone();
        let bar = Arc::clone(&storm_barrier);
        let cnt = Arc::clone(&storm_fired);
        storm_threads.push(thread::spawn(move || {
            bar.wait();
            let mut held = Vec::with_capacity(64);
            for i in 0..256 {
                let c = Arc::clone(&cnt);
                if let Some(g) = tok.register_sync_wakeup(move || {
                    c.fetch_add(1, Ordering::Relaxed);
                }) && i % 3 == 0
                {
                    held.push(g);
                }
            }
            drop(held);
        }));
    }
    storm_barrier.wait();
    storm_token.cancel_with_reason(StreamCancelReason::DeadlineExceeded);
    for h in storm_threads {
        h.join().expect("join cancel storm worker");
    }
    let storm_refcount_clean = Arc::strong_count(&storm_fired) == 1;

    audit.check(
        "Case4.cancellation_token_waiter_storm_and_cleanup",
        fired_live.load(Ordering::Relaxed) == total_waiters / 2
            && fired_dropped.load(Ordering::Relaxed) == 0
            && dropped_refcount_clean
            && live_refcount_clean
            && post_cancel_rejected
            && storm_refcount_clean,
        format!(
            "live_fired={}/{} dropped_fired={} dropped_rc1={dropped_refcount_clean} live_rc1={live_refcount_clean} post_cancel_none={post_cancel_rejected} storm_rc1={storm_refcount_clean}",
            fired_live.load(Ordering::Relaxed),
            total_waiters / 2,
            fired_dropped.load(Ordering::Relaxed),
        ),
    );
}

pub(crate) fn run_security_fuzz(scale: &SecurityFuzzScale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    let clock = MonotonicClock::new();
    let seed = resolve_seed();
    let mut rng = SplitMix64::new(seed);

    let mut audit = SecurityAudit::default();
    audit_case_1_path_traversal(&mut audit);
    audit_case_2_oom_and_archive_bombs(&mut audit, seed, scale.iters);
    audit_case_3_symlinks_and_tmp_toctou(&mut audit, seed, scale.payload_bytes);
    audit_case_4_identity_and_resource_exhaustion(&mut audit);

    let loop_sandbox = ScopedTempDir::new("sec-fuzz-loop");
    let loop_parent = loop_sandbox.path();
    let loop_cache_root = loop_parent.join("cache");
    let loop_store = HandoffSegmentStore::open_with_limits(
        loop_cache_root.clone(),
        StoreLimits::new(4 * 1024 * 1024, 0),
    )
    .expect("open loop store");
    let loop_canary = loop_parent.join("loop_canary.json");
    fs::write(&loop_canary, CANARY_JSON_BYTES).expect("write loop_canary.json");

    let (layout, raw) = build_archive_test_fixtures(false);
    let cg_seed = cg_archive::encode_page(&layout, &raw).expect("encode loop CacheGen seed");
    let tq_seed = tq_archive::encode_page(&layout, &raw).expect("encode loop TurboQuant seed");
    let inflight = Arc::new(InflightFillTable::default());

    let mut seen_l2_keys: HashMap<String, (String, String)> = HashMap::new();
    let mut path_probes = 0u64;
    let mut archive_mutations = 0u64;
    let mut archive_panics = 0u64;
    let mut loop_canary_violations = 0u64;
    let mut loop_identity_collisions = 0u64;

    let mut ring = SampleRing::new(nz(scale.iters.max(1)));
    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();

    for step in 0..scale.iters {
        let t0 = clock.now();
        match rng.next_usize(4) {
            0 => {
                path_probes += 1;
                let probe = match rng.next_usize(4) {
                    0 => format!("../../loop_probe_{step}"),
                    1 => format!("ns\0{step}"),
                    2 => format!("a/../../loop_nested_{step}"),
                    _ => "../../loop_canary".to_string(),
                };
                let _ = loop_store.load_manifest(&probe);
                let _ = loop_store.read_segment(&probe);
                if !canary_intact(&loop_canary, CANARY_JSON_BYTES) {
                    loop_canary_violations += 1;
                }
            }
            1 => {
                archive_mutations += 1;
                let use_cg = rng.next_usize(2) == 0;
                let mut mutated = if use_cg {
                    cg_seed.bytes.clone()
                } else {
                    tq_seed.bytes.clone()
                };
                let pos = rng.next_usize(mutated.len());
                mutated[pos] ^= 1u8 << rng.next_usize(8);
                if rng.next_usize(3) == 0 {
                    let cut = rng.next_usize(mutated.len());
                    mutated.truncate(cut);
                }
                let res = catch_unwind(AssertUnwindSafe(|| {
                    if use_cg {
                        let _ = cg_archive::validate_archive(&mutated, raw.len());
                        let _ = cg_archive::decode_page(&mutated, raw.len());
                    } else {
                        let _ = tq_archive::validate_archive(&mutated, raw.len());
                        let _ = tq_archive::decode_page(&mutated, raw.len());
                    }
                }));
                if res.is_err() {
                    archive_panics += 1;
                }
            }
            2 => {
                let sep = ["", ":", "/", "\0"][rng.next_usize(4)];
                let m = format!("m{step}{sep}x");
                let s = format!("s{sep}{step}");
                let k = l2_cache_key(&m, &s, "loop-ns", &[step as i32]);
                if let Some(prev) = seen_l2_keys.insert(k, (m.clone(), s.clone()))
                    && prev != (m, s)
                {
                    loop_identity_collisions += 1;
                }
            }
            _ => {
                let key = format!("loop-key-{}", rng.next_usize(8));
                if let FillAcquireOutcome::Claimed(leader) = inflight.acquire_or_subscribe(&key) {
                    let tok = CancellationToken::new();
                    let _guard = tok.register_sync_wakeup(|| {});
                    tok.cancel();
                    if rng.next_usize(2) == 0 {
                        leader.complete();
                    } else {
                        leader.abort();
                    }
                }
                assert!(
                    inflight.is_empty(),
                    "inflight table leaked claim in fuzz loop"
                );
            }
        }
        ring.record(clock.delta_ns(t0, clock.now()));
    }
    let wall_ns = clock.delta_ns(wall_start, clock.now());

    audit.check(
        "FuzzLoop.no_panics_or_canary_violations",
        archive_panics == 0 && loop_canary_violations == 0,
        format!(
            "archive_panics={archive_panics} loop_canary_violations={loop_canary_violations} loop_identity_collisions={loop_identity_collisions}",
        ),
    );

    eprintln!(
        "\n=== Security Fuzzer Audit (seed=0x{seed:016x}) ===\nPASSED ({}):\n{}\nFAILED ({}):\n{}\nFUZZ LOOP: iters={} path_probes={path_probes} archive_mutations={archive_mutations} archive_panics={archive_panics} loop_canary_violations={loop_canary_violations} loop_identity_collisions={loop_identity_collisions}\n",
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
        scale.iters,
    );

    assert!(
        audit.failures.is_empty(),
        "security fuzzer failures ({}):\n{}",
        audit.failures.len(),
        audit.failures.join("\n")
    );

    let arm = ArmReport {
        arm: "security_fuzz".to_string(),
        working_set_bytes: scale.payload_bytes * 16,
        latency: ring.summarize(wall_ns, scale.iters as u64),
        counters: counters.finish(scale.iters as u64, wall_ns),
        detail: json!({
            "seed": format!("0x{seed:016x}"),
            "iters": scale.iters,
            "path_probes": path_probes,
            "archive_mutations": archive_mutations,
            "archive_panics": archive_panics,
            "loop_canary_violations": loop_canary_violations,
            "loop_identity_collisions": loop_identity_collisions,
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
        test: "security_fuzz".to_string(),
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
