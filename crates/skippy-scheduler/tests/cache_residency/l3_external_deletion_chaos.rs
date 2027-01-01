use std::fs;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::json;
use skippy_cache::disk_policy::{DiskCacheBudget, acquire_disk_cache};
use skippy_cache::{
    CacheBlobStore, ExactStatePayload, ExactStatePayloadKind, FillAcquireOutcome, FillWaitStatus,
    HandoffManifest, HandoffSegmentRef, L2Origin, L2Tier, L3CacheManager, L3EffectiveState,
    L3EffectiveStatus, L3RestoreInvalidation, L3StateReason, L3Tier, SegmentCodecIdentity,
    StoreLimits, UnifiedRadixCache, l2_cache_key, l3_namespace_key, l3_prefix_key, segment_digest,
};

use super::clock::{MonotonicClock, SampleRing};
use super::counters::HardwareCounterSession;
use super::metrics::{ArmReport, BenchmarkReport, ThresholdSpec};
use super::platform::{
    CacheTopology, ScopedTempDir, ThreadRole, apply_thread_placement, deterministic_bytes,
};

const MODEL_ID: &str = "ext-del-chaos-model";
const STATE_ID: &str = "ext-del-chaos-state";
const DEFAULT_SEED: u64 = 0xDE1E_7E00_CA5E_5A0F;
const NAMESPACES: [&str; 2] = ["ns-ext-a", "ns-ext-b"];

pub(crate) struct ExternalDeletionChaosScale {
    pub(crate) mode: &'static str,
    pub(crate) iters: usize,
    pub(crate) payload_bytes: usize,
}

impl ExternalDeletionChaosScale {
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

fn open_test_l3(label: &str, budget_bytes: u64) -> (ScopedTempDir, L3CacheManager, L3Tier) {
    let tempdir = ScopedTempDir::new(label);
    let manager = acquire_disk_cache(tempdir.path(), DiskCacheBudget::Auto, 0)
        .expect("acquire auto disk cache")
        .expect("auto disk cache open");
    manager
        .update_limits(StoreLimits::new(budget_bytes, 0))
        .expect("set L3 budget");
    let tier = manager.tier_for_model(MODEL_ID.to_string(), STATE_ID.to_string(), 4096);
    (tempdir, manager, tier)
}

fn first_file_with_ext(dir: &Path, ext: &str) -> Option<std::path::PathBuf> {
    fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|e| e == ext))
}

#[derive(Default)]
struct ChaosAudit {
    passed: Vec<String>,
    failures: Vec<String>,
}

impl ChaosAudit {
    fn check(&mut self, id: &str, ok: bool, detail: impl Into<String>) {
        let msg = format!("{id}: {}", detail.into());
        if ok {
            self.passed.push(msg);
        } else {
            self.failures.push(msg);
        }
    }
}

fn audit_case_a(audit: &mut ChaosAudit, seed: u64, payload_bytes: usize) {
    let (_tmp, manager, l3) = open_test_l3("ext-del-case-a", 1024 * 1024);
    let tokens = vec![10, 11, 12, 13];
    let bytes = deterministic_bytes(seed ^ 0xA001, payload_bytes);
    let payload = ExactStatePayload::full_state(bytes.clone());

    let key = l3
        .spill("ns-a", &tokens, &payload, None, None)
        .expect("case A initial spill");
    let loc = l3
        .locate_longest("ns-a", &tokens, 8)
        .expect("case A locate")
        .expect("case A hit");

    let manifest_path = manager.root().join("manifests").join(format!("{key}.json"));
    fs::remove_file(&manifest_path).expect("delete single manifest");

    let load_err = l3
        .load_bounded_for_restore(&loc, payload_bytes as u64)
        .err()
        .expect("deleted manifest must fail load");
    audit.check(
        "CaseA.load_missing_manifest_is_invalidation",
        matches!(
            load_err.downcast_ref::<L3RestoreInvalidation>(),
            Some(L3RestoreInvalidation::MissingManifest(_))
        ),
        format!("err={load_err:#}"),
    );

    let shape_res = l3.restore_shape(&loc);
    audit.check(
        "CaseA.restore_shape_errors_without_panic",
        shape_res.is_err(),
        format!("res={shape_res:?}"),
    );

    let inv_res = l3.invalidate_manifest(&key);
    audit.check(
        "CaseA.invalidate_manifest_returns_ok_false",
        matches!(inv_res, Ok(false)),
        format!("res={inv_res:?}"),
    );

    let locate_after = l3.locate_longest_at_least("ns-a", &tokens, 8, 1);
    audit.check(
        "CaseA.locate_prunes_dangling_prefix_link_and_misses",
        matches!(locate_after, Ok(None)),
        format!("res={locate_after:?}"),
    );

    let res_spill = l3.spill("ns-a", &tokens, &payload, None, None);
    let recovered = res_spill.is_ok()
        && l3
            .locate_longest("ns-a", &tokens, 8)
            .ok()
            .flatten()
            .and_then(|l| l3.load(&l).ok())
            .is_some_and(|fill| payload_bytes_vec(&fill.payload) == bytes);
    audit.check(
        "CaseA.respill_and_reload_recovers",
        recovered,
        format!(
            "spill={res_spill:?}, status={:?}",
            manager.effective_status()
        ),
    );
}

fn audit_case_b(audit: &mut ChaosAudit, seed: u64, payload_bytes: usize) {
    // B1: Packed .pack deleted externally while manifest + pack-index remain.
    {
        let (_tmp, manager, l3) = open_test_l3("ext-del-case-b1", 1024 * 1024);
        let tokens = vec![20, 21, 22, 23];
        let bytes = deterministic_bytes(seed ^ 0xB001, payload_bytes);
        let payload = ExactStatePayload::full_state(bytes.clone());
        l3.spill("ns-b1", &tokens, &payload, None, None)
            .expect("B1 spill");
        let loc = l3
            .locate_longest("ns-b1", &tokens, 8)
            .expect("B1 locate")
            .expect("B1 hit");
        let pack =
            first_file_with_ext(&manager.root().join("packs"), "pack").expect("pack file exists");
        fs::remove_file(&pack).expect("delete .pack file");

        let err = l3
            .load_bounded_for_restore(&loc, payload_bytes as u64)
            .err()
            .expect("deleted .pack must fail load");
        audit.check(
            "CaseB1.deleted_pack_returns_L3RestoreInvalidation",
            err.is::<L3RestoreInvalidation>(),
            format!(
                "is_invalidation={}, err={err:#}",
                err.is::<L3RestoreInvalidation>()
            ),
        );

        let respill = l3.spill("ns-b1", &tokens, &payload, None, None);
        let reload_ok = respill.is_ok()
            && l3
                .locate_longest("ns-b1", &tokens, 8)
                .ok()
                .flatten()
                .and_then(|l| l3.load(&l).ok())
                .is_some_and(|fill| payload_bytes_vec(&fill.payload) == bytes);
        audit.check(
            "CaseB1.respill_after_deleted_pack_recovers",
            reload_ok,
            format!("respill={respill:?}"),
        );
    }

    // B2: Packed .pack truncated mid-segment externally while manifest remains.
    {
        let (_tmp, manager, l3) = open_test_l3("ext-del-case-b2", 1024 * 1024);
        let tokens = vec![24, 25, 26, 27];
        let bytes = deterministic_bytes(seed ^ 0xB002, payload_bytes);
        let payload = ExactStatePayload::full_state(bytes.clone());
        l3.spill("ns-b2", &tokens, &payload, None, None)
            .expect("B2 spill");
        let loc = l3
            .locate_longest("ns-b2", &tokens, 8)
            .expect("B2 locate")
            .expect("B2 hit");
        let pack =
            first_file_with_ext(&manager.root().join("packs"), "pack").expect("pack file exists");
        fs::write(&pack, &bytes[..16]).expect("truncate .pack to 16 bytes");

        // Before reading, test whether a concurrent spill of the exact same
        // bytes gets fooled by `location_is_present` checking `offset < len`.
        let respill_before_read = l3.spill("ns-b2-dup", &tokens, &payload, None, None);
        audit.check(
            "CaseB2.spill_with_truncated_pack_does_not_trust_partial_pack",
            respill_before_read.is_ok(),
            format!("respill_before_read={respill_before_read:?}"),
        );

        // Re-truncate to verify read path invalidation.
        if let Some(pack2) = first_file_with_ext(&manager.root().join("packs"), "pack") {
            let _ = fs::write(&pack2, &bytes[..16]);
        }
        let err = l3
            .load_bounded_for_restore(&loc, payload_bytes as u64)
            .err()
            .expect("truncated .pack must fail load");
        audit.check(
            "CaseB2.truncated_pack_returns_L3RestoreInvalidation_Corrupt",
            matches!(
                err.downcast_ref::<L3RestoreInvalidation>(),
                Some(L3RestoreInvalidation::Corrupt(_))
            ),
            format!("err={err:#}"),
        );
    }

    // B3: pack-indexes/<key>.json truncated/corrupted externally.
    {
        let (_tmp, manager, l3) = open_test_l3("ext-del-case-b3", 1024 * 1024);
        let tokens = vec![28, 29, 30, 31];
        let bytes = deterministic_bytes(seed ^ 0xB003, payload_bytes);
        let payload = ExactStatePayload::full_state(bytes);
        let key = l3
            .spill("ns-b3", &tokens, &payload, None, None)
            .expect("B3 spill");
        let loc = l3
            .locate_longest("ns-b3", &tokens, 8)
            .expect("B3 locate")
            .expect("B3 hit");
        let idx_path = manager
            .root()
            .join("pack-indexes")
            .join(format!("{key}.json"));
        fs::write(&idx_path, b"{truncated-index").expect("corrupt pack-index");

        let err = l3
            .load_bounded_for_restore(&loc, payload_bytes as u64)
            .err()
            .expect("corrupt pack-index must fail load");
        audit.check(
            "CaseB3.corrupt_pack_index_returns_L3RestoreInvalidation",
            err.is::<L3RestoreInvalidation>(),
            format!(
                "is_invalidation={}, err={err:#}",
                err.is::<L3RestoreInvalidation>()
            ),
        );
    }

    // B4: Loose segment file deleted externally while manifest remains.
    {
        let (_tmp, manager, l3) = open_test_l3("ext-del-case-b4", 1024 * 1024);
        let tokens = vec![32, 33, 34, 35];
        let bytes = deterministic_bytes(seed ^ 0xB004, 4096);
        let stored = l3.store().put_segment(&bytes).expect("put loose segment");
        let mut manifest = HandoffManifest::new_for_model(
            MODEL_ID.to_string(),
            STATE_ID.to_string(),
            "full-state".to_string(),
        );
        manifest.token_count = tokens.len() as u64;
        manifest.total_bytes = bytes.len() as u64;
        manifest.payload_digest = segment_digest(&bytes);
        manifest.segments.push(HandoffSegmentRef {
            index: 0,
            offset: 0,
            bytes: bytes.len() as u64,
            digest: stored.digest.clone(),
            codec_identity: Some(SegmentCodecIdentity::raw(bytes.len() as u64)),
            meta_json: None,
        });
        l3.store().commit(&manifest).expect("commit loose manifest");
        l3.store()
            .link_prefix(
                &l3_namespace_key("ns-b4"),
                tokens.len() as u64,
                &l3_prefix_key("ns-b4", &tokens),
                &manifest.payload_digest,
            )
            .expect("link loose prefix");
        drop(stored);
        let loc = l3
            .locate_longest("ns-b4", &tokens, 8)
            .expect("B4 locate")
            .expect("B4 hit");
        let seg_path = manager
            .root()
            .join("segments")
            .join(format!("{}.seg", manifest.segments[0].digest));
        fs::remove_file(&seg_path).expect("delete loose .seg file");

        let err = l3
            .load_bounded_for_restore(&loc, bytes.len() as u64)
            .err()
            .expect("deleted loose .seg must fail load");
        audit.check(
            "CaseB4.deleted_loose_segment_returns_L3RestoreInvalidation",
            err.is::<L3RestoreInvalidation>(),
            format!(
                "is_invalidation={}, err={err:#}",
                err.is::<L3RestoreInvalidation>()
            ),
        );
    }
}

fn audit_case_c(audit: &mut ChaosAudit, seed: u64, payload_bytes: usize) {
    let (_tmp, manager, l3) = open_test_l3("ext-del-case-c", 1024 * 1024);
    let tokens = vec![40, 41, 42, 43];
    let bytes = deterministic_bytes(seed ^ 0xC001, payload_bytes);
    let payload = ExactStatePayload::full_state(bytes.clone());
    l3.spill("ns-c", &tokens, &payload, None, None)
        .expect("case C spill");

    fs::remove_dir_all(manager.root().join("prefixes")).expect("delete prefixes dir");

    let locate = l3.locate_longest_at_least("ns-c", &tokens, 8, 1);
    audit.check(
        "CaseC.locate_after_prefixes_deleted_is_clean_miss",
        matches!(locate, Ok(None)),
        format!("locate={locate:?}"),
    );

    let usage = manager.usage();
    audit.check(
        "CaseC.usage_after_prefixes_deleted_succeeds",
        usage.is_ok(),
        format!("usage={usage:?}"),
    );

    let prune = manager.prune_to(0);
    audit.check(
        "CaseC.prune_after_prefixes_deleted_succeeds",
        prune.is_ok(),
        format!("prune={prune:?}"),
    );

    let respill = l3.spill("ns-c", &tokens, &payload, None, None);
    let reload_ok = respill.is_ok()
        && l3
            .locate_longest("ns-c", &tokens, 8)
            .ok()
            .flatten()
            .and_then(|l| l3.load(&l).ok())
            .is_some_and(|fill| payload_bytes_vec(&fill.payload) == bytes);
    audit.check(
        "CaseC.spill_recreates_prefixes_and_recovers",
        reload_ok && manager.effective_status() == L3EffectiveStatus::default(),
        format!(
            "respill={respill:?}, status={:?}",
            manager.effective_status()
        ),
    );
}

fn audit_case_d(audit: &mut ChaosAudit, seed: u64, payload_bytes: usize) {
    for (idx, subdir) in ["manifests", "segments", "packs", "pack-indexes"]
        .iter()
        .enumerate()
    {
        let (_tmp, manager, l3) = open_test_l3(&format!("ext-del-case-d-{subdir}"), 1024 * 1024);
        let tokens = vec![50 + idx as i32, 51, 52, 53];
        let bytes1 = deterministic_bytes(seed ^ 0xD000 ^ (idx as u64 + 1), payload_bytes);
        let payload1 = ExactStatePayload::full_state(bytes1);
        l3.spill("ns-d", &tokens, &payload1, None, None)
            .expect("case D initial spill");

        fs::remove_dir_all(manager.root().join(subdir)).expect("delete subdir");

        let locate = l3.locate_longest_at_least("ns-d", &tokens, 8, 1);
        audit.check(
            &format!("CaseD.{subdir}.locate_does_not_error"),
            locate.is_ok(),
            format!("locate={locate:?}"),
        );

        let usage = manager.usage();
        audit.check(
            &format!("CaseD.{subdir}.usage_succeeds"),
            usage.is_ok(),
            format!("usage={usage:?}"),
        );

        let prune = manager.prune_to(0);
        audit.check(
            &format!("CaseD.{subdir}.prune_to_succeeds"),
            prune.is_ok(),
            format!("prune={prune:?}"),
        );

        let tokens2 = vec![60 + idx as i32, 61, 62, 63];
        let bytes2 = deterministic_bytes(seed ^ 0xD100 ^ (idx as u64 + 1), payload_bytes);
        let payload2 = ExactStatePayload::full_state(bytes2.clone());
        let spill2 = l3.spill("ns-d", &tokens2, &payload2, None, None);
        let spill2_ok = spill2.is_ok()
            && l3
                .locate_longest("ns-d", &tokens2, 8)
                .ok()
                .flatten()
                .and_then(|l| l3.load(&l).ok())
                .is_some_and(|fill| payload_bytes_vec(&fill.payload) == bytes2);
        audit.check(
            &format!("CaseD.{subdir}.subsequent_spill_recreates_subdir_and_succeeds"),
            spill2_ok,
            format!("spill2={spill2:?}, status={:?}", manager.effective_status()),
        );
    }
}

fn audit_case_e(audit: &mut ChaosAudit, seed: u64, payload_bytes: usize) {
    let (_tmp, manager, l3) = open_test_l3("ext-del-case-e", 1024 * 1024);
    let tokens = vec![70, 71, 72, 73];
    let bytes = deterministic_bytes(seed ^ 0xE001, payload_bytes);
    let payload = ExactStatePayload::full_state(bytes.clone());
    let key = l3
        .spill("ns-e", &tokens, &payload, None, None)
        .expect("case E initial spill");
    let loc = l3
        .locate_longest("ns-e", &tokens, 8)
        .expect("case E locate")
        .expect("case E hit");

    fs::remove_dir_all(manager.root()).expect("delete entire L3 root");

    let locate = l3.locate_longest_at_least("ns-e", &tokens, 8, 1);
    audit.check(
        "CaseE.locate_after_root_deleted_is_clean_miss",
        matches!(locate, Ok(None)),
        format!("locate={locate:?}"),
    );

    let shape = l3.restore_shape(&loc);
    audit.check(
        "CaseE.restore_shape_errors_without_panic",
        shape.is_err(),
        format!("shape={shape:?}"),
    );

    let load_err = l3
        .load_bounded_for_restore(&loc, payload_bytes as u64)
        .err()
        .expect("load after root deleted must error");
    audit.check(
        "CaseE.load_after_root_deleted_is_L3RestoreInvalidation_MissingManifest",
        matches!(
            load_err.downcast_ref::<L3RestoreInvalidation>(),
            Some(L3RestoreInvalidation::MissingManifest(_))
        ),
        format!("err={load_err:#}"),
    );

    let inv = l3.invalidate_manifest(&key);
    audit.check(
        "CaseE.invalidate_manifest_returns_ok_false",
        matches!(inv, Ok(false)),
        format!("inv={inv:?}"),
    );

    let usage = manager.usage();
    audit.check(
        "CaseE.usage_after_root_deleted_succeeds",
        usage.is_ok(),
        format!("usage={usage:?}"),
    );

    let prune = manager.prune_to(0);
    audit.check(
        "CaseE.prune_after_root_deleted_succeeds",
        prune.is_ok(),
        format!("prune={prune:?}"),
    );

    let spill2 = l3.spill("ns-e", &tokens, &payload, None, None);
    let spill2_ok = spill2.is_ok()
        && l3
            .locate_longest("ns-e", &tokens, 8)
            .ok()
            .flatten()
            .and_then(|l| l3.load(&l).ok())
            .is_some_and(|fill| payload_bytes_vec(&fill.payload) == bytes);
    audit.check(
        "CaseE.subsequent_spill_recreates_root_and_recovers",
        spill2_ok,
        format!("spill2={spill2:?}, status={:?}", manager.effective_status()),
    );
}

fn audit_case_f(audit: &mut ChaosAudit, seed: u64, payload_bytes: usize) {
    // F1: L3CacheManager::effective_status() recovery after transient storage error.
    {
        let (_tmp, manager, l3) = open_test_l3("ext-del-case-f1", 1024 * 1024);
        let tokens1 = vec![80, 81, 82];
        let payload1 =
            ExactStatePayload::full_state(deterministic_bytes(seed ^ 0xF001, payload_bytes));
        let tokens2 = vec![83, 84, 85];
        let payload2 =
            ExactStatePayload::full_state(deterministic_bytes(seed ^ 0xF002, payload_bytes));

        fs::remove_dir_all(manager.root().join("packs")).expect("remove packs");
        let _ = l3.spill("ns-f1", &tokens1, &payload1, None, None);
        let degraded = manager.effective_status();
        audit.check(
            "CaseF1.missing_subdir_transitions_to_degraded_storage_error",
            degraded
                == L3EffectiveStatus {
                    state: L3EffectiveState::Degraded,
                    reason: Some(L3StateReason::StorageError),
                },
            format!("status={degraded:?}"),
        );

        // Recreate the directory externally and verify a healthy spill succeeds.
        fs::create_dir_all(manager.root().join("packs")).expect("recreate packs");
        let spill_ok = l3.spill("ns-f1", &tokens2, &payload2, None, None);
        let after = manager.effective_status();
        audit.check(
            "CaseF1.manager_recovers_from_degraded_after_healthy_write",
            spill_ok.is_ok() && after == L3EffectiveStatus::default(),
            format!("spill_ok={spill_ok:?}, status_after={after:?}"),
        );
    }

    // F2: InflightFillTable releases FillLeader cleanly as Aborted without hanging siblings.
    {
        let (_tmp, manager, l3) = open_test_l3("ext-del-case-f2", 1024 * 1024);
        let tokens = vec![86, 87, 88];
        let payload =
            ExactStatePayload::full_state(deterministic_bytes(seed ^ 0xF003, payload_bytes));
        l3.spill("ns-f2", &tokens, &payload, None, None)
            .expect("F2 spill");
        let loc = l3
            .locate_longest("ns-f2", &tokens, 8)
            .expect("F2 locate")
            .expect("F2 hit");

        let inflight = manager.inflight_fills();
        let claim_key = format!("f2-{}", loc.manifest_key);
        let FillAcquireOutcome::Claimed(leader) = inflight.acquire_or_subscribe(&claim_key) else {
            panic!("leader must claim");
        };
        let barrier = Arc::new(Barrier::new(2));
        let sibling_status = thread::scope(|scope| {
            let t = Arc::clone(&inflight);
            let b = Arc::clone(&barrier);
            let k = claim_key.clone();
            let handle = scope.spawn(move || {
                let FillAcquireOutcome::InFlight(waiter) = t.acquire_or_subscribe(&k) else {
                    panic!("sibling must subscribe");
                };
                b.wait();
                waiter.wait_until(Some(Instant::now() + Duration::from_secs(3)), None)
            });

            barrier.wait();
            // Delete entire L3 root while leader holds FillLeader and sibling waits.
            fs::remove_dir_all(manager.root()).expect("delete L3 root under inflight fill");
            let load_res = l3.load_bounded_for_restore(&loc, payload_bytes as u64);
            assert!(load_res.is_err());
            // Leader returns early without calling complete(): Drop must abort cleanly.
            drop(leader);
            handle.join().expect("sibling join")
        });

        audit.check(
            "CaseF2.inflight_leader_drop_aborts_sibling_and_drains_table",
            sibling_status == FillWaitStatus::Aborted && inflight.is_empty(),
            format!(
                "sibling_status={sibling_status:?}, is_empty={}",
                inflight.is_empty()
            ),
        );
    }

    // F3: L2Tier + L1 UnifiedRadixCache survive external L3 deletion cleanly.
    {
        let (_tmp, manager, l3) = open_test_l3("ext-del-case-f3", 1024 * 1024);
        let l2 = L2Tier::new((payload_bytes * 4) as u64);
        let mut l1: UnifiedRadixCache<ExactStatePayload, ()> = UnifiedRadixCache::new();
        let mut blobs = CacheBlobStore::new(1024);

        let tokens = vec![90, 91, 92, 93];
        let bytes = deterministic_bytes(seed ^ 0xF004, payload_bytes);
        let payload = ExactStatePayload::full_state(bytes.clone());
        let digest = segment_digest(&bytes);
        let l2_key = l2_cache_key(MODEL_ID, STATE_ID, "ns-f3", &tokens);

        l3.spill("ns-f3", &tokens, &payload, None, None)
            .expect("F3 spill");
        l2.admit_payload(
            l2_key.clone(),
            tokens.len() as u64,
            &digest,
            &payload,
            None,
            L2Origin::FromL3,
        )
        .expect("F3 L2 admit");
        let byte_len = payload.byte_len();
        let (deduped, _) = payload.dedupe_into(&mut blobs);
        l1.insert_resident("ns-f3", &tokens, byte_len, deduped)
            .expect("F3 L1 insert");

        // Nuke entire L3 root underneath live L1 + L2.
        fs::remove_dir_all(manager.root()).expect("F3 delete L3 root");

        let l2_hit_ok = l2
            .get(&l2_key)
            .is_some_and(|hit| payload_bytes_vec(&hit.to_payload()) == bytes);
        let l1_hit_ok = l1.lookup_resident("ns-f3", &tokens).is_some_and(|m| {
            m.matched_tokens == tokens.len() && payload_bytes_vec(&m.value) == bytes
        });
        let l2_remove_ok = l2.remove(&l2_key).is_some() && l2.get(&l2_key).is_none();

        while let Some(ev) = l1.evict_lru_resident() {
            ev.value.release_from(&mut blobs).expect("drain L1");
        }
        audit.check(
            "CaseF3.l1_and_l2_remain_intact_and_invalidatable_when_l3_vanishes",
            l2_hit_ok && l1_hit_ok && l2_remove_ok && blobs.physical_bytes() == 0,
            format!("l2_hit={l2_hit_ok}, l1_hit={l1_hit_ok}, l2_remove={l2_remove_ok}"),
        );
    }
}

#[derive(Default)]
struct ChaosLoopStats {
    chaos_events: u64,
    l2_hits: u64,
    l3_invalidations: u64,
    l3_unhandled_io_errors: u64,
    spill_failures: u64,
}

fn inject_external_deletion_fault(root: &Path, rng: &mut SplitMix64) {
    match rng.next_usize(6) {
        0 => {
            if let Some(f) = first_file_with_ext(&root.join("manifests"), "json") {
                let _ = fs::remove_file(f);
            }
        }
        1 => {
            if let Some(f) = first_file_with_ext(&root.join("packs"), "pack") {
                let _ = fs::remove_file(f);
            }
        }
        2 => {
            if let Some(f) = first_file_with_ext(&root.join("pack-indexes"), "json") {
                let _ = fs::write(f, b"{bad");
            }
        }
        3 => {
            let _ = fs::remove_dir_all(root.join("prefixes"));
        }
        4 => {
            let sub = ["manifests", "segments", "packs", "pack-indexes"][rng.next_usize(4)];
            let _ = fs::remove_dir_all(root.join(sub));
        }
        _ => {
            let _ = fs::remove_dir_all(root);
        }
    }
}

fn run_chaos_fuzz_loop(
    scale: &ExternalDeletionChaosScale,
    seed: u64,
    clock: &MonotonicClock,
    rng: &mut SplitMix64,
) -> (
    ChaosLoopStats,
    SampleRing,
    u64,
    super::counters::HardwareCounterSnapshot,
    L3EffectiveStatus,
) {
    let (_tmp, manager, l3) = open_test_l3("ext-del-chaos-loop", (scale.payload_bytes * 16) as u64);
    let l2 = L2Tier::new((scale.payload_bytes * 8) as u64);
    let inflight = manager.inflight_fills();
    let mut l1: UnifiedRadixCache<ExactStatePayload, ()> = UnifiedRadixCache::new();
    let mut blobs = CacheBlobStore::new(1024);

    let mut corpus = Vec::new();
    for (ns_idx, &ns) in NAMESPACES.iter().enumerate() {
        for slot in 0..6usize {
            let tokens = vec![
                (ns_idx as i32 + 1) * 100,
                (slot as i32 + 1) * 10,
                (slot as i32 + 1) * 10 + 1,
            ];
            let bytes = deterministic_bytes(
                seed ^ ((ns_idx as u64) << 16) ^ (slot as u64 + 1),
                scale.payload_bytes / 2,
            );
            corpus.push((ns.to_string(), tokens, bytes));
        }
    }

    let mut ring = SampleRing::new(nz(scale.iters.max(1)));
    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    let mut stats = ChaosLoopStats::default();

    for step in 0..scale.iters {
        let t0 = clock.now();
        let (ns, tokens, canonical) = &corpus[rng.next_usize(corpus.len())];
        let l2_key = l2_cache_key(MODEL_ID, STATE_ID, ns, tokens);
        let payload = ExactStatePayload::full_state(canonical.clone());

        match rng.next_usize(6) {
            0 | 1 => {
                let byte_len = payload.byte_len();
                let (deduped, _) = payload.clone().dedupe_into(&mut blobs);
                if let Ok(Some(old)) = l1.insert_resident(ns, tokens, byte_len, deduped) {
                    old.release_from(&mut blobs).expect("release replaced blob");
                }
                let _ = l2.admit_payload(
                    l2_key,
                    tokens.len() as u64,
                    &segment_digest(canonical),
                    &payload,
                    None,
                    L2Origin::FromL3,
                );
                if l3.spill(ns, tokens, &payload, None, None).is_err() {
                    stats.spill_failures += 1;
                }
            }
            2 | 3 => {
                if let Some(hit) = l2.get(&l2_key) {
                    assert_eq!(&payload_bytes_vec(&hit.to_payload()), canonical);
                    stats.l2_hits += 1;
                }
                if let Ok(Some(loc)) = l3.locate_longest_at_least(ns, tokens, 8, 1) {
                    let claim_key = format!("chaos-{}-{step}", loc.manifest_key);
                    if let FillAcquireOutcome::Claimed(leader) =
                        inflight.acquire_or_subscribe(&claim_key)
                    {
                        match l3.load_bounded_for_restore(&loc, canonical.len() as u64) {
                            Ok((fill, _)) => {
                                assert_eq!(&payload_bytes_vec(&fill.payload), canonical);
                                leader.complete();
                            }
                            Err(err) => {
                                if err.is::<L3RestoreInvalidation>() {
                                    stats.l3_invalidations += 1;
                                    let _ = l3.invalidate_manifest(&loc.manifest_key);
                                } else {
                                    stats.l3_unhandled_io_errors += 1;
                                }
                                drop(leader);
                            }
                        }
                    }
                }
            }
            4 => {
                stats.chaos_events += 1;
                inject_external_deletion_fault(manager.root(), rng);
            }
            _ => {
                let _ = manager.usage();
                let _ = manager.prune_to((scale.payload_bytes * 4) as u64);
            }
        }
        assert!(inflight.is_empty(), "inflight table must never leak claims");
        ring.record(clock.delta_ns(t0, clock.now()));
    }
    let wall_ns = clock.delta_ns(wall_start, clock.now());
    let counter_report = counters.finish(scale.iters as u64, wall_ns);

    while let Some(ev) = l1.evict_lru_resident() {
        ev.value.release_from(&mut blobs).expect("drain L1");
    }
    assert_eq!(blobs.physical_bytes(), 0);
    assert!(inflight.is_empty());

    let final_status = manager.effective_status();
    (stats, ring, wall_ns, counter_report, final_status)
}

pub(crate) fn run_l3_external_deletion_chaos(
    scale: &ExternalDeletionChaosScale,
) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();
    let seed = resolve_seed();
    let mut rng = SplitMix64::new(seed);

    let mut audit = ChaosAudit::default();
    audit_case_a(&mut audit, seed, scale.payload_bytes);
    audit_case_b(&mut audit, seed, scale.payload_bytes);
    audit_case_c(&mut audit, seed, scale.payload_bytes);
    audit_case_d(&mut audit, seed, scale.payload_bytes);
    audit_case_e(&mut audit, seed, scale.payload_bytes);
    audit_case_f(&mut audit, seed, scale.payload_bytes);

    let (stats, ring, wall_ns, counter_report, final_status) =
        run_chaos_fuzz_loop(scale, seed, &clock, &mut rng);

    eprintln!(
        "\n=== L3 External Deletion Chaos Audit (seed=0x{seed:016x}) ===\nPASSED ({}):\n{}\nFAILED ({}):\n{}\nCHAOS LOOP: events={} l2_hits={} l3_invalidations={} l3_unhandled_io_errors={} spill_failures={} final_status={:?}\n",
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
        stats.chaos_events,
        stats.l2_hits,
        stats.l3_invalidations,
        stats.l3_unhandled_io_errors,
        stats.spill_failures,
        final_status,
    );

    assert!(
        audit.failures.is_empty(),
        "external cache deletion resilience failures ({}):\n{}",
        audit.failures.len(),
        audit.failures.join("\n")
    );

    let arm = ArmReport {
        arm: "l3_external_deletion_chaos".to_string(),
        working_set_bytes: scale.payload_bytes * 16,
        latency: ring.summarize(wall_ns, scale.iters as u64),
        counters: counter_report,
        detail: json!({
            "seed": format!("0x{seed:016x}"),
            "iters": scale.iters,
            "chaos_events": stats.chaos_events,
            "l2_hits": stats.l2_hits,
            "l3_invalidations": stats.l3_invalidations,
            "l3_unhandled_io_errors": stats.l3_unhandled_io_errors,
            "spill_failures": stats.spill_failures,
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
        test: "l3_external_deletion_chaos".to_string(),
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
