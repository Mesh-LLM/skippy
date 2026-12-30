use super::*;
use crate::kv_integration::RadixResidentEntry;
use skippy_cache::{L3CacheManager, StoreLimits};
use skippy_protocol::{MessageBase, StageConfig, StageKvCacheConfig, StageKvCacheMode};
use skippy_runtime::{MemoryCacheCapabilities, ModelStateKind};
use std::path::Path;
#[cfg(unix)]
use {
    crate::frontend::iteration_scheduler::IterationScheduler,
    crate::telemetry::{Telemetry, TelemetryLevel},
    std::{sync::Mutex, time::Duration},
};

fn fixture(root: &Path) -> (KvStageIntegration, PrefillKvIdentity) {
    let manager = L3CacheManager::acquire(root, StoreLimits::new(1 << 20, 0)).unwrap();
    let config = StageConfig {
        layer_end: 1,
        source_model_sha256: Some("ab".repeat(32)),
        kv_cache: Some(StageKvCacheConfig {
            mode: StageKvCacheMode::LookupRecord,
            min_tokens: 1,
            max_entries: 8,
            max_bytes: 0,
            l2_max_bytes: 1024,
            l1_checkpoint_max_bytes: None,
            exact_max_bytes: None,
            codec: Default::default(),
            shared_prefix_stride_tokens: 1,
            shared_prefix_record_limit: 0,
            prefill_admission: Default::default(),
            retention: Default::default(),
            persistence: None,
        }),
        ..StageConfig::default()
    };
    let kv = KvStageIntegration::from_loaded_model_with_l3_manager(
        &config,
        Some(ModelStateKind::Dense),
        Some(MemoryCacheCapabilities {
            resident: true,
            resident_checkpoint: true,
            resident_attention: true,
            kv_recurrent: true,
            full_state: true,
        }),
        Some(manager),
        None,
    )
    .unwrap()
    .unwrap();
    let base: MessageBase = serde_json::from_value(serde_json::json!({
        "schema_version":1,"run_id":"run","request_id":"request","session_id":"session",
        "stage_id":"stage","stage_index":0,"topology_id":"topology"
    }))
    .unwrap();
    let identity = kv.prefill_identity(&config, &base, 0, &[1, 2, 3, 4, 5, 6, 7, 8]);
    (kv, identity)
}

fn spill(kv: &KvStageIntegration, identity: &PrefillKvIdentity) {
    let desc = super::super::tests::native_desc();
    kv.l3
        .as_ref()
        .unwrap()
        .spill(
            &identity.namespace,
            &identity.token_ids,
            &ExactStatePayload::kv_recurrent(vec![1; 256], vec![2; 16]),
            Some(serde_json::to_string(&desc).unwrap()),
            None,
        )
        .unwrap();
}

fn resident(kv: &KvStageIntegration, identity: &PrefillKvIdentity, count: usize, seq: i32) {
    kv.radix
        .lock()
        .unwrap()
        .insert_resident(
            &identity.namespace,
            &identity.token_ids[..count],
            16,
            RadixResidentEntry {
                page_id: format!("ram-{count}"),
                seq_id: seq,
                token_count: count as u64,
                recompute_cost: 1,
                retention_priority: 0,
            },
        )
        .unwrap();
}

#[test]
fn committed_longer_l3_beats_short_ram_and_equal_ram_keeps_native_ownership() {
    let root = tempfile::tempdir().unwrap();
    let (kv, identity) = fixture(root.path());
    spill(&kv, &identity);
    let prepared = kv.prepare_exact_state_restore(std::slice::from_ref(&identity), false);
    for (count, seq, expected_empty) in [(4, 8, false), (8, 9, true)] {
        resident(&kv, &identity, count, seq);
        assert_eq!(
            kv.ordered_restore_candidates(&prepared).is_empty(),
            expected_empty
        );
    }
    assert_eq!(
        kv.radix.lock().unwrap().stats().resident_entries,
        2,
        "metadata selection must not evict the resident fallback"
    );
}

#[test]
fn durable_cost_only_counts_prefill_beyond_the_radix_hit() {
    let root = tempfile::tempdir().unwrap();
    let (mut kv, identity) = fixture(root.path());
    kv.payload = StagePrefixCachePayload::KvRecurrent;
    spill(&kv, &identity);
    let prepared = kv.prepare_local_restore(&[identity]);
    let candidate = kv.ordered_restore_candidates(&prepared).pop().unwrap();
    for (matched, expected) in [(0, Some(8)), (6, Some(2)), (7, None), (8, None), (9, None)] {
        let lookup = candidate.durable_extension(matched, 2);
        assert_eq!(lookup.map(|l| l.saved_prefill.get()), expected);
    }
}

fn record_ram(kv: &KvStageIntegration, identity: &PrefillKvIdentity, count: usize) {
    kv.radix
        .lock()
        .unwrap()
        .insert_recurrent(
            identity.namespace.clone(),
            &identity.token_ids[..count],
            32,
            crate::kv_integration::RadixExactEntry::new(
                "ram".into(),
                ExactStatePayload::full_state(vec![9]),
                ExactStateExtra::default(),
                false,
            ),
        )
        .unwrap();
}

#[test]
fn stage_only_reads_longer_extensions_and_import_never_retries_disk() {
    for (matched, expected_bytes) in [(4, 272), (8, 0)] {
        let root = tempfile::tempdir().unwrap();
        let (mut kv, identity) = fixture(root.path());
        kv.payload = StagePrefixCachePayload::KvRecurrent;
        spill(&kv, &identity);
        record_ram(&kv, &identity, matched);
        let l3 = kv.l3.as_ref().unwrap();
        let before = l3.activity().bytes_read;
        let prepared = kv.prepare_local_restore(std::slice::from_ref(&identity));
        assert_eq!(l3.activity().bytes_read - before, expected_bytes);
        // Either import fails on a modelless runtime. Both must release the
        // reservation, leave a clean lane and consume no more disk bytes.
        let mut runtime = RuntimeState::new_modelless_for_test(1);
        assert!(
            kv.restore_prepared_exact_state(&mut runtime, "target", &prepared, None)
                .is_err()
        );
        assert_eq!(l3.activity().bytes_read - before, expected_bytes);
        assert!(kv.inflight_fills.lock().unwrap().is_empty());
        assert!(
            !kv.radix
                .lock()
                .unwrap()
                .release_recurrent(&identity.namespace, &identity.token_ids[..matched])
        );
        assert_eq!(runtime.active_session_count(), 0);
    }
}

#[test]
fn abandoned_staged_fill_releases_claim_and_competitor_keeps_ram() {
    let root = tempfile::tempdir().unwrap();
    let (mut kv, identity) = fixture(root.path());
    kv.payload = StagePrefixCachePayload::KvRecurrent;
    spill(&kv, &identity);
    record_ram(&kv, &identity, 4);
    let prepare = || kv.prepare_local_restore(std::slice::from_ref(&identity));
    let first = prepare();
    assert_eq!(kv.inflight_fills.lock().unwrap().len(), 1);
    let other = prepare();
    let mut runtime = RuntimeState::new_modelless_for_test(1);
    assert!(
        kv.restore_prepared_exact_state(&mut runtime, "second", &other, None)
            .is_err()
    );
    assert_eq!(kv.l3.as_ref().unwrap().activity().bytes_read, 272);
    drop(first);
    assert!(kv.inflight_fills.lock().unwrap().is_empty());
    drop(prepare());
    assert_eq!(kv.l3.as_ref().unwrap().activity().bytes_read, 544);
}

#[test]
fn resident_growing_during_fill_supersedes_staged_bytes() {
    let root = tempfile::tempdir().unwrap();
    let (kv, identity) = fixture(root.path());
    spill(&kv, &identity);
    let prepared = kv.prepare_local_restore(std::slice::from_ref(&identity));
    assert_eq!(kv.inflight_fills.lock().unwrap().len(), 1);
    resident(&kv, &identity, 8, 9);
    let mut runtime = RuntimeState::new_modelless_for_test(1);
    assert!(
        kv.restore_prepared_exact_state(&mut runtime, "target", &prepared, None)
            .unwrap()
            .is_none()
    );
    assert!(kv.inflight_fills.lock().unwrap().is_empty());
}

#[test]
fn prepared_miss_does_not_probe_a_newly_committed_disk_entry_under_runtime_lock() {
    let root = tempfile::tempdir().unwrap();
    let (mut kv, identity) = fixture(root.path());
    // Exercise the radix-miss fallback too, not only resident preference.
    kv.payload = StagePrefixCachePayload::KvRecurrent;
    let prepared = kv.prepare_exact_state_restore(std::slice::from_ref(&identity), false);
    assert!(prepared.locations[0].is_none());
    spill(&kv, &identity);
    let mut runtime = RuntimeState::new_modelless_for_test(1);
    assert!(
        kv.restore_prepared_exact_state(&mut runtime, "target", &prepared, None)
            .unwrap()
            .is_none(),
        "the completed miss must not discover/import the new disk entry"
    );
    assert_eq!(runtime.active_session_count(), 0);
}

#[cfg(unix)]
fn scheduler() -> IterationScheduler {
    let config = StageConfig::default();
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
    let telemetry = Telemetry::new(None, 1, config.clone(), TelemetryLevel::Off);
    IterationScheduler::new(runtime, &config, 8, true, None, telemetry).unwrap()
}

#[cfg(unix)]
fn pause_file(directory: &Path) -> (std::path::PathBuf, Vec<u8>) {
    use std::os::unix::ffi::OsStrExt;
    let path = std::fs::read_dir(directory)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
    // SAFETY: c_path is a valid NUL-terminated path in this test's private directory.
    assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
    (path, bytes)
}

#[cfg(unix)]
fn wait_for_lookup_reader(path: &Path) -> std::fs::File {
    use std::os::unix::fs::OpenOptionsExt;
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match std::fs::OpenOptions::new()
            .write(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(path)
        {
            Ok(writer) => return writer,
            Err(error) if error.raw_os_error() == Some(libc::ENXIO) => {
                assert!(
                    Instant::now() < deadline,
                    "lookup never opened its checkpoint file"
                );
                std::thread::yield_now();
            }
            Err(error) => panic!("open paused checkpoint file: {error}"),
        }
    }
}

#[test]
#[cfg(unix)]
fn stalled_disk_lookup_allows_unrelated_runtime_work_and_rechecks_growing_resident() {
    check_stalled_read("prefixes");
}

#[test]
#[cfg(unix)]
fn stalled_payload_assembly_does_not_block_the_scheduler() {
    check_stalled_read("pack-indexes");
}

#[cfg(unix)]
fn check_stalled_read(directory: &str) {
    use std::{io::Write as _, sync::mpsc, thread};
    let root = tempfile::tempdir().unwrap();
    let (kv, identity) = fixture(root.path());
    spill(&kv, &identity);
    resident(&kv, &identity, 4, 8);
    let mut dir = root.path().join(directory);
    if directory == "prefixes" {
        dir = std::fs::read_dir(dir)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
    }
    let (path, bytes) = pause_file(&dir);
    let kv = Arc::new(kv);
    let request_kv = Arc::clone(&kv);
    let request_identity = identity.clone();
    let scheduler = scheduler();
    let request_scheduler = scheduler.clone();
    let lookup = thread::spawn(move || {
        let prepared = request_kv.prepare_exact_state_restore(&[request_identity], false);
        request_scheduler.execute_runtime("restore-after-disk-lookup", move |runtime| {
            let restored = request_kv
                .restore_prepared_exact_state(runtime, "target", &prepared, None)
                .map_err(|error| {
                    skippy_inference_api::InferenceError::backend(error.to_string())
                })?;
            Ok((prepared, restored.is_none()))
        })
    });
    // Opening the writer synchronizes with the reader inside lookup or assembly.
    // Keep it empty: the real fs::read remains blocked, not a simulated sleep.
    let mut writer = wait_for_lookup_reader(&path);
    let claims = kv.inflight_fills.lock().unwrap().len();
    let (progress_tx, progress_rx) = mpsc::channel();
    let progress = thread::spawn(move || {
        let result = scheduler.execute_runtime("unrelated-during-disk-lookup", |runtime| {
            Ok(runtime.active_session_count())
        });
        progress_tx.send(result).unwrap();
    });
    let completed = progress_rx.recv_timeout(Duration::from_secs(30));
    resident(&kv, &identity, 8, 9);
    writer.write_all(&bytes).unwrap();
    drop(writer); // Release the disk reader even when the progress assertion fails.
    let (prepared, resident_won) = lookup.join().unwrap().unwrap();
    progress.join().unwrap();
    if directory == "pack-indexes" {
        assert_eq!(claims, 1, "the checkpoint load must already be in flight");
        assert_eq!(kv.l3.as_ref().unwrap().activity().bytes_read, 272);
        assert!(kv.inflight_fills.lock().unwrap().is_empty());
    }
    assert_eq!(
        completed.unwrap().unwrap(),
        0,
        "unrelated scheduler work must complete before disk lookup resumes"
    );
    assert!(
        kv.ordered_restore_candidates(&prepared).is_empty(),
        "the now-equal resident prefix must beat the earlier durable metadata"
    );
    assert!(
        resident_won,
        "the scheduled transaction must leave the native fallback intact"
    );
    assert_eq!(kv.radix.lock().unwrap().stats().resident_entries, 2);
}
