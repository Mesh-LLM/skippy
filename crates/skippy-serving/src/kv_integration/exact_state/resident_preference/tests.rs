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

pub(crate) fn fixture(root: &Path) -> (KvStageIntegration, PrefillKvIdentity) {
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
            pending_record_wait: Default::default(),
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

pub(crate) fn spill(kv: &KvStageIntegration, identity: &PrefillKvIdentity) {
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
    drop(prepared);
    drop(kv);
    root.close().unwrap();
}

#[test]
fn durable_cost_only_counts_prefill_beyond_the_radix_hit() {
    let root = tempfile::tempdir().unwrap();
    let (mut kv, identity) = fixture(root.path());
    kv.payload = StagePrefixCachePayload::KvRecurrent;
    spill(&kv, &identity);
    let prepared = kv.prepare_local_restore(&[identity]);
    let candidate = kv.ordered_restore_candidates(&prepared).pop().unwrap();
    let policy = RestorePolicy::LocalExtend {
        stride_tokens: std::num::NonZeroUsize::new(2).unwrap(),
    };
    for (matched, expected) in [(0, Some(8)), (6, Some(2)), (7, None), (8, None), (9, None)] {
        let lookup = candidate.durable_extension(matched, policy);
        assert_eq!(lookup.map(|l| l.saved_prefill.get()), expected);
    }
    drop(prepared);
    drop(kv);
    root.close().unwrap();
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
        let mut prepared = kv.prepare_local_restore(std::slice::from_ref(&identity));
        assert_eq!(l3.activity().bytes_read - before, expected_bytes);
        // Either import fails on a modelless runtime. Both must release the
        // reservation, leave a clean lane and consume no more disk bytes.
        let mut runtime = RuntimeState::new_modelless_for_test(1);
        assert!(
            kv.restore_prepared_exact_state(&mut runtime, "target", &mut prepared, None)
                .is_err()
        );
        assert_eq!(l3.activity().bytes_read - before, expected_bytes);
        assert!(kv.inflight_fills.is_empty());
        assert!(
            !kv.radix
                .lock()
                .unwrap()
                .release_recurrent(&identity.namespace, &identity.token_ids[..matched])
        );
        assert_eq!(runtime.active_session_count(), 0);
        drop(kv);
        root.close().unwrap();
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
    assert_eq!(kv.inflight_fills.len(), 1);
    let mut other = prepare();
    let mut runtime = RuntimeState::new_modelless_for_test(1);
    assert!(
        kv.restore_prepared_exact_state(&mut runtime, "second", &mut other, None)
            .is_err()
    );
    assert_eq!(kv.l3.as_ref().unwrap().activity().bytes_read, 272);
    drop(first);
    assert!(kv.inflight_fills.is_empty());
    drop(prepare());
    assert_eq!(kv.l3.as_ref().unwrap().activity().bytes_read, 544);
    drop(kv);
    root.close().unwrap();
}

#[test]
fn local_extensions_price_only_tokens_beyond_native_ram_and_recheck_growth() {
    let root = tempfile::tempdir().unwrap();
    let (mut kv, identity) = fixture(root.path());
    kv.checkpoint_policy.stride_tokens = 2;
    spill(&kv, &identity);
    resident(&kv, &identity, 6, 8);
    let identities = std::slice::from_ref(&identity);
    let mut prepared = kv.prepare_local_restore(identities);
    assert_eq!(prepared.staged_tokens(), Some(8));
    let candidate = kv.ordered_restore_candidates(&prepared).pop().unwrap();
    assert_eq!(
        candidate
            .durable_extension(
                0,
                RestorePolicy::LocalExtend {
                    stride_tokens: std::num::NonZeroUsize::new(2).unwrap(),
                },
            )
            .unwrap()
            .saved_prefill
            .get(),
        2
    );
    resident(&kv, &identity, 7, 9);
    let l3 = kv.l3.as_ref().unwrap();
    let before = l3.activity().hits;
    assert_eq!(kv.prepare_local_restore(identities).staged_tokens(), None);
    assert_eq!(l3.activity().hits, before);
    let mut runtime = RuntimeState::new_modelless_for_test(1);
    assert!(
        kv.restore_prepared_exact_state(&mut runtime, "target", &mut prepared, None)
            .unwrap()
            .is_none()
    );
    assert!(kv.inflight_fills.is_empty());
    // Split restore still admits a longer durable boundary over native RAM.
    let mut query = identity.clone();
    query.token_ids.extend_from_slice(&[9, 10]);
    assert_eq!(
        kv.durable_exact_lookup_token_ids(&query.token_ids),
        identity.token_ids
    );
    let split = kv.prepare_exact_state_restore(&[query], true);
    assert_eq!(split.staged_tokens(), Some(8));
    drop(split);
    drop(kv);
    root.close().unwrap();
}

#[test]
fn recurrent_only_checkpoint_requires_a_recurrent_only_resident_stage() {
    let root = tempfile::tempdir().unwrap();
    let (mut kv, identity) = fixture(root.path());
    let l3 = kv.l3.as_ref().unwrap();
    l3.spill(
        &identity.namespace,
        &identity.token_ids,
        &ExactStatePayload::recurrent_only(vec![2; 16]),
        None,
        None,
    )
    .unwrap();
    let identities = std::slice::from_ref(&identity);
    assert_eq!(kv.prepare_local_restore(identities).staged_tokens(), None);
    kv.loaded_memory_cache.as_mut().unwrap().resident_attention = false;
    let prepared = kv.prepare_local_restore(identities);
    assert_eq!(prepared.staged_tokens(), Some(8));
    drop(prepared);
    drop(kv);
    root.close().unwrap();
}

#[test]
fn disk_rewarm_cannot_release_another_recorders_page_claim() {
    let root = tempfile::tempdir().unwrap();
    let (mut kv, identity) = fixture(root.path());
    kv.payload = StagePrefixCachePayload::KvRecurrent;
    spill(&kv, &identity);
    let mut prepared = kv.prepare_local_restore(std::slice::from_ref(&identity));
    let staged = prepared.ready.take().unwrap();
    let location = prepared.locations[staged.index].as_ref().unwrap();
    assert!(kv.try_begin_record(&identity.page_id));
    assert!(!kv.rewarm_staged(&identity, location, staged));
    assert!(!kv.try_begin_record(&identity.page_id));
    assert!(kv.inflight_fills.is_empty());
    assert_eq!(
        kv.admission_outstanding
            .load(std::sync::atomic::Ordering::Acquire),
        0
    );
    kv.finish_record(&identity.page_id);
    drop(kv);
    root.close().unwrap();
}

#[test]
fn resident_growing_during_fill_supersedes_staged_bytes() {
    let root = tempfile::tempdir().unwrap();
    let (kv, identity) = fixture(root.path());
    spill(&kv, &identity);
    let mut prepared = kv.prepare_local_restore(std::slice::from_ref(&identity));
    assert_eq!(kv.inflight_fills.len(), 1);
    resident(&kv, &identity, 8, 9);
    let mut runtime = RuntimeState::new_modelless_for_test(1);
    assert!(
        kv.restore_prepared_exact_state(&mut runtime, "target", &mut prepared, None)
            .unwrap()
            .is_none()
    );
    assert!(kv.inflight_fills.is_empty());
    drop(kv);
    root.close().unwrap();
}

#[test]
fn prepared_miss_does_not_probe_a_newly_committed_disk_entry_under_runtime_lock() {
    let root = tempfile::tempdir().unwrap();
    let (mut kv, identity) = fixture(root.path());
    // Exercise the radix-miss fallback too, not only resident preference.
    kv.payload = StagePrefixCachePayload::KvRecurrent;
    let mut prepared = kv.prepare_exact_state_restore(std::slice::from_ref(&identity), false);
    assert!(prepared.locations[0].is_none());
    spill(&kv, &identity);
    let mut runtime = RuntimeState::new_modelless_for_test(1);
    assert!(
        kv.restore_prepared_exact_state(&mut runtime, "target", &mut prepared, None)
            .unwrap()
            .is_none(),
        "the completed miss must not discover/import the new disk entry"
    );
    assert_eq!(runtime.active_session_count(), 0);
    drop(kv);
    root.close().unwrap();
}

#[cfg(unix)]
fn scheduler() -> IterationScheduler {
    let config = StageConfig::default();
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
    let telemetry = Telemetry::new(None, 1, config.clone(), TelemetryLevel::Off);
    IterationScheduler::new(runtime, &config, 8, true, None, telemetry).unwrap()
}

#[test]
fn warm_radix_skips_full_split_boundary_and_only_stages_a_whole_stride_extension() {
    let root = tempfile::tempdir().unwrap();
    let (mut kv, identity) = fixture(root.path());
    kv.payload = StagePrefixCachePayload::KvRecurrent;
    kv.checkpoint_policy.stride_tokens = 2;
    spill(&kv, &identity);
    record_ram(&kv, &identity, 6);
    let identities = std::slice::from_ref(&identity);
    let l3 = kv.l3.as_ref().unwrap();
    let before = l3.activity().hits;
    // Partial radix (6/8) still admits a deeper SplitBoundary durable hit (8/8).
    let split = kv.prepare_exact_state_restore(identities, false);
    assert_eq!(split.staged_tokens(), Some(8));
    assert_eq!(l3.activity().hits, before + 1);
    drop(split);

    let mut prepared = kv.prepare_local_restore(identities);
    assert_eq!(prepared.staged_tokens(), Some(8));
    let affinity = kv.peek_cache_affinity_with_staged(
        &StageConfig::default(),
        identities,
        prepared.staged_tokens(),
    );
    assert_eq!(affinity.matched_tokens(), 8);

    record_ram(&kv, &identity, 7);
    let hits_before_short = l3.activity().hits;
    let mut short = kv.prepare_local_restore(identities);
    assert_eq!(short.staged_tokens(), None);
    assert_eq!(l3.activity().hits, hits_before_short);
    let mut runtime = RuntimeState::new_modelless_for_test(1);
    let error = kv
        .restore_prepared_exact_state(&mut runtime, "target", &mut prepared, None)
        .unwrap_err();
    // The RAM fixture contains a full state, while the staged disk copy
    // contains a KV page. Compare the failing import against a RAM-only hit.
    let ram_error = kv
        .restore_prepared_exact_state(&mut runtime, "target", &mut short, None)
        .unwrap_err();
    assert_eq!(error.to_string(), ram_error.to_string());
    assert!(kv.inflight_fills.is_empty());

    // Full radix hit (8/8) short-circuits SplitBoundary without probing L3.
    record_ram(&kv, &identity, 8);
    let hits_before_full = l3.activity().hits;
    let full = kv.prepare_exact_state_restore(identities, false);
    assert_eq!(full.staged_tokens(), None);
    assert_eq!(l3.activity().hits, hits_before_full);
    drop(kv);
    root.close().unwrap();
}

#[test]
fn bounded_disk_refusal_keeps_a_valid_host_mirror_until_the_manifest_disappears() {
    let root = tempfile::tempdir().unwrap();
    let (mut kv, identity) = fixture(root.path());
    spill(&kv, &identity);
    let mut prepared = kv.prepare_local_restore(std::slice::from_ref(&identity));
    drop(prepared.ready.take());
    let location = prepared.locations[0].as_ref().unwrap();
    let l3 = kv.l3.as_ref().unwrap();
    kv.l2 = Some(crate::kv_integration::l2_serving::StageL2::new(
        1024,
        l3.model_identity().into(),
        l3.state_identity().into(),
    ));
    let l2 = kv.l2.as_ref().unwrap();
    // A different namespace can share the same digest without satisfying
    // this request's L2 lookup.
    assert!(l2.promote(
        "other-namespace",
        &identity.token_ids,
        &location.manifest_key,
        &ExactStatePayload::kv_recurrent(vec![1; 256], vec![2; 16]),
        &ExactStateExtra {
            kv_desc: Some(super::super::tests::native_desc())
        },
    ));
    let shape = prepared.shapes[0].as_mut().unwrap();
    let original = shape.bytes;
    shape.bytes -= 1;
    assert!(kv.stage_restore(&prepared, None).is_none());
    assert_eq!(l2.stats().entries, 1);
    prepared.shapes[0].as_mut().unwrap().bytes = original;
    std::fs::remove_file(
        root.path()
            .join("manifests")
            .join(format!("{}.json", location.manifest_key)),
    )
    .unwrap();
    assert!(kv.stage_restore(&prepared, None).is_none());
    assert_eq!(l2.stats().entries, 0);
    assert!(kv.inflight_fills.is_empty());
    drop(kv);
    root.close().unwrap();
}

#[test]
fn corrupt_host_descriptor_is_evicted_before_falling_back_to_disk() {
    let root = tempfile::tempdir().unwrap();
    let (mut kv, identity) = fixture(root.path());
    spill(&kv, &identity);
    let l3 = kv.l3.as_ref().unwrap();
    let location = l3
        .locate_longest(&identity.namespace, &identity.token_ids, 1)
        .unwrap()
        .unwrap();
    kv.l2 = Some(crate::kv_integration::l2_serving::StageL2::new(
        1024,
        l3.model_identity().into(),
        l3.state_identity().into(),
    ));
    let l2 = kv.l2.as_ref().unwrap();
    let mut desc = super::super::tests::native_desc();
    desc.token_count -= 1;
    assert!(l2.promote(
        &identity.namespace,
        &identity.token_ids,
        &location.manifest_key,
        &ExactStatePayload::kv_recurrent(vec![1; 256], vec![2; 16]),
        &ExactStateExtra {
            kv_desc: Some(desc)
        },
    ));
    let prepared = kv.prepare_local_restore(std::slice::from_ref(&identity));
    assert_eq!(l2.stats().entries, 0);
    assert_eq!(prepared.staged_tokens(), Some(8));
    assert_eq!(l3.activity().bytes_read, 272);
    assert_eq!(kv.inflight_fills.len(), 1);
    drop(prepared);
    assert!(kv.inflight_fills.is_empty());
    assert!(l2.promote(
        &identity.namespace,
        &identity.token_ids,
        &location.manifest_key,
        &ExactStatePayload::kv_recurrent(vec![1; 256], vec![2; 16]),
        &ExactStateExtra {
            kv_desc: Some(super::super::tests::native_desc())
        },
    ));
    let mut host = kv.prepare_local_restore(std::slice::from_ref(&identity));
    assert_eq!(host.staged_tokens(), Some(8));
    assert_eq!(l3.activity().bytes_read, 272);
    assert!(kv.inflight_fills.is_empty());
    drop(host.ready.take());
    // Simulate a stale disk descriptor with the same authoritative payload
    // digest. The host's independent descriptor is valid.
    let disk = host.locations[0].as_mut().unwrap();
    disk.native_kv_passthrough = true;
    disk.kv_desc_json = Some("invalid".into());
    let hits = l2.stats().hits;
    assert!(kv.stage_restore(&host, None).is_none());
    assert_eq!(l2.stats().hits, hits, "resident preflight must precede L2");
    kv.payload = StagePrefixCachePayload::KvRecurrent;
    assert!(kv.stage_restore(&host, None).is_some());
    assert_eq!(kv.l2.as_ref().unwrap().stats().hits, hits + 1);
    assert_eq!(l3.activity().bytes_read, 272);
    drop(host);
    drop(kv);
    root.close().unwrap();
}

#[cfg(unix)]
fn pause_file(path: std::path::PathBuf) -> (std::path::PathBuf, Vec<u8>) {
    use std::os::unix::ffi::OsStrExt;
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
    // SAFETY: c_path is a valid NUL-terminated path in this test's private directory.
    assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
    (path, bytes)
}

#[cfg(unix)]
struct PausedRead<T> {
    path: std::path::PathBuf,
    writer: Option<std::fs::File>,
    lookup: Option<std::thread::JoinHandle<T>>,
}

#[cfg(unix)]
impl<T> PausedRead<T> {
    fn wait_for_reader(&mut self) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while !self.try_open_writer().expect("open paused checkpoint file") {
            assert!(
                !self.lookup.as_ref().unwrap().is_finished(),
                "lookup ended before opening checkpoint"
            );
            assert!(
                Instant::now() < deadline,
                "lookup never opened its checkpoint file"
            );
            std::thread::yield_now();
        }
    }

    fn try_open_writer(&mut self) -> std::io::Result<bool> {
        use std::os::unix::fs::OpenOptionsExt;
        match std::fs::OpenOptions::new()
            .write(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(&self.path)
        {
            Ok(writer) => {
                self.writer = Some(writer);
                Ok(true)
            }
            Err(error) if error.raw_os_error() == Some(libc::ENXIO) => Ok(false),
            Err(error) => Err(error),
        }
    }

    fn finish(&mut self) -> std::io::Result<T> {
        self.finish_before(Instant::now() + Duration::from_secs(30))
    }

    fn finish_before(&mut self, deadline: Instant) -> std::io::Result<T> {
        let lookup = self
            .lookup
            .take()
            .ok_or_else(|| std::io::Error::other("lookup already joined"))?;
        // A panic may precede the reader's open. Give it a writer so it can
        // observe EOF, but never wait indefinitely for a missing reader or
        // for a worker that remains blocked after the FIFO closes.
        while self.writer.is_none() && !lookup.is_finished() && !self.try_open_writer()? {
            if Instant::now() >= deadline {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "lookup never opened checkpoint",
                ));
            }
            std::thread::yield_now();
        }
        drop(self.writer.take());
        while !lookup.is_finished() {
            if Instant::now() >= deadline {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "lookup did not exit",
                ));
            }
            std::thread::yield_now();
        }
        lookup
            .join()
            .map_err(|_| std::io::Error::other("lookup panicked"))
    }
}

#[cfg(unix)]
impl<T> Drop for PausedRead<T> {
    fn drop(&mut self) {
        if self.lookup.is_some() {
            let _ = self.finish();
        }
    }
}

#[test]
#[cfg(unix)]
fn paused_read_teardown_bounds_missing_readers_and_stuck_workers() {
    use std::sync::mpsc;
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("checkpoint");
    std::fs::write(&path, b"checkpoint").unwrap();
    let (path, _) = pause_file(path);
    for opened in [false, true] {
        let (release, wait) = mpsc::channel();
        let lookup = std::thread::spawn(move || wait.recv().unwrap());
        let mut paused = PausedRead {
            path: path.clone(),
            writer: opened.then(|| std::fs::File::open(root.path()).unwrap()),
            lookup: Some(lookup),
        };
        assert_eq!(
            paused.finish_before(Instant::now()).unwrap_err().kind(),
            std::io::ErrorKind::TimedOut
        );
        release.send(()).unwrap();
    }
    std::fs::remove_file(&path).unwrap();
    let (release, wait) = mpsc::channel();
    let mut paused = PausedRead {
        path,
        writer: None,
        lookup: Some(std::thread::spawn(move || wait.recv().unwrap())),
    };
    assert_eq!(
        paused.try_open_writer().unwrap_err().kind(),
        std::io::ErrorKind::NotFound
    );
    drop(paused);
    release.send(()).unwrap();
    root.close().unwrap();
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

#[test]
#[cfg(unix)]
fn stalled_staging_releases_the_waiter_but_retains_the_read_claim() {
    use skippy_inference_api::{CancellationToken, InferenceErrorKind};
    use std::{io::Write as _, sync::mpsc, thread};
    for expected in [InferenceErrorKind::Cancelled, InferenceErrorKind::Timeout] {
        let root = tempfile::tempdir().unwrap();
        let (mut kv, identity) = fixture(root.path());
        kv.payload = StagePrefixCachePayload::KvRecurrent;
        spill(&kv, &identity);
        record_ram(&kv, &identity, 4);
        let l3 = kv.l3.as_ref().unwrap();
        let location = l3
            .locate_longest(&identity.namespace, &identity.token_ids, 1)
            .unwrap()
            .unwrap();
        let (path, bytes) = pause_file(
            root.path()
                .join("pack-indexes")
                .join(format!("{}.json", location.manifest_key)),
        );
        let kv = Arc::new(kv);
        let request_kv = Arc::clone(&kv);
        let cancellation = CancellationToken::new();
        let control = CacheRuntimeContext::new(
            "stalled-reader".into(),
            Instant::now()
                + if expected == InferenceErrorKind::Timeout {
                    Duration::from_secs(1)
                } else {
                    Duration::from_secs(30)
                },
            Some(&cancellation),
        );
        let (done, result) = mpsc::channel();
        let lookup = thread::spawn(move || {
            let prepared = request_kv.prepare_local_restore_for_request(&[identity], &control);
            let _ = done.send(prepared.err().map(|error| error.kind()));
            // Join the reader's lifetime as well, including on an early panic.
            while Arc::strong_count(&request_kv) > 2 {
                thread::yield_now();
            }
        });
        let mut paused = PausedRead {
            path,
            writer: None,
            lookup: Some(lookup),
        };
        paused.wait_for_reader();
        if expected == InferenceErrorKind::Cancelled {
            cancellation.cancel();
        }
        assert_eq!(
            result.recv_timeout(Duration::from_secs(5)).unwrap(),
            Some(expected)
        );
        assert_eq!(kv.inflight_fills.len(), 1);
        assert_eq!(kv.l3.as_ref().unwrap().activity().bytes_read, 0);
        paused.writer.as_mut().unwrap().write_all(&bytes).unwrap();
        paused.finish().unwrap();
        assert!(kv.inflight_fills.is_empty());
        drop(kv);
        root.close().unwrap();
    }
}

#[cfg(unix)]
fn check_stalled_read(directory: &str) {
    use std::{io::Write as _, sync::mpsc, thread};
    let root = tempfile::tempdir().unwrap();
    let (kv, identity) = fixture(root.path());
    spill(&kv, &identity);
    resident(&kv, &identity, 4, 8);
    let location = kv
        .l3
        .as_ref()
        .unwrap()
        .locate_longest(&identity.namespace, &identity.token_ids, 1)
        .unwrap()
        .unwrap();
    let file = if directory == "prefixes" {
        let namespace = location.namespace_key.trim_start_matches("blake3:");
        let prefix = location.prefix_key.trim_start_matches("blake3:");
        root.path()
            .join(directory)
            .join(namespace)
            .join(format!("{:012}-{prefix}.key", location.token_count))
    } else {
        root.path()
            .join(directory)
            .join(format!("{}.json", location.manifest_key))
    };
    let (path, bytes) = pause_file(file);
    let kv = Arc::new(kv);
    let request_kv = Arc::clone(&kv);
    let request_identity = identity.clone();
    let scheduler = scheduler();
    let request_scheduler = scheduler.clone();
    let lookup = thread::spawn(move || {
        let control = CacheRuntimeContext::new(
            "stalled-extension".into(),
            Instant::now() + Duration::from_secs(30),
            None,
        );
        let mut prepared =
            request_kv.prepare_local_restore_for_request(&[request_identity], &control)?;
        request_scheduler.execute_runtime("restore-after-disk-lookup", move |runtime| {
            let restored = request_kv
                .restore_prepared_exact_state(runtime, "target", &mut prepared, None)
                .map_err(|error| {
                    skippy_inference_api::InferenceError::backend(error.to_string())
                })?;
            Ok((prepared, restored.is_none()))
        })
    });
    // Opening the writer synchronizes with the reader inside lookup or assembly.
    // Keep it empty: the real fs::read remains blocked, not a simulated sleep.
    let mut paused = PausedRead {
        path,
        writer: None,
        lookup: Some(lookup),
    };
    paused.wait_for_reader();
    let claims = kv.inflight_fills.len();
    let (progress_tx, progress_rx) = mpsc::channel();
    let progress = thread::spawn(move || {
        let result = scheduler.execute_runtime("unrelated-during-disk-lookup", |runtime| {
            Ok(runtime.active_session_count())
        });
        progress_tx.send(result).unwrap();
    });
    let completed = progress_rx.recv_timeout(Duration::from_secs(30));
    resident(&kv, &identity, 8, 9);
    paused.writer.as_mut().unwrap().write_all(&bytes).unwrap();
    let (prepared, resident_won) = paused.finish().unwrap().unwrap();
    progress.join().unwrap();
    if directory == "pack-indexes" {
        assert_eq!(claims, 1, "the checkpoint load must already be in flight");
        assert_eq!(kv.l3.as_ref().unwrap().activity().bytes_read, 272);
        assert!(kv.inflight_fills.is_empty());
    }
    assert_eq!(
        completed.unwrap().unwrap(),
        0,
        "unrelated scheduler work must complete before disk lookup resumes"
    );
    assert!(prepared.preparation_time() > Duration::ZERO);
    assert!(prepared.staged_tokens().is_none());
    assert!(
        kv.ordered_restore_candidates(&prepared).is_empty(),
        "the now-equal resident prefix must beat the earlier durable metadata"
    );
    assert!(
        resident_won,
        "the scheduled transaction must leave the native fallback intact"
    );
    assert_eq!(kv.radix.lock().unwrap().stats().resident_entries, 2);
    drop(prepared);
    drop(kv);
    root.close().unwrap();
}

#[test]
fn receipts_skip_exact_state_staging_and_restore() {
    let root = tempfile::tempdir().unwrap();
    let (mut kv, identity) = fixture(root.path());
    kv.payload = StagePrefixCachePayload::KvRecurrent;
    spill(&kv, &identity);
    record_ram(&kv, &identity, 4);

    // Preparing while receipts are active does not read or stage L3 payloads.
    kv.receipts_active = true;
    let l3 = kv.l3.as_ref().unwrap();
    let before = l3.activity().bytes_read;
    let mut prepared = kv.prepare_local_restore(std::slice::from_ref(&identity));
    assert_eq!(l3.activity().bytes_read, before);
    assert_eq!(prepared.staged_tokens(), None);
    assert!(kv.inflight_fills.is_empty());

    let mut runtime = RuntimeState::new_modelless_for_test(1);
    assert!(
        kv.restore_prepared_exact_state(&mut runtime, "target", &mut prepared, None)
            .unwrap()
            .is_none()
    );

    // Even if a restore was staged before receipts were checked, an active
    // stage receipt recorder refuses the import and drops the staged claim.
    kv.receipts_active = false;
    let mut staged = kv.prepare_local_restore(std::slice::from_ref(&identity));
    assert_eq!(staged.staged_tokens(), Some(8));
    assert_eq!(kv.inflight_fills.len(), 1);
    runtime.set_receipts(Arc::new(crate::receipts::StageReceipts::for_test(0)));
    assert!(
        kv.restore_prepared_exact_state(&mut runtime, "target", &mut staged, None)
            .unwrap()
            .is_none()
    );
    assert_eq!(staged.staged_tokens(), None);
    assert!(kv.inflight_fills.is_empty());

    drop(staged);
    drop(kv);
    root.close().unwrap();
}

#[test]
fn short_radix_on_first_identity_still_stages_deeper_l3_on_second_identity() {
    let root = tempfile::tempdir().unwrap();
    let (mut kv, base_identity) = fixture(root.path());
    kv.payload = StagePrefixCachePayload::KvRecurrent;
    kv.checkpoint_policy.stride_tokens = 128;

    let prompt: Vec<i32> = (1..=2048).collect();
    let mut id0 = base_identity.clone();
    id0.namespace = "ns-session".into();
    id0.page_id = "page-session".into();
    id0.token_ids = prompt.clone();

    let mut id1 = base_identity;
    id1.namespace = "ns-shared".into();
    id1.page_id = "page-shared".into();
    id1.token_ids = prompt;

    record_ram(&kv, &id0, 128);
    let mut desc = super::super::tests::native_desc();
    desc.token_count = 2048;
    desc.payload_bytes = 256;
    kv.l3
        .as_ref()
        .unwrap()
        .spill(
            &id1.namespace,
            &id1.token_ids,
            &ExactStatePayload::kv_recurrent(vec![1; 256], vec![2; 16]),
            Some(serde_json::to_string(&desc).unwrap()),
            None,
        )
        .unwrap();

    let identities = [id0, id1];
    let local = kv.prepare_local_restore(&identities);
    assert_eq!(local.staged_tokens(), Some(2048));
    assert_eq!(local.ready.as_ref().map(|ready| ready.index), Some(1));
    drop(local);

    let split = kv.prepare_exact_state_restore(&identities, false);
    assert_eq!(split.staged_tokens(), Some(2048));
    assert_eq!(split.ready.as_ref().map(|ready| ready.index), Some(1));
    drop(split);
    drop(kv);
    root.close().unwrap();
}

#[test]
fn l3_fill_claim_key_frames_model_state_namespace_and_manifest_unambiguously() {
    let a = format_l3_fill_claim_key("model-a", "state:1", "ns:x", "manifest");
    let b = format_l3_fill_claim_key("model-b", "state:1", "ns:x", "manifest");
    let c = format_l3_fill_claim_key("model-a", "state:1", "ns:y", "manifest");
    let d = format_l3_fill_claim_key("model-a", "state", "1|ns:x", "manifest");
    let e = format_l3_fill_claim_key("model-a:state:1", "", "ns:x", "manifest");
    for (left, right) in [(&a, &b), (&a, &c), (&a, &d), (&a, &e), (&b, &c)] {
        assert_ne!(left, right);
    }
}

#[test]
fn inflight_fill_siblings_do_not_starve_staging_executor_slots() {
    use skippy_cache::FillAcquireOutcome;
    use skippy_inference_api::CancellationToken;
    use std::{sync::mpsc, thread};

    let root = tempfile::tempdir().unwrap();
    let (mut kv, id_a) = fixture(root.path());
    kv.payload = StagePrefixCachePayload::KvRecurrent;
    spill(&kv, &id_a);

    // Distinct payload bytes so id_b has its own content-addressed manifest_key.
    let mut id_b = id_a.clone();
    id_b.namespace = "unrelated-tenant".into();
    id_b.page_id = "page-unrelated".into();
    id_b.token_ids = vec![9, 10, 11, 12, 13, 14, 15, 16];
    let desc_b = super::super::tests::native_desc();
    kv.l3
        .as_ref()
        .unwrap()
        .spill(
            &id_b.namespace,
            &id_b.token_ids,
            &ExactStatePayload::kv_recurrent(vec![3; 256], vec![4; 16]),
            Some(serde_json::to_string(&desc_b).unwrap()),
            None,
        )
        .unwrap();

    let l3 = kv.l3.as_ref().unwrap();
    let loc_a = l3
        .locate_longest(&id_a.namespace, &id_a.token_ids, 1)
        .unwrap()
        .unwrap();
    let claim_key_a = l3_fill_claim_key(l3, &loc_a);

    // Hold 1 active StagingExecutor worker + 1 active InflightFillTable leader for prefix A.
    let kv = Arc::new(kv);
    let executor = StagingExecutor::new();
    let (leader_entered_tx, leader_entered_rx) = mpsc::channel();
    let (release_leader_tx, release_leader_rx) = mpsc::channel();
    let leader_kv = Arc::clone(&kv);
    let leader_claim = claim_key_a.clone();
    executor
        .try_dispatch_reader(move || {
            let leader = match leader_kv.inflight_fills.acquire_or_subscribe(&leader_claim) {
                FillAcquireOutcome::Claimed(leader) => leader,
                _ => panic!("expected leader claim for prefix A"),
            };
            let _ = leader_entered_tx.send(());
            let _ = release_leader_rx.recv();
            drop(leader);
        })
        .ok()
        .expect("dispatch simulated leader");
    leader_entered_rx
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    assert_eq!(kv.inflight_fills.len(), 1);
    assert_eq!(executor.busy_workers(), 1);

    // Spawn 5 sibling waiters (> MAX_STAGING_SLOTS = 4) for the same prefix A,
    // waiting for each sibling's short executor lookup to finish and release its
    // worker slot before spawning the next so all 5 are deterministically parked
    // in `wait_for_inflight_fill` on their own caller threads.
    let cancel_siblings = CancellationToken::new();
    let mut siblings = Vec::new();
    for idx in 0..5 {
        let sib_kv = Arc::clone(&kv);
        let sib_id = id_a.clone();
        let sib_exec = executor.clone();
        let sib_cancel = cancel_siblings.clone();
        let target_completed = executor.completed_jobs() + 1;
        siblings.push(thread::spawn(move || {
            let control = CacheRuntimeContext::new(
                format!("sibling-a-{idx}"),
                Instant::now() + Duration::from_secs(30),
                Some(&sib_cancel),
            );
            sib_kv.prepare_exact_state_restore_on_executor(
                &[sib_id],
                false,
                sib_kv.local_restore_policy(),
                &control,
                &sib_exec,
            )
        }));
        let settle_deadline = Instant::now() + Duration::from_secs(5);
        while executor.completed_jobs() < target_completed || executor.busy_workers() > 1 {
            assert!(
                Instant::now() < settle_deadline,
                "sibling {idx} must release its StagingExecutor worker thread while waiting on InflightFillTable"
            );
            thread::sleep(Duration::from_millis(5));
        }
    }

    // Unrelated prefix B must still stage concurrently without hitting Busy.
    let control_b = CacheRuntimeContext::new(
        "unrelated-b".into(),
        Instant::now() + Duration::from_secs(30),
        None,
    );
    let prepared_b = kv
        .prepare_exact_state_restore_on_executor(
            &[id_b],
            false,
            kv.local_restore_policy(),
            &control_b,
            &executor,
        )
        .unwrap();
    assert_eq!(
        prepared_b.staged_tokens(),
        Some(8),
        "unrelated prefix must not be starved by 5 siblings waiting on prefix A"
    );
    drop(prepared_b);

    // Cancel siblings and release leader cleanly.
    cancel_siblings.cancel();
    for sibling in siblings {
        let _ = sibling.join().unwrap();
    }
    let _ = release_leader_tx.send(());
    let cleanup_deadline = Instant::now() + Duration::from_secs(5);
    while !kv.inflight_fills.is_empty() || executor.busy_workers() > 0 {
        assert!(Instant::now() < cleanup_deadline, "leader did not release");
        thread::sleep(Duration::from_millis(5));
    }
    drop(kv);
    root.close().unwrap();
}

#[test]
fn split_boundary_probes_and_stages_longer_l3_candidate_despite_shorter_full_radix_hit() {
    let root = tempfile::tempdir().unwrap();
    let (mut kv, mut id_long) = fixture(root.path());
    kv.payload = StagePrefixCachePayload::KvRecurrent;

    id_long.namespace = "shared-long".into();
    id_long.page_id = "page-long-200".into();
    id_long.token_ids = (1..=200).collect();

    let mut id_short = id_long.clone();
    id_short.namespace = "session-short".into();
    id_short.page_id = "page-short-64".into();
    id_short.token_ids = (1..=64).collect();

    record_ram(&kv, &id_short, 64);

    let mut desc = super::super::tests::native_desc();
    desc.token_count = 200;
    desc.payload_bytes = 256;
    kv.l3
        .as_ref()
        .unwrap()
        .spill(
            &id_long.namespace,
            &id_long.token_ids,
            &ExactStatePayload::kv_recurrent(vec![1; 256], vec![2; 16]),
            Some(serde_json::to_string(&desc).unwrap()),
            None,
        )
        .unwrap();

    for identities in [
        [id_long.clone(), id_short.clone()],
        [id_short.clone(), id_long.clone()],
    ] {
        let prepared = kv.prepare_exact_state_restore(&identities, false);
        assert_eq!(
            prepared.staged_tokens(),
            Some(200),
            "short 64-token full radix hit must not suppress 200-token L3 candidate under SplitBoundary"
        );
        drop(prepared);
    }

    drop(kv);
    root.close().unwrap();
}
