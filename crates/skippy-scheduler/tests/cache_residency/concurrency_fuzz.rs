use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::json;
use skippy_cache::disk_policy::{DiskCacheBudget, acquire_disk_cache};
use skippy_cache::{
    ExactStatePayload, ExactStatePayloadKind, FillAcquireOutcome, FillLeader, FillWaitStatus,
    InflightFillTable, L2Origin, L2Tier, L3CacheManager, L3EffectiveState, L3Location,
    L3RestoreInvalidation, L3Tier, StoreLimits, l2_cache_key, segment_digest,
};
use skippy_inference_api::{CancelWakeGuard, CancellationToken, StreamCancelReason};

use super::clock::{MonotonicClock, SampleRing};
use super::counters::HardwareCounterSession;
use super::metrics::{ArmReport, BenchmarkReport, ThresholdSpec};
use super::platform::{
    CacheTopology, ScopedTempDir, ThreadRole, apply_thread_placement, deterministic_bytes,
};

const MODEL_ID: &str = "conc-fuzz-model";
const STATE_ID: &str = "conc-fuzz-state";
const DEFAULT_SEED: u64 = 0xC0C0_F022_5190_A11C;
const NAMESPACES: [&str; 2] = ["ns-conc-a", "ns-conc-b"];
const MAX_INFLIGHT_SLOTS: usize = 64;
const WORKER_TIMEOUT: Duration = Duration::from_secs(15);
const SHORT_TIMEOUT: Duration = Duration::from_secs(5);

pub(crate) struct ConcurrencyFuzzScale {
    pub(crate) mode: &'static str,
    pub(crate) l3_race_rounds: usize,
    pub(crate) cancel_rounds: usize,
    pub(crate) inflight_rounds: usize,
    pub(crate) chaos_iters: usize,
    pub(crate) payload_bytes: usize,
}

impl ConcurrencyFuzzScale {
    pub(crate) fn ci_smoke() -> Self {
        let override_iters = env_usize("SKIPPY_BENCH_FUZZ_ITERS");
        Self {
            mode: "ci-smoke",
            l3_race_rounds: override_iters.unwrap_or(24).min(64),
            cancel_rounds: override_iters.map_or(400, |n| n.max(200)),
            inflight_rounds: override_iters.unwrap_or(120),
            chaos_iters: override_iters.unwrap_or(48),
            payload_bytes: 8 * 1024,
        }
    }

    pub(crate) fn full_hardware() -> Self {
        let override_iters = env_usize("SKIPPY_BENCH_FUZZ_ITERS");
        Self {
            mode: "full-hardware",
            l3_race_rounds: override_iters.unwrap_or(96),
            cancel_rounds: override_iters.map_or(1500, |n| n.max(1000)),
            inflight_rounds: override_iters.unwrap_or(400),
            chaos_iters: override_iters.unwrap_or(192),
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

fn open_test_l3(label: &str, budget_bytes: u64) -> (ScopedTempDir, L3CacheManager, Arc<L3Tier>) {
    let tempdir = ScopedTempDir::new(label);
    let manager = acquire_disk_cache(tempdir.path(), DiskCacheBudget::Auto, 0)
        .expect("acquire auto disk cache")
        .expect("auto disk cache open");
    manager
        .update_limits(StoreLimits::new(budget_bytes, 0))
        .expect("set L3 budget");
    let tier = Arc::new(manager.tier_for_model(MODEL_ID.to_string(), STATE_ID.to_string(), 4096));
    (tempdir, manager, tier)
}

fn is_not_found_err(err: &(dyn std::error::Error + 'static)) -> bool {
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(cause) = current {
        if let Some(io_err) = cause.downcast_ref::<std::io::Error>()
            && io_err.kind() == std::io::ErrorKind::NotFound
        {
            return true;
        }
        current = cause.source();
    }
    let msg = format!("{err}");
    msg.contains("No such file") || msg.contains("NotFound")
}

fn await_worker<T>(
    rx: &mpsc::Receiver<T>,
    handle: thread::JoinHandle<()>,
    timeout: Duration,
    label: &str,
) -> Result<T, String> {
    match rx.recv_timeout(timeout) {
        Ok(value) => {
            handle
                .join()
                .map_err(|_| format!("{label} panicked after reporting"))?;
            Ok(value)
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => match handle.join() {
            Err(_) => Err(format!("{label} panicked")),
            Ok(()) => Err(format!("{label} exited without reporting")),
        },
        Err(mpsc::RecvTimeoutError::Timeout) => Err(format!(
            "{label} timed out after {}ms (hang/deadlock)",
            timeout.as_millis()
        )),
    }
}

#[derive(Default)]
struct ConcurrencyAudit {
    passed: Vec<String>,
    failures: Vec<String>,
}

impl ConcurrencyAudit {
    fn check(&mut self, id: &str, ok: bool, detail: impl Into<String>) {
        let msg = format!("{id}: {}", detail.into());
        if ok {
            self.passed.push(msg);
        } else {
            self.failures.push(msg);
        }
    }
}

fn audit_case_1a_pinned_load_vs_invalidate(
    audit: &mut ConcurrencyAudit,
    seed: u64,
    rounds: usize,
    payload_bytes: usize,
) {
    let (_tmp, _manager, l3) = open_test_l3("conc-1a", 1024 * 1024);
    let mut load_failures = 0usize;
    let mut pinned_unlink_true = 0usize;
    let mut pinned_unlink_errors = 0usize;
    let mut unpin_unlink_failures = 0usize;
    let mut worker_errors = Vec::new();
    let sample_rounds = rounds.min(16);

    for round in 0..sample_rounds {
        let tokens = vec![100 + round as i32, 200 + round as i32, 300];
        let canonical = deterministic_bytes(seed ^ (round as u64 + 0x1A00), payload_bytes);
        let payload = ExactStatePayload::full_state(canonical.clone());
        let key = l3
            .spill_with_cost(NAMESPACES[0], &tokens, &payload, None, None, None)
            .expect("case 1a seed spill")
            .expect("case 1a key");
        let loc = l3
            .locate_longest_at_least(NAMESPACES[0], &tokens, 8, 1)
            .expect("case 1a locate")
            .expect("case 1a location");
        let pin = l3.store().pin(&key);

        let barrier = Arc::new(Barrier::new(2));
        let (tx_load, rx_load) = mpsc::channel();
        let (tx_inv, rx_inv) = mpsc::channel();

        let l3_r = Arc::clone(&l3);
        let b_r = Arc::clone(&barrier);
        let loc_r = loc.clone();
        let expected = canonical.clone();
        let h_load = thread::spawn(move || {
            b_r.wait();
            let res = l3_r.load_bounded_for_restore(&loc_r, payload_bytes as u64);
            let ok = match res {
                Ok((fill, _)) => payload_bytes_vec(&fill.payload) == expected,
                Err(_) => false,
            };
            let _ = tx_load.send(ok);
        });

        let l3_i = Arc::clone(&l3);
        let b_i = Arc::clone(&barrier);
        let key_i = key.clone();
        let h_inv = thread::spawn(move || {
            b_i.wait();
            let mut removed_any = false;
            let mut errs = 0usize;
            for _ in 0..8 {
                match l3_i.invalidate_manifest(&key_i) {
                    Ok(true) => removed_any = true,
                    Ok(false) => {}
                    Err(_) => errs += 1,
                }
            }
            let _ = tx_inv.send((removed_any, errs));
        });

        match await_worker(&rx_load, h_load, SHORT_TIMEOUT, "case1a-load") {
            Ok(true) => {}
            Ok(false) => load_failures += 1,
            Err(e) => worker_errors.push(e),
        }
        match await_worker(&rx_inv, h_inv, SHORT_TIMEOUT, "case1a-invalidate") {
            Ok((removed_any, errs)) => {
                if removed_any {
                    pinned_unlink_true += 1;
                }
                pinned_unlink_errors += errs;
            }
            Err(e) => worker_errors.push(e),
        }

        drop(pin);
        if !matches!(l3.invalidate_manifest(&key), Ok(true)) {
            unpin_unlink_failures += 1;
        }
    }

    audit.check(
        "Case1a.pinned_load_succeeds",
        load_failures == 0 && worker_errors.is_empty(),
        format!(
            "rounds={sample_rounds} load_failures={load_failures} worker_errors={worker_errors:?}"
        ),
    );
    audit.check(
        "Case1a.invalidate_blocked_while_pinned",
        pinned_unlink_true == 0 && pinned_unlink_errors == 0 && unpin_unlink_failures == 0,
        format!(
            "pinned_unlink_true={pinned_unlink_true} errs={pinned_unlink_errors} unpin_unlink_failures={unpin_unlink_failures}"
        ),
    );
}

struct SpillRaceOutcome {
    spills_ok: usize,
    not_found_aborts: usize,
    other_errors: usize,
    first_error: Option<String>,
}

struct Case1bContext {
    rounds: usize,
    seed: u64,
    payload_bytes: usize,
    l3: Arc<L3Tier>,
    keys_pool: Arc<Mutex<Vec<String>>>,
    start_barrier: Arc<Barrier>,
    end_barrier: Arc<Barrier>,
}

struct InvalidateRaceOutcome {
    unlinked: usize,
    errors: usize,
    first_error: Option<String>,
}

fn spawn_case_1b_spiller(
    tid: usize,
    ctx: &Case1bContext,
) -> (mpsc::Receiver<SpillRaceOutcome>, thread::JoinHandle<()>) {
    let rounds = ctx.rounds;
    let seed = ctx.seed;
    let payload_bytes = ctx.payload_bytes;
    let l3 = Arc::clone(&ctx.l3);
    let keys_pool = Arc::clone(&ctx.keys_pool);
    let start_barrier = Arc::clone(&ctx.start_barrier);
    let end_barrier = Arc::clone(&ctx.end_barrier);
    let (tx, rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let mut out = SpillRaceOutcome {
            spills_ok: 0,
            not_found_aborts: 0,
            other_errors: 0,
            first_error: None,
        };
        for round in 0..rounds {
            start_barrier.wait();
            for seq in 0..3usize {
                let id = (round * 16 + tid * 4 + seq) as i32;
                let tokens = vec![1000 + id, 2000 + id, 3000 + seq as i32];
                let bytes = deterministic_bytes(seed ^ ((id as u64 + 1) << 20), payload_bytes);
                let payload = ExactStatePayload::full_state(bytes);
                match l3.spill_with_cost(
                    NAMESPACES[seq % NAMESPACES.len()],
                    &tokens,
                    &payload,
                    None,
                    None,
                    None,
                ) {
                    Ok(Some(key)) => {
                        out.spills_ok += 1;
                        if let Ok(mut guard) = keys_pool.lock() {
                            guard.push(key);
                        }
                    }
                    Ok(None) => {}
                    Err(err) => {
                        if is_not_found_err(err.as_ref()) {
                            out.not_found_aborts += 1;
                        } else {
                            out.other_errors += 1;
                        }
                        if out.first_error.is_none() {
                            out.first_error = Some(format!("{err:#}"));
                        }
                    }
                }
            }
            end_barrier.wait();
        }
        let _ = tx.send(out);
    });
    (rx, handle)
}

fn spawn_case_1b_invalidator(
    tid: usize,
    ctx: &Case1bContext,
) -> (
    mpsc::Receiver<InvalidateRaceOutcome>,
    thread::JoinHandle<()>,
) {
    let rounds = ctx.rounds;
    let l3 = Arc::clone(&ctx.l3);
    let keys_pool = Arc::clone(&ctx.keys_pool);
    let start_barrier = Arc::clone(&ctx.start_barrier);
    let end_barrier = Arc::clone(&ctx.end_barrier);
    let (tx, rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let mut out = InvalidateRaceOutcome {
            unlinked: 0,
            errors: 0,
            first_error: None,
        };
        for _ in 0..rounds {
            start_barrier.wait();
            let snapshot = keys_pool.lock().map(|g| g.clone()).unwrap_or_default();
            let iter: Box<dyn Iterator<Item = &String>> = if tid.is_multiple_of(2) {
                Box::new(snapshot.iter().rev())
            } else {
                Box::new(snapshot.iter())
            };
            for key in iter {
                match l3.invalidate_manifest(key) {
                    Ok(true) => out.unlinked += 1,
                    Ok(false) => {}
                    Err(err) => {
                        out.errors += 1;
                        if out.first_error.is_none() {
                            out.first_error = Some(format!("{err:#}"));
                        }
                    }
                }
            }
            end_barrier.wait();
        }
        let _ = tx.send(out);
    });
    (rx, handle)
}

fn audit_case_1b_spill_gc_vs_invalidate(
    audit: &mut ConcurrencyAudit,
    seed: u64,
    rounds: usize,
    payload_bytes: usize,
) {
    let tight_budget = (payload_bytes * 10).max(96 * 1024) as u64;
    let (_tmp, manager, l3) = open_test_l3("conc-1b", tight_budget);
    let keys_pool: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let start_barrier = Arc::new(Barrier::new(5));
    let end_barrier = Arc::new(Barrier::new(5));
    let ctx = Case1bContext {
        rounds,
        seed: seed ^ 0x1B00,
        payload_bytes,
        l3: Arc::clone(&l3),
        keys_pool: Arc::clone(&keys_pool),
        start_barrier: Arc::clone(&start_barrier),
        end_barrier: Arc::clone(&end_barrier),
    };

    let mut spillers = Vec::new();
    for tid in 0..2 {
        spillers.push(spawn_case_1b_spiller(tid, &ctx));
    }
    let mut invalidators = Vec::new();
    for tid in 0..2 {
        invalidators.push(spawn_case_1b_invalidator(tid, &ctx));
    }

    let mut seed_errors = 0usize;
    for round in 0..rounds {
        let mut seeded = Vec::with_capacity(8);
        for slot in 0..8usize {
            let id = (round * 32 + slot) as i32;
            let tokens = vec![5000 + id, 6000 + slot as i32];
            let bytes = deterministic_bytes(seed ^ ((id as u64 + 1) << 12), payload_bytes);
            let payload = ExactStatePayload::full_state(bytes);
            match l3.spill_with_cost(NAMESPACES[slot % 2], &tokens, &payload, None, None, None) {
                Ok(Some(k)) => seeded.push(k),
                Ok(None) => {}
                Err(_) => seed_errors += 1,
            }
        }
        if let Ok(mut guard) = keys_pool.lock() {
            *guard = seeded;
        }
        start_barrier.wait();
        end_barrier.wait();
    }

    let mut spills_ok = 0usize;
    let mut not_found_aborts = 0usize;
    let mut other_spill_errors = 0usize;
    let mut first_spill_err = None;
    let mut worker_errors = Vec::new();
    for (idx, (rx, h)) in spillers.into_iter().enumerate() {
        match await_worker(&rx, h, WORKER_TIMEOUT, &format!("case1b-spiller-{idx}")) {
            Ok(out) => {
                spills_ok += out.spills_ok;
                not_found_aborts += out.not_found_aborts;
                other_spill_errors += out.other_errors;
                if first_spill_err.is_none() {
                    first_spill_err = out.first_error;
                }
            }
            Err(e) => worker_errors.push(e),
        }
    }

    let mut total_unlinked = 0usize;
    let mut inv_errors = 0usize;
    let mut first_inv_err = None;
    for (idx, (rx, h)) in invalidators.into_iter().enumerate() {
        match await_worker(&rx, h, WORKER_TIMEOUT, &format!("case1b-inv-{idx}")) {
            Ok(out) => {
                total_unlinked += out.unlinked;
                inv_errors += out.errors;
                if first_inv_err.is_none() {
                    first_inv_err = out.first_error;
                }
            }
            Err(e) => worker_errors.push(e),
        }
    }

    let usage = manager.usage();
    let inventory = manager.inventory();
    let consistent = match (&usage, &inventory) {
        (Ok(u), Ok(inv)) => u.manifests as usize == inv.len(),
        _ => false,
    };
    let evictions = manager.activity_without_inventory().evictions;

    audit.check(
        "Case1b.spill_gc_vs_invalidate_zero_not_found_aborts",
        not_found_aborts == 0
            && other_spill_errors == 0
            && seed_errors == 0
            && worker_errors.is_empty(),
        format!(
            "rounds={rounds} spills_ok={spills_ok} unlinked={total_unlinked} evictions={evictions} not_found_aborts={not_found_aborts} other_errors={other_spill_errors} first_err={first_spill_err:?} worker_errors={worker_errors:?}"
        ),
    );
    audit.check(
        "Case1b.invalidate_errors_zero",
        inv_errors == 0,
        format!("inv_errors={inv_errors} first_inv_err={first_inv_err:?}"),
    );
    audit.check(
        "Case1b.post_run_usage_manifest_consistency",
        consistent && manager.effective_status().state == L3EffectiveState::Active,
        format!(
            "usage={:?} inv_len={:?} status={:?}",
            usage.as_ref().map(|u| (u.manifests, u.used_bytes)),
            inventory.as_ref().map(Vec::len),
            manager.effective_status().state
        ),
    );
}

fn audit_case_1c_lifecycle_vs_invalidate(
    audit: &mut ConcurrencyAudit,
    seed: u64,
    rounds: usize,
    payload_bytes: usize,
) {
    let (_tmp, manager, l3) = open_test_l3("conc-1c", 1024 * 1024);
    let mut lifecycle_errors = 0usize;
    let mut first_lifecycle_err = None;
    let mut inv_errors = 0usize;
    let mut corrupt_reads = 0usize;
    let mut worker_errors = Vec::new();
    let sample_rounds = rounds.min(16);

    for round in 0..sample_rounds {
        let mut keys = Vec::new();
        let mut locs: Vec<(L3Location, Vec<u8>)> = Vec::new();
        for slot in 0..4usize {
            let tokens = vec![7000 + (round * 8 + slot) as i32, 7100 + slot as i32];
            let canonical = deterministic_bytes(
                seed ^ ((round as u64) << 16) ^ (slot as u64 + 1),
                payload_bytes,
            );
            let payload = ExactStatePayload::full_state(canonical.clone());
            let key = l3
                .spill_with_cost(NAMESPACES[0], &tokens, &payload, None, None, None)
                .expect("case 1c seed spill")
                .expect("case 1c key");
            if let Ok(Some(loc)) = l3.locate_longest_at_least(NAMESPACES[0], &tokens, 8, 1) {
                locs.push((loc, canonical));
            }
            keys.push(key);
        }

        let barrier = Arc::new(Barrier::new(3));
        let (tx_life, rx_life) = mpsc::channel();
        let (tx_inv, rx_inv) = mpsc::channel();
        let (tx_read, rx_read) = mpsc::channel();

        let mgr = manager.clone();
        let b1 = Arc::clone(&barrier);
        let h_life = thread::spawn(move || {
            b1.wait();
            let res = if round.is_multiple_of(2) {
                mgr.prune_to(0)
            } else {
                mgr.clear_model(MODEL_ID)
            };
            let _ = tx_life.send(res.err().map(|e| format!("{e:#}")));
        });

        let l3_i = Arc::clone(&l3);
        let b2 = Arc::clone(&barrier);
        let h_inv = thread::spawn(move || {
            b2.wait();
            let mut errs = 0usize;
            for key in &keys {
                if l3_i.invalidate_manifest(key).is_err() {
                    errs += 1;
                }
            }
            let _ = tx_inv.send(errs);
        });

        let l3_r = Arc::clone(&l3);
        let b3 = Arc::clone(&barrier);
        let h_read = thread::spawn(move || {
            b3.wait();
            let mut corrupt = 0usize;
            for (loc, expected) in &locs {
                if let Ok((fill, _)) = l3_r.load_bounded_for_restore(loc, payload_bytes as u64)
                    && payload_bytes_vec(&fill.payload) != *expected
                {
                    corrupt += 1;
                }
            }
            let _ = tx_read.send(corrupt);
        });

        match await_worker(&rx_life, h_life, SHORT_TIMEOUT, "case1c-lifecycle") {
            Ok(Some(err)) => {
                lifecycle_errors += 1;
                if first_lifecycle_err.is_none() {
                    first_lifecycle_err = Some(err);
                }
            }
            Ok(None) => {}
            Err(e) => worker_errors.push(e),
        }
        match await_worker(&rx_inv, h_inv, SHORT_TIMEOUT, "case1c-invalidate") {
            Ok(e) => inv_errors += e,
            Err(e) => worker_errors.push(e),
        }
        match await_worker(&rx_read, h_read, SHORT_TIMEOUT, "case1c-read") {
            Ok(c) => corrupt_reads += c,
            Err(e) => worker_errors.push(e),
        }
    }

    let _ = manager.clear_model(MODEL_ID);
    let remaining_for_model = manager
        .inventory()
        .map(|inv| {
            inv.into_iter()
                .filter(|e| e.model_identity == MODEL_ID)
                .count()
        })
        .unwrap_or(usize::MAX);

    audit.check(
        "Case1c.lifecycle_guards_vs_invalidate",
        lifecycle_errors == 0
            && inv_errors == 0
            && corrupt_reads == 0
            && remaining_for_model == 0
            && worker_errors.is_empty(),
        format!(
            "rounds={sample_rounds} lifecycle_errors={lifecycle_errors} first_err={first_lifecycle_err:?} inv_errors={inv_errors} corrupt_reads={corrupt_reads} remaining={remaining_for_model} worker_errors={worker_errors:?}"
        ),
    );
}

#[derive(Default)]
struct CancelRaceCounters {
    none_with_atomic_false: AtomicUsize,
    some_missed_wakeup: AtomicUsize,
    some_duplicate_wakeup: AtomicUsize,
    dropper_duplicate_wakeup: AtomicUsize,
    none_observed: AtomicUsize,
    some_observed: AtomicUsize,
}

fn spawn_cancel_registrar_retained(
    tokens: Arc<Vec<CancellationToken>>,
    start_barrier: Arc<Barrier>,
    end_barrier: Arc<Barrier>,
    counters: Arc<CancelRaceCounters>,
) -> (mpsc::Receiver<()>, thread::JoinHandle<()>) {
    let (tx, rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        for token in tokens.iter() {
            let fired = Arc::new(AtomicUsize::new(0));
            let fired_cb = Arc::clone(&fired);
            start_barrier.wait();
            let guard = token.register_sync_wakeup(move || {
                fired_cb.fetch_add(1, Ordering::AcqRel);
            });
            if guard.is_none() {
                counters.none_observed.fetch_add(1, Ordering::Relaxed);
                if !token.as_atomic().load(Ordering::Acquire) {
                    counters
                        .none_with_atomic_false
                        .fetch_add(1, Ordering::Relaxed);
                }
            } else {
                counters.some_observed.fetch_add(1, Ordering::Relaxed);
            }
            end_barrier.wait();
            if guard.is_some() {
                let count = fired.load(Ordering::Acquire);
                if count == 0 {
                    counters.some_missed_wakeup.fetch_add(1, Ordering::Relaxed);
                } else if count > 1 {
                    counters
                        .some_duplicate_wakeup
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
            drop(guard);
        }
        let _ = tx.send(());
    });
    (rx, handle)
}

fn spawn_cancel_registrar_prober(
    tokens: Arc<Vec<CancellationToken>>,
    start_barrier: Arc<Barrier>,
    end_barrier: Arc<Barrier>,
    counters: Arc<CancelRaceCounters>,
) -> (mpsc::Receiver<()>, thread::JoinHandle<()>) {
    let (tx, rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        for token in tokens.iter() {
            start_barrier.wait();
            let mut probe_counts = Vec::with_capacity(16);
            for _ in 0..64 {
                let fired = Arc::new(AtomicUsize::new(0));
                let fired_cb = Arc::clone(&fired);
                let guard = token.register_sync_wakeup(move || {
                    fired_cb.fetch_add(1, Ordering::AcqRel);
                });
                match guard {
                    None => {
                        counters.none_observed.fetch_add(1, Ordering::Relaxed);
                        if !token.as_atomic().load(Ordering::Acquire) {
                            counters
                                .none_with_atomic_false
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        break;
                    }
                    Some(g) => {
                        probe_counts.push(fired);
                        drop(g);
                    }
                }
            }
            end_barrier.wait();
            for count in probe_counts {
                if count.load(Ordering::Acquire) > 1 {
                    counters
                        .dropper_duplicate_wakeup
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        let _ = tx.send(());
    });
    (rx, handle)
}

fn spawn_cancel_guard_dropper(
    tokens: Arc<Vec<CancellationToken>>,
    start_barrier: Arc<Barrier>,
    end_barrier: Arc<Barrier>,
    counters: Arc<CancelRaceCounters>,
) -> (mpsc::Receiver<()>, thread::JoinHandle<()>) {
    let (tx, rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        for token in tokens.iter() {
            let fired = Arc::new(AtomicUsize::new(0));
            let fired_cb = Arc::clone(&fired);
            let guard = token.register_sync_wakeup(move || {
                fired_cb.fetch_add(1, Ordering::AcqRel);
            });
            start_barrier.wait();
            drop(guard);
            end_barrier.wait();
            if fired.load(Ordering::Acquire) > 1 {
                counters
                    .dropper_duplicate_wakeup
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        let _ = tx.send(());
    });
    (rx, handle)
}

fn audit_case_2a_cancel_race(audit: &mut ConcurrencyAudit, rounds: usize) {
    let tokens: Arc<Vec<CancellationToken>> = Arc::new(
        (0..rounds)
            .map(|_| CancellationToken::new())
            .collect::<Vec<_>>(),
    );
    const RETAINED: usize = 2;
    const PROBERS: usize = 2;
    const DROPPERS: usize = 2;
    let total_threads = 1 + RETAINED + PROBERS + DROPPERS;
    let start_barrier = Arc::new(Barrier::new(total_threads));
    let end_barrier = Arc::new(Barrier::new(total_threads));
    let counters = Arc::new(CancelRaceCounters::default());

    let mut workers = Vec::with_capacity(total_threads);
    {
        let tokens_c = Arc::clone(&tokens);
        let sb = Arc::clone(&start_barrier);
        let eb = Arc::clone(&end_barrier);
        let (tx, rx) = mpsc::channel();
        let h = thread::spawn(move || {
            for (idx, token) in tokens_c.iter().enumerate() {
                sb.wait();
                if idx.is_multiple_of(2) {
                    token.cancel();
                } else {
                    token.cancel_with_reason(StreamCancelReason::ClientDisconnected);
                }
                eb.wait();
            }
            let _ = tx.send(());
        });
        workers.push(("case2a-canceller", rx, h));
    }
    for _ in 0..RETAINED {
        let (rx, h) = spawn_cancel_registrar_retained(
            Arc::clone(&tokens),
            Arc::clone(&start_barrier),
            Arc::clone(&end_barrier),
            Arc::clone(&counters),
        );
        workers.push(("case2a-registrar-retained", rx, h));
    }
    for _ in 0..PROBERS {
        let (rx, h) = spawn_cancel_registrar_prober(
            Arc::clone(&tokens),
            Arc::clone(&start_barrier),
            Arc::clone(&end_barrier),
            Arc::clone(&counters),
        );
        workers.push(("case2a-registrar-prober", rx, h));
    }
    for _ in 0..DROPPERS {
        let (rx, h) = spawn_cancel_guard_dropper(
            Arc::clone(&tokens),
            Arc::clone(&start_barrier),
            Arc::clone(&end_barrier),
            Arc::clone(&counters),
        );
        workers.push(("case2a-dropper", rx, h));
    }

    let mut worker_errors = Vec::new();
    for (label, rx, h) in workers {
        if let Err(e) = await_worker(&rx, h, WORKER_TIMEOUT, label) {
            worker_errors.push(e);
        }
    }

    let none_atomic_false = counters.none_with_atomic_false.load(Ordering::Acquire);
    let missed = counters.some_missed_wakeup.load(Ordering::Acquire);
    let dup = counters.some_duplicate_wakeup.load(Ordering::Acquire);
    let drop_dup = counters.dropper_duplicate_wakeup.load(Ordering::Acquire);
    let none_obs = counters.none_observed.load(Ordering::Acquire);
    let some_obs = counters.some_observed.load(Ordering::Acquire);

    audit.check(
        "Case2a.register_none_implies_atomic_cancelled_true",
        none_atomic_false == 0 && worker_errors.is_empty(),
        format!(
            "rounds={rounds} none_observed={none_obs} ordering_violations={none_atomic_false} worker_errors={worker_errors:?}"
        ),
    );
    audit.check(
        "Case2a.register_some_fires_exactly_once",
        missed == 0 && dup == 0 && drop_dup == 0,
        format!(
            "some_observed={some_obs} missed={missed} duplicates={dup} dropper_duplicates={drop_dup}"
        ),
    );
}

fn audit_case_2b_sibling_guard_drop(audit: &mut ConcurrencyAudit) {
    let (tx, rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let mut ok_rounds = 0usize;
        for _ in 0..32 {
            let token = CancellationToken::new();
            let guard_a: Arc<Mutex<Option<CancelWakeGuard>>> = Arc::new(Mutex::new(None));
            let guard_b: Arc<Mutex<Option<CancelWakeGuard>>> = Arc::new(Mutex::new(None));
            let fired_a = Arc::new(AtomicUsize::new(0));
            let fired_b = Arc::new(AtomicUsize::new(0));
            let fired_c = Arc::new(AtomicUsize::new(0));

            let gb_drop = Arc::clone(&guard_b);
            let fa = Arc::clone(&fired_a);
            let tok_reenter = token.clone();
            let ga = token.register_sync_wakeup(move || {
                fa.fetch_add(1, Ordering::AcqRel);
                let _dropped = gb_drop.lock().ok().and_then(|mut g| g.take());
                assert!(tok_reenter.register_sync_wakeup(|| {}).is_none());
            });
            *guard_a.lock().expect("lock a") = ga;

            let fb = Arc::clone(&fired_b);
            let gb = token.register_sync_wakeup(move || {
                fb.fetch_add(1, Ordering::AcqRel);
            });
            *guard_b.lock().expect("lock b") = gb;

            let ga_drop = Arc::clone(&guard_a);
            let fc = Arc::clone(&fired_c);
            let _gc = token.register_sync_wakeup(move || {
                fc.fetch_add(1, Ordering::AcqRel);
                let _dropped = ga_drop.lock().ok().and_then(|mut g| g.take());
            });

            token.cancel();

            if fired_a.load(Ordering::Acquire) == 1
                && fired_b.load(Ordering::Acquire) <= 1
                && fired_c.load(Ordering::Acquire) == 1
            {
                ok_rounds += 1;
            }
        }
        let _ = tx.send(ok_rounds);
    });

    match await_worker(&rx, handle, SHORT_TIMEOUT, "case2b-sibling-drop") {
        Ok(ok_rounds) => audit.check(
            "Case2b.callback_dropping_sibling_guard_no_deadlock",
            ok_rounds == 32,
            format!("ok_rounds={ok_rounds}/32"),
        ),
        Err(e) => audit.check(
            "Case2b.callback_dropping_sibling_guard_no_deadlock",
            false,
            e,
        ),
    }
}

fn audit_case_2c_panic_isolation(audit: &mut ConcurrencyAudit) {
    let token = CancellationToken::new();
    let before = Arc::new(AtomicUsize::new(0));
    let after_a = Arc::new(AtomicUsize::new(0));
    let after_b = Arc::new(AtomicUsize::new(0));

    let b = Arc::clone(&before);
    let _g1 = token.register_sync_wakeup(move || {
        b.fetch_add(1, Ordering::AcqRel);
    });
    let _g2 = token.register_sync_wakeup(|| {
        panic!("intentional sync wakeup callback panic");
    });
    let aa = Arc::clone(&after_a);
    let _g3 = token.register_sync_wakeup(move || {
        aa.fetch_add(1, Ordering::AcqRel);
    });
    let ab = Arc::clone(&after_b);
    let _g4 = token.register_sync_wakeup(move || {
        ab.fetch_add(1, Ordering::AcqRel);
    });

    let _ = catch_unwind(AssertUnwindSafe(|| token.cancel()));

    let b_cnt = before.load(Ordering::Acquire);
    let a1_cnt = after_a.load(Ordering::Acquire);
    let a2_cnt = after_b.load(Ordering::Acquire);
    audit.check(
        "Case2c.panicking_callback_does_not_strand_subsequent_waiters",
        b_cnt == 1 && a1_cnt == 1 && a2_cnt == 1 && token.as_atomic().load(Ordering::Acquire),
        format!(
            "before={b_cnt} after_a={a1_cnt} after_b={a2_cnt} cancelled_atomic={}",
            token.as_atomic().load(Ordering::Acquire)
        ),
    );
}

fn audit_case_3a_leader_panic_unwind(audit: &mut ConcurrencyAudit) {
    const SIBLINGS: usize = 4;
    const ROUNDS: usize = 16;
    let table = Arc::new(InflightFillTable::default());
    let mut non_aborted = 0usize;
    let mut reclaim_failures = 0usize;
    let mut worker_errors = Vec::new();

    for round in 0..ROUNDS {
        let key = format!("panic-key-{round}");
        let (claimed_tx, claimed_rx) = mpsc::channel();
        let park_barrier = Arc::new(Barrier::new(SIBLINGS + 1));

        let tbl_l = Arc::clone(&table);
        let key_l = key.clone();
        let pb_l = Arc::clone(&park_barrier);
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let h_leader = thread::spawn(move || {
            let _unwind_signal = done_tx;
            let FillAcquireOutcome::Claimed(_leader) = tbl_l.acquire_or_subscribe(&key_l) else {
                panic!("leader failed to claim fresh key");
            };
            let _ = claimed_tx.send(());
            pb_l.wait();
            panic!("intentional leader unwind");
        });

        if claimed_rx.recv_timeout(SHORT_TIMEOUT).is_err() {
            worker_errors.push(format!("round {round}: leader claim timed out"));
            break;
        }

        let mut sibling_workers = Vec::with_capacity(SIBLINGS);
        for s in 0..SIBLINGS {
            let tbl_s = Arc::clone(&table);
            let key_s = key.clone();
            let pb_s = Arc::clone(&park_barrier);
            let (tx_s, rx_s) = mpsc::channel();
            let h_s = thread::spawn(move || {
                let outcome = tbl_s.acquire_or_subscribe(&key_s);
                pb_s.wait();
                let status = match outcome {
                    FillAcquireOutcome::InFlight(waiter) => {
                        waiter.wait_until(Some(Instant::now() + Duration::from_secs(3)), None)
                    }
                    _ => FillWaitStatus::TimedOut,
                };
                let _ = tx_s.send(status);
            });
            sibling_workers.push((s, rx_s, h_s));
        }

        match done_rx.recv_timeout(SHORT_TIMEOUT) {
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                if h_leader.join().is_ok() {
                    worker_errors.push(format!("round {round}: leader did not panic"));
                }
            }
            _ => worker_errors.push(format!("round {round}: leader did not unwind in time")),
        }

        for (s, rx_s, h_s) in sibling_workers {
            match await_worker(
                &rx_s,
                h_s,
                SHORT_TIMEOUT,
                &format!("case3a-r{round}-sib{s}"),
            ) {
                Ok(FillWaitStatus::Aborted) => {}
                Ok(_) => non_aborted += 1,
                Err(e) => worker_errors.push(e),
            }
        }

        match table.acquire_or_subscribe(&key) {
            FillAcquireOutcome::Claimed(reclaimed) => reclaimed.complete(),
            _ => reclaim_failures += 1,
        }
    }

    audit.check(
        "Case3a.leader_panic_wakes_siblings_aborted_and_reclaims",
        non_aborted == 0 && reclaim_failures == 0 && table.is_empty() && worker_errors.is_empty(),
        format!(
            "rounds={ROUNDS} non_aborted={non_aborted} reclaim_failures={reclaim_failures} table_empty={} worker_errors={worker_errors:?}",
            table.is_empty()
        ),
    );
}

fn audit_case_3b_saturation_and_reactive_cancel(audit: &mut ConcurrencyAudit) {
    let table = Arc::new(InflightFillTable::default());
    let mut leaders: Vec<FillLeader> = Vec::with_capacity(MAX_INFLIGHT_SLOTS);
    let mut claim_ok = true;
    for idx in 0..MAX_INFLIGHT_SLOTS {
        match table.acquire_or_subscribe(&format!("sat-{idx}")) {
            FillAcquireOutcome::Claimed(leader) => leaders.push(leader),
            _ => claim_ok = false,
        }
    }

    let saturated_65th = matches!(
        table.acquire_or_subscribe("sat-overflow"),
        FillAcquireOutcome::Saturated
    );
    let sat_count_ok = table.saturated_count() >= 1;

    let cancel_flags: Vec<Arc<AtomicBool>> =
        (0..4).map(|_| Arc::new(AtomicBool::new(false))).collect();
    let mut wakes = Vec::with_capacity(4);
    let mut cancel_waiters = Vec::with_capacity(4);
    let park = Arc::new(Barrier::new(5));

    for (idx, flag) in cancel_flags.iter().enumerate() {
        let FillAcquireOutcome::InFlight(waiter) =
            table.acquire_or_subscribe(&format!("sat-{idx}"))
        else {
            claim_ok = false;
            continue;
        };
        wakes.push(waiter.wake_handle());
        let f = Arc::clone(flag);
        let p = Arc::clone(&park);
        let (tx, rx) = mpsc::channel();
        let h = thread::spawn(move || {
            p.wait();
            let status = waiter.wait_until(Some(Instant::now() + Duration::from_secs(5)), Some(&f));
            let _ = tx.send(status);
        });
        cancel_waiters.push((idx, rx, h));
    }

    park.wait();
    for (flag, wake) in cancel_flags.iter().zip(&wakes) {
        flag.store(true, Ordering::Release);
        wake.wake();
    }

    let mut reactive_cancel_ok = true;
    let mut worker_errors = Vec::new();
    for (idx, rx, h) in cancel_waiters {
        match await_worker(&rx, h, SHORT_TIMEOUT, &format!("case3b-cancel-{idx}")) {
            Ok(FillWaitStatus::Cancelled) => {}
            Ok(_) => reactive_cancel_ok = false,
            Err(e) => worker_errors.push(e),
        }
    }
    let leaders_intact_after_cancel = table.len() == MAX_INFLIGHT_SLOTS;

    let abort_waiter = match table.acquire_or_subscribe("sat-0") {
        FillAcquireOutcome::InFlight(w) => Some(w),
        _ => None,
    };
    let complete_waiter = match table.acquire_or_subscribe("sat-1") {
        FillAcquireOutcome::InFlight(w) => Some(w),
        _ => None,
    };

    let leader1 = leaders.remove(1);
    let leader0 = leaders.remove(0);
    drop(leader0);
    leader1.complete();

    let abort_status_ok = abort_waiter.is_some_and(|w| {
        w.wait_until(Some(Instant::now() + Duration::from_secs(2)), None) == FillWaitStatus::Aborted
    });
    let complete_status_ok = complete_waiter.is_some_and(|w| {
        w.wait_until(Some(Instant::now() + Duration::from_secs(2)), None)
            == FillWaitStatus::Completed
    });

    let reclaim_ok = match table.acquire_or_subscribe("sat-overflow") {
        FillAcquireOutcome::Claimed(overflow_leader) => {
            overflow_leader.complete();
            true
        }
        _ => false,
    };

    for leader in leaders {
        leader.complete();
    }

    audit.check(
        "Case3b.saturation_64_reactive_cancel_and_reclaim",
        claim_ok
            && saturated_65th
            && sat_count_ok
            && reactive_cancel_ok
            && leaders_intact_after_cancel
            && abort_status_ok
            && complete_status_ok
            && reclaim_ok
            && table.is_empty()
            && worker_errors.is_empty(),
        format!(
            "claim={claim_ok} sat65={saturated_65th} sat_cnt={} cancel={reactive_cancel_ok} intact={leaders_intact_after_cancel} abort={abort_status_ok} complete={complete_status_ok} reclaim={reclaim_ok} empty={} worker_errors={worker_errors:?}",
            table.saturated_count(),
            table.is_empty()
        ),
    );
}

#[derive(Default)]
struct StormStats {
    claimed: usize,
    inflight: usize,
    saturated: usize,
    timed_out: usize,
}

fn spawn_case_3c_worker(
    tid: usize,
    seed: u64,
    rounds: usize,
    table: Arc<InflightFillTable>,
    barrier: Arc<Barrier>,
) -> (mpsc::Receiver<StormStats>, thread::JoinHandle<()>) {
    let (tx, rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let mut rng = SplitMix64::new(seed ^ (tid as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95));
        let mut stats = StormStats::default();
        let mut held: Vec<FillLeader> = Vec::new();
        barrier.wait();

        for step in 0..rounds {
            let key = format!("storm-{}", rng.next_usize(72));
            match table.acquire_or_subscribe(&key) {
                FillAcquireOutcome::Claimed(leader) => {
                    stats.claimed += 1;
                    match rng.next_usize(5) {
                        0 => leader.complete(),
                        1 => {
                            leader.abort();
                            if let FillAcquireOutcome::Claimed(reclaimed) =
                                table.acquire_or_subscribe(&key)
                            {
                                reclaimed.complete();
                            }
                        }
                        2 => drop(leader),
                        3 if held.len() < 10 => held.push(leader),
                        _ => leader.complete(),
                    }
                }
                FillAcquireOutcome::InFlight(waiter) => {
                    for l in held.drain(..) {
                        l.complete();
                    }
                    stats.inflight += 1;
                    let deadline = Some(Instant::now() + Duration::from_secs(3));
                    let status = if rng.next_usize(4) == 0 {
                        let cancel = AtomicBool::new(false);
                        let wake = waiter.wake_handle();
                        cancel.store(true, Ordering::Release);
                        wake.wake();
                        waiter.wait_until(deadline, Some(&cancel))
                    } else {
                        waiter.wait_until(deadline, None)
                    };
                    if status == FillWaitStatus::TimedOut {
                        stats.timed_out += 1;
                    }
                }
                FillAcquireOutcome::Saturated => {
                    stats.saturated += 1;
                    if let Some(l) = held.pop() {
                        l.complete();
                    }
                }
            }
            if step.is_multiple_of(8) {
                for l in held.drain(..) {
                    l.complete();
                }
            }
        }
        for l in held.drain(..) {
            l.complete();
        }
        let _ = tx.send(stats);
    });
    (rx, handle)
}

fn audit_case_3c_inflight_storm(audit: &mut ConcurrencyAudit, seed: u64, rounds: usize) {
    const THREADS: usize = 6;
    let table = Arc::new(InflightFillTable::default());
    let barrier = Arc::new(Barrier::new(THREADS));
    let mut workers = Vec::with_capacity(THREADS);
    for tid in 0..THREADS {
        workers.push((
            tid,
            spawn_case_3c_worker(
                tid,
                seed ^ 0x3C00,
                rounds,
                Arc::clone(&table),
                Arc::clone(&barrier),
            ),
        ));
    }

    let mut total = StormStats::default();
    let mut worker_errors = Vec::new();
    for (tid, (rx, h)) in workers {
        match await_worker(&rx, h, WORKER_TIMEOUT, &format!("case3c-worker-{tid}")) {
            Ok(s) => {
                total.claimed += s.claimed;
                total.inflight += s.inflight;
                total.saturated += s.saturated;
                total.timed_out += s.timed_out;
            }
            Err(e) => worker_errors.push(e),
        }
    }

    audit.check(
        "Case3c.inflight_storm_zero_lost_wakeups_and_quiescent",
        total.timed_out == 0 && table.is_empty() && worker_errors.is_empty(),
        format!(
            "claimed={} inflight={} saturated={} timed_out={} empty={} worker_errors={worker_errors:?}",
            total.claimed,
            total.inflight,
            total.saturated,
            total.timed_out,
            table.is_empty()
        ),
    );
}

struct ChaosCorpusEntry {
    ns: String,
    tokens: Vec<i32>,
    bytes: Vec<u8>,
}

struct ChaosShared {
    manager: L3CacheManager,
    l3: Arc<L3Tier>,
    l2: Arc<L2Tier>,
    inflight: Arc<InflightFillTable>,
    corpus: Arc<Vec<ChaosCorpusEntry>>,
    keys: Arc<Mutex<Vec<String>>>,
    tokens: Arc<Mutex<Vec<CancellationToken>>>,
    l2_budget: u64,
    l3_budget: u64,
}

#[derive(Default)]
struct ChaosWorkerReport {
    ops: u64,
    l2_hits: u64,
    l3_hits: u64,
    spills_ok: u64,
    spill_errors: u64,
    invalidations: u64,
    cancels_fired: u64,
    corrupt_reads: u64,
    wait_timeouts: u64,
    first_spill_err: Option<String>,
    latencies_ns: Vec<u64>,
}

fn chaos_step_read(
    shared: &ChaosShared,
    entry: &ChaosCorpusEntry,
    l2_key: &str,
    rep: &mut ChaosWorkerReport,
) {
    if let Some(hit) = shared.l2.get(l2_key) {
        if payload_bytes_vec(&hit.to_payload()) != entry.bytes {
            rep.corrupt_reads += 1;
        } else {
            rep.l2_hits += 1;
        }
    }
    let Ok(Some(loc)) = shared
        .l3
        .locate_longest_at_least(&entry.ns, &entry.tokens, 8, 1)
    else {
        return;
    };
    match shared.inflight.acquire_or_subscribe(&loc.manifest_key) {
        FillAcquireOutcome::Claimed(leader) => {
            match shared
                .l3
                .load_bounded_for_restore(&loc, entry.bytes.len() as u64)
            {
                Ok((fill, _)) => {
                    if payload_bytes_vec(&fill.payload) != entry.bytes {
                        rep.corrupt_reads += 1;
                    } else {
                        rep.l3_hits += 1;
                        let _ = shared.l2.admit_payload(
                            l2_key.to_string(),
                            entry.tokens.len() as u64,
                            &segment_digest(&entry.bytes),
                            &fill.payload,
                            None,
                            L2Origin::FromL3,
                        );
                    }
                    leader.complete();
                }
                Err(err) => {
                    if err.is::<L3RestoreInvalidation>() {
                        let _ = shared.l3.invalidate_manifest(&loc.manifest_key);
                    }
                    leader.abort();
                }
            }
        }
        FillAcquireOutcome::InFlight(waiter) => {
            let token = CancellationToken::new();
            let wake = waiter.wake_handle();
            let _guard = token.register_sync_wakeup(move || wake.wake());
            if let Ok(mut list) = shared.tokens.lock()
                && list.len() < 32
            {
                list.push(token.clone());
            }
            let status = waiter.wait_until(
                Some(Instant::now() + Duration::from_secs(3)),
                Some(token.as_atomic()),
            );
            if status == FillWaitStatus::TimedOut {
                rep.wait_timeouts += 1;
            }
        }
        FillAcquireOutcome::Saturated => {}
    }
}

fn spawn_case_4_worker(
    tid: usize,
    seed: u64,
    iters: usize,
    shared: Arc<ChaosShared>,
    barrier: Arc<Barrier>,
) -> (mpsc::Receiver<ChaosWorkerReport>, thread::JoinHandle<()>) {
    let (tx, rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let clock = MonotonicClock::new();
        let mut rng = SplitMix64::new(seed ^ (tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut rep = ChaosWorkerReport {
            latencies_ns: Vec::with_capacity(iters),
            ..ChaosWorkerReport::default()
        };
        barrier.wait();

        for step in 0..iters {
            let t0 = clock.now();
            let entry = &shared.corpus[rng.next_usize(shared.corpus.len())];
            let l2_key = l2_cache_key(MODEL_ID, STATE_ID, &entry.ns, &entry.tokens);
            match rng.next_usize(10) {
                0..=2 => {
                    let payload = ExactStatePayload::full_state(entry.bytes.clone());
                    let _ = shared.l2.admit_payload(
                        l2_key,
                        entry.tokens.len() as u64,
                        &segment_digest(&entry.bytes),
                        &payload,
                        None,
                        L2Origin::FromL3,
                    );
                    match shared.l3.spill_with_cost(
                        &entry.ns,
                        &entry.tokens,
                        &payload,
                        None,
                        None,
                        None,
                    ) {
                        Ok(Some(key)) => {
                            rep.spills_ok += 1;
                            if let Ok(mut keys) = shared.keys.lock() {
                                if keys.len() >= 64 {
                                    keys.remove(0);
                                }
                                keys.push(key);
                            }
                        }
                        Ok(None) => {}
                        Err(err) => {
                            rep.spill_errors += 1;
                            if rep.first_spill_err.is_none() {
                                rep.first_spill_err = Some(format!("{err:#}"));
                            }
                        }
                    }
                }
                3..=5 => chaos_step_read(&shared, entry, &l2_key, &mut rep),
                6 => {
                    let maybe_key = shared.keys.lock().ok().and_then(|mut k| {
                        if k.is_empty() {
                            None
                        } else {
                            let idx = rng.next_usize(k.len());
                            Some(k.swap_remove(idx))
                        }
                    });
                    if let Some(key) = maybe_key
                        && matches!(shared.l3.invalidate_manifest(&key), Ok(true))
                    {
                        rep.invalidations += 1;
                    }
                }
                7 => {
                    let maybe_tok = shared.tokens.lock().ok().and_then(|mut t| t.pop());
                    if let Some(tok) = maybe_tok {
                        tok.cancel();
                        rep.cancels_fired += 1;
                    }
                }
                8 => {
                    if step.is_multiple_of(2) {
                        let _ = shared.l2.shrink_to(shared.l2_budget / 2);
                    } else {
                        let _ = shared.manager.prune_to(shared.l3_budget / 2);
                    }
                }
                _ => {
                    if tid == 0 && step.is_multiple_of(16) {
                        let _ = shared.manager.clear_model(MODEL_ID);
                    } else {
                        let _ = shared.l2.remove(&l2_key);
                    }
                }
            }
            rep.ops += 1;
            rep.latencies_ns.push(clock.delta_ns(t0, clock.now()));
        }
        let _ = tx.send(rep);
    });
    (rx, handle)
}

struct Case4Summary {
    total_ops: u64,
    l2_hits: u64,
    l3_hits: u64,
    spills_ok: u64,
    spill_errors: u64,
    invalidations: u64,
    cancels_fired: u64,
    latencies_ns: Vec<u64>,
}

fn run_case_4_chaos_loop(
    audit: &mut ConcurrencyAudit,
    seed: u64,
    scale: &ConcurrencyFuzzScale,
) -> Case4Summary {
    const THREADS: usize = 4;
    let l3_budget = (scale.payload_bytes * 12).max(128 * 1024) as u64;
    let l2_budget = (scale.payload_bytes * 4) as u64;
    let (_tmp, manager, l3) = open_test_l3("conc-4-chaos", l3_budget);
    let l2 = Arc::new(L2Tier::new(l2_budget));
    let inflight = manager.inflight_fills();

    let mut corpus = Vec::with_capacity(12);
    for (ns_idx, &ns) in NAMESPACES.iter().enumerate() {
        for slot in 0..6usize {
            corpus.push(ChaosCorpusEntry {
                ns: ns.to_string(),
                tokens: vec![
                    (ns_idx as i32 + 1) * 100,
                    (slot as i32 + 1) * 10,
                    (slot as i32 + 1) * 10 + 1,
                ],
                bytes: deterministic_bytes(
                    seed ^ ((ns_idx as u64) << 16) ^ (slot as u64 + 1),
                    scale.payload_bytes / 2,
                ),
            });
        }
    }

    let shared = Arc::new(ChaosShared {
        manager: manager.clone(),
        l3,
        l2: Arc::clone(&l2),
        inflight: Arc::clone(&inflight),
        corpus: Arc::new(corpus),
        keys: Arc::new(Mutex::new(Vec::new())),
        tokens: Arc::new(Mutex::new(Vec::new())),
        l2_budget,
        l3_budget,
    });
    let barrier = Arc::new(Barrier::new(THREADS));
    let mut workers = Vec::with_capacity(THREADS);
    for tid in 0..THREADS {
        workers.push((
            tid,
            spawn_case_4_worker(
                tid,
                seed ^ 0x4000,
                scale.chaos_iters,
                Arc::clone(&shared),
                Arc::clone(&barrier),
            ),
        ));
    }

    let mut summary = Case4Summary {
        total_ops: 0,
        l2_hits: 0,
        l3_hits: 0,
        spills_ok: 0,
        spill_errors: 0,
        invalidations: 0,
        cancels_fired: 0,
        latencies_ns: Vec::new(),
    };
    let mut corrupt_reads = 0u64;
    let mut wait_timeouts = 0u64;
    let mut first_spill_err = None;
    let mut worker_errors = Vec::new();

    for (tid, (rx, h)) in workers {
        match await_worker(&rx, h, WORKER_TIMEOUT, &format!("case4-worker-{tid}")) {
            Ok(rep) => {
                summary.total_ops += rep.ops;
                summary.l2_hits += rep.l2_hits;
                summary.l3_hits += rep.l3_hits;
                summary.spills_ok += rep.spills_ok;
                summary.spill_errors += rep.spill_errors;
                summary.invalidations += rep.invalidations;
                summary.cancels_fired += rep.cancels_fired;
                corrupt_reads += rep.corrupt_reads;
                wait_timeouts += rep.wait_timeouts;
                if first_spill_err.is_none() {
                    first_spill_err = rep.first_spill_err;
                }
                summary.latencies_ns.extend(rep.latencies_ns);
            }
            Err(e) => worker_errors.push(e),
        }
    }

    let inflight_empty = inflight.is_empty();
    let _ = l2.clear();
    let l2_empty = l2.is_empty();
    let clear_ok = manager.clear().is_ok();
    let post_manifests = manager.usage().map(|u| u.manifests).unwrap_or(u64::MAX);

    audit.check(
        "Case4.chaos_zero_hangs_panics_corruption",
        worker_errors.is_empty() && corrupt_reads == 0 && wait_timeouts == 0,
        format!(
            "ops={} l2_hits={} l3_hits={} spills={} inv={} cancels={} corrupt={} timeouts={} worker_errors={worker_errors:?}",
            summary.total_ops,
            summary.l2_hits,
            summary.l3_hits,
            summary.spills_ok,
            summary.invalidations,
            summary.cancels_fired,
            corrupt_reads,
            wait_timeouts
        ),
    );
    audit.check(
        "Case4.chaos_zero_spill_errors",
        summary.spill_errors == 0,
        format!(
            "spill_errors={} first_err={first_spill_err:?}",
            summary.spill_errors
        ),
    );
    audit.check(
        "Case4.chaos_full_cleanup",
        inflight_empty && l2_empty && clear_ok && post_manifests == 0,
        format!(
            "inflight_empty={inflight_empty} l2_empty={l2_empty} clear_ok={clear_ok} post_manifests={post_manifests}"
        ),
    );

    summary
}

pub(crate) fn run_concurrency_fuzz(scale: &ConcurrencyFuzzScale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();
    let seed = resolve_seed();

    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    let mut audit = ConcurrencyAudit::default();

    audit_case_1a_pinned_load_vs_invalidate(
        &mut audit,
        seed,
        scale.l3_race_rounds,
        scale.payload_bytes,
    );
    audit_case_1b_spill_gc_vs_invalidate(
        &mut audit,
        seed,
        scale.l3_race_rounds,
        scale.payload_bytes,
    );
    audit_case_1c_lifecycle_vs_invalidate(
        &mut audit,
        seed,
        scale.l3_race_rounds,
        scale.payload_bytes,
    );
    audit_case_2a_cancel_race(&mut audit, scale.cancel_rounds);
    audit_case_2b_sibling_guard_drop(&mut audit);
    audit_case_2c_panic_isolation(&mut audit);
    audit_case_3a_leader_panic_unwind(&mut audit);
    audit_case_3b_saturation_and_reactive_cancel(&mut audit);
    audit_case_3c_inflight_storm(&mut audit, seed, scale.inflight_rounds);
    let case4 = run_case_4_chaos_loop(&mut audit, seed, scale);

    let wall_ns = clock.delta_ns(wall_start, clock.now());
    let mut ring = SampleRing::new(nz(case4.latencies_ns.len().max(1)));
    for ns in &case4.latencies_ns {
        ring.record(*ns);
    }

    let total_passed = audit.passed.len();
    let total_failed = audit.failures.len();
    eprintln!(
        "\n=== CONCURRENCY FUZZ AUDIT (seed=0x{seed:016x}, mode={}, pass={total_passed}, fail={total_failed}) ===\n{}\n{}\n",
        scale.mode,
        audit
            .passed
            .iter()
            .map(|s| format!("  [PASS] {s}"))
            .collect::<Vec<_>>()
            .join("\n"),
        audit
            .failures
            .iter()
            .map(|s| format!("  [FAIL] {s}"))
            .collect::<Vec<_>>()
            .join("\n"),
    );

    assert!(
        audit.failures.is_empty(),
        "concurrency fuzz failures ({}):\n{}",
        audit.failures.len(),
        audit.failures.join("\n")
    );

    let ops = case4.total_ops;
    let arm = ArmReport {
        arm: "concurrency_fuzz".to_string(),
        working_set_bytes: scale.payload_bytes * 16,
        latency: ring.summarize(wall_ns, ops),
        counters: counters.finish(ops, wall_ns),
        detail: json!({
            "seed": format!("0x{seed:016x}"),
            "l3_race_rounds": scale.l3_race_rounds,
            "cancel_rounds": scale.cancel_rounds,
            "inflight_rounds": scale.inflight_rounds,
            "chaos_iters": scale.chaos_iters,
            "checks_passed": total_passed,
            "checks_failed": total_failed,
            "chaos_ops": case4.total_ops,
            "chaos_l2_hits": case4.l2_hits,
            "chaos_l3_hits": case4.l3_hits,
            "chaos_spills_ok": case4.spills_ok,
            "chaos_spill_errors": case4.spill_errors,
            "chaos_invalidations": case4.invalidations,
            "chaos_cancels_fired": case4.cancels_fired,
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
        test: "concurrency_fuzz".to_string(),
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
