use std::sync::{
    Arc, Condvar, Mutex,
    atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering, fence},
};
use std::thread;
use std::time::Duration;

const INFLIGHT_FILL_SLOTS: usize = 64;

const SLOT_FREE: u8 = 0;
const SLOT_CLAIMING: u8 = 1;
const SLOT_INFLIGHT: u8 = 2;
const SLOT_COMMITTED: u8 = 3;
const SLOT_ABORTED: u8 = 4;

const WAIT_POLL_CAP: Duration = Duration::from_millis(10);
const CLAIMING_SPIN_LIMIT: u32 = 64;

fn spin_or_yield(spins: &mut u32) {
    if *spins < CLAIMING_SPIN_LIMIT {
        *spins += 1;
        std::hint::spin_loop();
    } else {
        *spins = 0;
        thread::yield_now();
    }
}

/// Result of attempting to claim single-flight ownership of a key in
/// [`InflightFillTable`].
#[derive(Debug)]
pub enum FillAcquireOutcome {
    /// Caller claimed single-flight ownership and must drive the fill.
    Claimed(FillClaim),
    /// Another caller already owns an active fill for this key.
    InFlight,
    /// All slots are occupied by active fills or unreleased waiters.
    Saturated,
}

/// Terminal signal recorded when a single-flight L3 [`FillClaim`] completes or aborts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FillWaitOutcome {
    /// Leader committed (or finished rewarming); waiters should re-check RAM/L2.
    Completed,
    /// Leader aborted, failed validation/import, or dropped unexpectedly.
    Aborted,
}

#[repr(align(128))]
#[derive(Debug)]
struct InflightFillSlot {
    key_lo: AtomicU64,
    key_hi: AtomicU64,
    generation: AtomicU64,
    state: AtomicU8,
    waiters: AtomicU32,
    wait_lock: Mutex<()>,
    wait_cv: Condvar,
}

impl InflightFillSlot {
    fn new() -> Self {
        Self {
            key_lo: AtomicU64::new(0),
            key_hi: AtomicU64::new(0),
            generation: AtomicU64::new(0),
            state: AtomicU8::new(SLOT_FREE),
            waiters: AtomicU32::new(0),
            wait_lock: Mutex::new(()),
            wait_cv: Condvar::new(),
        }
    }

    fn read_snapshot(&self) -> Option<(u8, u64, u64, u64)> {
        for _ in 0..8 {
            let gen1 = self.generation.load(Ordering::Acquire);
            let state = self.state.load(Ordering::SeqCst);
            if state == SLOT_FREE || state == SLOT_CLAIMING {
                return Some((state, gen1, 0, 0));
            }
            let key_lo = self.key_lo.load(Ordering::Relaxed);
            let key_hi = self.key_hi.load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            let gen2 = self.generation.load(Ordering::Relaxed);
            if gen1 == gen2 {
                return Some((state, gen1, key_lo, key_hi));
            }
            std::hint::spin_loop();
        }
        None
    }

    fn read_snapshot_consistent(&self) -> (u8, u64, u64, u64) {
        let mut spins = 0u32;
        loop {
            if let Some(snapshot) = self.read_snapshot() {
                return snapshot;
            }
            spin_or_yield(&mut spins);
        }
    }

    fn notify_waiters(&self) {
        if self.waiters.load(Ordering::SeqCst) > 0 {
            let _guard = self
                .wait_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.wait_cv.notify_all();
        }
    }

    fn try_claim(&self, expected: u8) -> bool {
        if expected != SLOT_FREE && self.waiters.load(Ordering::Acquire) != 0 {
            return false;
        }
        if self
            .state
            .compare_exchange(expected, SLOT_CLAIMING, Ordering::SeqCst, Ordering::Acquire)
            .is_err()
        {
            return false;
        }
        if expected != SLOT_FREE && self.waiters.load(Ordering::SeqCst) != 0 {
            self.state.store(expected, Ordering::Release);
            return false;
        }
        true
    }
}

fn key_hash(key: &str) -> (u64, u64) {
    let hash = blake3::hash(key.as_bytes());
    let bytes = hash.as_bytes();
    let lo = u64::from_le_bytes(bytes[0..8].try_into().expect("8-byte slice"));
    let hi = u64::from_le_bytes(bytes[8..16].try_into().expect("8-byte slice"));
    (lo, hi)
}

/// Lock-free-fast-path fixed-slot single-flight registry for in-flight L3 fills
/// and sibling waiters. Uncontended acquire/release touches only atomics;
/// contended waiters park on a per-slot condvar woken directly by `release()`.
#[derive(Debug)]
pub struct InflightFillTable {
    slots: [InflightFillSlot; INFLIGHT_FILL_SLOTS],
    next_generation: AtomicU64,
    saturated_count: AtomicU64,
}

impl Default for InflightFillTable {
    fn default() -> Self {
        Self {
            slots: std::array::from_fn(|_| InflightFillSlot::new()),
            next_generation: AtomicU64::new(0),
            saturated_count: AtomicU64::new(0),
        }
    }
}

impl InflightFillTable {
    /// Claim single-flight ownership of `key`. Distinguishes an active sibling
    /// fill ([`FillAcquireOutcome::InFlight`]) from table saturation
    /// ([`FillAcquireOutcome::Saturated`]).
    pub fn try_acquire(self: &Arc<Self>, key: &str) -> FillAcquireOutcome {
        let (lo, hi) = key_hash(key);
        let mut retry_claiming_spins = 0u32;
        'retry: loop {
            let mut same_key_reclaim = None;
            let mut free_slot = None;
            let mut any_reclaim = None;
            let mut saw_claiming = false;

            for (idx, slot) in self.slots.iter().enumerate() {
                let Some((state, _, klo, khi)) = slot.read_snapshot() else {
                    continue 'retry;
                };
                match state {
                    SLOT_INFLIGHT if klo == lo && khi == hi => return FillAcquireOutcome::InFlight,
                    SLOT_CLAIMING => saw_claiming = true,
                    SLOT_FREE => {
                        if free_slot.is_none() {
                            free_slot = Some(idx);
                        }
                    }
                    SLOT_COMMITTED | SLOT_ABORTED if slot.waiters.load(Ordering::Acquire) == 0 => {
                        if klo == lo && khi == hi && same_key_reclaim.is_none() {
                            same_key_reclaim = Some((idx, state));
                        } else if any_reclaim.is_none() {
                            any_reclaim = Some((idx, state));
                        }
                    }
                    _ => {}
                }
            }

            let candidate = same_key_reclaim
                .or_else(|| free_slot.map(|idx| (idx, SLOT_FREE)))
                .or(any_reclaim);

            let Some((my_slot, expected)) = candidate else {
                if saw_claiming {
                    spin_or_yield(&mut retry_claiming_spins);
                    continue 'retry;
                }
                self.saturated_count.fetch_add(1, Ordering::Relaxed);
                return FillAcquireOutcome::Saturated;
            };
            retry_claiming_spins = 0;

            if !self.slots[my_slot].try_claim(expected) {
                continue 'retry;
            }

            let slot = &self.slots[my_slot];
            let generation = self
                .next_generation
                .fetch_add(1, Ordering::Relaxed)
                .wrapping_add(1);
            slot.generation.store(generation, Ordering::Release);
            fence(Ordering::Release);
            slot.key_lo.store(lo, Ordering::Relaxed);
            slot.key_hi.store(hi, Ordering::Relaxed);
            fence(Ordering::SeqCst);

            for (other_idx, other) in self.slots.iter().enumerate() {
                if other_idx == my_slot {
                    continue;
                }
                let mut other_spins = 0u32;
                loop {
                    let Some((state, _, klo, khi)) = other.read_snapshot() else {
                        spin_or_yield(&mut other_spins);
                        continue;
                    };
                    if state == SLOT_CLAIMING {
                        if other_idx < my_slot {
                            spin_or_yield(&mut other_spins);
                            continue;
                        }
                        slot.state.store(SLOT_FREE, Ordering::Release);
                        let mut wait_spins = 0u32;
                        while other.state.load(Ordering::Acquire) == SLOT_CLAIMING {
                            spin_or_yield(&mut wait_spins);
                        }
                        continue 'retry;
                    }
                    if state == SLOT_INFLIGHT && klo == lo && khi == hi {
                        slot.state.store(SLOT_FREE, Ordering::Release);
                        return FillAcquireOutcome::InFlight;
                    }
                    break;
                }
            }

            slot.state.store(SLOT_INFLIGHT, Ordering::Release);
            return FillAcquireOutcome::Claimed(FillClaim {
                table: Arc::clone(self),
                slot: my_slot,
                generation,
                outcome: FillWaitOutcome::Aborted,
                armed: true,
            });
        }
    }

    /// Wait for the active leader of `key` to finish, waking immediately on
    /// leader release while still polling `poll_active` on bounded intervals.
    pub fn wait_for_release<E>(
        &self,
        key: &str,
        mut poll_active: impl FnMut() -> Result<Duration, E>,
    ) -> Result<FillWaitOutcome, E> {
        let (lo, hi) = key_hash(key);
        let mut locate_claiming_spins = 0u32;

        'locate: loop {
            let _ = poll_active()?;
            let mut active = None;
            let mut terminal: Option<(u64, FillWaitOutcome)> = None;
            let mut saw_claiming = false;

            for (idx, slot) in self.slots.iter().enumerate() {
                let Some((state, generation, klo, khi)) = slot.read_snapshot() else {
                    continue 'locate;
                };
                if state == SLOT_CLAIMING {
                    saw_claiming = true;
                    continue;
                }
                if klo != lo || khi != hi {
                    continue;
                }
                match state {
                    SLOT_INFLIGHT => {
                        active = Some((idx, generation));
                        break;
                    }
                    SLOT_COMMITTED
                        if terminal.is_none_or(|(best_gen, _)| generation >= best_gen) =>
                    {
                        terminal = Some((generation, FillWaitOutcome::Completed));
                    }
                    SLOT_ABORTED if terminal.is_none_or(|(best_gen, _)| generation >= best_gen) => {
                        terminal = Some((generation, FillWaitOutcome::Aborted));
                    }
                    _ => {}
                }
            }

            let Some((idx, generation)) = active else {
                if saw_claiming {
                    let _ = poll_active()?;
                    spin_or_yield(&mut locate_claiming_spins);
                    continue 'locate;
                }
                return Ok(terminal.map_or(FillWaitOutcome::Completed, |(_, outcome)| outcome));
            };
            locate_claiming_spins = 0;

            let slot = &self.slots[idx];
            slot.waiters.fetch_add(1, Ordering::SeqCst);
            struct WaiterGuard<'a>(&'a InflightFillSlot);
            impl Drop for WaiterGuard<'_> {
                fn drop(&mut self) {
                    self.0.waiters.fetch_sub(1, Ordering::Release);
                }
            }
            let _guard = WaiterGuard(slot);

            let mut claiming_spins = 0u32;
            let mut zero_remaining_spins = 0u32;
            loop {
                let state = slot.state.load(Ordering::SeqCst);
                if state == SLOT_CLAIMING {
                    let _ = poll_active()?;
                    spin_or_yield(&mut claiming_spins);
                    continue;
                }
                claiming_spins = 0;
                if slot.generation.load(Ordering::SeqCst) != generation {
                    drop(_guard);
                    continue 'locate;
                }
                match state {
                    SLOT_COMMITTED => return Ok(FillWaitOutcome::Completed),
                    SLOT_ABORTED => return Ok(FillWaitOutcome::Aborted),
                    SLOT_FREE => return Ok(FillWaitOutcome::Completed),
                    SLOT_INFLIGHT => {}
                    _ => return Ok(FillWaitOutcome::Completed),
                }

                let remaining = poll_active()?;
                if remaining.is_zero() {
                    spin_or_yield(&mut zero_remaining_spins);
                    continue;
                }
                zero_remaining_spins = 0;
                let wait_for = remaining.min(WAIT_POLL_CAP);
                let guard = slot
                    .wait_lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if slot.state.load(Ordering::SeqCst) == SLOT_INFLIGHT
                    && slot.generation.load(Ordering::SeqCst) == generation
                {
                    let _ = slot
                        .wait_cv
                        .wait_timeout(guard, wait_for)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
            }
        }
    }

    fn release(&self, slot_idx: usize, generation: u64, outcome: FillWaitOutcome) {
        let slot = &self.slots[slot_idx];
        debug_assert_eq!(slot.generation.load(Ordering::Acquire), generation);
        let terminal = match outcome {
            FillWaitOutcome::Completed => SLOT_COMMITTED,
            FillWaitOutcome::Aborted => SLOT_ABORTED,
        };
        slot.state.store(terminal, Ordering::SeqCst);
        slot.notify_waiters();
    }

    pub fn len(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| slot.state.load(Ordering::Acquire) == SLOT_INFLIGHT)
            .count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn contains(&self, key: &str) -> bool {
        let (lo, hi) = key_hash(key);
        self.slots.iter().any(|slot| {
            let (state, _, klo, khi) = slot.read_snapshot_consistent();
            state == SLOT_INFLIGHT && klo == lo && khi == hi
        })
    }

    pub fn saturated_count(&self) -> u64 {
        self.saturated_count.load(Ordering::Relaxed)
    }

    pub fn waiter_count(&self, key: &str) -> usize {
        let (lo, hi) = key_hash(key);
        self.slots
            .iter()
            .find_map(|slot| {
                let (state, _, klo, khi) = slot.read_snapshot_consistent();
                (state == SLOT_INFLIGHT && klo == lo && khi == hi)
                    .then(|| slot.waiters.load(Ordering::Acquire) as usize)
            })
            .unwrap_or(0)
    }
}

/// Move-only RAII handle owning one active single-flight slot in
/// [`InflightFillTable`].
#[derive(Debug)]
pub struct FillClaim {
    table: Arc<InflightFillTable>,
    slot: usize,
    generation: u64,
    outcome: FillWaitOutcome,
    armed: bool,
}

impl FillClaim {
    pub fn mark_committed(&mut self) {
        self.outcome = FillWaitOutcome::Completed;
    }

    pub fn set_outcome(&mut self, outcome: FillWaitOutcome) {
        self.outcome = outcome;
    }

    pub fn finish(mut self, outcome: FillWaitOutcome) {
        self.outcome = outcome;
        drop(self);
    }
}

impl Drop for FillClaim {
    fn drop(&mut self) {
        if self.armed {
            self.armed = false;
            self.table.release(self.slot, self.generation, self.outcome);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc, Barrier,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use std::thread;
    use std::time::{Duration, Instant};

    use super::{
        FillAcquireOutcome, FillWaitOutcome, INFLIGHT_FILL_SLOTS, InflightFillTable, SLOT_CLAIMING,
        SLOT_INFLIGHT,
    };

    #[test]
    fn same_key_race_claims_exactly_one_leader_per_round() {
        const THREADS: usize = 8;
        const ROUNDS: usize = 2_000;

        let table = Arc::new(InflightFillTable::default());
        let start_barrier = Arc::new(Barrier::new(THREADS));
        let post_acquire_barrier = Arc::new(Barrier::new(THREADS));
        let end_barrier = Arc::new(Barrier::new(THREADS));
        let round_claims: Arc<Vec<AtomicUsize>> =
            Arc::new((0..ROUNDS).map(|_| AtomicUsize::new(0)).collect());

        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let table = Arc::clone(&table);
                let start_barrier = Arc::clone(&start_barrier);
                let post_acquire_barrier = Arc::clone(&post_acquire_barrier);
                let end_barrier = Arc::clone(&end_barrier);
                let round_claims = Arc::clone(&round_claims);
                thread::spawn(move || {
                    for round in 0..ROUNDS {
                        let key = format!("shared-key-{}", round % 16);
                        let expected_outcome = if round.is_multiple_of(2) {
                            FillWaitOutcome::Completed
                        } else {
                            FillWaitOutcome::Aborted
                        };
                        start_barrier.wait();
                        match table.try_acquire(&key) {
                            FillAcquireOutcome::Claimed(claim) => {
                                round_claims[round].fetch_add(1, Ordering::Relaxed);
                                post_acquire_barrier.wait();
                                claim.finish(expected_outcome);
                            }
                            FillAcquireOutcome::InFlight => {
                                post_acquire_barrier.wait();
                                let deadline = Instant::now() + Duration::from_secs(5);
                                let outcome = table
                                    .wait_for_release(&key, || {
                                        let rem =
                                            deadline.saturating_duration_since(Instant::now());
                                        if rem.is_zero() {
                                            Err("wait_for_release timed out")
                                        } else {
                                            Ok(rem)
                                        }
                                    })
                                    .expect("waiter must wake without hanging");
                                assert_eq!(outcome, expected_outcome);
                            }
                            FillAcquireOutcome::Saturated => {
                                panic!("single-key race must never report Saturated");
                            }
                        }
                        end_barrier.wait();
                    }
                })
            })
            .collect();

        for handle in handles {
            handle.join().expect("race worker thread panicked");
        }
        for (round, claims) in round_claims.iter().enumerate() {
            assert_eq!(
                claims.load(Ordering::Relaxed),
                1,
                "round {round} must have exactly one leader"
            );
        }
        assert!(table.is_empty());
        assert_eq!(table.saturated_count(), 0);
    }

    #[test]
    fn reclaim_vs_waiter_race_never_hangs_or_leaks_waiters() {
        let table = Arc::new(InflightFillTable::default());
        let stop = Arc::new(AtomicBool::new(false));
        let completed_waits = Arc::new(AtomicUsize::new(0));
        let reclaimed_fills = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::new();

        // Leaders repeatedly claim and finish target keys with alternating outcomes.
        for leader_id in 0..2 {
            let table = Arc::clone(&table);
            let stop = Arc::clone(&stop);
            handles.push(thread::spawn(move || {
                let mut iter = 0usize;
                while !stop.load(Ordering::Relaxed) {
                    let key = format!("target-{}", (leader_id + iter) % 4);
                    if let FillAcquireOutcome::Claimed(claim) = table.try_acquire(&key) {
                        if iter.is_multiple_of(3) {
                            thread::yield_now();
                        }
                        let outcome = if iter.is_multiple_of(2) {
                            FillWaitOutcome::Completed
                        } else {
                            FillWaitOutcome::Aborted
                        };
                        claim.finish(outcome);
                    }
                    iter += 1;
                }
            }));
        }

        // Waiters continuously register and wake on the same target keys.
        for waiter_id in 0..4 {
            let table = Arc::clone(&table);
            let stop = Arc::clone(&stop);
            let completed_waits = Arc::clone(&completed_waits);
            handles.push(thread::spawn(move || {
                let mut iter = 0usize;
                while !stop.load(Ordering::Relaxed) {
                    let key = format!("target-{}", (waiter_id + iter) % 4);
                    let deadline = Instant::now() + Duration::from_secs(5);
                    let _ = table
                        .wait_for_release(&key, || {
                            let rem = deadline.saturating_duration_since(Instant::now());
                            if rem.is_zero() {
                                Err("reclaim-vs-waiter timed out")
                            } else {
                                Ok(rem)
                            }
                        })
                        .expect("waiter must not hang during slot reclamation");
                    completed_waits.fetch_add(1, Ordering::Relaxed);
                    iter += 1;
                }
            }));
        }

        // Reclaimers churn >64 distinct keys to aggressively reclaim terminal slots.
        for reclaimer_id in 0..4 {
            let table = Arc::clone(&table);
            let stop = Arc::clone(&stop);
            let reclaimed_fills = Arc::clone(&reclaimed_fills);
            handles.push(thread::spawn(move || {
                let mut iter = 0usize;
                while !stop.load(Ordering::Relaxed) {
                    let key = format!("churn-{reclaimer_id}-{}", iter % (INFLIGHT_FILL_SLOTS * 2));
                    if let FillAcquireOutcome::Claimed(claim) = table.try_acquire(&key) {
                        reclaimed_fills.fetch_add(1, Ordering::Relaxed);
                        claim.finish(FillWaitOutcome::Completed);
                    }
                    iter += 1;
                }
            }));
        }

        let deadline = Instant::now() + Duration::from_millis(250);
        while Instant::now() < deadline
            || completed_waits.load(Ordering::Relaxed) < 100
            || reclaimed_fills.load(Ordering::Relaxed) < INFLIGHT_FILL_SLOTS * 4
        {
            assert!(
                Instant::now() < deadline + Duration::from_secs(5),
                "reclaim-vs-waiter stress test failed to make progress"
            );
            thread::sleep(Duration::from_millis(5));
        }
        stop.store(true, Ordering::Relaxed);

        for handle in handles {
            handle.join().expect("stress worker panicked");
        }
        assert!(table.is_empty());
        for idx in 0..4 {
            assert_eq!(table.waiter_count(&format!("target-{idx}")), 0);
        }
    }

    #[test]
    fn table_saturation_distinguishes_saturated_from_inflight_and_recovers_on_drop() {
        let table = Arc::new(InflightFillTable::default());
        let mut claims = Vec::with_capacity(INFLIGHT_FILL_SLOTS);
        for idx in 0..INFLIGHT_FILL_SLOTS {
            let key = format!("slot-key-{idx}");
            match table.try_acquire(&key) {
                FillAcquireOutcome::Claimed(claim) => claims.push(claim),
                other => panic!("expected Claimed for slot {idx}, got {other:?}"),
            }
        }
        assert_eq!(table.len(), INFLIGHT_FILL_SLOTS);
        assert_eq!(table.saturated_count(), 0);

        // An already-active key must report InFlight, not Saturated.
        assert!(matches!(
            table.try_acquire("slot-key-0"),
            FillAcquireOutcome::InFlight
        ));
        assert_eq!(table.saturated_count(), 0);

        // The 65th distinct key reports Saturated and increments saturated_count.
        assert!(matches!(
            table.try_acquire("slot-key-overflow"),
            FillAcquireOutcome::Saturated
        ));
        assert_eq!(table.saturated_count(), 1);

        // Dropping one claim frees a slot for the previously saturated key.
        let released = claims.remove(0);
        drop(released);
        let recovered = match table.try_acquire("slot-key-overflow") {
            FillAcquireOutcome::Claimed(claim) => claim,
            other => panic!("expected Claimed after releasing one slot, got {other:?}"),
        };
        assert_eq!(table.len(), INFLIGHT_FILL_SLOTS);
        assert_eq!(table.saturated_count(), 1);

        drop(recovered);
        drop(claims);
        assert!(table.is_empty());
    }

    #[test]
    fn wait_for_release_checks_poll_active_while_slot_is_claiming() {
        let table = Arc::new(InflightFillTable::default());
        let FillAcquireOutcome::Claimed(claim) = table.try_acquire("claiming-cancel") else {
            panic!("expected Claimed");
        };
        let slot_idx = claim.slot;
        let table_waiter = Arc::clone(&table);
        let claiming_set = Arc::new(AtomicBool::new(false));
        let claiming_set_clone = Arc::clone(&claiming_set);
        let claiming_polls = AtomicUsize::new(0);
        let (tx, rx) = std::sync::mpsc::channel();

        let waiter = thread::spawn(move || {
            let result = table_waiter.wait_for_release("claiming-cancel", || {
                if !claiming_set_clone.load(Ordering::Acquire) {
                    return Ok(Duration::from_millis(1));
                }
                if claiming_polls.fetch_add(1, Ordering::AcqRel) >= 1 {
                    Err("cancelled during claiming")
                } else {
                    Ok(Duration::from_millis(1))
                }
            });
            let _ = tx.send(result);
        });

        // Wait until wait_for_release has attached its WaiterGuard to the active
        // slot and entered the inner wait loop before transitioning to SLOT_CLAIMING.
        let wait_deadline = Instant::now() + Duration::from_secs(2);
        while table.slots[slot_idx].waiters.load(Ordering::Acquire) == 0 {
            assert!(Instant::now() < wait_deadline);
            thread::yield_now();
        }
        // Hold the slot in SLOT_CLAIMING directly so wait_for_release must
        // observe poll_active() cancellation inside the SLOT_CLAIMING branch.
        table.slots[slot_idx]
            .state
            .store(SLOT_CLAIMING, Ordering::SeqCst);
        claiming_set.store(true, Ordering::Release);

        let result = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("wait_for_release hung while slot stayed in SLOT_CLAIMING");
        assert_eq!(result, Err("cancelled during claiming"));
        waiter.join().expect("waiter thread panicked");

        assert_eq!(
            table.slots[slot_idx].waiters.load(Ordering::Acquire),
            0,
            "waiter guard must clear slot.waiters on cancellation"
        );

        // Restore state before dropping claim.
        table.slots[slot_idx]
            .state
            .store(SLOT_INFLIGHT, Ordering::SeqCst);
        drop(claim);
        assert!(table.is_empty());
    }

    #[test]
    fn cross_slot_generation_prefers_newer_commit_over_older_high_churn_abort() {
        let table = Arc::new(InflightFillTable::default());

        // Churn slot 0 many times so a per-slot generation counter would grow large.
        for i in 0..8 {
            let key = format!("churn-{i}");
            let FillAcquireOutcome::Claimed(claim) = table.try_acquire(&key) else {
                panic!("expected claim");
            };
            claim.finish(FillWaitOutcome::Completed);
        }

        // Abort "target" in a high-churn slot, then pin its waiter count so the next
        // acquire of "target" lands in a fresh slot and commits there.
        let FillAcquireOutcome::Claimed(first) = table.try_acquire("target") else {
            panic!("expected first target claim");
        };
        let slot0 = first.slot;
        first.finish(FillWaitOutcome::Aborted);

        // Pin slot 0 briefly so a new "target" fill must claim a different slot.
        table.slots[slot0].waiters.fetch_add(1, Ordering::SeqCst);
        let FillAcquireOutcome::Claimed(second) = table.try_acquire("target") else {
            panic!("expected second target claim");
        };
        assert_ne!(second.slot, slot0, "second claim must land in another slot");
        second.finish(FillWaitOutcome::Completed);
        table.slots[slot0].waiters.fetch_sub(1, Ordering::SeqCst);

        let outcome = table
            .wait_for_release("target", || Ok::<Duration, ()>(Duration::from_secs(1)))
            .expect("wait_for_release");
        assert_eq!(
            outcome,
            FillWaitOutcome::Completed,
            "newer commit on fresh slot must beat older abort on churned slot"
        );
    }
}
