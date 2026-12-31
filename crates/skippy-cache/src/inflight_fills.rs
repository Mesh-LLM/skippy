use std::sync::{
    Arc,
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

const WAIT_INITIAL_BACKOFF: Duration = Duration::from_micros(100);
const WAIT_MAX_BACKOFF: Duration = Duration::from_millis(1);

/// Terminal signal recorded when a single-flight L3 [`FillClaim`] completes or aborts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FillWaitOutcome {
    /// Leader committed (or finished rewarming); waiters should re-check RAM/L2.
    Completed,
    /// Leader aborted, failed validation/import, or dropped unexpectedly.
    Aborted,
}

#[derive(Debug)]
struct InflightFillSlot {
    key_lo: AtomicU64,
    key_hi: AtomicU64,
    generation: AtomicU64,
    state: AtomicU8,
    waiters: AtomicU32,
}

impl InflightFillSlot {
    fn new() -> Self {
        Self {
            key_lo: AtomicU64::new(0),
            key_hi: AtomicU64::new(0),
            generation: AtomicU64::new(0),
            state: AtomicU8::new(SLOT_FREE),
            waiters: AtomicU32::new(0),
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

/// Lock-free fixed-slot single-flight registry for in-flight L3 fills and
/// sibling waiters.
#[derive(Debug)]
pub struct InflightFillTable {
    slots: [InflightFillSlot; INFLIGHT_FILL_SLOTS],
}

impl Default for InflightFillTable {
    fn default() -> Self {
        Self {
            slots: std::array::from_fn(|_| InflightFillSlot::new()),
        }
    }
}

impl InflightFillTable {
    /// Claim single-flight ownership of `key`. Returns `None` if `key` is
    /// already in flight or all slots are occupied.
    pub fn try_acquire(self: &Arc<Self>, key: &str) -> Option<FillClaim> {
        let (lo, hi) = key_hash(key);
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
                    SLOT_INFLIGHT if klo == lo && khi == hi => return None,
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
                    std::hint::spin_loop();
                    continue 'retry;
                }
                return None;
            };

            if !self.slots[my_slot].try_claim(expected) {
                continue 'retry;
            }

            let slot = &self.slots[my_slot];
            let generation = slot
                .generation
                .fetch_add(1, Ordering::AcqRel)
                .wrapping_add(1);
            fence(Ordering::Release);
            slot.key_lo.store(lo, Ordering::Relaxed);
            slot.key_hi.store(hi, Ordering::Relaxed);
            fence(Ordering::SeqCst);

            for (other_idx, other) in self.slots.iter().enumerate() {
                if other_idx == my_slot {
                    continue;
                }
                loop {
                    let Some((state, _, klo, khi)) = other.read_snapshot() else {
                        continue;
                    };
                    if state == SLOT_CLAIMING {
                        if other_idx < my_slot {
                            std::hint::spin_loop();
                            continue;
                        }
                        slot.state.store(SLOT_FREE, Ordering::Release);
                        while other.state.load(Ordering::Acquire) == SLOT_CLAIMING {
                            std::hint::spin_loop();
                        }
                        continue 'retry;
                    }
                    if state == SLOT_INFLIGHT && klo == lo && khi == hi {
                        slot.state.store(SLOT_FREE, Ordering::Release);
                        return None;
                    }
                    break;
                }
            }

            slot.state.store(SLOT_INFLIGHT, Ordering::Release);
            return Some(FillClaim {
                table: Arc::clone(self),
                slot: my_slot,
                generation,
                outcome: FillWaitOutcome::Aborted,
                armed: true,
            });
        }
    }

    /// Wait for the active leader of `key` to finish, polling `poll_active`
    /// between short bounded sleeps (`100µs -> 1ms`).
    pub fn wait_for_release<E>(
        &self,
        key: &str,
        mut poll_active: impl FnMut() -> Result<Duration, E>,
    ) -> Result<FillWaitOutcome, E> {
        let (lo, hi) = key_hash(key);
        let mut backoff = WAIT_INITIAL_BACKOFF;

        'locate: loop {
            let _ = poll_active()?;
            let mut active = None;
            let mut terminal: Option<(u64, FillWaitOutcome)> = None;

            for (idx, slot) in self.slots.iter().enumerate() {
                let Some((state, generation, klo, khi)) = slot.read_snapshot() else {
                    continue 'locate;
                };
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
                return Ok(terminal.map_or(FillWaitOutcome::Completed, |(_, outcome)| outcome));
            };

            let slot = &self.slots[idx];
            slot.waiters.fetch_add(1, Ordering::SeqCst);
            struct WaiterGuard<'a>(&'a InflightFillSlot);
            impl Drop for WaiterGuard<'_> {
                fn drop(&mut self) {
                    self.0.waiters.fetch_sub(1, Ordering::Release);
                }
            }
            let _guard = WaiterGuard(slot);

            loop {
                let state = slot.state.load(Ordering::SeqCst);
                if state == SLOT_CLAIMING {
                    std::hint::spin_loop();
                    continue;
                }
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
                    std::hint::spin_loop();
                    continue;
                }
                thread::sleep(backoff.min(remaining));
                backoff = backoff.saturating_mul(2).min(WAIT_MAX_BACKOFF);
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
        slot.state.store(terminal, Ordering::Release);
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
            slot.read_snapshot().is_some_and(|(state, _, klo, khi)| {
                state == SLOT_INFLIGHT && klo == lo && khi == hi
            })
        })
    }

    pub fn waiter_count(&self, key: &str) -> usize {
        let (lo, hi) = key_hash(key);
        self.slots
            .iter()
            .find_map(|slot| {
                let (state, _, klo, khi) = slot.read_snapshot()?;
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
