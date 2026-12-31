//! Host-memory admission for exact-state snapshots. On unified-memory hosts
//! the GPU state lives in host RAM, so exporting a snapshot that does not fit
//! the remaining headroom kills the process instead of degrading the cache.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::runtime_state::RuntimeState;

use super::super::{KvLifecycleEvent, KvStageIntegration, StagePrefixCachePayload};
use super::{is_native_kv_unavailable, is_recurrent_unavailable};

/// Worst-case host copies of one snapshot while it is recorded: the native
/// export buffer, plus the blob store's standalone block copies when the new
/// payload's blocks collide with blocks already stored.
pub(crate) const SNAPSHOT_TRANSIENT_COPIES: u64 = 2;

/// Share of total host RAM kept free after recording (1/16, about 4 GiB on a
/// 64 GiB host) for decode growth and the allocations the export itself does
/// not account for.
pub(crate) const HOST_RESERVE_DIVISOR: u64 = 16;

static RESERVED_BYTES: AtomicU64 = AtomicU64::new(0);

#[derive(Debug)]
pub(in crate::kv_integration) struct SnapshotReservation {
    bytes: u64,
    counter: &'static AtomicU64,
}

#[cfg(test)]
impl SnapshotReservation {
    pub(super) fn bytes(&self) -> u64 {
        self.bytes
    }
}

#[cfg(test)]
pub(super) fn reserve_staging_on_counter_for_test(
    counter: &'static AtomicU64,
    bytes: u64,
) -> SnapshotReservation {
    reserve_staging_with(counter, bytes, || {
        Some(HostMemory {
            total_bytes: 1 << 30,
            available_bytes: 1 << 30,
        })
    })
    .expect("1 GiB test host memory admits staging reservation")
}

#[cfg(test)]
pub(super) fn reserved_bytes() -> u64 {
    RESERVED_BYTES.load(Ordering::Acquire)
}

impl Drop for SnapshotReservation {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let prev = self
                .counter
                .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    Some(cur.saturating_sub(self.bytes))
                })
                .expect("saturating_sub update always returns Some");
            if prev < self.bytes {
                tracing::error!(
                    reserved = prev,
                    releasing = self.bytes,
                    "SnapshotReservation underflow"
                );
                if !std::thread::panicking() {
                    debug_assert!(
                        prev >= self.bytes,
                        "SnapshotReservation underflow: reserved={prev} < releasing={}",
                        self.bytes
                    );
                }
            }
        }
    }
}

fn reserve_snapshot(
    counter: &'static AtomicU64,
    snapshot_bytes: u64,
    held: Option<SnapshotReservation>,
    host: impl FnOnce() -> Option<HostMemory>,
) -> Result<SnapshotReservation, SnapshotAdmission> {
    reserve_copies(
        counter,
        snapshot_bytes,
        SNAPSHOT_TRANSIENT_COPIES,
        held,
        host,
    )
}

/// Reserves `copies` host copies of `bytes`, if they fit the headroom left
/// after every other active reservation.
///
/// `held` is a reservation the same capture already holds for part of those
/// bytes. It is checked against and replaced in one CAS step, so its bytes
/// are not counted twice and no other capture can take them in between.
/// If the new reservation does not fit, `held` is released.
fn reserve_copies(
    counter: &'static AtomicU64,
    bytes: u64,
    copies: u64,
    held: Option<SnapshotReservation>,
    host: impl FnOnce() -> Option<HostMemory>,
) -> Result<SnapshotReservation, SnapshotAdmission> {
    let mut held = held.filter(|held| std::ptr::eq(held.counter, counter));
    let held_bytes = held.as_ref().map_or(0, |held| held.bytes);
    let raw_host = host();
    let Some(reservation_bytes) = bytes.checked_mul(copies) else {
        let others = counter.load(Ordering::Acquire).saturating_sub(held_bytes);
        return Err(SnapshotAdmission::Skip {
            required_bytes: u64::MAX,
            available_bytes: raw_host.map_or(0, |host| host.available_bytes.saturating_sub(others)),
        });
    };
    let mut skip_reason = None;
    let updated = counter.try_update(Ordering::AcqRel, Ordering::Acquire, |reserved| {
        let others = reserved.saturating_sub(held_bytes);
        let host = raw_host.map(|mut host| {
            host.available_bytes = host.available_bytes.saturating_sub(others);
            host
        });
        let Some(next_reserved) = others.checked_add(reservation_bytes) else {
            skip_reason = Some(SnapshotAdmission::Skip {
                required_bytes: u64::MAX,
                available_bytes: host.map_or(0, |host| host.available_bytes),
            });
            return None;
        };
        match admit_copies(bytes, copies, host) {
            SnapshotAdmission::Admit => Some(next_reserved),
            skip => {
                skip_reason = Some(skip);
                None
            }
        }
    });
    match updated {
        Ok(_) => {
            if let Some(held) = held.as_mut() {
                // Taken over atomically above; dropping it must not release it again.
                held.bytes = 0;
            }
            Ok(SnapshotReservation {
                bytes: reservation_bytes,
                counter,
            })
        }
        Err(_) => Err(skip_reason.unwrap_or(SnapshotAdmission::Skip {
            required_bytes: u64::MAX,
            available_bytes: 0,
        })),
    }
}

fn reserve_staging_with(
    counter: &'static AtomicU64,
    bytes: u64,
    host: impl FnOnce() -> Option<HostMemory>,
) -> Option<SnapshotReservation> {
    let host = host()?;
    reserve_copies(counter, bytes, 1, None, || Some(host)).ok()
}

/// Reserves one host copy of `bytes` for off-lock restore staging against the
/// shared `RESERVED_BYTES` counter. Fails closed when host memory cannot be
/// queried or headroom is insufficient.
pub(super) fn reserve_staging(bytes: u64) -> Option<SnapshotReservation> {
    reserve_staging_with(&RESERVED_BYTES, bytes, current_host_memory)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HostMemory {
    pub(crate) total_bytes: u64,
    pub(crate) available_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SnapshotAdmission {
    Admit,
    Skip {
        required_bytes: u64,
        available_bytes: u64,
    },
}

/// Available host memory a snapshot of `snapshot_bytes` needs before it may
/// be exported: `snapshot * SNAPSHOT_TRANSIENT_COPIES + total / HOST_RESERVE_DIVISOR`.
#[cfg(test)]
fn required_headroom_bytes(snapshot_bytes: u64, total_bytes: u64) -> u64 {
    required_headroom_bytes_for_copies(snapshot_bytes, SNAPSHOT_TRANSIENT_COPIES, total_bytes)
        .unwrap_or(u64::MAX)
}

fn required_headroom_bytes_for_copies(bytes: u64, copies: u64, total_bytes: u64) -> Option<u64> {
    bytes
        .checked_mul(copies)?
        .checked_add(total_bytes / HOST_RESERVE_DIVISOR)
}

#[cfg(test)]
fn admit_snapshot(snapshot_bytes: u64, host: Option<HostMemory>) -> SnapshotAdmission {
    admit_copies(snapshot_bytes, SNAPSHOT_TRANSIENT_COPIES, host)
}

/// Whether `copies` host copies of `bytes` fit, keeping
/// `total / HOST_RESERVE_DIVISOR` free. Unknown host memory keeps recording,
/// as before.
fn admit_copies(bytes: u64, copies: u64, host: Option<HostMemory>) -> SnapshotAdmission {
    let Some(host) = host else {
        return SnapshotAdmission::Admit;
    };
    let Some(required_bytes) = required_headroom_bytes_for_copies(bytes, copies, host.total_bytes)
    else {
        return SnapshotAdmission::Skip {
            required_bytes: u64::MAX,
            available_bytes: host.available_bytes,
        };
    };
    if host.available_bytes >= required_bytes {
        SnapshotAdmission::Admit
    } else {
        SnapshotAdmission::Skip {
            required_bytes,
            available_bytes: host.available_bytes,
        }
    }
}

fn current_host_memory() -> Option<HostMemory> {
    skippy_hardware_profile::model_capacity::host_memory_bytes().map(
        |(total_bytes, available_bytes)| HostMemory {
            total_bytes,
            available_bytes,
        },
    )
}

fn warn(message: &str, context: String) {
    let _ =
        skippy_events::diagnostics::emit(skippy_events::diagnostics::ServingDiagnostic::Warning {
            message: message.to_string(),
            context: Some(context),
        });
}

impl KvStageIntegration {
    /// Sizes the snapshot through the native size-only queries, then checks it
    /// against host memory read now, before any state is copied. A size probe
    /// that fails declines resident checkpoint copies. Legacy exported-state
    /// records retain their warning-and-export behavior on a failed size probe.
    pub(in crate::kv_integration) fn reserve_snapshot_host_memory(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        payload: StagePrefixCachePayload,
        token_count: u64,
        held: Option<SnapshotReservation>,
    ) -> Option<Option<SnapshotReservation>> {
        let snapshot_bytes = match self.snapshot_size(runtime, session_id, payload, token_count) {
            Ok(snapshot_bytes) => snapshot_bytes,
            Err(_) if payload == StagePrefixCachePayload::ResidentKv => {
                self.exact_state_records_dropped
                    .fetch_add(1, Ordering::Relaxed);
                return None;
            }
            Err(_) => {
                if self
                    .snapshot_size_probe_failures
                    .fetch_add(1, Ordering::Relaxed)
                    == 0
                {
                    warn(
                        "Prefix-cache snapshot size probe failed; host-memory admission is off for this stage",
                        format!(
                            "stage payload={payload:?}; snapshots are recorded without a host-memory check"
                        ),
                    );
                }
                // Unsized, so not checked; a copy already held stays counted.
                return Some(held);
            }
        };
        match reserve_snapshot(&RESERVED_BYTES, snapshot_bytes, held, current_host_memory) {
            Ok(reservation) => Some(Some(reservation)),
            Err(skip) => {
                self.skip_for_headroom(skip, snapshot_bytes, token_count);
                None
            }
        }
    }

    /// Reserves the recurrent state a deferred capture copies at its boundary
    /// and holds until the session ends. Until then no snapshot reservation
    /// covers it, so without this the copies held across concurrent sessions
    /// would sit outside the headroom check. Same contract as
    /// [`Self::reserve_snapshot_host_memory`].
    pub(super) fn reserve_retained_recurrent_host_memory(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        token_count: u64,
    ) -> Option<Option<SnapshotReservation>> {
        let recurrent_bytes = match runtime.recurrent_state_size(session_id) {
            Ok(bytes) => bytes,
            // No recurrent memory, nothing retained; any other probe error
            // the export reports itself.
            Err(_) => return Some(None),
        };
        match reserve_copies(
            &RESERVED_BYTES,
            recurrent_bytes,
            1,
            None,
            current_host_memory,
        ) {
            Ok(reservation) => Some(Some(reservation)),
            Err(skip) => {
                self.skip_for_headroom(skip, recurrent_bytes, token_count);
                None
            }
        }
    }

    fn skip_for_headroom(&self, skip: SnapshotAdmission, snapshot_bytes: u64, token_count: u64) {
        let SnapshotAdmission::Skip {
            required_bytes,
            available_bytes,
        } = skip
        else {
            return;
        };
        self.exact_state_records_dropped
            .fetch_add(1, Ordering::Relaxed);
        self.notify_kv_lifecycle(KvLifecycleEvent::ExactStateRecordFailed);
        if self.snapshot_headroom_skips.fetch_add(1, Ordering::Relaxed) == 0 {
            warn(
                "Skipping prefix-cache snapshot: it would not fit in host memory",
                format!(
                    "snapshot_bytes={snapshot_bytes} token_count={token_count} \
                     required_available_bytes={required_bytes} \
                     available_bytes={available_bytes}; further skips on this stage are \
                     counted in skippy.exact_cache.records_dropped"
                ),
            );
        }
    }

    /// Mirrors the export: a missing native KV page or a dense model's absent
    /// recurrent memory contributes no bytes; any other probe error is returned.
    fn snapshot_size(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        payload: StagePrefixCachePayload,
        token_count: u64,
    ) -> anyhow::Result<u64> {
        match payload {
            StagePrefixCachePayload::FullState => runtime.full_state_size(session_id),
            StagePrefixCachePayload::KvRecurrent => {
                let kv = match runtime.kv_page_size(session_id, 0, token_count) {
                    Ok(bytes) => bytes,
                    Err(error) if is_native_kv_unavailable(&error) => 0,
                    Err(error) => return Err(error),
                };
                let recurrent = match runtime.recurrent_state_size(session_id) {
                    Ok(bytes) => bytes,
                    Err(error)
                        if self.dense_without_recurrent && is_recurrent_unavailable(&error) =>
                    {
                        0
                    }
                    Err(error) => return Err(error),
                };
                Ok(kv.saturating_add(recurrent))
            }
            StagePrefixCachePayload::ResidentKv if self.resident_requires_checkpoint() => {
                runtime.recurrent_state_size(session_id)
            }
            StagePrefixCachePayload::Disabled | StagePrefixCachePayload::ResidentKv => Ok(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    fn host_bytes(total_bytes: u64, available_bytes: u64) -> Option<HostMemory> {
        Some(HostMemory {
            total_bytes,
            available_bytes,
        })
    }

    fn host(total_gib: u64, available_gib: u64) -> Option<HostMemory> {
        host_bytes(total_gib * GIB, available_gib * GIB)
    }

    #[test]
    fn headroom_reserves_two_snapshot_copies_and_a_sixteenth_of_host_ram() {
        assert_eq!(required_headroom_bytes(10 * GIB, 64 * GIB), 24 * GIB);
        assert_eq!(required_headroom_bytes(0, 64 * GIB), 4 * GIB);
    }

    #[test]
    fn active_reservation_blocks_another_export_until_dropped() {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let first = reserve_snapshot(&COUNTER, 10 * GIB, None, || host(64, 24)).unwrap();
        assert!(reserve_snapshot(&COUNTER, 10 * GIB, None, || host(64, 24)).is_err());
        drop(first);
        assert!(reserve_snapshot(&COUNTER, 10 * GIB, None, || host(64, 24)).is_ok());
    }

    #[test]
    fn a_retained_recurrent_copy_holds_its_bytes_against_later_snapshots() {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        // 64 GiB host with 24 GiB free: a 10 GiB snapshot fits exactly.
        let retained = reserve_copies(&COUNTER, GIB, 1, None, || host(64, 24)).unwrap();
        assert_eq!(COUNTER.load(Ordering::Acquire), GIB, "one copy is reserved");
        assert!(
            reserve_snapshot(&COUNTER, 10 * GIB, None, || host(64, 24)).is_err(),
            "the retained copy leaves too little for the snapshot"
        );
        drop(retained);
        assert_eq!(COUNTER.load(Ordering::Acquire), 0);
        assert!(reserve_snapshot(&COUNTER, 10 * GIB, None, || host(64, 24)).is_ok());
    }

    #[test]
    fn a_snapshot_takes_over_its_own_retained_copy_without_counting_it_twice() {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        // 64 GiB host with 24 GiB free: a 10 GiB snapshot fits exactly, so it
        // fits only if its own retained 1 GiB is not counted against it.
        let retained = reserve_copies(&COUNTER, GIB, 1, None, || host(64, 24)).unwrap();
        let snapshot = reserve_snapshot(&COUNTER, 10 * GIB, Some(retained), || host(64, 24))
            .expect("the capture's own retained copy does not count against it");
        assert_eq!(
            COUNTER.load(Ordering::Acquire),
            20 * GIB,
            "only the snapshot is counted"
        );
        drop(snapshot);
        assert_eq!(COUNTER.load(Ordering::Acquire), 0);
    }

    #[test]
    fn a_takeover_still_counts_other_captures_reservations() {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let other = reserve_copies(&COUNTER, GIB, 1, None, || host(64, 24)).unwrap();
        let retained = reserve_copies(&COUNTER, GIB, 1, None, || host(64, 24)).unwrap();
        assert!(
            reserve_snapshot(&COUNTER, 10 * GIB, Some(retained), || host(64, 24)).is_err(),
            "another capture's copy leaves too little"
        );
        assert_eq!(
            COUNTER.load(Ordering::Acquire),
            GIB,
            "a declined takeover releases the retained copy and keeps the other"
        );
        drop(other);
        assert_eq!(COUNTER.load(Ordering::Acquire), 0);
    }

    #[test]
    fn retained_copies_stop_being_admitted_once_headroom_runs_out() {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        // 64 GiB host with 8 GiB free keeps 4 GiB back: four 1 GiB copies fit.
        let held: Vec<_> = (0..4)
            .map(|_| reserve_copies(&COUNTER, GIB, 1, None, || host(64, 8)).unwrap())
            .collect();
        assert!(reserve_copies(&COUNTER, GIB, 1, None, || host(64, 8)).is_err());
        drop(held);
        assert!(reserve_copies(&COUNTER, GIB, 1, None, || host(64, 8)).is_ok());
    }

    #[test]
    fn snapshot_is_admitted_exactly_at_the_headroom_boundary() {
        assert_eq!(
            admit_snapshot(10 * GIB, host(64, 24)),
            SnapshotAdmission::Admit
        );
    }

    #[test]
    fn snapshot_is_skipped_one_byte_below_the_headroom_boundary() {
        assert_eq!(
            admit_snapshot(10 * GIB, host_bytes(64 * GIB, 24 * GIB - 1)),
            SnapshotAdmission::Skip {
                required_bytes: 24 * GIB,
                available_bytes: 24 * GIB - 1,
            }
        );
    }

    // Measured on a 64 GB Orin: ~24 GiB free after a 178K-token hybrid
    // prefill, and the end-of-prefill snapshot alone grew RSS by 12-20 GiB.
    #[test]
    fn long_prompt_snapshot_on_a_unified_memory_host_is_skipped() {
        assert_eq!(
            admit_snapshot(12 * GIB, host(61, 24)),
            SnapshotAdmission::Skip {
                required_bytes: required_headroom_bytes(12 * GIB, 61 * GIB),
                available_bytes: 24 * GIB,
            }
        );
    }

    #[test]
    fn short_prompt_snapshots_and_large_hosts_still_record() {
        assert_eq!(
            admit_snapshot(256 * MIB, host(61, 13)),
            SnapshotAdmission::Admit
        );
        assert_eq!(
            admit_snapshot(12 * GIB, host(512, 400)),
            SnapshotAdmission::Admit
        );
    }

    #[test]
    fn unknown_host_memory_keeps_recording() {
        assert_eq!(admit_snapshot(40 * GIB, None), SnapshotAdmission::Admit);
    }

    #[test]
    fn reserve_copies_fails_closed_on_overflow_without_skewing_counter() {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        assert!(reserve_copies(&COUNTER, u64::MAX, 2, None, || None).is_err());
        assert_eq!(COUNTER.load(Ordering::Acquire), 0);

        let held = reserve_copies(&COUNTER, 16, 1, None, || None).unwrap();
        assert!(reserve_copies(&COUNTER, u64::MAX - 8, 1, None, || None).is_err());
        assert_eq!(COUNTER.load(Ordering::Acquire), 16);
        drop(held);
        assert_eq!(COUNTER.load(Ordering::Acquire), 0);
    }

    #[test]
    fn reserve_staging_fails_closed_on_unknown_memory_overflow_and_insufficient_headroom() {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        assert!(reserve_staging_with(&COUNTER, GIB, || None).is_none());
        assert!(reserve_staging_with(&COUNTER, u64::MAX, || host(64, 32)).is_none());
        // 64 GiB host with 8 GiB free keeps 4 GiB reserve -> max 4 GiB staging.
        assert!(reserve_staging_with(&COUNTER, 4 * GIB + 1, || host(64, 8)).is_none());
        let lease = reserve_staging_with(&COUNTER, 4 * GIB, || host(64, 8)).unwrap();
        assert_eq!(COUNTER.load(Ordering::Acquire), 4 * GIB);
        assert!(reserve_staging_with(&COUNTER, 1, || host(64, 8)).is_none());
        drop(lease);
        assert_eq!(COUNTER.load(Ordering::Acquire), 0);
    }

    #[test]
    fn reservation_drop_saturates_instead_of_wrapping_on_accounting_skew() {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let reservation = SnapshotReservation {
            bytes: 64,
            counter: &COUNTER,
        };
        COUNTER.store(16, Ordering::Release);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            drop(reservation);
        }));
        assert_eq!(
            COUNTER.load(Ordering::Acquire),
            0,
            "drop must saturate to 0 instead of wrapping to u64::MAX"
        );
        if cfg!(debug_assertions) {
            assert!(
                result.is_err(),
                "debug_assert must fire on accounting underflow"
            );
        } else {
            assert!(result.is_ok());
        }

        // During panic unwind, drop must saturate without double-panic aborting.
        COUNTER.store(8, Ordering::Release);
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _reservation = SnapshotReservation {
                bytes: 64,
                counter: &COUNTER,
            };
            panic!("outer panic while holding underflowing reservation");
        }));
        assert!(unwind.is_err());
        assert_eq!(COUNTER.load(Ordering::Acquire), 0);
    }
}
