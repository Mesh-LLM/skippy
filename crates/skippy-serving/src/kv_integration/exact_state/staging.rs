//! Stage checkpoint bytes outside the scheduler. Only the scheduler
//! may import them, after checking the live resident and radix prefixes.
use super::*;
use crate::telemetry::log_events::KvTier;
use resident_preference::RestoreCandidate;
use skippy_cache::{CacheBytesReconstructStats, KvArchiveCodec, L3Location};
use skippy_runtime::RuntimeKvPageDesc;
use snapshot_headroom::SnapshotReservation;
use std::collections::BTreeSet;
use std::sync::Mutex;

struct FillClaim {
    inflight: Arc<Mutex<BTreeSet<String>>>,
    key: Option<String>,
}

impl FillClaim {
    fn acquire(kv: &KvStageIntegration, key: String) -> Option<Self> {
        let inflight = &kv.inflight_fills;
        if !inflight
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key.clone())
        {
            return None;
        }
        Some(Self {
            inflight: Arc::clone(inflight),
            key: Some(key),
        })
    }
}

impl Drop for FillClaim {
    fn drop(&mut self) {
        if let Some(key) = &self.key {
            self.inflight
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(key);
        }
    }
}

pub(super) struct ReadyRestore {
    pub(super) index: usize,
    lookup: Duration,
    fill: Duration,
    payload: ValidatedPayload,
    record: ExactStatePayload,
    reconstruction: CacheBytesReconstructStats,
    disk: Option<DiskRestore>,
    reservation: SnapshotReservation,
}

struct DiskRestore {
    benefit: Option<skippy_cache::L3RestoreBenefit>,
    chain_depth: u16,
    chained: bool,
    claim: FillClaim,
}

enum ValidatedPayload {
    FullState(Arc<Vec<u8>>),
    KvRecurrent {
        page: Option<ValidatedPage>,
        recurrent: Arc<Vec<u8>>,
    },
}

struct ValidatedPage {
    bytes: Arc<Vec<u8>>,
    desc: RuntimeKvPageDesc,
    archive: Option<KvArchiveCodec>,
}

#[derive(Default)]
struct ImportTime {
    kv: Duration,
    recurrent: Duration,
}

impl KvStageIntegration {
    pub(super) fn stage_restore(
        &self,
        prepared: &PreparedExactStateRestore,
        control: Option<&crate::frontend::iteration_scheduler::CacheRuntimeContext>,
    ) -> Option<ReadyRestore> {
        let l3 = self.l3.as_ref()?;
        for candidate in self.ordered_restore_candidates(prepared) {
            if let Some(control) = control {
                control.ensure_active().ok()?;
            }
            let identity = candidate.identity;
            let matched = self.radix_match(identity);
            if matched > 0 && prepared.policy == RadixHitPolicy::Keep {
                return None;
            }
            if let Some(lookup) =
                candidate.durable_extension(matched, self.checkpoint_policy.stride_tokens)
                && let Some(mut staged) = self.stage_source(identity, l3, lookup, candidate.index)
            {
                staged.lookup += prepared.lookup_time;
                return Some(staged);
            }
            if matched > 0 {
                return None;
            }
        }
        None
    }

    fn stage_source(
        &self,
        identity: &PrefillKvIdentity,
        l3: &skippy_cache::L3Tier,
        lookup: DurableRestoreLookup<'_>,
        index: usize,
    ) -> Option<ReadyRestore> {
        let started = Instant::now();
        let location = lookup.location;
        // A resident checkpoint must pass the native capability check
        // before probing any tier. A serialized host copy has its own
        // descriptor and can still be valid when the disk descriptor is bad.
        let native_kv_desc = if self.records_resident_prefixes() {
            Some(preflight_l3_kv_location(location).ok()?)
        } else {
            None
        };
        if let Some(l2) = &self.l2 {
            let hit = l2.get(identity, location);
            super::super::tier_metrics::record_lookup(
                KvTier::L2,
                hit.as_ref().map(|(_, hit)| hit.token_count),
            );
            if let Some((key, hit)) = hit {
                let fill_started = Instant::now();
                let record = hit.to_payload();
                let reservation = snapshot_headroom::reserve_staging(record.byte_len())?;
                let validated = hit
                    .payload
                    .kv_desc_json()
                    .map(serde_json::from_str::<RuntimeKvPageDesc>)
                    .transpose()
                    .ok()
                    .and_then(|desc| self.validate_payload(&record, hit.token_count, desc, None));
                if let Some((payload, reconstruction)) = validated {
                    return Some(ReadyRestore {
                        index,
                        lookup: fill_started.duration_since(started),
                        fill: fill_started.elapsed(),
                        payload,
                        record,
                        reconstruction,
                        disk: None,
                        reservation,
                    });
                }
                // A bad host entry does not invalidate the committed disk copy.
                l2.remove(&key);
            }
        }
        let native_kv_desc = match native_kv_desc {
            Some(desc) => desc,
            None => preflight_l3_kv_location(location).ok()?,
        };
        let shape = lookup.shape?;
        if !self.restore_beats_prefill(shape, lookup.saved_prefill.get(), identity.token_ids.len())
        {
            tracing::debug!(
                namespace = %identity.namespace,
                tokens = location.token_count,
                "durable prefix left in place: its prefill is predicted faster than the restore"
            );
            return None;
        }
        let claim = FillClaim::acquire(self, l3_fill_claim_key(l3, location))?;
        let reservation = snapshot_headroom::reserve_staging(shape.bytes)?;
        let fill_started = Instant::now();
        let (fill, benefit) = match l3.load_bounded_for_restore(location, shape.bytes) {
            Ok(fill) => fill,
            Err(error) => {
                if error.is::<skippy_cache::L3RestoreInvalidation>()
                    && let Some(l2) = &self.l2
                {
                    l2.invalidate_digest(&location.manifest_key);
                }
                return None;
            }
        };
        if fill.token_count != location.token_count
            || fill.kv_archive != location.kv_archive
            || fill.kv_decoded_bytes != location.kv_decoded_bytes
            || (native_kv_desc.is_some() && fill.kv_desc_json != location.kv_desc_json)
        {
            return None;
        }
        let desc = match native_kv_desc {
            Some(desc) => Some(desc),
            None => fill
                .kv_desc_json
                .as_deref()
                .map(serde_json::from_str)
                .transpose()
                .ok()?,
        };
        let (payload, reconstruction) =
            self.validate_payload(&fill.payload, fill.token_count, desc, fill.kv_archive)?;
        Some(ReadyRestore {
            index,
            lookup: fill_started.duration_since(started),
            fill: fill_started.elapsed(),
            payload,
            record: fill.payload,
            reconstruction,
            disk: Some(DiskRestore {
                benefit: Some(benefit),
                chain_depth: fill.chain_depth,
                chained: fill.chained,
                claim,
            }),
            reservation,
        })
    }

    pub(in crate::kv_integration) fn import_branch(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        tokens: &[i32],
        payload: &ExactStatePayload,
        desc: RuntimeKvPageDesc,
    ) -> anyhow::Result<()> {
        let count = tokens.len() as u64;
        let (checked, _) = self
            .validate_payload(payload, count, Some(desc), None)
            .context("invalid branch components")?;
        runtime.reset_for_branch(session)?;
        checked.import(runtime, session, count)?;
        runtime.restore_token_history(session, tokens)
    }

    fn validate_payload(
        &self,
        record: &ExactStatePayload,
        token_count: u64,
        desc: Option<RuntimeKvPageDesc>,
        archive: Option<KvArchiveCodec>,
    ) -> Option<(ValidatedPayload, CacheBytesReconstructStats)> {
        if token_count == 0
            || record.byte_len() == 0
            || !self.native_payload_is_complete(record.kind())
        {
            return None;
        }
        match record {
            ExactStatePayload::FullState { bytes } => {
                let (state, stats) = bytes.shared_bytes().ok()?;
                Some((ValidatedPayload::FullState(state), stats))
            }
            ExactStatePayload::KvRecurrent { kv, recurrent, .. } => {
                if !self.native_components_are_complete(kv.len(), recurrent.len(), desc.is_some())
                    || (recurrent.is_empty() && !self.dense_without_recurrent)
                {
                    return None;
                }
                let (recurrent, mut stats) = recurrent.shared_bytes().ok()?;
                let page = match desc {
                    Some(desc) => {
                        let (bytes, kv_stats) = kv.shared_bytes().ok()?;
                        if desc.token_start != 0 || desc.token_count != token_count {
                            return None;
                        }
                        if let Some(codec) = archive {
                            if !archive_valid(
                                &bytes,
                                usize::try_from(desc.payload_bytes).ok()?,
                                codec,
                            ) {
                                return None;
                            }
                        } else {
                            desc.validate_payload(bytes.len()).ok()?;
                        }
                        add_reconstruct_stats(
                            &mut stats.reconstruct_ms,
                            &mut stats.reconstruct_bytes,
                            &mut stats.reconstruct_blocks,
                            kv_stats,
                        );
                        Some(ValidatedPage {
                            bytes,
                            desc,
                            archive,
                        })
                    }
                    None if kv.is_empty() && archive.is_none() => None,
                    None => return None,
                };
                if page.is_none()
                    && self
                        .loaded_memory_cache
                        .is_some_and(|caps| caps.resident && caps.resident_attention)
                {
                    return None;
                }
                Some((ValidatedPayload::KvRecurrent { page, recurrent }, stats))
            }
            ExactStatePayload::RecurrentOnly { recurrent } => {
                if desc.is_some()
                    || archive.is_some()
                    || !self.native_components_are_complete(0, recurrent.len(), false)
                {
                    return None;
                }
                let (recurrent, stats) = recurrent.shared_bytes().ok()?;
                Some((
                    ValidatedPayload::KvRecurrent {
                        page: None,
                        recurrent,
                    },
                    stats,
                ))
            }
        }
    }

    /// Price the extension before reading any segments. The bounded probe
    /// lets a previous refusal be reconsidered as the tier warms up.
    fn restore_beats_prefill(
        &self,
        shape: skippy_cache::L3RestoreShape,
        prefill_tokens: usize,
        prompt_tokens: usize,
    ) -> bool {
        let Some(published) = self.step_cost.get() else {
            return true;
        };
        // Release the published model before any segment read.
        let cost = published
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.restore_probe.admits_restore(
            &cost,
            &CacheRestoreShape {
                bytes: shape.bytes,
                chain_depth: shape.chain_depth,
            },
            prefill_tokens,
            prompt_tokens,
            Instant::now(),
        )
    }

    pub(super) fn import_staged(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        candidate: &RestoreCandidate<'_>,
        mut staged: ReadyRestore,
        cold_prefill_cost: Option<f64>,
    ) -> Result<Option<ImportedExactState>> {
        let Some(location) = candidate.location else {
            return Ok(None);
        };
        let identity = candidate.identity;
        let token_count = location.token_count;
        let imported = staged.payload.import(runtime, session_id, token_count)?;
        let mut restored = ImportedExactState {
            page_id: identity.page_id.clone(),
            token_count: token_count as usize,
            payload_kind: staged.record.kind(),
            logical_bytes: staged.record.byte_len(),
            entries: 0,
            reconstruct_ms: staged.reconstruction.reconstruct_ms,
            reconstruct_bytes: staged.reconstruction.reconstruct_bytes,
            reconstruct_blocks: staged.reconstruction.reconstruct_blocks,
            lookup: staged.lookup,
            fill: staged.fill,
            kv_import: imported.kv,
            recurrent_import: imported.recurrent,
            source: "l2",
            rewarm_enqueued: false,
        };
        if let Some(disk) = &mut staged.disk {
            restored.source = match location.kv_archive {
                Some(KvArchiveCodec::CacheGen) => "l3-cachegen",
                Some(KvArchiveCodec::TurboQuant) => "l3-turboquant",
                None => "l3",
            };
            if let Some(shape) = candidate.shape {
                restored.logical_bytes = shape.bytes;
            }
            let staging = staged.lookup + staged.fill;
            let import = imported.kv + imported.recurrent;
            runtime.note_restore(
                CacheRestoreShape {
                    bytes: restored.logical_bytes,
                    chain_depth: disk.chain_depth,
                },
                staging,
                import,
            );
            if let Some(benefit) = disk.benefit.take() {
                benefit.observe(cold_prefill_cost, staging + import);
            }
        } else if let Some(l2) = &self.l2 {
            restored.entries = l2.stats().entries as usize;
        }
        let tokens = &identity.token_ids[..restored.token_count];
        if self.records_resident_prefixes() {
            self.rewarm_resident_prefix(runtime, session_id, identity, tokens)?;
        }
        restored.rewarm_enqueued = self.rewarm_staged(identity, location, staged);
        Ok(Some(restored))
    }

    pub(super) fn rewarm_staged(
        &self,
        identity: &PrefillKvIdentity,
        location: &L3Location,
        staged: ReadyRestore,
    ) -> bool {
        let ReadyRestore {
            record,
            payload,
            mut disk,
            reservation,
            ..
        } = staged;
        if location.kv_archive.is_some() {
            return false;
        }
        // A chain digest cannot key an L2 entry that verifies a whole payload.
        let l2_promotion_digest = disk
            .as_ref()
            .filter(|disk| !disk.chained)
            .and(self.l2.as_ref())
            .and_then(|l2| {
                l2.consider_l3_fill(
                    &location.manifest_key,
                    location.token_count,
                    record.byte_len(),
                )
                .then(|| location.manifest_key.clone())
            });
        if self.records_resident_prefixes() && l2_promotion_digest.is_none() {
            return false;
        }
        let Some(mut admission_credit) = ExactStateAdmissionCredit::acquire(
            self.exact_state_admission_budget,
            &self.admission_outstanding,
            &self.admission_best_effort_outstanding,
            CaptureAdmission::BestEffort,
        ) else {
            return false;
        };
        if !self.try_begin_record(&identity.page_id) {
            return false;
        }
        let kv_desc = match payload {
            ValidatedPayload::KvRecurrent { page, .. } => page.map(|page| page.desc),
            ValidatedPayload::FullState(_) => None,
        };
        // The recorder owns the same bytes and reservation until publication.
        admission_credit.snapshot_reservation = Some(reservation);
        let queued = matches!(
            self.enqueue_exact_state_record(PendingExactStateRecord {
                page_id: identity.page_id.clone(),
                payload: record,
                extra: ExactStateExtra { kv_desc },
                namespace: identity.namespace.clone(),
                retention_priority: identity
                    .exact_state_retention_priority(CaptureAdmission::BestEffort),
                token_ids: identity.token_ids[..location.token_count as usize].to_vec(),
                l3_fill_claim: disk.as_ref().and_then(|disk| disk.claim.key.clone()),
                write_through_l3: false,
                l2_promotion_digest,
                l3_cost: None,
                admission_credit,
            }),
            ExactStateRecordAdmission::Queued
        );
        if queued && let Some(disk) = &mut disk {
            disk.claim.key = None;
        }
        queued
    }
}

impl ValidatedPayload {
    fn import(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        token_count: u64,
    ) -> Result<ImportTime> {
        let mut time = ImportTime::default();
        match self {
            Self::FullState(bytes) => {
                let started = Instant::now();
                runtime.import_full_state_for_token_count(session_id, bytes, token_count)?;
                time.kv = started.elapsed();
            }
            Self::KvRecurrent { page, recurrent } => {
                if let Some(page) = page {
                    let started = Instant::now();
                    match page.archive {
                        Some(KvArchiveCodec::CacheGen) => {
                            runtime.import_cachegen_kv_page(session_id, &page.desc, &page.bytes)?
                        }
                        // The runtime streams token ranges, bounding scratch space
                        // without materializing a second full decoded checkpoint.
                        Some(KvArchiveCodec::TurboQuant) => runtime.import_turboquant_kv_page(
                            session_id,
                            &page.desc,
                            &page.bytes,
                        )?,
                        None => runtime.import_kv_page(session_id, &page.desc, &page.bytes)?,
                    }
                    time.kv = started.elapsed();
                }
                let started = Instant::now();
                if recurrent.is_empty() {
                    runtime.set_session_position(session_id, token_count)?;
                } else {
                    runtime.import_recurrent_state_for_token_count(
                        session_id,
                        recurrent,
                        token_count,
                    )?;
                }
                time.recurrent = started.elapsed();
            }
        }
        Ok(time)
    }
}
