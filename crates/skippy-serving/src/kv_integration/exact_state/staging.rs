//! Stage checkpoint bytes on the requesting thread. Only the scheduler
//! may import them, after checking the live resident and radix prefixes.
use super::*;
use crate::telemetry::log_events::KvTier;
use skippy_cache::{L2Hit, L3Fill, L3Location};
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
    location: L3Location,
    load_time: Duration,
    source: Source,
}

enum Source {
    Host(String, L2Hit),
    Disk {
        fill: L3Fill,
        kv_desc: Option<skippy_runtime::RuntimeKvPageDesc>,
        claim: FillClaim,
    },
}

impl ReadyRestore {
    pub(super) fn matches(
        &self,
        candidate: &resident_preference::RestoreCandidate<'_>,
        matched: usize,
    ) -> bool {
        candidate.location == Some(&self.location) && self.location.token_count > matched as u64
    }
}

impl KvStageIntegration {
    pub(super) fn stage_restore(
        &self,
        prepared: &PreparedExactStateRestore,
    ) -> Option<ReadyRestore> {
        let l3 = self.l3.as_ref()?;
        for candidate in self.ordered_restore_candidates(prepared) {
            let identity = candidate.identity;
            let matched = self
                .radix
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .peek_recurrent(&identity.namespace, &identity.token_ids)
                .map_or(0, |hit| hit.stored_tokens.len());
            if matched > 0 && prepared.policy == RadixHitPolicy::Keep {
                return None;
            }
            if let Some(lookup) =
                candidate.durable_extension(matched, self.checkpoint_policy.stride_tokens)
            {
                let started = Instant::now();
                let location = lookup.location.clone();
                if let Some(source) = self.stage_source(identity, l3, lookup) {
                    return Some(ReadyRestore {
                        location,
                        load_time: started.elapsed(),
                        source,
                    });
                }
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
    ) -> Option<Source> {
        let location = lookup.location;
        if let Some(l2) = &self.l2 {
            let hit = l2.get(identity, location);
            super::super::tier_metrics::record_lookup(
                KvTier::L2,
                hit.as_ref().map(|(_, hit)| hit.token_count),
            );
            if let Some((key, hit)) = hit {
                return Some(Source::Host(key, hit));
            }
        }
        // Native page capability is checked from manifest metadata before the
        // tier reads any segment bytes. Runtime ABI, platform and numerical
        // mode are already bound by the tier's exact-state identity; the page
        // descriptor completes the representation check.
        let Ok(native_kv_desc) = preflight_l3_kv_location(location) else {
            return None;
        };
        if !self.restore_beats_prefill(
            lookup.shape,
            lookup.saved_prefill.get(),
            identity.token_ids.len(),
        ) {
            tracing::debug!(
                namespace = %identity.namespace,
                tokens = location.token_count,
                "durable prefix left in place: its prefill is predicted faster than the restore"
            );
            return None;
        }
        let claim = FillClaim::acquire(self, l3_fill_claim_key(l3, location))?;
        // A load failure (corrupt segment, now quarantined) is a miss, not a
        // request failure. Import failures below do propagate: the transaction
        // rolls the lane back and the caller falls back to cold prefill.
        let fill = match l3.load(location) {
            Ok(fill) => fill,
            Err(_) => {
                if let Some(l2) = &self.l2 {
                    l2.invalidate_digest(&location.manifest_key);
                }
                return None;
            }
        };
        if fill.token_count != location.token_count || fill.payload.byte_len() == 0 {
            return None;
        }
        if (location.native_kv_passthrough || location.kv_archive.is_some())
            && (fill.kv_desc_json != location.kv_desc_json
                || fill.kv_archive != location.kv_archive
                || fill.kv_decoded_bytes != location.kv_decoded_bytes)
        {
            return None;
        }
        if !self.native_payload_is_complete(fill.payload.kind()) {
            return None;
        }
        let kv_desc: Option<skippy_runtime::RuntimeKvPageDesc> = native_kv_desc.or_else(|| {
            fill.kv_desc_json
                .as_deref()
                .and_then(|json| serde_json::from_str(json).ok())
        });

        self.validate_fill(&fill, kv_desc.as_ref())?;
        Some(Source::Disk {
            fill,
            kv_desc,
            claim,
        })
    }

    fn validate_fill(
        &self,
        fill: &L3Fill,
        kv_desc: Option<&skippy_runtime::RuntimeKvPageDesc>,
    ) -> Option<()> {
        let token_count = fill.token_count;
        if StagePrefixCachePayload::from(fill.payload.kind())
            == StagePrefixCachePayload::KvRecurrent
        {
            let kv = fill.payload.kv_bytes().ok()?;
            let recurrent = fill.payload.recurrent_state_bytes().ok()?;
            if !self.native_components_are_complete(
                kv.as_ref().map_or(0, |bytes| bytes.len() as u64),
                recurrent.len() as u64,
                kv_desc.is_some(),
            ) {
                return None;
            }
            if recurrent.is_empty() && !self.dense_without_recurrent {
                return None;
            }
            let kv_page = match (kv.as_ref(), kv_desc) {
                (Some(kv), Some(desc)) => {
                    // Same fail-closed checks as a radix restore: a
                    // descriptor that does not describe these bytes, or a
                    // page that is not the whole prefix, is a miss.
                    let payload_valid = if let Some(codec) = fill.kv_archive {
                        usize::try_from(desc.payload_bytes)
                            .ok()
                            .is_some_and(|raw_len| archive_valid(kv, raw_len, codec))
                    } else {
                        desc.validate_payload(kv.len()).is_ok()
                    };
                    if !payload_valid || desc.token_start != 0 || desc.token_count != token_count {
                        return None;
                    }
                    Some((kv, desc))
                }
                (Some(kv), None) if !kv.is_empty() => return None,
                _ => None,
            };

            if self
                .loaded_memory_cache
                .is_some_and(|caps| caps.resident && caps.resident_attention)
                && kv_page.is_none()
            {
                return None;
            }
        }
        Some(())
    }

    /// Whether the record is worth restoring for this request, by the
    /// scheduler's step cost model: a restore predicted slower than
    /// prefilling the tokens it covers is skipped, and the record stays in
    /// place for a request it does help. A bounded probe lets a past refusal
    /// be reconsidered as the tier warms up. Every restore proceeds without a
    /// step policy, and the load below reports a missing or foreign manifest
    /// as a miss. The record's shape is the one the prepare phase read off
    /// the manifest, so this decision never reads the disk under the
    /// runtime lock; a shape the prepare could not read restores anyway,
    /// matching a shape load failure.
    fn restore_beats_prefill(
        &self,
        shape: Option<skippy_cache::L3RestoreShape>,
        prefill_tokens: usize,
        prompt_tokens: usize,
    ) -> bool {
        let Some(published) = self.step_cost.get() else {
            return true;
        };
        let Some(shape) = shape else {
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
        identity: &PrefillKvIdentity,
        staged: ReadyRestore,
        cold_prefill_cost: Option<f64>,
    ) -> Result<Option<ExactStateRestore>> {
        let ReadyRestore {
            location,
            source,
            load_time,
        } = staged;
        let fill_ms = load_time.as_secs_f64() * 1000.0;
        let (fill, kv_desc, mut claim) = match source {
            Source::Host(key, hit) => {
                return self.restore_from_l2(runtime, session_id, identity, key, hit, fill_ms);
            }
            Source::Disk {
                fill,
                kv_desc,
                claim,
            } => (fill, kv_desc, claim),
        };
        let Some(l3) = &self.l3 else { return Ok(None) };
        let location = &location;
        let token_count = fill.token_count;
        let lookup_ms = fill_ms;
        let import_started = Instant::now();
        let Some((kv_import_ms, recurrent_import_ms)) =
            self.import_l3_payload(runtime, session_id, &fill, kv_desc.as_ref())?
        else {
            return Ok(None);
        };
        let logical_bytes = if fill.kv_archive.is_some() {
            fill.kv_decoded_bytes.saturating_add(
                fill.payload
                    .recurrent_state_bytes()
                    .map(|bytes| bytes.len() as u64)
                    .unwrap_or_default(),
            )
        } else {
            fill.payload.byte_len()
        };
        let payload_kind = fill.payload.kind();
        let restore_took = load_time + import_started.elapsed();
        runtime.note_restore(
            CacheRestoreShape {
                bytes: logical_bytes,
                chain_depth: fill.chain_depth,
            },
            restore_took,
        );
        l3.benefit_observe_l3_restore(
            &identity.namespace,
            &identity.token_ids[..token_count as usize],
            location,
            cold_prefill_cost,
            restore_took.as_secs_f64() * 1_000.0,
        );
        let resident = self.records_resident_prefixes();
        let tokens = &identity.token_ids[..token_count as usize];
        if resident {
            self.rewarm_resident_prefix(runtime, session_id, identity, tokens)?;
        }
        // L2 admits a fill under the key its whole payload hashes to; a chained
        // record is keyed by its chain digest instead, so it stays on disk.
        let l2_promotion_digest = if fill.kv_archive.is_some() || fill.chained {
            None
        } else {
            self.l2.as_ref().and_then(|l2| {
                l2.consider_l3_fill(&location.manifest_key, token_count, fill.payload.byte_len())
                    .then(|| location.manifest_key.clone())
            })
        };
        if fill.kv_archive.is_some() || (resident && l2_promotion_digest.is_none()) {
            return Ok(Some(ExactStateRestore {
                page_id: identity.page_id.clone(),
                token_count: token_count as usize,
                payload_kind,
                logical_bytes,
                entries: 0,
                reconstruct_ms: 0.0,
                reconstruct_bytes: 0,
                reconstruct_blocks: 0,
                lookup_ms,
                kv_import_ms,
                recurrent_import_ms,
                source: match fill.kv_archive {
                    Some(skippy_cache::KvArchiveCodec::CacheGen) => "l3-cachegen",
                    Some(skippy_cache::KvArchiveCodec::TurboQuant) => "l3-turboquant",
                    None => "l3",
                },
                fill_ms,
                rewarm_enqueued: false,
            }));
        }
        let rewarm_enqueued = ExactStateAdmissionCredit::acquire(
            self.exact_state_admission_budget,
            &self.admission_outstanding,
            &self.admission_best_effort_outstanding,
            CaptureAdmission::BestEffort,
        )
        .is_some_and(|admission_credit| {
            matches!(
                self.enqueue_exact_state_record(PendingExactStateRecord {
                    page_id: identity.page_id.clone(),
                    payload: fill.payload,
                    extra: ExactStateExtra { kv_desc },
                    namespace: identity.namespace.clone(),
                    retention_priority: identity
                        .exact_state_retention_priority(CaptureAdmission::BestEffort),
                    token_ids: identity.token_ids[..token_count as usize].to_vec(),
                    l3_fill_claim: claim.key.clone(),
                    write_through_l3: false,
                    l2_promotion_digest,
                    l3_cost: None,
                    admission_credit,
                }),
                ExactStateRecordAdmission::Queued
            )
        });
        if rewarm_enqueued {
            // The record worker now owns the claim until RAM publication.
            claim.key = None;
        }
        Ok(Some(ExactStateRestore {
            page_id: identity.page_id.clone(),
            token_count: token_count as usize,
            payload_kind,
            logical_bytes,
            entries: 0,
            reconstruct_ms: 0.0,
            reconstruct_bytes: 0,
            reconstruct_blocks: 0,
            lookup_ms,
            kv_import_ms,
            recurrent_import_ms,
            source: "l3",
            fill_ms,
            rewarm_enqueued,
        }))
    }

    fn import_l3_payload(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        fill: &skippy_cache::L3Fill,
        kv_desc: Option<&skippy_runtime::RuntimeKvPageDesc>,
    ) -> Result<Option<(f64, f64)>> {
        let token_count = fill.token_count;
        let mut kv_import_ms = 0.0;
        let mut recurrent_import_ms = 0.0;
        match fill.payload.kind().into() {
            StagePrefixCachePayload::FullState => {
                let (full_state, _) = fill
                    .payload
                    .full_state_bytes_timed()
                    .context("reconstruct L3 full-state payload")?;
                if full_state.is_empty() {
                    return Ok(None);
                }
                let import_started = Instant::now();
                runtime.import_full_state_for_token_count(
                    session_id,
                    full_state.as_ref(),
                    token_count,
                )?;
                kv_import_ms = import_started.elapsed().as_secs_f64() * 1000.0;
            }
            StagePrefixCachePayload::KvRecurrent => {
                let kv = fill
                    .payload
                    .kv_bytes()
                    .context("reconstruct L3 KV payload")?;
                let recurrent = fill
                    .payload
                    .recurrent_state_bytes()
                    .context("reconstruct L3 recurrent payload")?;
                let kv_page = kv.as_ref().zip(kv_desc);
                if let Some((kv, desc)) = kv_page {
                    let import_started = Instant::now();
                    match fill.kv_archive {
                        // CacheGen restores through the device importer, which
                        // decodes its own archive format.
                        Some(skippy_cache::KvArchiveCodec::CacheGen) => {
                            runtime.import_cachegen_kv_page(session_id, desc, kv.as_ref())?;
                        }
                        // TurboQuant decodes on the host, a token range at a time,
                        // into native pages the runtime imports.
                        Some(skippy_cache::KvArchiveCodec::TurboQuant) => {
                            runtime.import_turboquant_kv_page(session_id, desc, kv.as_ref())?;
                        }
                        None => runtime.import_kv_page(session_id, desc, kv.as_ref())?,
                    }
                    kv_import_ms = import_started.elapsed().as_secs_f64() * 1000.0;
                }
                let import_started = Instant::now();
                if recurrent.is_empty() {
                    runtime.set_session_position(session_id, token_count)?;
                } else {
                    runtime.import_recurrent_state_for_token_count(
                        session_id,
                        recurrent.as_ref(),
                        token_count,
                    )?;
                }
                recurrent_import_ms = import_started.elapsed().as_secs_f64() * 1000.0;
            }
            _ => return Ok(None),
        }
        Ok(Some((kv_import_ms, recurrent_import_ms)))
    }
}
