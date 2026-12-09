//! Materialize a native prefix only when releasing it to the persistent tier.
use super::*;
use crate::runtime_state::RuntimeState;
use config::durable_spill::{DurableSpillReservation, DurableSpillSender, PendingDurableSpill};

#[derive(Debug)]
pub(super) struct NativeOffloadClaim {
    claims: Arc<Mutex<BTreeSet<String>>>,
    key: String,
}

impl NativeOffloadClaim {
    pub(in crate::kv_integration) fn acquire(
        claims: &Arc<Mutex<BTreeSet<String>>>,
        namespace: &str,
        tokens: &[i32],
    ) -> Option<Self> {
        let key = format!(
            "native-offload:{}",
            skippy_cache::l3_prefix_key(namespace, tokens)
        );
        if !claims
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key.clone())
        {
            return None;
        }
        Some(Self {
            claims: Arc::clone(claims),
            key,
        })
    }
}

impl Drop for NativeOffloadClaim {
    fn drop(&mut self) {
        self.claims
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&self.key);
    }
}

impl KvStageIntegration {
    /// Whether a durable record of `kind` holds every part of this stage's prefix.
    pub(super) fn native_payload_is_complete(
        &self,
        kind: skippy_cache::ExactStatePayloadKind,
    ) -> bool {
        if !self.records_resident_prefixes() {
            return kind != skippy_cache::ExactStatePayloadKind::RecurrentOnly;
        }
        if !self.page_is_complete() {
            return kind == skippy_cache::ExactStatePayloadKind::FullState;
        }
        self.resident_checkpoint_shape()
            .is_some_and(|shape| shape.payload_kind() == kind)
    }

    /// Whether a KV page with the recurrent state covers the stage: false
    /// while it keeps cell tiers a page leaves out, such as an indexer key
    /// cache, which only whole state carries.
    fn page_is_complete(&self) -> bool {
        self.loaded_memory_cache
            .is_none_or(|capabilities| capabilities.kv_recurrent)
    }

    /// The parts a resident prefix of this stage is checkpointed by.
    fn resident_checkpoint_shape(&self) -> Option<skippy_runtime::CheckpointShape> {
        self.loaded_memory_cache
            .and_then(skippy_runtime::CheckpointShape::of_resident)
    }

    pub(super) fn native_components_are_complete(
        &self,
        kv_bytes: u64,
        recurrent_bytes: u64,
        has_descriptor: bool,
    ) -> bool {
        self.resident_checkpoint_shape()
            .is_none_or(|shape| shape.is_covered_by(kv_bytes, recurrent_bytes, has_descriptor))
    }

    pub(super) fn release_native_prefix(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        victim: &skippy_cache::RadixEvictionCandidate<RadixResidentEntry>,
    ) -> Result<()> {
        // Disk admission/export is optional. Failure must not prevent reclaiming
        // native cells needed by an active request.
        if let Err(error) = self.offload_native_prefix(runtime, session, victim) {
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::AcqRel) {
                let _ = skippy_events::diagnostics::emit(
                    skippy_events::diagnostics::ServingDiagnostic::Warning {
                        message:
                            "Native prefix cold offload failed; continuing with cache eviction"
                                .into(),
                        context: Some(format!("reason={error:#}")),
                    },
                );
            }
        }
        runtime.drop_resident_prefix_sequence(session, victim.value.seq_id)
    }

    fn offload_native_prefix(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        victim: &skippy_cache::RadixEvictionCandidate<RadixResidentEntry>,
    ) -> Result<bool> {
        let sender = self
            .exact_state_record_worker
            .durable_sender
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let Some(sender) = sender else {
            return Ok(false);
        };
        let Some(capabilities) = self.loaded_memory_cache else {
            return Ok(false);
        };
        if self.l3.is_none() {
            return Ok(false);
        }
        let Some(claim) =
            NativeOffloadClaim::acquire(&self.inflight_records, &victim.namespace, &victim.tokens)
        else {
            return Ok(false);
        };
        let sequence = victim.value.seq_id;
        let tokens = victim.tokens.len() as u64;
        let offloaded = if self.durable_payload == Some(StagePrefixCachePayload::FullState) {
            // A page leaves out the cell tiers beside the attention cells, so whole state is
            // the one complete export: a lane that borrows the prefix reads it.
            runtime
                .export_resident_full_state(sequence, &victim.tokens, |bytes| {
                    sender.try_reserve(bytes)
                })?
                .map(|(state, reservation)| {
                    (
                        ExactStatePayload::full_state(state),
                        ExactStateExtra::default(),
                        reservation,
                    )
                })
        } else {
            self.offload_resident_page(runtime, session, sequence, tokens, capabilities, &sender)?
        };
        let Some((payload, extra, reservation)) = offloaded else {
            return Ok(false);
        };
        Ok(sender.send_reserved(
            PendingDurableSpill {
                page_id: victim.value.page_id.clone(),
                payload,
                extra,
                namespace: victim.namespace.clone(),
                token_ids: victim.tokens.clone(),
                l3_cost: None,
                native_raw: true,
            },
            reservation,
            claim,
        ))
    }

    /// The KV page and recurrent state of resident prefix `sequence`, with its
    /// bytes reserved on the durable queue.
    fn offload_resident_page(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        sequence: i32,
        tokens: u64,
        capabilities: MemoryCacheCapabilities,
        sender: &DurableSpillSender,
    ) -> Result<Option<(ExactStatePayload, ExactStateExtra, DurableSpillReservation)>> {
        let desc = if capabilities.resident_attention {
            Some(runtime.resident_kv_page_desc(session, sequence, tokens)?)
        } else {
            None
        };
        let recurrent_bytes = if capabilities.resident_checkpoint {
            runtime.resident_recurrent_state_bytes(session, sequence)?
        } else {
            0
        };
        let kv_bytes = desc.as_ref().map_or(0, |desc| desc.payload_bytes);
        let bytes = kv_bytes
            .checked_add(recurrent_bytes as u64)
            .ok_or_else(|| anyhow::anyhow!("native offload size overflow"))?;
        if bytes == 0 {
            return Ok(None);
        }
        let Some(reservation) = sender.try_reserve(bytes) else {
            return Ok(None);
        };
        let kv = if let Some(desc) = &desc {
            runtime
                .export_resident_kv_page(
                    session,
                    sequence,
                    tokens,
                    usize::try_from(desc.payload_bytes)?,
                )?
                .payload
        } else {
            Vec::new()
        };
        let recurrent = if recurrent_bytes > 0 {
            runtime.export_resident_recurrent_state(session, sequence, recurrent_bytes)?
        } else {
            Vec::new()
        };
        let payload = if capabilities.resident_attention {
            ExactStatePayload::kv_recurrent(kv, recurrent)
        } else {
            anyhow::ensure!(
                capabilities.resident_checkpoint && !recurrent.is_empty(),
                "resident prefix has no complete export component"
            );
            ExactStatePayload::recurrent_only(recurrent)
        };
        Ok(Some((
            payload,
            ExactStateExtra { kv_desc: desc },
            reservation,
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_offload_claim_is_token_keyed_and_released_on_every_drop() {
        let claims = Arc::new(Mutex::new(BTreeSet::new()));
        let claim = NativeOffloadClaim::acquire(&claims, "model", &[1, 2]).unwrap();
        assert!(NativeOffloadClaim::acquire(&claims, "model", &[1, 2]).is_none());
        assert!(NativeOffloadClaim::acquire(&claims, "model", &[1, 3]).is_some());
        assert!(NativeOffloadClaim::acquire(&claims, "other", &[1, 2]).is_some());
        drop(claim);
        assert!(NativeOffloadClaim::acquire(&claims, "model", &[1, 2]).is_some());
        assert!(claims.lock().unwrap().is_empty());
    }

    #[test]
    fn a_resident_prefix_is_durable_only_as_the_representation_its_page_covers() {
        use skippy_cache::ExactStatePayloadKind;
        use skippy_protocol::{StageConfig, StageKvCacheConfig, StageKvCacheMode};
        let config = StageConfig {
            kv_cache: Some(StageKvCacheConfig {
                mode: StageKvCacheMode::LookupRecord,
                max_entries: 64,
                max_bytes: 0,
                l2_max_bytes: 128,
                exact_max_bytes: None,
                codec: Default::default(),
                min_tokens: 1,
                shared_prefix_stride_tokens: 128,
                shared_prefix_record_limit: 2,
                prefill_admission: Default::default(),
                retention: Default::default(),
            }),
            ..StageConfig::default()
        };
        for (kv_recurrent, durable) in [
            (true, ExactStatePayloadKind::KvRecurrent),
            (false, ExactStatePayloadKind::FullState),
        ] {
            let integration = KvStageIntegration::from_loaded_model_with_l3_manager(
                &config,
                Some(skippy_runtime::ModelStateKind::Hybrid),
                Some(MemoryCacheCapabilities {
                    resident: true,
                    resident_attention: true,
                    resident_checkpoint: true,
                    kv_recurrent,
                    full_state: true,
                }),
                None,
                None,
            )
            .unwrap()
            .unwrap();
            for kind in [
                ExactStatePayloadKind::KvRecurrent,
                ExactStatePayloadKind::FullState,
                ExactStatePayloadKind::RecurrentOnly,
            ] {
                assert_eq!(
                    integration.native_payload_is_complete(kind),
                    kind == durable,
                    "{kind:?}"
                );
            }
        }
    }
}
