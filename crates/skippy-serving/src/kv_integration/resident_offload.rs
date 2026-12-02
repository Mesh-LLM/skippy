//! Capture resident prefixes for optional persistence between scheduler work turns.
use super::*;
use crate::runtime_state::RuntimeState;
use config::durable_spill::{DurableSpillSender, NativeSpillExtension};
use std::num::NonZeroU64;

mod kv_chunks;
mod work;

pub(in crate::kv_integration) use work::NativeCapturePayload;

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
    pub(super) fn rewarm_resident_prefix(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        identity: &PrefillKvIdentity,
        tokens: &[i32],
    ) -> Result<()> {
        runtime.restore_token_history(session_id, tokens)?;
        let mut prefix = identity.clone();
        prefix.token_ids = tokens.to_vec();
        prefix.identity.token_count = tokens.len() as u64;
        let _ = self.record_resident_prefix(runtime, session_id, &prefix, tokens);
        Ok(())
    }

    pub(super) fn native_payload_is_complete(
        &self,
        kind: skippy_cache::ExactStatePayloadKind,
    ) -> bool {
        if !self.records_resident_prefixes() {
            return kind != skippy_cache::ExactStatePayloadKind::RecurrentOnly;
        }
        self.loaded_memory_cache.is_some_and(|caps| {
            if caps.resident_attention {
                kind == skippy_cache::ExactStatePayloadKind::KvRecurrent
            } else {
                caps.resident_checkpoint
                    && kind == skippy_cache::ExactStatePayloadKind::RecurrentOnly
            }
        })
    }

    pub(super) fn native_components_are_complete(
        &self,
        kv_bytes: u64,
        recurrent_bytes: u64,
        has_descriptor: bool,
    ) -> bool {
        self.loaded_memory_cache.is_none_or(|caps| {
            !caps.resident
                || ((!caps.resident_attention || (kv_bytes > 0 && has_descriptor))
                    && (!caps.resident_checkpoint || recurrent_bytes > 0))
        })
    }

    pub(super) fn release_native_prefix(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        victim: &skippy_cache::RadixEvictionCandidate<RadixResidentEntry>,
    ) -> Result<()> {
        runtime.drop_resident_prefix_sequence(session, victim.value.seq_id)
    }

    pub(crate) fn offer_prefix_capture(
        self: &Arc<Self>,
        runtime: &mut RuntimeState,
        session_id: &str,
        identity: PrefillKvIdentity,
        preferred: bool,
    ) {
        let cache = Arc::downgrade(self);
        let mut capture = None;
        runtime.offer_prefix_capture(session_id, preferred, move |runtime, session| {
            let Some(cache) = cache.upgrade() else {
                return std::ops::ControlFlow::Break(());
            };
            match cache.advance_prefix_capture(runtime, session, &identity, &mut capture) {
                Ok(std::ops::ControlFlow::Continue(())) => std::ops::ControlFlow::Continue(()),
                Ok(std::ops::ControlFlow::Break(_)) => std::ops::ControlFlow::Break(()),
                Err(error) => {
                    tracing::debug!(%error, "durable prefix capture abandoned");
                    std::ops::ControlFlow::Break(())
                }
            }
        });
    }

    #[cfg(test)]
    pub(crate) fn capture_resident_prefix_for_l3(
        &self,
        runtime: &mut RuntimeState,
        identity: &PrefillKvIdentity,
    ) -> Result<bool> {
        let mut capture = None;
        const SESSION: &str = "test-durable-prefix-capture";
        runtime.ensure_session_active(SESSION)?;
        let result = loop {
            match self.advance_prefix_capture(runtime, SESSION, identity, &mut capture) {
                Ok(std::ops::ControlFlow::Continue(())) => {}
                Ok(std::ops::ControlFlow::Break(committed)) => break Ok(committed),
                Err(error) => break Err(error),
            }
        };
        runtime.drop_session_timed(SESSION)?;
        result
    }
}

fn incremental_capture(
    sender: &DurableSpillSender,
    identity: &PrefillKvIdentity,
    full: &skippy_runtime::RuntimeKvPageDesc,
    recurrent_bytes: usize,
) -> Option<NativeSpillExtension> {
    let base = sender.native_base(&identity.namespace, &identity.token_ids)?;
    let base_desc = serde_json::from_str(base.kv_desc_json.as_deref()?).ok()?;
    let slice_bytes = sender.slice_bytes();
    let base_geometry = config::kv_page_geometry(&base_desc, base.kv_bytes, slice_bytes)?;
    let total = full.payload_bytes.checked_add(recurrent_bytes as u64)?;
    let geometry = config::kv_page_geometry(full, total, slice_bytes)?;
    if base_geometry.blocks != geometry.blocks
        || base_geometry.window_rows != geometry.window_rows
        || base_geometry.rows != base.token_count
        || full.token_start != 0
    {
        return None;
    }
    let reused_rows =
        NonZeroU64::new(base.token_count / geometry.window_rows * geometry.window_rows)?;
    Some(NativeSpillExtension {
        base,
        reused_rows,
        geometry,
    })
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
}
