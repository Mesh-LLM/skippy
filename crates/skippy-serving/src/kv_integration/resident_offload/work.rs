//! A durable capture owns the host bytes it has copied. A resident entry can
//! leave L1 between steps. Its eviction cancels the unfinished copy and never
//! runs or waits for the exporter.

use std::ops::ControlFlow;

use anyhow::{Context, ensure};

use super::kv_chunks::KvCaptureChunks;
use super::*;
use crate::kv_integration::config::durable_spill::{
    DurableSpillPayload, DurableSpillReservation, PendingDurableSpill,
};

const KV_BYTES_PER_CAPTURE_STEP: u64 = 8 * 1024 * 1024;
const MAX_CAPTURE_BYTES: u64 = 1024 * 1024 * 1024;
// The recurrent snapshot is already in host memory. Its byte size is fixed
// by the model, and copying it occupies its own scheduler turn.
const MAX_RECURRENT_CAPTURE_BYTES: usize = 256 * 1024 * 1024;

pub(super) struct NativePrefixCapture {
    entry: RadixResidentEntry,
    full_desc: Option<RuntimeKvPageDesc>,
    capture: Option<AttentionCapture>,
    recurrent_bytes: usize,
    recurrent: Option<Vec<u8>>,
    extension: Option<NativeSpillExtension>,
    sender: DurableSpillSender,
    reservation: DurableSpillReservation,
    claim: NativeOffloadClaim,
}

enum AttentionCapture {
    Chunks(Box<KvCaptureChunks>),
    Single {
        desc: RuntimeKvPageDesc,
        bytes: Option<Vec<u8>>,
    },
}

impl AttentionCapture {
    fn new(desc: RuntimeKvPageDesc) -> Option<Self> {
        if desc.payload_bytes <= KV_BYTES_PER_CAPTURE_STEP {
            return Some(Self::Single { desc, bytes: None });
        }
        Some(Self::Chunks(Box::new(KvCaptureChunks::try_new(
            desc,
            KV_BYTES_PER_CAPTURE_STEP,
        )?)))
    }

    fn step(&mut self, runtime: &mut RuntimeState, session: &str, sequence: i32) -> Result<bool> {
        match self {
            Self::Chunks(chunks) => {
                let Some(range) = chunks.next_range() else {
                    return Ok(false);
                };
                let bytes = chunks.range_bytes(&range)?;
                chunks.append(runtime.export_resident_kv_page(session, sequence, range, bytes)?)?;
            }
            Self::Single { desc, bytes } => {
                if bytes.is_some() {
                    return Ok(false);
                }
                let end = desc.token_start + desc.token_count;
                let page = runtime.export_resident_kv_page(
                    session,
                    sequence,
                    desc.token_start..end,
                    usize::try_from(desc.payload_bytes)?,
                )?;
                ensure!(
                    page.desc == *desc,
                    "native KV descriptor changed during capture"
                );
                page.desc.validate_payload(page.payload.len())?;
                *bytes = Some(page.payload);
            }
        }
        Ok(true)
    }
}

impl KvStageIntegration {
    pub(super) fn advance_prefix_capture(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        identity: &PrefillKvIdentity,
        state: &mut Option<NativePrefixCapture>,
    ) -> Result<ControlFlow<bool>> {
        let entry = self
            .radix
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .resident_exact(&identity.namespace, &identity.token_ids)
            .map(|entry| entry.value);
        let Some(entry) = entry else {
            return Ok(ControlFlow::Break(false));
        };
        let Some(capture) = state.as_mut() else {
            *state = self.prepare_prefix_capture(runtime, session, identity, entry)?;
            return Ok(if state.is_some() {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(false)
            });
        };
        if capture.entry.seq_id != entry.seq_id || capture.entry.page_id != entry.page_id {
            return Ok(ControlFlow::Break(false));
        }
        if let Some(attention) = capture.capture.as_mut()
            && attention.step(runtime, session, entry.seq_id)?
        {
            return Ok(ControlFlow::Continue(()));
        }
        if capture.recurrent_bytes != 0 && capture.recurrent.is_none() {
            capture.recurrent = Some(runtime.export_resident_recurrent_state(
                session,
                entry.seq_id,
                capture.recurrent_bytes,
            )?);
            return Ok(ControlFlow::Continue(()));
        }

        let capture = state.take().context("missing durable prefix capture")?;
        let recurrent = capture.recurrent.unwrap_or_default();
        let payload = match capture.capture {
            Some(AttentionCapture::Chunks(chunks)) => {
                DurableSpillPayload::KvChunks { chunks, recurrent }
            }
            Some(AttentionCapture::Single { bytes, .. }) => ExactStatePayload::kv_recurrent(
                bytes.context("native KV capture did not finish")?,
                recurrent,
            )
            .into(),
            None => ExactStatePayload::recurrent_only(recurrent).into(),
        };
        Ok(ControlFlow::Break(capture.sender.send_reserved(
            PendingDurableSpill {
                page_id: entry.page_id,
                payload,
                extra: ExactStateExtra {
                    kv_desc: capture.full_desc,
                },
                namespace: identity.namespace.clone(),
                token_ids: identity.token_ids.to_vec(),
                l3_cost: None,
                native_raw: true,
                extension: capture.extension,
            },
            capture.reservation,
            capture.claim,
        )))
    }

    fn prepare_prefix_capture(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        identity: &PrefillKvIdentity,
        entry: RadixResidentEntry,
    ) -> Result<Option<NativePrefixCapture>> {
        let sender = self
            .exact_state_record_worker
            .durable_sender
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let (Some(sender), Some(capabilities)) = (sender, self.loaded_memory_cache) else {
            return Ok(None);
        };
        if self.l3.is_none()
            || sender.has_native_checkpoint(&identity.namespace, &identity.token_ids)
        {
            return Ok(None);
        }
        let Some(claim) = NativeOffloadClaim::acquire(
            &self.inflight_records,
            &identity.namespace,
            &identity.token_ids,
        ) else {
            return Ok(None);
        };
        let sequence = entry.seq_id;
        let tokens = entry.token_count;
        let full_desc = capabilities
            .resident_attention
            .then(|| runtime.resident_kv_page_desc(session, sequence, 0..tokens))
            .transpose()?;
        let recurrent_bytes = if capabilities.resident_checkpoint {
            runtime.resident_recurrent_state_bytes(session, sequence)?
        } else {
            0
        };
        if recurrent_bytes > MAX_RECURRENT_CAPTURE_BYTES {
            return Ok(None);
        }
        let incremental = full_desc
            .as_ref()
            .and_then(|full| incremental_capture(&sender, identity, full, recurrent_bytes))
            .and_then(|extension| {
                let start = extension.reused_rows.get();
                let tail = runtime
                    .resident_kv_page_desc(session, sequence, start..tokens)
                    .ok()?;
                let geometry = config::kv_page_geometry(&tail, tail.payload_bytes)?;
                (tail.token_start == start
                    && tail.token_count == tokens - start
                    && geometry.blocks == extension.geometry.blocks
                    && geometry.window_rows == extension.geometry.window_rows)
                    .then_some((extension, tail))
            });
        let (extension, capture_desc) = match incremental {
            Some((extension, tail)) => (Some(extension), Some(tail)),
            None => (None, full_desc.clone()),
        };
        let kv_bytes = capture_desc.as_ref().map_or(0, |desc| desc.payload_bytes);
        let bytes = kv_bytes
            .checked_add(recurrent_bytes as u64)
            .context("native offload size overflow")?;
        if bytes == 0 || bytes > MAX_CAPTURE_BYTES {
            return Ok(None);
        }
        let capture = match capture_desc {
            Some(desc) => {
                let Some(attention) = AttentionCapture::new(desc) else {
                    return Ok(None);
                };
                Some(attention)
            }
            None => None,
        };
        // The spill worker may temporarily hold both assembled KV and its
        // source windows. Account for both under the queue's byte limit.
        let reserved = if matches!(capture, Some(AttentionCapture::Chunks(_))) {
            bytes + kv_bytes
        } else {
            bytes
        };
        let Some(reservation) = sender.try_reserve(reserved) else {
            return Ok(None);
        };
        Ok(Some(NativePrefixCapture {
            entry,
            full_desc,
            capture,
            recurrent_bytes,
            recurrent: None,
            extension,
            sender,
            reservation,
            claim,
        }))
    }
}
