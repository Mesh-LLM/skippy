//! Exact token-prefix reuse, using the existing model/topology cache identity.

use super::sequence::DecisionSequence;
use super::*;
use crate::binary_transport::write_stage_message_conditioned;
use crate::frontend::generation::InferenceBackendMode;
use crate::frontend::util::openai_io_error;
use crate::frontend::wire_messages::embedded_prefix_cache_message;
use skippy_protocol::binary::{WireMessageKind, WireReplyKind, recv_reply};

impl DecisionSequence<'_> {
    /// Restore the longest usable exact prefix for a local or split readout sequence.
    pub(super) fn restore_prefix(&mut self, tokens: &[i32]) -> InferenceResult<()> {
        let Some(kv) = self.backend.kv.as_ref().filter(|kv| kv.should_lookup()) else {
            return Ok(());
        };
        if tokens.is_empty() {
            return Ok(());
        }
        let base = self.backend.local_kv_message_base(&self.session, self.ids);
        let identities = kv.lookup_identities(&self.backend.config, &base, 0, tokens);
        let prefill_deadline = self.backend.prefill_deadline(tokens.len()).overall();
        let staging_control = crate::frontend::iteration_scheduler::CacheRuntimeContext::new(
            self.ids.request_id_string(),
            prefill_deadline,
            Some(self.cancellation),
        );
        staging_control.ensure_active()?;
        let prepared = kv.prepare_exact_state_restore_for_request(
            &identities,
            true,
            skippy_scheduler::step_plan::RestorePolicy::SplitBoundary,
            &staging_control,
        )?;
        staging_control.ensure_active()?;
        let cache = kv.clone();
        let session = self.session.clone();
        let token_ids: Arc<[i32]> = Arc::from(tokens);
        let cold_prefill_cost = self
            .backend
            .generation_service_estimator
            .estimated_prefill_ms(tokens.len());
        let staged_tokens = prepared.staged_tokens();
        let scheduling = kv.scheduling_policy();
        let refresh_kv = Arc::clone(kv);
        let refresh_config = self.backend.config.clone();
        let refresh_identities = identities;
        let outcome = self
            .backend
            .iteration_scheduler
            .execute_cache_aware_runtime_timed(
                "decision-prefix-restore",
                crate::frontend::iteration_scheduler::cache_runtime::CacheAwareRuntimeRequest {
                    operation_id: self.ids.request_id_string(),
                    deadline: prefill_deadline,
                    cancellation: Some(self.cancellation),
                    prompt_tokens: Arc::clone(&token_ids),
                    priority: self.ids.request_tier().priority(),
                    scheduling,
                    refresh_affinity: Box::new(move || {
                        refresh_kv.peek_cache_affinity_with_staged(
                            &refresh_config,
                            &refresh_identities,
                            staged_tokens,
                        )
                    }),
                    prepared: Some(prepared),
                },
                move |runtime, _control, prepared| {
                    let mut prepared = prepared.ok_or_else(|| {
                        InferenceError::backend("missing prepared decision restore")
                    })?;
                    cache
                        .restore_prepared_exact_or_fallback(
                            runtime,
                            &session,
                            &mut prepared,
                            &token_ids,
                            cold_prefill_cost,
                        )
                        .map(|outcome| {
                            (
                                outcome.hit.map_or(0, |hit| hit.token_count()),
                                outcome.recovered_exact_error,
                            )
                        })
                        .map_err(|error| openai_backend_error(error.into_anyhow()))
                },
            )?;
        let (restored, recovered_exact_error) = outcome.value;
        if let Some(error) = recovered_exact_error {
            tracing::warn!(
                session = %self.session,
                error = %error,
                "decision prefix restore recovered from exact-state import error via RAM fallback"
            );
        }
        if restored > tokens.len() {
            return Err(InferenceError::backend(
                "decision cache restored past requested prefix",
            ));
        }
        if restored > 0 && !self.restore_downstream(&tokens[..restored])? {
            let session = self.session.clone();
            self.backend.iteration_scheduler.execute_runtime(
                "decision-prefix-miss",
                move |runtime| {
                    runtime
                        .drop_session_timed(&session)
                        .map(|_| ())
                        .map_err(openai_backend_error)
                },
            )?;
            return Ok(());
        }
        self.position = restored;
        self.cached = restored;
        Ok(())
    }

    /// Restore matching downstream prefix state or fall back to recomputing the prompt.
    fn restore_downstream(&mut self, tokens: &[i32]) -> InferenceResult<bool> {
        let Some((_, lane)) = self.lane.as_mut() else {
            return Ok(true);
        };
        let InferenceBackendMode::EmbeddedStageZero {
            downstream_wire_condition,
            ..
        } = &self.backend.mode
        else {
            return Ok(false);
        };
        let message = embedded_prefix_cache_message(
            WireMessageKind::TryRestorePrefill,
            tokens,
            self.ids.request_id,
            self.ids.session_id,
            self.ids.request_class(),
        )?;
        write_stage_message_conditioned(&mut lane.stream, &message, *downstream_wire_condition)
            .map_err(openai_io_error)?;
        let reply = recv_reply(&mut lane.stream).map_err(openai_io_error)?;
        if reply.kind != WireReplyKind::Ack {
            return Err(InferenceError::backend(
                "expected decision prefix restore ACK",
            ));
        }
        let restored = reply.stats.kv_lookup_hits > 0
            && reply.stats.kv_lookup_misses == 0
            && reply.stats.kv_lookup_errors == 0;
        if !restored {
            // Reset every stage, including recurrent state that cannot safely
            // be truncated after a partial chain restore.
            let stop = crate::frontend::wire_messages::stop_message(
                self.ids.request_id,
                self.ids.session_id,
                self.ids.request_class(),
            );
            write_stage_message_conditioned(&mut lane.stream, &stop, *downstream_wire_condition)
                .map_err(openai_io_error)?;
            if recv_reply(&mut lane.stream).map_err(openai_io_error)?.kind != WireReplyKind::Ack {
                return Err(InferenceError::backend(
                    "expected partial decision restore cleanup ACK",
                ));
            }
        }
        Ok(restored)
    }
}
