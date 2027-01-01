use super::*;

impl StageOpenAiBackend {
    pub(in crate::frontend) fn try_restore_embedded_split_prefill(
        &self,
        request: &EmbeddedStageZeroGeneration<'_>,
        session_key: &str,
        downstream: &mut TcpStream,
        prefill_tokens: &[i32],
    ) -> InferenceResult<Option<ChainPrefixRestore>> {
        let Some(kv) = self.kv.as_ref() else {
            return Ok(None);
        };
        if prefill_tokens.is_empty() || !kv.should_lookup() {
            return Ok(None);
        }
        let base = self.local_kv_message_base(session_key, request.ids);
        let identities = kv.lookup_identities(request.config, &base, 0, prefill_tokens);
        let prefill_deadline = self.prefill_deadline(prefill_tokens.len()).overall();
        let staging_control = crate::frontend::iteration_scheduler::CacheRuntimeContext::new(
            request.ids.request_id_string(),
            prefill_deadline,
            request.cancellation,
        );
        staging_control.ensure_active()?;
        let prepared = kv.prepare_exact_state_restore_for_request(
            &identities,
            true,
            skippy_scheduler::step_plan::RestorePolicy::SplitBoundary,
            &staging_control,
        )?;
        staging_control.ensure_active()?;
        let mut restore_stats = StageReplyStats::default();
        let scheduler_kv = Arc::clone(kv);
        let scheduler_session_key = session_key.to_string();
        let scheduler_prefill_tokens: Arc<[i32]> = Arc::from(prefill_tokens);
        let cold_prefill_cost = self
            .generation_service_estimator
            .estimated_prefill_ms(prefill_tokens.len());
        let staged_tokens = prepared.staged_tokens();
        let scheduling = kv.scheduling_policy();
        let refresh_kv = Arc::clone(kv);
        let refresh_config = request.config.clone();
        let refresh_identities = identities;
        let outcome = self.iteration_scheduler.execute_cache_aware_runtime_timed(
            "embedded-split-prefix-restore",
            crate::frontend::iteration_scheduler::cache_runtime::CacheAwareRuntimeRequest {
                operation_id: request.ids.request_id_string(),
                deadline: prefill_deadline,
                cancellation: request.cancellation,
                prompt_tokens: Arc::clone(&scheduler_prefill_tokens),
                priority: request.ids.request_tier().priority(),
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
                let mut prepared = prepared
                    .ok_or_else(|| InferenceError::backend("missing prepared split restore"))?;
                scheduler_kv
                    .restore_prepared_exact_or_fallback(
                        runtime,
                        &scheduler_session_key,
                        &mut prepared,
                        &scheduler_prefill_tokens,
                        cold_prefill_cost,
                    )
                    .map(|outcome| {
                        (
                            outcome.hit.map(|hit| hit.token_count()),
                            outcome.recovered_exact_error,
                        )
                    })
                    .map_err(|error| openai_backend_error(error.into_anyhow()))
            },
        )?;
        let (local_restore, recovered_exact_error) = outcome.value;
        if let Some(error) = recovered_exact_error {
            restore_stats.kv_lookup_errors += 1;
            tracing::warn!(
                session_key,
                error = %error,
                "embedded split prefix restore recovered from exact-state import error via RAM fallback"
            );
        }
        let Some(local_restore) = local_restore else {
            return Ok(None);
        };
        if local_restore == 0 {
            return Ok(None);
        }
        if local_restore > prefill_tokens.len() {
            return Err(InferenceError::backend(
                "embedded split cache restored past requested prefix",
            ));
        }
        let restored_tokens = local_restore;
        restore_stats.kv_lookup_hits += 1;
        restore_stats.kv_imported_pages += 1;
        restore_stats.kv_imported_tokens += restored_tokens as i64;
        restore_stats.kv_hit_stage_mask |= openai_stage_mask(request.config.stage_index);
        let restore = embedded_prefix_cache_message(
            WireMessageKind::TryRestorePrefill,
            &prefill_tokens[..restored_tokens],
            request.ids.request_id,
            request.ids.session_id,
            request.ids.request_class(),
        )?;
        write_stage_message_conditioned(
            &mut *downstream,
            &restore,
            request.downstream_wire_condition,
        )
        .map_err(openai_io_error)?;
        let downstream_restore = recv_reply(&mut *downstream).map_err(openai_io_error)?;
        if downstream_restore.kind != WireReplyKind::Ack {
            return Err(InferenceError::backend(format!(
                "expected prefix try-restore ACK from downstream, got {:?}",
                downstream_restore.kind
            )));
        }
        restore_stats.merge(downstream_restore.stats);
        if !downstream_chain_restore_succeeded(&downstream_restore.stats) {
            self.drop_embedded_split_restore(request, session_key, downstream);
            return Ok(None);
        }
        let mut attrs = self.openai_attrs(request.ids);
        attrs.insert("skippy.kv.decision".to_string(), json!("chain_restore_hit"));
        attrs.insert(
            "skippy.kv.restored_tokens".to_string(),
            json!(restored_tokens),
        );
        attrs.insert(
            "skippy.kv.suffix_prefill_tokens".to_string(),
            json!(prefill_tokens.len().saturating_sub(restored_tokens)),
        );
        attrs.insert(
            "skippy.kv.lookup_hits".to_string(),
            json!(restore_stats.kv_lookup_hits),
        );
        attrs.insert(
            "skippy.kv.hit_stage_mask".to_string(),
            json!(restore_stats.kv_hit_stage_mask),
        );
        insert_chain_prefix_cache_savings_attrs(
            &mut attrs,
            chain_prefix_cache_savings(&restore_stats, restored_tokens, request.activation_width),
        );
        self.telemetry
            .emit("stage.openai_kv_lookup_decision", attrs);
        Ok(Some(ChainPrefixRestore {
            restored_tokens,
            stats: restore_stats,
        }))
    }
}

fn downstream_chain_restore_succeeded(stats: &StageReplyStats) -> bool {
    stats.kv_lookup_hits > 0 && stats.kv_lookup_misses == 0 && stats.kv_lookup_errors == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovered_local_exact_error_does_not_tear_down_clean_downstream_chain_hit() {
        let mut restore_stats = StageReplyStats {
            kv_lookup_errors: 1,
            kv_lookup_hits: 1,
            ..StageReplyStats::default()
        };
        let downstream = StageReplyStats {
            kv_lookup_hits: 1,
            kv_lookup_misses: 0,
            kv_lookup_errors: 0,
            ..StageReplyStats::default()
        };
        restore_stats.merge(downstream);
        assert!(downstream_chain_restore_succeeded(&downstream));
        assert_eq!(restore_stats.kv_lookup_errors, 1);
        assert_eq!(restore_stats.kv_lookup_hits, 2);

        for failing in [
            StageReplyStats {
                kv_lookup_hits: 0,
                ..StageReplyStats::default()
            },
            StageReplyStats {
                kv_lookup_hits: 1,
                kv_lookup_misses: 1,
                ..StageReplyStats::default()
            },
            StageReplyStats {
                kv_lookup_hits: 1,
                kv_lookup_errors: 1,
                ..StageReplyStats::default()
            },
        ] {
            assert!(!downstream_chain_restore_succeeded(&failing));
        }
    }
}
