//! Transaction boundaries and sampler-history completion for every exact tier.
use super::*;

/// Internal restore timings stay in durations until the public API or telemetry
/// boundary. The synchronous API exposes the original millisecond fields.
#[derive(Debug)]
pub(crate) struct ImportedExactState {
    pub(crate) page_id: String,
    pub(crate) token_count: usize,
    pub(crate) payload_kind: skippy_cache::ExactStatePayloadKind,
    pub(crate) logical_bytes: u64,
    pub(crate) entries: usize,
    pub(crate) reconstruct_ms: f64,
    pub(crate) reconstruct_bytes: u64,
    pub(crate) reconstruct_blocks: usize,
    pub(crate) lookup: Duration,
    pub(crate) kv_import: Duration,
    pub(crate) recurrent_import: Duration,
    pub(crate) source: &'static str,
    pub(crate) fill: Duration,
    pub(crate) rewarm_enqueued: bool,
}

impl From<ImportedExactState> for ExactStateRestore {
    fn from(hit: ImportedExactState) -> Self {
        Self {
            page_id: hit.page_id,
            token_count: hit.token_count,
            payload_kind: hit.payload_kind,
            logical_bytes: hit.logical_bytes,
            entries: hit.entries,
            reconstruct_ms: hit.reconstruct_ms,
            reconstruct_bytes: hit.reconstruct_bytes,
            reconstruct_blocks: hit.reconstruct_blocks,
            lookup_ms: hit.lookup.as_secs_f64() * 1_000.0,
            kv_import_ms: hit.kv_import.as_secs_f64() * 1_000.0,
            recurrent_import_ms: hit.recurrent_import.as_secs_f64() * 1_000.0,
            source: hit.source,
            fill_ms: hit.fill.as_secs_f64() * 1_000.0,
            rewarm_enqueued: hit.rewarm_enqueued,
        }
    }
}

pub(crate) enum PrefixRestoreHit {
    Exact(ImportedExactState),
    Resident(crate::kv_integration::ResidentPrefixRestore),
}

impl PrefixRestoreHit {
    pub(crate) fn token_count(&self) -> usize {
        match self {
            Self::Exact(hit) => hit.token_count,
            Self::Resident(hit) => hit.token_count,
        }
    }
}

pub(crate) struct PreparedFallbackRestore {
    pub(crate) hit: Option<PrefixRestoreHit>,
    pub(crate) recovered_exact_error: Option<anyhow::Error>,
}

pub(crate) enum PreparedRestoreFallbackError {
    Exact(anyhow::Error),
    Resident {
        error: anyhow::Error,
        recovered_exact_error: Option<anyhow::Error>,
    },
}

impl PreparedRestoreFallbackError {
    pub(crate) fn into_anyhow(self) -> anyhow::Error {
        match self {
            Self::Exact(error) => error,
            Self::Resident {
                error,
                recovered_exact_error: Some(exact_error),
            } => error.context(format!("exact restore also failed: {exact_error:#}")),
            Self::Resident {
                error,
                recovered_exact_error: None,
            } => error,
        }
    }
}

impl KvStageIntegration {
    /// Synchronously locate and restore an exact prefix. Scheduled callers use
    /// prepared metadata so this lookup does not hold the shared runtime lock.
    pub fn restore_exact_state(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        identities: &[PrefillKvIdentity],
    ) -> Result<Option<ExactStateRestore>> {
        self.restore_exact_state_with_cold_cost(runtime, session_id, identities, None)
    }

    /// Restore an exact prefix, using the estimated cold cost for L3 admission.
    pub fn restore_exact_state_with_cold_cost(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        identities: &[PrefillKvIdentity],
        cold_prefill_cost: Option<f64>,
    ) -> Result<Option<ExactStateRestore>> {
        let mut prepared = self.prepare_exact_state_restore(identities, false);
        self.restore_prepared_exact_state(runtime, session_id, &mut prepared, cold_prefill_cost)
            .map(|hit| hit.map(ExactStateRestore::from))
    }

    /// Recheck resident preference and import prepared bytes within
    /// the existing rollback transaction; never repeat a completed disk lookup.
    pub(crate) fn restore_prepared_exact_state(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        prepared: &mut PreparedExactStateRestore,
        cold_prefill_cost: Option<f64>,
    ) -> Result<Option<ImportedExactState>> {
        // Serialized exact-state imports load KV cells outside the receipt
        // recorder and cannot be opened for a receipt.
        if self.receipts_active || runtime.receipts().is_some() {
            prepared.ready = None;
            return Ok(None);
        }
        let mut retry = None;
        let result = runtime.restore_transaction(session_id, |runtime| {
            self.restore_exact_state_inner(
                runtime,
                session_id,
                prepared,
                cold_prefill_cost,
                &mut retry,
            )
        });
        let Err(error) = result else { return result };
        if retry.is_none() || !matches!(runtime.canonical_session_position(session_id), Ok(0)) {
            return Err(error);
        }
        // A failed import can leave partial state. Only a verified rollback
        // permits a new transaction and the staged bytes are already consumed.
        let hit = runtime.restore_transaction(session_id, |runtime| {
            self.restore_exact_state_inner(
                runtime,
                session_id,
                prepared,
                cold_prefill_cost,
                &mut retry,
            )
        })?;
        hit.map(Some).ok_or(error)
    }

    /// Consume a prepared exact-state restore and, on miss or verified clean
    /// rollback (`canonical_session_position == Ok(0)`), fall back to
    /// `restore_resident_prefix` or cold prefill while surfacing any recovered
    /// exact-state error for telemetry and error counters.
    pub(crate) fn restore_prepared_exact_or_fallback(
        &self,
        runtime: &mut crate::frontend::iteration_scheduler::GlobalRuntimeMutation<'_>,
        session_id: &str,
        prepared: &mut PreparedExactStateRestore,
        prefill_tokens: &[i32],
        cold_prefill_cost: Option<f64>,
    ) -> std::result::Result<PreparedFallbackRestore, PreparedRestoreFallbackError> {
        let recovered_exact_error = match self.restore_prepared_exact_state(
            runtime,
            session_id,
            prepared,
            cold_prefill_cost,
        ) {
            Ok(Some(restored)) => {
                return Ok(PreparedFallbackRestore {
                    hit: Some(PrefixRestoreHit::Exact(restored)),
                    recovered_exact_error: None,
                });
            }
            Ok(None) => None,
            Err(error) if matches!(runtime.canonical_session_position(session_id), Ok(0)) => {
                Some(error)
            }
            Err(error) => return Err(PreparedRestoreFallbackError::Exact(error)),
        };
        if self.records_resident_prefixes() {
            match self.restore_resident_prefix(
                runtime,
                session_id,
                prepared.identities(),
                prefill_tokens,
            ) {
                Ok(Some(restored)) => {
                    return Ok(PreparedFallbackRestore {
                        hit: Some(PrefixRestoreHit::Resident(restored)),
                        recovered_exact_error,
                    });
                }
                Ok(None) => {}
                Err(error) => {
                    return Err(PreparedRestoreFallbackError::Resident {
                        error,
                        recovered_exact_error,
                    });
                }
            }
        }
        Ok(PreparedFallbackRestore {
            hit: None,
            recovered_exact_error,
        })
    }
}

pub(super) fn finish_restore(
    runtime: &mut RuntimeState,
    session_id: &str,
    identity: &PrefillKvIdentity,
    restored: ImportedExactState,
) -> Result<Option<ImportedExactState>> {
    // A longest-prefix lookup may restore fewer tokens than the candidate.
    // Keep this inside the restore transaction: a history failure must retire
    // the imported state rather than allow a partially restored cache hit.
    let tokens = identity
        .token_ids
        .get(..restored.token_count)
        .context("restored state extends beyond its prefix token identity")?;
    runtime.restore_token_history(session_id, tokens)?;
    Ok(Some(restored))
}
