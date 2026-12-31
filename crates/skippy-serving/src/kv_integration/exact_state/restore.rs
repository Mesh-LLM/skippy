//! Transaction boundaries and sampler-history completion for every exact tier.
use skippy_runtime::RuntimeKvPageDesc;
use skippy_scheduler::step_plan::RestorePolicy;

use super::super::ResidentPrefixRestore;
use super::staging::PreparedStagedRestore;
use super::*;

pub(crate) enum PrefixRestoreHit {
    Exact(ExactStateRestore),
    Resident(ResidentPrefixRestore),
}

impl PrefixRestoreHit {
    pub(crate) fn token_count(&self) -> usize {
        match self {
            Self::Exact(restored) => restored.token_count,
            Self::Resident(restored) => restored.token_count,
        }
    }
}

pub(crate) struct StagedFallbackRestore {
    pub(crate) hit: Option<PrefixRestoreHit>,
    pub(crate) recovered_exact_error: Option<anyhow::Error>,
    pub(crate) identities: Vec<PrefillKvIdentity>,
}

#[derive(Debug)]
pub(crate) enum StagedRestoreFallbackError {
    Exact(anyhow::Error),
    Resident {
        error: anyhow::Error,
        recovered_exact_error: Option<anyhow::Error>,
    },
}

impl StagedRestoreFallbackError {
    pub(crate) fn into_anyhow(self) -> anyhow::Error {
        match self {
            Self::Exact(error) | Self::Resident { error, .. } => error,
        }
    }
}

pub(super) trait StagedRestoreRuntime {
    fn restore_transaction<T>(
        &mut self,
        session_id: &str,
        restore: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T>;

    fn ensure_session_lane(&mut self, session_id: &str) -> Result<()>;

    fn canonical_session_position(&self, session_id: &str) -> Result<u64>;

    fn import_full_state_for_token_count(
        &mut self,
        session_id: &str,
        bytes: &[u8],
        token_count: u64,
    ) -> Result<()>;

    fn import_kv_page(
        &mut self,
        session_id: &str,
        desc: &RuntimeKvPageDesc,
        bytes: &[u8],
    ) -> Result<()>;

    fn import_cachegen_kv_page(
        &mut self,
        session_id: &str,
        desc: &RuntimeKvPageDesc,
        archive: &[u8],
    ) -> Result<()>;

    fn import_turboquant_kv_page(
        &mut self,
        session_id: &str,
        desc: &RuntimeKvPageDesc,
        archive: &[u8],
    ) -> Result<()>;

    fn import_recurrent_state_for_token_count(
        &mut self,
        session_id: &str,
        bytes: &[u8],
        token_count: u64,
    ) -> Result<()>;

    fn set_session_position(&mut self, session_id: &str, token_count: u64) -> Result<()>;

    fn restore_token_history(&mut self, session_id: &str, tokens: &[i32]) -> Result<()>;

    fn note_restore(
        &mut self,
        shape: CacheRestoreShape,
        staging: Option<Duration>,
        import: Duration,
    );

    fn rewarm_resident_prefix(
        &mut self,
        kv: &KvStageIntegration,
        session_id: &str,
        identity: &PrefillKvIdentity,
        tokens: &[i32],
    ) -> Result<()>;
}

pub(super) trait StagedFallbackRuntime {
    type ExactRuntime: StagedRestoreRuntime + ?Sized;

    fn as_exact_runtime(&mut self) -> &mut Self::ExactRuntime;

    fn restore_resident_prefix(
        &mut self,
        kv: &KvStageIntegration,
        session_id: &str,
        identities: &[PrefillKvIdentity],
        prefill_tokens: &[i32],
    ) -> Result<Option<ResidentPrefixRestore>>;
}

impl StagedRestoreRuntime for RuntimeState {
    fn restore_transaction<T>(
        &mut self,
        session_id: &str,
        restore: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        RuntimeState::restore_transaction(self, session_id, restore)
    }

    fn ensure_session_lane(&mut self, session_id: &str) -> Result<()> {
        RuntimeState::ensure_session_lane(self, session_id)
    }

    fn canonical_session_position(&self, session_id: &str) -> Result<u64> {
        RuntimeState::canonical_session_position(self, session_id)
    }

    fn import_full_state_for_token_count(
        &mut self,
        session_id: &str,
        bytes: &[u8],
        token_count: u64,
    ) -> Result<()> {
        RuntimeState::import_full_state_for_token_count(self, session_id, bytes, token_count)
    }

    fn import_kv_page(
        &mut self,
        session_id: &str,
        desc: &RuntimeKvPageDesc,
        bytes: &[u8],
    ) -> Result<()> {
        RuntimeState::import_kv_page(self, session_id, desc, bytes)
    }

    fn import_cachegen_kv_page(
        &mut self,
        session_id: &str,
        desc: &RuntimeKvPageDesc,
        archive: &[u8],
    ) -> Result<()> {
        RuntimeState::import_cachegen_kv_page(self, session_id, desc, archive)
    }

    fn import_turboquant_kv_page(
        &mut self,
        session_id: &str,
        desc: &RuntimeKvPageDesc,
        archive: &[u8],
    ) -> Result<()> {
        RuntimeState::import_turboquant_kv_page(self, session_id, desc, archive)
    }

    fn import_recurrent_state_for_token_count(
        &mut self,
        session_id: &str,
        bytes: &[u8],
        token_count: u64,
    ) -> Result<()> {
        RuntimeState::import_recurrent_state_for_token_count(self, session_id, bytes, token_count)
    }

    fn set_session_position(&mut self, session_id: &str, token_count: u64) -> Result<()> {
        RuntimeState::set_session_position(self, session_id, token_count)
    }

    fn restore_token_history(&mut self, session_id: &str, tokens: &[i32]) -> Result<()> {
        RuntimeState::restore_token_history(self, session_id, tokens)
    }

    fn note_restore(
        &mut self,
        shape: CacheRestoreShape,
        staging: Option<Duration>,
        import: Duration,
    ) {
        RuntimeState::note_restore(self, shape, staging, import);
    }

    fn rewarm_resident_prefix(
        &mut self,
        kv: &KvStageIntegration,
        session_id: &str,
        identity: &PrefillKvIdentity,
        tokens: &[i32],
    ) -> Result<()> {
        kv.rewarm_resident_prefix(self, session_id, identity, tokens)
    }
}

impl StagedFallbackRuntime for crate::frontend::iteration_scheduler::GlobalRuntimeMutation<'_> {
    type ExactRuntime = RuntimeState;

    fn as_exact_runtime(&mut self) -> &mut RuntimeState {
        self
    }

    fn restore_resident_prefix(
        &mut self,
        kv: &KvStageIntegration,
        session_id: &str,
        identities: &[PrefillKvIdentity],
        prefill_tokens: &[i32],
    ) -> Result<Option<ResidentPrefixRestore>> {
        kv.restore_resident_prefix(self, session_id, identities, prefill_tokens)
    }
}

impl KvStageIntegration {
    /// Synchronously stage and restore an exact prefix for tests and internal
    /// callers. Scheduled frontends call [`Self::stage_exact_state_restore`]
    /// off the runtime lock and [`Self::restore_staged_exact_or_fallback`] on it.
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
        let prepared =
            self.stage_exact_state_restore(identities, false, RestorePolicy::SplitBoundary);
        self.restore_staged_exact_state(runtime, session_id, prepared, cold_prefill_cost)
    }

    /// Move-only restore consuming a pre-staged preparation: rechecks live RAM
    /// under `RestorePricingPhase::PreImport`, imports staged bytes without any
    /// disk or L2 I/O under the runtime lock, and falls through ordered RAM
    /// fallbacks across all identities after a verified clean rollback.
    pub(crate) fn restore_staged_exact_state(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        prepared: PreparedStagedRestore,
        cold_prefill_cost: Option<f64>,
    ) -> Result<Option<ExactStateRestore>> {
        self.restore_staged_exact_state_with(runtime, session_id, prepared, cold_prefill_cost)
    }

    /// Consume a staged restore preparation and, on miss or verified clean
    /// rollback (`canonical_session_position == Ok(0)`), fall back to
    /// `restore_resident_prefix` or cold prefill instead of hard-failing the
    /// request.
    pub(crate) fn restore_staged_exact_or_fallback(
        &self,
        runtime: &mut crate::frontend::iteration_scheduler::GlobalRuntimeMutation<'_>,
        session_id: &str,
        prepared: PreparedStagedRestore,
        prefill_tokens: &[i32],
        cold_prefill_cost: Option<f64>,
    ) -> std::result::Result<StagedFallbackRestore, StagedRestoreFallbackError> {
        self.restore_staged_exact_or_fallback_with(
            runtime,
            session_id,
            prepared,
            prefill_tokens,
            cold_prefill_cost,
        )
    }

    pub(super) fn restore_staged_exact_or_fallback_with<R: StagedFallbackRuntime + ?Sized>(
        &self,
        runtime: &mut R,
        session_id: &str,
        prepared: PreparedStagedRestore,
        prefill_tokens: &[i32],
        cold_prefill_cost: Option<f64>,
    ) -> std::result::Result<StagedFallbackRestore, StagedRestoreFallbackError> {
        let identities = prepared.identities().to_vec();
        let recovered_exact_error = match self.restore_staged_exact_state_with(
            runtime.as_exact_runtime(),
            session_id,
            prepared,
            cold_prefill_cost,
        ) {
            Ok(Some(restored)) => {
                return Ok(StagedFallbackRestore {
                    hit: Some(PrefixRestoreHit::Exact(restored)),
                    recovered_exact_error: None,
                    identities,
                });
            }
            Ok(None) => None,
            Err(error)
                if matches!(
                    runtime
                        .as_exact_runtime()
                        .canonical_session_position(session_id),
                    Ok(0)
                ) =>
            {
                Some(error)
            }
            Err(error) => return Err(StagedRestoreFallbackError::Exact(error)),
        };
        if self.records_resident_prefixes() {
            match runtime.restore_resident_prefix(self, session_id, &identities, prefill_tokens) {
                Ok(Some(restored)) => {
                    return Ok(StagedFallbackRestore {
                        hit: Some(PrefixRestoreHit::Resident(restored)),
                        recovered_exact_error,
                        identities,
                    });
                }
                Ok(None) => {}
                Err(error) => {
                    return Err(StagedRestoreFallbackError::Resident {
                        error,
                        recovered_exact_error,
                    });
                }
            }
        }
        Ok(StagedFallbackRestore {
            hit: None,
            recovered_exact_error,
            identities,
        })
    }
}

pub(super) fn finish_restore<R: StagedRestoreRuntime + ?Sized>(
    runtime: &mut R,
    session_id: &str,
    identity: &PrefillKvIdentity,
    restored: ExactStateRestore,
) -> Result<ExactStateRestore> {
    // A longest-prefix lookup may restore fewer tokens than the candidate.
    // Keep this inside the restore transaction: a history failure must retire
    // the imported state rather than allow a partially restored cache hit.
    let tokens = identity
        .token_ids
        .get(..restored.token_count)
        .context("restored state extends beyond its prefix token identity")?;
    runtime.restore_token_history(session_id, tokens)?;
    Ok(restored)
}
