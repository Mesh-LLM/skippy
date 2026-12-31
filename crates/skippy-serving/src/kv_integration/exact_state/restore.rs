//! Transaction boundaries and sampler-history completion for every exact tier.
use skippy_runtime::RuntimeKvPageDesc;

use super::staging::PreparedStagedRestore;
use super::*;

pub(super) trait StagedRestoreRuntime {
    fn restore_transaction<T>(
        &mut self,
        session_id: &str,
        restore: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T>;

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

    fn note_restore(&mut self, shape: CacheRestoreShape, staging: Duration, import: Duration);

    fn rewarm_resident_prefix(
        &mut self,
        kv: &KvStageIntegration,
        session_id: &str,
        identity: &PrefillKvIdentity,
        tokens: &[i32],
    ) -> Result<()>;
}

impl StagedRestoreRuntime for RuntimeState {
    fn restore_transaction<T>(
        &mut self,
        session_id: &str,
        restore: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        RuntimeState::restore_transaction(self, session_id, restore)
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

    fn note_restore(&mut self, shape: CacheRestoreShape, staging: Duration, import: Duration) {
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
        let prepared = self.prepare_exact_state_restore(identities, false);
        self.restore_prepared_exact_state(runtime, session_id, &prepared, cold_prefill_cost)
    }

    /// Recheck resident preference and import prepared durable metadata within
    /// the existing rollback transaction; never repeat a completed disk lookup.
    pub(crate) fn restore_prepared_exact_state(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        prepared: &PreparedExactStateRestore,
        cold_prefill_cost: Option<f64>,
    ) -> Result<Option<ExactStateRestore>> {
        runtime.restore_transaction(session_id, |runtime| {
            self.restore_exact_state_inner(runtime, session_id, prepared, cold_prefill_cost)
        })
    }

    /// Move-only restore consuming a pre-staged preparation: rechecks live RAM
    /// under `RestorePricingPhase::PreImport`, imports staged bytes without any
    /// disk or L2 I/O under the runtime lock, and falls through ordered RAM
    /// fallbacks across all identities after a verified clean rollback.
    #[allow(dead_code)] // Migrated across all 4 frontends in Card 2.5.
    pub(crate) fn restore_staged_exact_state(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        prepared: PreparedStagedRestore,
        cold_prefill_cost: Option<f64>,
    ) -> Result<Option<ExactStateRestore>> {
        self.restore_staged_exact_state_with(runtime, session_id, prepared, cold_prefill_cost)
    }
}

pub(super) fn finish_restore<R: StagedRestoreRuntime + ?Sized>(
    runtime: &mut R,
    session_id: &str,
    identity: &PrefillKvIdentity,
    restored: ExactStateRestore,
) -> Result<Option<ExactStateRestore>> {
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
