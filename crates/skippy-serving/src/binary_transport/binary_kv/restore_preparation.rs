//! Off-lock restore staging before binary work enters the runtime scheduler.
use std::time::{Duration, Instant};

use super::*;
use crate::frontend::iteration_scheduler::CacheRuntimeContext;
use crate::kv_integration::{PreparedExactStateRestore, ResidentActivationRestore};
use skippy_inference_api::CancellationToken;
use skippy_scheduler::step_plan::RestorePolicy;

pub(in crate::binary_transport) const BINARY_STAGE_TIMEOUT: Duration = Duration::from_secs(30);

pub(in crate::binary_transport) struct PreparedPrefixControl {
    pub(super) kv: Arc<KvStageIntegration>,
    pub(super) exact: Option<PreparedExactStateRestore>,
}

impl PreparedPrefixControl {
    pub(in crate::binary_transport) fn take_staged_for_scheduler(
        &mut self,
    ) -> Option<PreparedExactStateRestore> {
        let has_staged = self
            .exact
            .as_ref()
            .is_some_and(PreparedExactStateRestore::has_staged_import);
        has_staged.then(|| self.exact.take()).flatten()
    }

    pub(in crate::binary_transport) fn restore_staged_from_scheduler(
        &mut self,
        staged: Option<PreparedExactStateRestore>,
    ) {
        if let Some(staged) = staged {
            self.exact = Some(staged);
        }
    }
}

pub(in crate::binary_transport) struct PreparedBinaryPrefill {
    pub(super) kv: Arc<KvStageIntegration>,
    pub(super) identities: Vec<PrefillKvIdentity>,
    pub(super) activation: Option<ResidentActivationRestore>,
    pub(super) exact: Option<PreparedExactStateRestore>,
}

impl PreparedBinaryPrefill {
    pub(in crate::binary_transport) fn kv(&self) -> &Arc<KvStageIntegration> {
        &self.kv
    }

    pub(in crate::binary_transport) fn identities(&self) -> &[PrefillKvIdentity] {
        &self.identities
    }

    pub(in crate::binary_transport) fn take_staged_for_scheduler(
        &mut self,
    ) -> Option<PreparedExactStateRestore> {
        let has_staged = self
            .exact
            .as_ref()
            .is_some_and(PreparedExactStateRestore::has_staged_import);
        has_staged.then(|| self.exact.take()).flatten()
    }

    pub(in crate::binary_transport) fn restore_staged_from_scheduler(
        &mut self,
        staged: Option<PreparedExactStateRestore>,
    ) {
        if let Some(staged) = staged {
            self.exact = Some(staged);
        }
    }
}

pub(in crate::binary_transport) fn prepare_prefix_cache_control(
    config: &StageConfig,
    kv: Option<&Arc<KvStageIntegration>>,
    session_id: &str,
    message: &StageWireMessage,
    tokens: &[i32],
    deadline: Instant,
    cancellation: &CancellationToken,
) -> Result<Option<PreparedPrefixControl>> {
    let pos_start = u64::try_from(message.pos_start).context("negative wire pos_start")?;
    let Some(kv) = kv else {
        return Ok(None);
    };
    let restoring = matches!(
        message.kind,
        WireMessageKind::RestorePrefill
            | WireMessageKind::TryRestorePrefill
            | WireMessageKind::TryRestorePrefillDecode
    );
    let exact = if restoring
        && kv.should_lookup()
        && !tokens.is_empty()
        && (pos_start == 0 || message.kind == WireMessageKind::TryRestorePrefillDecode)
    {
        let base = binary_message_base(config, session_id, message);
        let identity = kv.prefill_identity(config, &base, 0, tokens);
        let control = CacheRuntimeContext::new(
            format!("binary-control-{session_id}"),
            deadline,
            Some(cancellation),
        );
        let prepared = kv
            .prepare_exact_state_restore_for_request(
                &[identity],
                false,
                RestorePolicy::SplitExactBoundary,
                &control,
            )
            .map_err(|error| anyhow::anyhow!(format!("{error:#}")))?;
        Some(prepared)
    } else {
        None
    };
    Ok(Some(PreparedPrefixControl {
        kv: Arc::clone(kv),
        exact,
    }))
}

#[allow(clippy::too_many_arguments)]
pub(in crate::binary_transport) fn prepare_binary_prefill(
    config: &StageConfig,
    kv: Option<&Arc<KvStageIntegration>>,
    session_id: &str,
    message: &StageWireMessage,
    tokens: &[i32],
    activation_width: i32,
    restores_prefixes_alone: bool,
    deadline: Instant,
    cancellation: &CancellationToken,
) -> Result<Option<PreparedBinaryPrefill>> {
    let start = u64::try_from(message.pos_start).context("negative wire pos_start")?;
    let Some(kv) = kv else {
        return Ok(None);
    };
    let can_lookup = restores_prefixes_alone
        && message.kind.is_prefill()
        && !message.kind.requires_predicted_reply()
        && kv.should_lookup()
        && !tokens.is_empty()
        && start == 0;
    let base = binary_message_base(config, session_id, message);
    let identities = if can_lookup {
        kv.lookup_identities(config, &base, start, tokens)
    } else {
        Vec::new()
    };
    let activation = (can_lookup && config.downstream.is_some())
        .then(|| kv.restore_resident_activation(config, &base, start, tokens, activation_width))
        .flatten();
    let (candidates, policy): (&[PrefillKvIdentity], RestorePolicy) = if !can_lookup {
        (&[], RestorePolicy::SplitBoundary)
    } else if config.downstream.is_some() {
        (
            activation
                .as_ref()
                .map(|hit| std::slice::from_ref(&hit.identity))
                .unwrap_or_default(),
            RestorePolicy::SplitExactBoundary,
        )
    } else {
        (&identities, RestorePolicy::SplitBoundary)
    };
    let exact = if candidates.is_empty() {
        None
    } else {
        let control = CacheRuntimeContext::new(
            format!("binary-prefill-{session_id}"),
            deadline,
            Some(cancellation),
        );
        let prepared = kv
            .prepare_exact_state_restore_for_request(candidates, false, policy, &control)
            .map_err(|error| anyhow::anyhow!(format!("{error:#}")))?;
        Some(prepared)
    };
    Ok(Some(PreparedBinaryPrefill {
        kv: Arc::clone(kv),
        identities,
        activation,
        exact,
    }))
}

/// Execute a prepared prefix-cache control lookup, routing through the
/// cache-aware step planner when staged host bytes need device import.
#[allow(clippy::too_many_arguments)]
pub(in crate::binary_transport) fn run_prefix_cache_control(
    label: &'static str,
    operation_prefix: &str,
    iteration_scheduler: &crate::frontend::iteration_scheduler::IterationScheduler,
    config: &StageConfig,
    kv: Option<&Arc<KvStageIntegration>>,
    telemetry: &Telemetry,
    cancellation: &CancellationToken,
    session_id: &str,
    message: &StageWireMessage,
    tokens: &[i32],
) -> Result<BinaryPrefixCacheControlResult> {
    let deadline = Instant::now() + BINARY_STAGE_TIMEOUT;
    let mut prepared = prepare_prefix_cache_control(
        config,
        kv,
        session_id,
        message,
        tokens,
        deadline,
        cancellation,
    )?;
    let staged = prepared
        .as_mut()
        .and_then(PreparedPrefixControl::take_staged_for_scheduler);
    let lookup_config = config.clone();
    let lookup_telemetry = telemetry.clone();
    let lookup_session_id = session_id.to_string();
    let lookup_message = message.clone();
    let lookup_tokens = tokens.to_vec();
    if let Some(staged) = staged {
        let prompt_tokens: Arc<[i32]> = Arc::from(tokens);
        let staged_tokens = staged.staged_tokens();
        let refresh_kv = Arc::clone(
            &prepared
                .as_ref()
                .expect("staged restore requires prepared prefix control")
                .kv,
        );
        let refresh_config = config.clone();
        let refresh_identities = staged.identities().to_vec();
        let scheduling = refresh_kv.scheduling_policy();
        let priority = crate::stage_request_class::stage_request_class(config, message.state)
            .tier()
            .priority();
        iteration_scheduler
            .execute_cache_aware_runtime_timed(
                label,
                crate::frontend::iteration_scheduler::cache_runtime::CacheAwareRuntimeRequest {
                    operation_id: format!("{operation_prefix}-{session_id}"),
                    deadline,
                    cancellation: Some(cancellation),
                    prompt_tokens,
                    priority,
                    scheduling,
                    refresh_affinity: Box::new(move || {
                        refresh_kv.peek_cache_affinity_with_staged(
                            &refresh_config,
                            &refresh_identities,
                            staged_tokens,
                        )
                    }),
                    prepared: Some(staged),
                },
                move |runtime, _control, staged| {
                    if let Some(prepared) = prepared.as_mut() {
                        prepared.restore_staged_from_scheduler(staged);
                    }
                    Ok(maybe_prefix_cache_control(
                        &lookup_config,
                        runtime,
                        prepared,
                        &lookup_telemetry,
                        &lookup_session_id,
                        &lookup_message,
                        &lookup_tokens,
                    ))
                },
            )
            .map(|outcome| outcome.value)
            .map_err(|error| anyhow::anyhow!(format!("{error:#}")))
    } else {
        iteration_scheduler
            .execute_global_mutation(label, move |runtime| {
                Ok(maybe_prefix_cache_control(
                    &lookup_config,
                    runtime,
                    prepared,
                    &lookup_telemetry,
                    &lookup_session_id,
                    &lookup_message,
                    &lookup_tokens,
                ))
            })
            .map_err(|error| anyhow::anyhow!(format!("{error:#}")))
    }
}
