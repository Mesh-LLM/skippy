//! Compare token metadata before choosing a warm alias or loading durable bytes.
use super::*;
use crate::frontend::iteration_scheduler::{
    CacheRuntimeContext, cache_reply_channel, wait_for_cache_result,
};
use skippy_inference_api::InferenceResult;
use skippy_scheduler::step_plan::DeviceImportOffer;
use staging::{StagingDispatchError, StagingExecutor};

struct DurableProbe {
    index: usize,
    token_count: usize,
    minimum: u64,
}

pub(super) struct RestoreCandidate<'a> {
    pub(super) index: usize,
    /// Eligible native fallback for local extensions. Split restores keep their own boundary.
    resident_tokens: usize,
    pub(super) identity: &'a PrefillKvIdentity,
    pub(super) location: Option<&'a skippy_cache::L3Location>,
    /// The record's shape as the prepare phase read it, so the restore
    /// decision never reads the manifest under the runtime lock.
    pub(super) shape: Option<skippy_cache::L3RestoreShape>,
}

pub(super) struct DurableRestoreLookup<'a> {
    pub(super) saved_prefill: std::num::NonZeroUsize,
    pub(super) location: &'a skippy_cache::L3Location,
    pub(super) shape: Option<skippy_cache::L3RestoreShape>,
}

impl<'a> RestoreCandidate<'a> {
    /// Ties stay in memory. Only prefill beyond the radix hit can pay for a read,
    /// except `SplitExactBoundary` which requires covering the full requested boundary.
    #[must_use]
    pub(super) fn durable_extension(
        &self,
        radix_tokens: usize,
        policy: RestorePolicy,
    ) -> Option<DurableRestoreLookup<'a>> {
        let radix_tokens = radix_tokens.max(self.resident_tokens);
        let location = self.location?;
        let tokens = usize::try_from(location.token_count).ok()?;
        let saved_prefill = match policy {
            RestorePolicy::SplitExactBoundary => {
                let target = self.identity.token_ids.len();
                if tokens < target || radix_tokens >= target {
                    return None;
                }
                std::num::NonZeroUsize::new(tokens.checked_sub(radix_tokens)?)?
            }
            RestorePolicy::LocalExtend { stride_tokens } => {
                let saved_prefill = std::num::NonZeroUsize::new(tokens.checked_sub(radix_tokens)?)?;
                // A small extension still imports the whole checkpoint. Require a
                // full shared stride before pricing it, even during cost-model warmup.
                if radix_tokens != 0 && saved_prefill.get() < stride_tokens.get() {
                    return None;
                }
                saved_prefill
            }
            RestorePolicy::SplitBoundary => {
                std::num::NonZeroUsize::new(tokens.checked_sub(radix_tokens)?)?
            }
        };
        Some(DurableRestoreLookup {
            saved_prefill,
            location,
            shape: self.shape,
        })
    }
}

/// One request owns at most one staged payload. A miss never retries disk
/// work on the scheduler, even if the RAM entry disappears before import.
pub(crate) struct PreparedExactStateRestore {
    pub(super) ready: Option<staging::ReadyRestore>,
    pub(super) lookup_time: Duration,
    preparation_time: Duration,
    pub(super) policy: RestorePolicy,
    identities: Vec<PrefillKvIdentity>,
    locations: Vec<Option<skippy_cache::L3Location>>,
    shapes: Vec<Option<skippy_cache::L3RestoreShape>>,
}

impl PreparedExactStateRestore {
    #[must_use]
    pub(crate) fn staged_tokens(&self) -> Option<usize> {
        let location = self.locations[self.ready.as_ref()?.index].as_ref()?;
        usize::try_from(location.token_count).ok()
    }

    #[must_use]
    pub(crate) fn has_staged_import(&self) -> bool {
        self.ready.is_some()
    }

    #[must_use]
    pub(crate) fn import_offer(&self, order: u64) -> Option<DeviceImportOffer> {
        self.ready.as_ref().map(|ready| ready.import_offer(order))
    }

    pub(crate) fn preparation_time(&self) -> Duration {
        self.preparation_time
    }

    /// The exact identity order paired with these completed durable probes.
    pub(crate) fn identities(&self) -> &[PrefillKvIdentity] {
        &self.identities
    }
}

impl KvStageIntegration {
    pub(crate) fn local_restore_policy(&self) -> RestorePolicy {
        let stride = std::num::NonZeroUsize::new(
            usize::try_from(self.checkpoint_policy.stride_tokens)
                .unwrap_or(1)
                .max(1),
        )
        .expect("max(1) is non-zero");
        RestorePolicy::LocalExtend {
            stride_tokens: stride,
        }
    }

    #[cfg(test)]
    pub(crate) fn prepare_local_restore(
        &self,
        identities: &[PrefillKvIdentity],
    ) -> PreparedExactStateRestore {
        self.prepare_restore(identities, false, self.local_restore_policy())
    }

    /// Only potentially blocking work moves to a reader. The reader owns
    /// its permit and all staged resources even if the caller stops waiting.
    pub(crate) fn prepare_local_restore_for_request(
        self: &Arc<Self>,
        identities: &[PrefillKvIdentity],
        control: &CacheRuntimeContext,
    ) -> InferenceResult<PreparedExactStateRestore> {
        self.prepare_exact_state_restore_for_request(
            identities,
            false,
            self.local_restore_policy(),
            control,
        )
    }

    /// Stage durable checkpoint probes and payload reads for one request under
    /// `policy` on the bounded [`StagingExecutor`] reader pool.
    pub(crate) fn prepare_exact_state_restore_for_request(
        self: &Arc<Self>,
        identities: &[PrefillKvIdentity],
        shared_durable_fallback: bool,
        policy: RestorePolicy,
        control: &CacheRuntimeContext,
    ) -> InferenceResult<PreparedExactStateRestore> {
        self.prepare_exact_state_restore_on_executor(
            identities,
            shared_durable_fallback,
            policy,
            control,
            StagingExecutor::global(),
        )
    }

    pub(super) fn prepare_exact_state_restore_on_executor(
        self: &Arc<Self>,
        identities: &[PrefillKvIdentity],
        shared_durable_fallback: bool,
        policy: RestorePolicy,
        control: &CacheRuntimeContext,
        executor: &StagingExecutor,
    ) -> InferenceResult<PreparedExactStateRestore> {
        control.ensure_active()?;
        let started = Instant::now();
        let (mut prepared, probes) = self.plan_restore(identities, shared_durable_fallback, policy);
        if !probes.is_empty() {
            let kv = Arc::clone(self);
            let worker_control = control.clone();
            let worker_executor = executor.clone();
            let (sender, result) = cache_reply_channel();
            let reader = crate::telemetry::trace_context::propagate(move || {
                let result = kv.read_restore_on_executor(
                    prepared,
                    probes,
                    Some(&worker_control),
                    &worker_executor,
                );
                sender.send(result);
            });
            match executor.try_dispatch_reader(reader) {
                Ok(()) => {
                    let (mut read_prepared, pending_wait) =
                        wait_for_cache_result(result, control, "checkpoint reader stopped")?;
                    // Wait for a coalesced in-flight fill on the caller thread so waiting
                    // siblings hold zero `StagingExecutor` worker threads or transfer slots.
                    if let Some(pending_wait) = pending_wait
                        && let Some(location) = read_prepared.locations[pending_wait.index].as_ref()
                    {
                        let identity = &read_prepared.identities[pending_wait.index];
                        if let Some(mut staged) = self.wait_for_inflight_fill(
                            pending_wait.waiter,
                            identity,
                            location,
                            pending_wait.index,
                            pending_wait.started,
                            Some(control),
                        ) {
                            staged.lookup += read_prepared.lookup_time;
                            read_prepared.ready = Some(staged);
                        }
                    }
                    read_prepared.preparation_time = started.elapsed();
                    prepared = read_prepared;
                }
                Err(StagingDispatchError::Busy) => {
                    prepared = self
                        .plan_restore(identities, shared_durable_fallback, policy)
                        .0;
                }
                Err(StagingDispatchError::Spawn(error)) => {
                    tracing::warn!(%error, "checkpoint reader unavailable, using RAM fallback");
                    prepared = self
                        .plan_restore(identities, shared_durable_fallback, policy)
                        .0;
                }
            }
        }
        control.ensure_active()?;
        Ok(prepared)
    }

    pub(crate) fn prepare_exact_state_restore(
        &self,
        identities: &[PrefillKvIdentity],
        shared_durable_fallback: bool,
    ) -> PreparedExactStateRestore {
        self.prepare_restore(
            identities,
            shared_durable_fallback,
            RestorePolicy::SplitBoundary,
        )
    }

    fn prepare_restore(
        &self,
        identities: &[PrefillKvIdentity],
        shared_durable_fallback: bool,
        policy: RestorePolicy,
    ) -> PreparedExactStateRestore {
        let (prepared, probes) = self.plan_restore(identities, shared_durable_fallback, policy);
        self.read_restore_on_executor(prepared, probes, None, StagingExecutor::global())
            .expect("synchronous restore has no cancellation")
            .0
    }

    fn plan_restore(
        &self,
        identities: &[PrefillKvIdentity],
        shared_durable_fallback: bool,
        policy: RestorePolicy,
    ) -> (PreparedExactStateRestore, Vec<DurableProbe>) {
        let mut probes = Vec::new();
        let prepared = PreparedExactStateRestore {
            ready: None,
            lookup_time: Duration::ZERO,
            preparation_time: Duration::ZERO,
            policy,
            identities: identities.to_vec(),
            locations: vec![None; identities.len()],
            shapes: vec![None; identities.len()],
        };
        if self.receipts_active
            || self.l3.is_none()
            || !self.should_lookup()
            || self.exact_state_payload().is_none()
        {
            return (prepared, probes);
        }
        let resident = self.longest_resident(identities);
        let mut max_ram = resident;
        let mut max_radix = 0usize;
        let mut token_counts = Vec::with_capacity(identities.len());
        for identity in identities {
            let tokens = if shared_durable_fallback {
                self.durable_exact_lookup_token_ids(&identity.token_ids)
            } else {
                &identity.token_ids
            };
            let radix_tokens = self.radix_match(identity);
            max_radix = max_radix.max(radix_tokens);
            max_ram = max_ram.max(radix_tokens);
            token_counts.push(tokens.len());
        }
        let max_target_tokens = token_counts.iter().copied().max().unwrap_or(0);
        let has_full_radix_hit = max_target_tokens > 0 && max_radix >= max_target_tokens;
        if matches!(
            policy,
            RestorePolicy::SplitBoundary | RestorePolicy::SplitExactBoundary
        ) && has_full_radix_hit
        {
            return (prepared, probes);
        }
        for (index, token_count) in token_counts.into_iter().enumerate() {
            if token_count == 0 {
                continue;
            }
            if matches!(
                policy,
                RestorePolicy::SplitBoundary | RestorePolicy::SplitExactBoundary
            ) && max_radix >= token_count
            {
                continue;
            }
            let minimum = match policy {
                RestorePolicy::SplitExactBoundary => {
                    if max_ram >= token_count {
                        continue;
                    }
                    token_count as u64
                }
                RestorePolicy::SplitBoundary => (max_ram as u64).saturating_add(1),
                RestorePolicy::LocalExtend { stride_tokens } => {
                    if max_ram > 0 {
                        (max_ram as u64).saturating_add(stride_tokens.get() as u64)
                    } else {
                        1
                    }
                }
            };
            if minimum <= token_count as u64 {
                probes.push(DurableProbe {
                    index,
                    token_count,
                    minimum,
                });
            }
        }
        (prepared, probes)
    }

    fn read_restore_on_executor(
        &self,
        mut prepared: PreparedExactStateRestore,
        probes: Vec<DurableProbe>,
        control: Option<&CacheRuntimeContext>,
        executor: &StagingExecutor,
    ) -> InferenceResult<(
        PreparedExactStateRestore,
        Option<staging::PendingInflightWait>,
    )> {
        let Some(l3) = self.l3.as_ref() else {
            return Ok((prepared, None));
        };
        let started = Instant::now();
        for probe in probes {
            if let Some(control) = control {
                control.ensure_active()?;
            }
            let identity = &prepared.identities[probe.index];
            let location = l3
                .locate_longest_at_least(
                    &identity.namespace,
                    &identity.token_ids[..probe.token_count],
                    MAX_PREFIX_PROBES,
                    probe.minimum,
                )
                .ok()
                .flatten();
            super::super::tier_metrics::record_lookup(
                crate::telemetry::log_events::KvTier::L3,
                location.as_ref().map(|location| location.token_count),
            );
            if let Some(control) = control {
                control.ensure_active()?;
            }
            prepared.shapes[probe.index] = location
                .as_ref()
                .and_then(|location| l3.restore_shape(location).ok());
            prepared.locations[probe.index] = location;
        }
        prepared.lookup_time = started.elapsed();
        let mut pending_wait = None;
        if prepared.locations.iter().any(Option::is_some) {
            match self.stage_restore_on_executor(&prepared, control, executor) {
                staging::StageOutcome::Ready(ready) => prepared.ready = Some(*ready),
                staging::StageOutcome::WaitInFlight(wait) => pending_wait = Some(wait),
                staging::StageOutcome::None => {}
            }
            if let Some(control) = control {
                control.ensure_active()?;
            }
        }
        Ok((prepared, pending_wait))
    }

    #[must_use]
    pub(super) fn radix_match(&self, identity: &PrefillKvIdentity) -> usize {
        self.radix
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .peek_recurrent(&identity.namespace, &identity.token_ids)
            .map_or(0, |hit| hit.stored_tokens.len())
    }

    pub(super) fn longest_resident(&self, identities: &[PrefillKvIdentity]) -> usize {
        if !self.records_resident_prefixes() {
            return 0;
        }
        let radix = self
            .radix
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        identities
            .iter()
            .filter_map(|identity| {
                self.peek_native_prefix(&radix, &identity.namespace, &identity.token_ids)
            })
            .map(|hit| hit.matched_tokens)
            .filter(|&matched| self.meets_shared_prefix_min_tokens(matched))
            .max()
            .unwrap_or(0)
    }

    pub(super) fn ordered_restore_candidates<'a>(
        &self,
        prepared: &'a PreparedExactStateRestore,
    ) -> Vec<RestoreCandidate<'a>> {
        if !self.records_resident_prefixes() {
            return prepared
                .identities
                .iter()
                .zip(&prepared.locations)
                .zip(&prepared.shapes)
                .enumerate()
                .map(|(index, ((identity, location), shape))| RestoreCandidate {
                    index,
                    resident_tokens: 0,
                    identity,
                    location: location.as_ref(),
                    shape: *shape,
                })
                .collect();
        }
        let resident = self.longest_resident(&prepared.identities);
        let mut durable = prepared
            .identities
            .iter()
            .zip(&prepared.locations)
            .zip(&prepared.shapes)
            .enumerate()
            .filter_map(|(index, ((identity, location), shape))| {
                let location = location.as_ref()?;
                let meets_exact = prepared.policy != RestorePolicy::SplitExactBoundary
                    || location.token_count >= identity.token_ids.len() as u64;
                (location.token_count > resident as u64 && meets_exact).then_some((
                    location.token_count,
                    RestoreCandidate {
                        index,
                        resident_tokens: if matches!(
                            prepared.policy,
                            RestorePolicy::LocalExtend { .. }
                        ) {
                            resident
                        } else {
                            0
                        },
                        identity,
                        location: Some(location),
                        shape: *shape,
                    },
                ))
            })
            .collect::<Vec<_>>();
        // Never load a candidate shorter than the native fallback. Check again after staging
        // because another request may have warmed a longer prefix.
        durable.sort_by_key(|(count, _)| std::cmp::Reverse(*count));
        durable
            .into_iter()
            .map(|(_, candidate)| candidate)
            .collect()
    }
}

#[cfg(test)]
#[path = "resident_preference/tests.rs"]
pub(crate) mod tests;
