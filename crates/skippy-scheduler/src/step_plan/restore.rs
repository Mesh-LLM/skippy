//! Pure multi-candidate prefix-restore planning and staging outcome contracts.
//!
//! Pre-stage probe pruning, pre-import stride rechecks, and post-rollback RAM
//! fallback ranking all share this module so callers across local, split,
//! binary, and causal frontends apply one decision model.

use std::cmp::Reverse;
use std::num::NonZeroUsize;

use super::cost::{CacheRestoreShape, StepCostModel};

/// Policy governing whether a durable checkpoint may replace a warm RAM prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestorePolicy {
    /// Local generation may replace a RAM hit with a durable checkpoint when
    /// the extension saves at least `stride_tokens` additional prefill tokens
    /// and beats prefill in the cost model.
    LocalExtend { stride_tokens: NonZeroUsize },
    /// Split/binary callers keep a warm radix hit and never replace it with disk I/O.
    SplitBoundary,
}

/// Linear outcome reported when a staged restore lease is consumed on the compute lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StagingOutcome {
    /// Device import and token-history restore both committed; safe to record
    /// import timing and run post-commit rewarm/benefit hooks.
    Commit,
    /// Deterministic payload corruption during native import; evict or quarantine
    /// the backing L2/L3 entry and wake any coalesced waiters.
    CorruptPayload,
    /// Transient runtime/lane failure or cancellation; release staging memory
    /// and fill claims without evicting healthy cache entries.
    TransientAbort,
}

/// Whether staging bytes still need to be read from L2/L3 or are already in host RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestorePricingPhase {
    /// Pre-stage admission: price full `staging + import` against saved prefill.
    PreStage,
    /// Pre-import recheck: staging is sunk; price only `import` against saved prefill.
    PreImport,
}

/// Metadata for a durable L2/L3 checkpoint already located for one lookup identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DurableCandidate {
    pub token_count: NonZeroUsize,
    pub shape: CacheRestoreShape,
}

/// Snapshot of live RAM (radix + native resident) and optional durable metadata
/// for one lookup identity (e.g. session-scoped or shared namespace).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestoreCandidateView {
    /// Caller's index into the identity slice, preserved in plans and fallbacks.
    pub index: usize,
    /// Total tokens in this identity's prompt lookup slice.
    pub prompt_tokens: usize,
    /// Longest exact-state radix match currently in host RAM for this identity.
    pub radix_tokens: usize,
    /// Longest native resident prefix currently on device for this identity.
    pub resident_tokens: usize,
    /// Optional durable checkpoint metadata if already probed.
    pub durable: Option<DurableCandidate>,
}

/// Minimum durable token count worth probing in L3 for one identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DurableProbePlan {
    pub index: usize,
    pub min_tokens: NonZeroUsize,
}

/// Primary restore action selected across all candidate identities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestoreChoice {
    /// Import a durable checkpoint for `index`, saving `saved_prefill` tokens over live RAM.
    Durable {
        index: usize,
        token_count: NonZeroUsize,
        saved_prefill: NonZeroUsize,
    },
    /// Reuse the live RAM (radix or resident) match for `index` without durable I/O.
    Ram {
        index: usize,
        token_count: NonZeroUsize,
    },
}

/// Ordered RAM fallback candidate available if a primary restore fails and rolls back cleanly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FallbackCandidate {
    pub index: usize,
    pub token_count: NonZeroUsize,
}

/// Result of multi-identity restore planning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestoreCandidatePlan {
    /// Highest-priority action (`None` when no RAM or admissible durable match exists).
    pub primary: Option<RestoreChoice>,
    /// Ordered RAM fallbacks (longest first, then identity index) excluding `primary`.
    pub fallbacks: Vec<FallbackCandidate>,
}

/// Compute which identities warrant an L3 prefix probe and the minimum token count
/// each probe must beat.
///
/// Unlike single-identity early breaks, [`RestorePolicy::LocalExtend`] evaluates
/// every identity so a short radix hit on a session namespace cannot hide a longer
/// durable checkpoint on a shared namespace.
#[must_use]
pub fn plan_durable_probes(
    candidates: &[RestoreCandidateView],
    policy: RestorePolicy,
) -> Vec<DurableProbePlan> {
    plan_durable_probes_with_min_tokens(candidates, policy, NonZeroUsize::MIN)
}

/// Same as [`plan_durable_probes`] while enforcing a caller-configured shared
/// prefix minimum (`min_shared_tokens`), preventing short L3 hits below the
/// checkpoint policy threshold from overriding RAM or bypassing affinity rules.
#[must_use]
pub fn plan_durable_probes_with_min_tokens(
    candidates: &[RestoreCandidateView],
    policy: RestorePolicy,
    min_shared_tokens: NonZeroUsize,
) -> Vec<DurableProbePlan> {
    if policy == RestorePolicy::SplitBoundary
        && candidates.iter().any(|candidate| {
            candidate.prompt_tokens > 0 && candidate.radix_tokens >= candidate.prompt_tokens
        })
    {
        return Vec::new();
    }
    let max_ram = candidates
        .iter()
        .map(|candidate| candidate.radix_tokens.max(candidate.resident_tokens))
        .max()
        .unwrap_or(0);

    let mut probes = Vec::new();
    for candidate in candidates {
        let min_tokens = match policy {
            RestorePolicy::SplitBoundary => max_ram.saturating_add(1).max(min_shared_tokens.get()),
            RestorePolicy::LocalExtend { stride_tokens } => {
                if max_ram > 0 {
                    max_ram
                        .saturating_add(stride_tokens.get())
                        .max(min_shared_tokens.get())
                } else {
                    min_shared_tokens.get()
                }
            }
        };
        if min_tokens <= candidate.prompt_tokens
            && let Some(min_tokens) = NonZeroUsize::new(min_tokens)
        {
            probes.push(DurableProbePlan {
                index: candidate.index,
                min_tokens,
            });
        }
    }
    probes
}

/// Rank durable and live-RAM candidates into one primary action plus ordered RAM fallbacks.
#[must_use]
pub fn plan_restore_candidates(
    candidates: &[RestoreCandidateView],
    policy: RestorePolicy,
    phase: RestorePricingPhase,
    deepest_context: usize,
    cost: &dyn StepCostModel,
) -> RestoreCandidatePlan {
    let mut ram_fallbacks: Vec<FallbackCandidate> = candidates
        .iter()
        .filter_map(|candidate| {
            let token_count =
                NonZeroUsize::new(candidate.radix_tokens.max(candidate.resident_tokens))?;
            Some(FallbackCandidate {
                index: candidate.index,
                token_count,
            })
        })
        .collect();
    ram_fallbacks.sort_by_key(|fallback| (Reverse(fallback.token_count.get()), fallback.index));

    let best_ram = ram_fallbacks
        .first()
        .map_or(0, |fallback| fallback.token_count.get());
    let has_full_radix_hit = candidates.iter().any(|candidate| {
        candidate.prompt_tokens > 0 && candidate.radix_tokens >= candidate.prompt_tokens
    });

    let best_durable = if policy == RestorePolicy::SplitBoundary && has_full_radix_hit {
        None
    } else {
        candidates
            .iter()
            .filter_map(|candidate| {
                let durable = candidate.durable?;
                let baseline = best_ram;
                let saved = durable.token_count.get().checked_sub(baseline)?;
                let saved_prefill = NonZeroUsize::new(saved)?;
                if let RestorePolicy::LocalExtend { stride_tokens } = policy
                    && baseline > 0
                    && saved_prefill.get() < stride_tokens.get()
                {
                    return None;
                }
                let beats_prefill = match phase {
                    RestorePricingPhase::PreStage => cost.restore_beats_prefill(
                        &durable.shape,
                        saved_prefill.get(),
                        deepest_context,
                    ),
                    RestorePricingPhase::PreImport => cost.import_beats_prefill(
                        &durable.shape,
                        saved_prefill.get(),
                        deepest_context,
                    ),
                };
                beats_prefill.then_some((durable.token_count, saved_prefill, candidate.index))
            })
            .max_by_key(|&(token_count, saved_prefill, index)| {
                (token_count.get(), saved_prefill.get(), Reverse(index))
            })
    };

    if let Some((token_count, saved_prefill, index)) = best_durable {
        return RestoreCandidatePlan {
            primary: Some(RestoreChoice::Durable {
                index,
                token_count,
                saved_prefill,
            }),
            fallbacks: ram_fallbacks,
        };
    }

    let primary = ram_fallbacks
        .first()
        .copied()
        .map(|best| RestoreChoice::Ram {
            index: best.index,
            token_count: best.token_count,
        });
    if primary.is_some() {
        ram_fallbacks.remove(0);
    }
    RestoreCandidatePlan {
        primary,
        fallbacks: ram_fallbacks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::step_plan::cost::{CacheIoCostTerms, FixedStepCost, StepCostTerms, Ubatch};

    fn nz(value: usize) -> NonZeroUsize {
        NonZeroUsize::new(value).unwrap()
    }

    fn cheap_shape(mib: u64) -> CacheRestoreShape {
        CacheRestoreShape::uniform(mib * 1_048_576, 0)
    }

    #[test]
    fn local_extend_probes_later_identities_past_short_radix_hit_while_split_stops() {
        let candidates = [
            RestoreCandidateView {
                index: 0,
                prompt_tokens: 256,
                radix_tokens: 128,
                resident_tokens: 0,
                durable: None,
            },
            RestoreCandidateView {
                index: 1,
                prompt_tokens: 2_048,
                radix_tokens: 0,
                resident_tokens: 0,
                durable: None,
            },
        ];

        let local = plan_durable_probes(
            &candidates,
            RestorePolicy::LocalExtend {
                stride_tokens: nz(128),
            },
        );
        assert_eq!(
            local,
            vec![
                DurableProbePlan {
                    index: 0,
                    min_tokens: nz(256),
                },
                DurableProbePlan {
                    index: 1,
                    min_tokens: nz(256),
                },
            ]
        );

        let split = plan_durable_probes(&candidates, RestorePolicy::SplitBoundary);
        assert_eq!(
            split,
            vec![
                DurableProbePlan {
                    index: 0,
                    min_tokens: nz(129),
                },
                DurableProbePlan {
                    index: 1,
                    min_tokens: nz(129),
                },
            ]
        );

        let full_radix = [RestoreCandidateView {
            radix_tokens: 256,
            ..candidates[0]
        }];
        assert!(plan_durable_probes(&full_radix, RestorePolicy::SplitBoundary).is_empty());

        let floored = plan_durable_probes_with_min_tokens(
            &[RestoreCandidateView {
                index: 0,
                prompt_tokens: 2_048,
                radix_tokens: 0,
                resident_tokens: 0,
                durable: None,
            }],
            RestorePolicy::LocalExtend {
                stride_tokens: nz(128),
            },
            nz(256),
        );
        assert_eq!(
            floored,
            vec![DurableProbePlan {
                index: 0,
                min_tokens: nz(256),
            }]
        );
    }

    #[test]
    fn multi_identity_planner_enforces_stride_and_preserves_cross_identity_fallbacks() {
        let cost = FixedStepCost::GB10_QWEN35_4B;
        let policy = RestorePolicy::LocalExtend {
            stride_tokens: nz(128),
        };
        // Candidate 0 has a longer durable checkpoint and no RAM hit; candidate 1 has a warm RAM hit.
        let candidates = [
            RestoreCandidateView {
                index: 0,
                prompt_tokens: 4_096,
                radix_tokens: 0,
                resident_tokens: 0,
                durable: Some(DurableCandidate {
                    token_count: nz(4_096),
                    shape: cheap_shape(8),
                }),
            },
            RestoreCandidateView {
                index: 1,
                prompt_tokens: 4_096,
                radix_tokens: 1_024,
                resident_tokens: 0,
                durable: None,
            },
        ];

        let plan = plan_restore_candidates(
            &candidates,
            policy,
            RestorePricingPhase::PreStage,
            4_096,
            &cost,
        );
        assert_eq!(
            plan.primary,
            Some(RestoreChoice::Durable {
                index: 0,
                token_count: nz(4_096),
                saved_prefill: nz(3_072),
            })
        );
        assert_eq!(
            plan.fallbacks,
            vec![FallbackCandidate {
                index: 1,
                token_count: nz(1_024),
            }]
        );

        // If RAM grows to within < stride_tokens of durable, pre-import recheck keeps RAM.
        let grown = [
            candidates[0],
            RestoreCandidateView {
                radix_tokens: 4_000,
                ..candidates[1]
            },
        ];
        let rechecked =
            plan_restore_candidates(&grown, policy, RestorePricingPhase::PreImport, 4_096, &cost);
        assert_eq!(
            rechecked.primary,
            Some(RestoreChoice::Ram {
                index: 1,
                token_count: nz(4_000),
            })
        );
        assert!(rechecked.fallbacks.is_empty());
    }

    #[test]
    fn pre_import_phase_ignores_sunk_staging_cost() {
        let slow_staging_fast_import =
            FixedStepCost::linear(StepCostTerms::GB10_QWEN35_4B, Ubatch::DEFAULT).with_cache_io(
                CacheIoCostTerms::with_restore_split(1.0, 0.25, 4.0, 0.1, 0.5).unwrap(),
            );
        let candidates = [RestoreCandidateView {
            index: 0,
            prompt_tokens: 1_024,
            radix_tokens: 0,
            resident_tokens: 0,
            durable: Some(DurableCandidate {
                token_count: nz(512),
                shape: cheap_shape(100),
            }),
        }];
        let policy = RestorePolicy::LocalExtend {
            stride_tokens: nz(128),
        };

        let pre_stage = plan_restore_candidates(
            &candidates,
            policy,
            RestorePricingPhase::PreStage,
            1_024,
            &slow_staging_fast_import,
        );
        assert_eq!(pre_stage.primary, None);

        let pre_import = plan_restore_candidates(
            &candidates,
            policy,
            RestorePricingPhase::PreImport,
            1_024,
            &slow_staging_fast_import,
        );
        assert_eq!(
            pre_import.primary,
            Some(RestoreChoice::Durable {
                index: 0,
                token_count: nz(512),
                saved_prefill: nz(512),
            })
        );
    }

    #[test]
    fn split_boundary_keeps_radix_hit_and_allows_durable_above_resident_when_radix_misses() {
        let cost = FixedStepCost::GB10_QWEN35_4B;
        let with_radix = [RestoreCandidateView {
            index: 0,
            prompt_tokens: 2_048,
            radix_tokens: 256,
            resident_tokens: 0,
            durable: Some(DurableCandidate {
                token_count: nz(2_048),
                shape: cheap_shape(4),
            }),
        }];
        // Full radix hit covering the entire prompt suppresses durable replacement.
        let full_radix = [RestoreCandidateView {
            radix_tokens: 2_048,
            ..with_radix[0]
        }];
        let kept = plan_restore_candidates(
            &full_radix,
            RestorePolicy::SplitBoundary,
            RestorePricingPhase::PreStage,
            2_048,
            &cost,
        );
        assert_eq!(
            kept.primary,
            Some(RestoreChoice::Ram {
                index: 0,
                token_count: nz(2_048),
            })
        );

        // Short partial radix hit (256 < 2048) allows a full 2048-token durable boundary hit.
        let extended_from_short_radix = plan_restore_candidates(
            &with_radix,
            RestorePolicy::SplitBoundary,
            RestorePricingPhase::PreStage,
            2_048,
            &cost,
        );
        assert_eq!(
            extended_from_short_radix.primary,
            Some(RestoreChoice::Durable {
                index: 0,
                token_count: nz(2_048),
                saved_prefill: nz(1_792),
            })
        );

        let resident_only = [RestoreCandidateView {
            index: 0,
            prompt_tokens: 2_048,
            radix_tokens: 0,
            resident_tokens: 256,
            durable: Some(DurableCandidate {
                token_count: nz(2_048),
                shape: cheap_shape(4),
            }),
        }];
        let extended = plan_restore_candidates(
            &resident_only,
            RestorePolicy::SplitBoundary,
            RestorePricingPhase::PreStage,
            2_048,
            &cost,
        );
        assert_eq!(
            extended.primary,
            Some(RestoreChoice::Durable {
                index: 0,
                token_count: nz(2_048),
                saved_prefill: nz(1_792),
            })
        );
        assert_eq!(
            extended.fallbacks,
            vec![FallbackCandidate {
                index: 0,
                token_count: nz(256),
            }]
        );

        let mixed_full_radix = [
            RestoreCandidateView {
                index: 0,
                prompt_tokens: 2_048,
                radix_tokens: 0,
                resident_tokens: 0,
                durable: None,
            },
            RestoreCandidateView {
                index: 1,
                prompt_tokens: 2_048,
                radix_tokens: 2_048,
                resident_tokens: 0,
                durable: None,
            },
        ];
        assert!(
            plan_durable_probes(&mixed_full_radix, RestorePolicy::SplitBoundary).is_empty(),
            "SplitBoundary must suppress durable probes once any candidate covers the full boundary in radix"
        );
    }
}
