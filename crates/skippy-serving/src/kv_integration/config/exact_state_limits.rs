//! Exact-state snapshot retention limits, including indivisible payloads.
use skippy_cache::SupersededBy;
use skippy_protocol::{StageExactRetention, StageExactSuperseded, StageExactWorkingSet};

use super::super::{ExactStateByteLimits, ExactStateRetention};

impl ExactStateRetention {
    /// Resolves the configured policy for a stage with `lane_count` lanes
    /// whose catalog holds at most `max_entries` entries.
    pub(super) fn for_stage(
        configured: StageExactRetention,
        lane_count: u32,
        max_entries: usize,
    ) -> Self {
        Self {
            working_set_entries: exact_state_working_set(
                configured.working_set,
                lane_count,
                max_entries,
            ),
            soft_reclaim: configured.reclaim,
            superseded_by: match configured.superseded {
                StageExactSuperseded::AnyExtension => SupersededBy::AnyExtension,
                StageExactSuperseded::SingleBranch => SupersededBy::SingleBranch,
            },
        }
    }
}

/// The configured count, or one conversation per lane and at least the
/// built-in count; never past the entry limit.
fn exact_state_working_set(
    configured: StageExactWorkingSet,
    lane_count: u32,
    max_entries: usize,
) -> usize {
    let entries = match configured {
        StageExactWorkingSet::Entries(entries) => entries.get(),
        StageExactWorkingSet::PerLane => {
            StageExactWorkingSet::DEFAULT_ENTRIES.get().max(lane_count)
        }
    };
    usize::try_from(entries)
        .unwrap_or(usize::MAX)
        .min(max_entries)
}

// That retention floor is not allowed to grow without bound. Once the catalog
// crosses this multiple of the soft cap it evicts again, down to the single
// entry that keeps exact prefix reuse alive for the stage. That indivisible
// entry may itself exceed the limit.
const EXACT_STATE_HARD_CAP_MULTIPLE: u64 = 8;

/// Resolves the exact-state byte budget from the stage cache cap.
///
/// `configured_max_bytes` is the attention-derived stage budget, which is used
/// as the soft cap. The hard limit defaults to a multiple of it so the working
/// set stays bounded without inheriting an estimate that structurally
/// undercounts exact-state payloads. One indivisible snapshot may remain above
/// that limit. `configured_exact_max_bytes` wins over the legacy environment
/// override when provided; zero means unbounded on either surface.
pub(super) fn exact_state_byte_limits(
    configured_max_bytes: u64,
    configured_exact_max_bytes: Option<u64>,
    override_max_bytes: Option<&str>,
    retention: ExactStateRetention,
) -> ExactStateByteLimits {
    let explicit = configured_exact_max_bytes
        .or_else(|| override_max_bytes.and_then(|value| value.trim().parse::<u64>().ok()));
    ExactStateByteLimits {
        soft_bytes: configured_max_bytes,
        hard_bytes: explicit
            .unwrap_or_else(|| configured_max_bytes.saturating_mul(EXACT_STATE_HARD_CAP_MULTIPLE)),
        hard_is_explicit: explicit.is_some(),
        retention,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy_protocol::StageExactReclaim;
    use std::num::NonZeroU32;

    /// The policy of a four-lane stage that configures none of it.
    fn built_in() -> ExactStateRetention {
        ExactStateRetention::for_stage(StageExactRetention::default(), 4, 512)
    }
    fn limits(soft_bytes: u64, hard_bytes: u64) -> ExactStateByteLimits {
        ExactStateByteLimits {
            soft_bytes,
            hard_bytes,
            hard_is_explicit: false,
            retention: built_in(),
        }
    }
    fn explicit(soft_bytes: u64, hard_bytes: u64) -> ExactStateByteLimits {
        ExactStateByteLimits {
            hard_is_explicit: true,
            ..limits(soft_bytes, hard_bytes)
        }
    }
    /// The limits for a stage that configures no retention policy.
    fn resolve(
        configured_max_bytes: u64,
        configured_exact_max_bytes: Option<u64>,
        override_max_bytes: Option<&str>,
    ) -> ExactStateByteLimits {
        exact_state_byte_limits(
            configured_max_bytes,
            configured_exact_max_bytes,
            override_max_bytes,
            built_in(),
        )
    }

    #[test]
    fn an_unconfigured_policy_is_the_built_in_one_whatever_the_lane_count() {
        for lane_count in [1, 4, 16] {
            assert_eq!(
                ExactStateRetention::for_stage(StageExactRetention::default(), lane_count, 512),
                ExactStateRetention {
                    working_set_entries: 4,
                    soft_reclaim: StageExactReclaim::Recency,
                    superseded_by: SupersededBy::AnyExtension,
                }
            );
        }
    }

    #[test]
    fn a_per_lane_working_set_holds_one_conversation_per_lane_within_the_entry_limit() {
        let per_lane = StageExactWorkingSet::PerLane;
        assert_eq!(exact_state_working_set(per_lane, 1, 64), 4);
        assert_eq!(exact_state_working_set(per_lane, 16, 64), 16);
        assert_eq!(exact_state_working_set(per_lane, 16, 8), 8);
        assert_eq!(exact_state_working_set(per_lane, 1, 2), 2);
    }

    #[test]
    fn a_counted_working_set_ignores_the_lane_count_but_not_the_entry_limit() {
        let six = StageExactWorkingSet::Entries(NonZeroU32::new(6).unwrap());
        assert_eq!(exact_state_working_set(six, 1, 64), 6);
        assert_eq!(exact_state_working_set(six, 16, 64), 6);
        assert_eq!(exact_state_working_set(six, 16, 4), 4);
    }

    #[test]
    fn the_configured_reclaim_and_superseded_rule_reach_the_resolved_policy() {
        let configured = StageExactRetention {
            working_set: StageExactWorkingSet::PerLane,
            reclaim: StageExactReclaim::Superseded,
            superseded: StageExactSuperseded::SingleBranch,
        };
        assert_eq!(
            ExactStateRetention::for_stage(configured, 8, 512),
            ExactStateRetention {
                working_set_entries: 8,
                soft_reclaim: StageExactReclaim::Superseded,
                superseded_by: SupersededBy::SingleBranch,
            }
        );
    }

    #[test]
    fn exact_state_byte_limits_scale_the_ceiling_off_the_stage_budget() {
        assert_eq!(
            resolve(1_024, None, None),
            limits(1_024, 1_024 * EXACT_STATE_HARD_CAP_MULTIPLE)
        );
        // An unset stage budget stays unbounded, as it was before.
        assert_eq!(resolve(0, None, None), limits(0, 0));
    }

    #[test]
    fn exact_state_byte_limits_honour_the_operator_override() {
        assert_eq!(resolve(1_024, None, Some(" 4096 ")), explicit(1_024, 4_096));
        assert_eq!(resolve(1_024, None, Some("0")), explicit(1_024, 0));
        // A malformed override must not silently disable the ceiling.
        assert_eq!(
            resolve(1_024, None, Some("not-a-number")),
            limits(1_024, 1_024 * EXACT_STATE_HARD_CAP_MULTIPLE)
        );
    }

    #[test]
    fn configured_limit_overrides_the_legacy_environment_including_unbounded() {
        assert_eq!(
            resolve(1024, Some(2048), Some("4096")),
            explicit(1024, 2048)
        );
        assert_eq!(resolve(1024, Some(0), Some("4096")), explicit(1024, 0));
    }
}
