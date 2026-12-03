//! One view of a resolved plan's proposers.
//!
//! Code that asks whether a plan proposes, stands it down or looks for the
//! drafter it attaches goes through here, so that it never lists the plan's
//! proposer fields by hand. [`SpeculativeDecodeConfig::proposers`] and
//! [`SpeculativeDecodeConfig::without_proposers`] name every field of the
//! plan: a new field does not compile until it is classified in both.

use std::path::Path;

use skippy_runtime::DrafterShape;

use super::{
    DFlashProposalConfig, NativeMtpProposalConfig, NgramProposalConfig, SpeculativeDecodeConfig,
};

/// One proposer of a resolved plan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlanProposer<'a> {
    /// A DFlash-family draft attached to the target model.
    DFlash(&'a DFlashProposalConfig),
    /// The target's own multi-token-prediction heads.
    NativeMtp(&'a NativeMtpProposalConfig),
    /// A history N-gram proposer.
    Ngram(&'a NgramProposalConfig),
}

/// A drafter that a plan attaches to its target model.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlannedDrafter<'a> {
    pub shape: DrafterShape,
    pub model_path: &'a Path,
    /// The plan's cap on draft tokens per window. `None` leaves it to the
    /// drafter.
    pub max_draft_tokens: Option<usize>,
}

impl<'a> PlanProposer<'a> {
    /// The most tokens it drafts per verify window. `None` when only the
    /// attached drafter knows.
    pub fn max_draft_tokens(&self) -> Option<usize> {
        match *self {
            Self::DFlash(dflash) => dflash.max_draft_tokens,
            Self::NativeMtp(native_mtp) => Some(native_mtp.max_draft_tokens),
            Self::Ngram(ngram) => Some(ngram.max_proposal_tokens),
        }
    }

    /// The drafter it attaches to the target model, when it is one.
    pub fn attached_drafter(&self) -> Option<PlannedDrafter<'a>> {
        match *self {
            Self::DFlash(dflash) => Some(PlannedDrafter {
                shape: DrafterShape::RowMirror,
                model_path: dflash.draft_model_path.as_path(),
                max_draft_tokens: dflash.max_draft_tokens,
            }),
            Self::NativeMtp(_) | Self::Ngram(_) => None,
        }
    }
}

impl SpeculativeDecodeConfig {
    /// The plan's proposers, in the order the generation paths prefer them.
    pub fn proposers(&self) -> impl Iterator<Item = PlanProposer<'_>> {
        let Self {
            dflash,
            native_mtp,
            ngram,
            // Not proposers: how proposals are composed, verified and gated.
            requested_strategy: _,
            effective_strategy: _,
            extension: _,
            verify_window: _,
            ngram_fallback_draft: _,
            draft_acceptance_threshold: _,
            draft_split_probability: _,
            draft_device: _,
            draft_threads: _,
            draft_cache_type_k: _,
            draft_cache_type_v: _,
            gate: _,
        } = self;
        [
            dflash.as_ref().map(PlanProposer::DFlash),
            native_mtp
                .enabled
                .then_some(PlanProposer::NativeMtp(native_mtp)),
            ngram.as_ref().map(PlanProposer::Ngram),
        ]
        .into_iter()
        .flatten()
    }

    /// Whether the plan itself proposes. A separate draft model is opened
    /// beside the plan and is not counted.
    pub fn proposes(&self) -> bool {
        self.proposers().next().is_some()
    }

    /// The drafter the plan attaches to its target model.
    pub fn attached_drafter(&self) -> Option<PlannedDrafter<'_>> {
        self.proposers()
            .find_map(|proposer| proposer.attached_drafter())
    }

    /// This plan with every proposer stood down, as a closed speculation gate
    /// or a request that records logprobs needs it.
    pub fn without_proposers(&self) -> Self {
        let Self {
            requested_strategy,
            effective_strategy,
            native_mtp,
            ngram: _,
            extension: _,
            verify_window,
            ngram_fallback_draft,
            draft_acceptance_threshold,
            draft_split_probability,
            draft_device,
            draft_threads,
            draft_cache_type_k,
            draft_cache_type_v,
            gate,
            dflash: _,
        } = self.clone();
        Self {
            requested_strategy,
            effective_strategy,
            native_mtp: NativeMtpProposalConfig {
                enabled: false,
                ..native_mtp
            },
            ngram: None,
            extension: None,
            verify_window,
            ngram_fallback_draft,
            draft_acceptance_threshold,
            draft_split_probability,
            draft_device,
            draft_threads,
            draft_cache_type_k,
            draft_cache_type_v,
            gate,
            dflash: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::frontend::speculation_gate::speculation_plan_is_active;
    use crate::frontend::speculative::{NgramExtensionConfig, NgramProposerKind};

    fn dflash(max_draft_tokens: Option<usize>) -> DFlashProposalConfig {
        DFlashProposalConfig {
            draft_model_path: PathBuf::from("/models/draft-dflash.gguf"),
            max_draft_tokens,
            target_layers: Vec::new(),
            context_window: None,
            feature_encoding: None,
        }
    }

    fn ngram() -> NgramProposalConfig {
        NgramProposalConfig {
            kind: NgramProposerKind::Suffix,
            min_ngram: 3,
            max_ngram: 8,
            max_proposal_tokens: 5,
        }
    }

    fn plan(with_dflash: bool, with_native_mtp: bool, with_ngram: bool) -> SpeculativeDecodeConfig {
        let defaults = SpeculativeDecodeConfig::default();
        SpeculativeDecodeConfig {
            dflash: with_dflash.then(|| dflash(Some(8))),
            native_mtp: NativeMtpProposalConfig {
                enabled: with_native_mtp,
                ..defaults.native_mtp.clone()
            },
            ngram: with_ngram.then(ngram),
            ..defaults
        }
    }

    /// Every proposer set, and every other field off its default. No plan
    /// that validates looks like this; it is here to show what survives.
    fn crowded_plan() -> SpeculativeDecodeConfig {
        SpeculativeDecodeConfig {
            requested_strategy: "auto".to_string(),
            effective_strategy: "mtp-ngram".to_string(),
            extension: Some(NgramExtensionConfig { max_tokens: 6 }),
            ngram_fallback_draft: true,
            draft_acceptance_threshold: 0.5,
            draft_split_probability: 0.25,
            draft_device: Some("gpu1".to_string()),
            draft_threads: Some(4),
            draft_cache_type_k: "q8_0".to_string(),
            draft_cache_type_v: "q8_0".to_string(),
            ..plan(true, true, true)
        }
    }

    #[test]
    fn proposers_come_in_the_order_generation_prefers_them() {
        let plan = plan(true, true, true);
        assert_eq!(
            plan.proposers().collect::<Vec<_>>(),
            vec![
                PlanProposer::DFlash(plan.dflash.as_ref().unwrap()),
                PlanProposer::NativeMtp(&plan.native_mtp),
                PlanProposer::Ngram(plan.ngram.as_ref().unwrap()),
            ]
        );
    }

    #[test]
    fn a_plan_proposes_exactly_when_it_has_a_proposer() {
        for with_dflash in [false, true] {
            for with_native_mtp in [false, true] {
                for with_ngram in [false, true] {
                    let plan = plan(with_dflash, with_native_mtp, with_ngram);
                    assert_eq!(
                        plan.proposes(),
                        with_dflash || with_native_mtp || with_ngram,
                        "dflash={with_dflash} native_mtp={with_native_mtp} ngram={with_ngram}"
                    );
                }
            }
        }
    }

    #[test]
    fn native_mtp_proposes_only_while_enabled() {
        assert_eq!(plan(false, false, false).proposers().count(), 0);
        assert_eq!(plan(false, true, false).proposers().count(), 1);
    }

    #[test]
    fn standing_down_clears_what_the_gate_and_logprobs_paths_clear() {
        let plan = crowded_plan();
        let mut by_hand = plan.clone();
        by_hand.ngram = None;
        by_hand.extension = None;
        by_hand.native_mtp.enabled = false;
        by_hand.dflash = None;

        let stood_down = plan.without_proposers();
        assert_eq!(stood_down, by_hand);
        assert!(!stood_down.proposes());
        assert!(!speculation_plan_is_active(&stood_down));
    }

    #[test]
    fn standing_down_a_plan_that_does_not_propose_changes_nothing() {
        let plan = plan(false, false, false);
        assert_eq!(plan.without_proposers(), plan);
    }

    #[test]
    fn only_a_dflash_draft_attaches_a_drafter_to_the_target() {
        let with_dflash = plan(true, true, true);
        assert_eq!(
            with_dflash.attached_drafter(),
            Some(PlannedDrafter {
                shape: DrafterShape::RowMirror,
                model_path: Path::new("/models/draft-dflash.gguf"),
                max_draft_tokens: Some(8),
            })
        );
        let without_dflash = plan(false, true, true);
        assert_eq!(without_dflash.attached_drafter(), None);
    }

    #[test]
    fn each_proposer_states_its_window_cap() {
        let capped = dflash(Some(8));
        let uncapped = dflash(None);
        let native_mtp = SpeculativeDecodeConfig::default().native_mtp;
        let ngram = ngram();
        assert_eq!(PlanProposer::DFlash(&capped).max_draft_tokens(), Some(8));
        assert_eq!(PlanProposer::DFlash(&uncapped).max_draft_tokens(), None);
        assert_eq!(
            PlanProposer::NativeMtp(&native_mtp).max_draft_tokens(),
            Some(native_mtp.max_draft_tokens)
        );
        assert_eq!(PlanProposer::Ngram(&ngram).max_draft_tokens(), Some(5));
    }
}
