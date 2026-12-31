//! The outcome of a verify: which proposals the target accepted, and what it emitted.
use anyhow::{Result, ensure};
use std::num::NonZeroUsize;

/// Most proposals of one verify.
pub(in crate::kernels) const DEPTH: NonZeroUsize = NonZeroUsize::new(4).unwrap();

/// Proposals to make when `remaining` tokens are left. The verify emits one token more.
pub(in crate::kernels) fn proposal_count(remaining: usize) -> usize {
    DEPTH.get().min(remaining.saturating_sub(1))
}

pub(in crate::kernels) struct Round {
    /// Committed rows before the verify.
    pub(in crate::kernels) base_past: usize,
    /// The accepted proposals, then the target's own next token.
    pub(in crate::kernels) emitted: Vec<u32>,
    /// Whether the verify also ran rows of rejected proposals, which the state must drop.
    pub(in crate::kernels) rejected: bool,
}

impl Round {
    /// `verify` holds the target's token after the pending token and after each proposal.
    pub(in crate::kernels) fn new(
        base_past: usize,
        proposals: &[u32],
        verify: &[u32],
    ) -> Result<Self> {
        ensure!(
            verify.len() == proposals.len() + 1,
            "verify rows must cover the pending token and every proposal"
        );
        let accepted = proposals
            .iter()
            .zip(verify)
            .take_while(|(proposal, token)| proposal == token)
            .count();
        Ok(Self {
            base_past,
            emitted: verify[..=accepted].to_vec(),
            rejected: accepted < proposals.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proposals_stop_one_short_of_the_remaining_output() {
        assert_eq!([10, 5, 3, 2, 1, 0].map(proposal_count), [4, 4, 2, 1, 0, 0]);
    }

    #[test]
    fn rounds_emit_the_accepted_prefix_and_one_token_more() {
        for (verify, emitted, rejected) in [
            ([9, 6, 7, 8], &[9][..], true),
            ([5, 9, 7, 8], &[5, 9], true),
            ([5, 6, 9, 8], &[5, 6, 9], true),
            ([5, 6, 7, 9], &[5, 6, 7, 9], false),
        ] {
            let round = Round::new(10, &[5, 6, 7], &verify).unwrap();
            assert_eq!((round.base_past, round.rejected), (10, rejected));
            assert_eq!(round.emitted, emitted);
        }
        let last = Round::new(10, &[], &[3]).unwrap();
        assert_eq!((last.emitted, last.rejected), (vec![3], false));
        assert!(Round::new(10, &[5], &[5]).is_err());
    }
}
