//! The host's part in choosing a verify's proposals.
//!
//! The draft reads a proposal from a head over part of the vocabulary. The host replaces
//! its choice when the committed output already shows what follows, and otherwise scores it
//! against earlier tokens of the request on the target's own head.
pub(super) mod history;
pub(super) mod rescore;

use super::resident::draft::PROPOSAL_ROWS;
use anyhow::{Context, Result, ensure};

/// Tokens of the committed output, or distinct ones of the prompt, that the host looks at.
const LOOKBACK: usize = 1024;

/// What the draft makes a proposal from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum HeadRole {
    /// The target's hidden rows, after the prompt or a verify.
    Seed,
    /// The draft's own hidden row of the proposal before.
    Recursive,
}

impl HeadRole {
    /// The role of the proposal that follows `prefix`.
    pub(super) const fn after(prefix: &[u32]) -> Self {
        if prefix.is_empty() {
            Self::Seed
        } else {
            Self::Recursive
        }
    }

    /// Leading rows of the proposal head that this role reads.
    pub(super) const fn rows(self) -> usize {
        match self {
            Self::Seed => PROPOSAL_ROWS,
            Self::Recursive => 32 * 1024,
        }
    }
}

/// The vocabulary that each role's proposals can name.
pub(super) struct HeadCoverage {
    seed: Coverage,
    recursive: Coverage,
}

impl HeadCoverage {
    /// `ids` is the token of each proposal row.
    pub(super) fn new(ids: &[u32], vocabulary: usize) -> Result<Self> {
        ensure!(ids.len() == PROPOSAL_ROWS, "incomplete proposal token map");
        let of = |role: HeadRole| Coverage::new(&ids[..role.rows()], vocabulary);
        Ok(Self {
            seed: of(HeadRole::Seed)?,
            recursive: of(HeadRole::Recursive)?,
        })
    }

    pub(super) const fn of(&self, role: HeadRole) -> &Coverage {
        match role {
            HeadRole::Seed => &self.seed,
            HeadRole::Recursive => &self.recursive,
        }
    }
}

/// Whether a proposal can name each vocabulary token.
pub(super) struct Coverage(Vec<bool>);

impl Coverage {
    fn new(ids: &[u32], vocabulary: usize) -> Result<Self> {
        let mut covered = vec![false; vocabulary];
        for &id in ids {
            *covered
                .get_mut(id as usize)
                .context("proposal row names a token outside the vocabulary")? = true;
        }
        Ok(Self(covered))
    }

    /// Whether `token` is in the vocabulary but no proposal can name it.
    fn misses(&self, token: u32) -> bool {
        self.0.get(token as usize) == Some(&false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_first_proposal_after_a_verify_reads_the_whole_head() {
        assert_eq!(HeadRole::after(&[]), HeadRole::Seed);
        for prefix in [&[1][..], &[1, 2], &[1, 2, 3]] {
            assert_eq!(HeadRole::after(prefix), HeadRole::Recursive);
        }
        assert_eq!(HeadRole::Seed.rows(), 131_072);
        assert_eq!(HeadRole::Recursive.rows(), 32_768);
    }

    #[test]
    fn each_role_covers_the_tokens_of_its_own_rows() {
        let ids: Vec<u32> = (0..131_072).rev().collect();
        let heads = HeadCoverage::new(&ids, 131_073).unwrap();
        for role in [HeadRole::Seed, HeadRole::Recursive] {
            let head = heads.of(role);
            assert!(!head.misses(ids[32_767]));
            assert_eq!(head.misses(ids[32_768]), role == HeadRole::Recursive);
            assert!(head.misses(131_072));
            assert!(!head.misses(131_073), "outside the vocabulary");
        }
        assert!(HeadCoverage::new(&ids[1..], 131_073).is_err());
        assert!(HeadCoverage::new(&ids, 131_071).is_err());
    }
}
