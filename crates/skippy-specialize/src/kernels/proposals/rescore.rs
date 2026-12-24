//! Tokens to score on the target's head beside the draft's choice.
//!
//! They are the request's earlier tokens that the draft's head cannot name. After a verify
//! the committed output that it can name is scored as well.
use super::{HeadCoverage, HeadRole, LOOKBACK};
use crate::kernels::resident::layout::VOCAB;
use anyhow::{Result, ensure};
use std::collections::BTreeSet;

/// Most rows of a shortlist: the draft's choice, then prompt and output tokens.
pub(in crate::kernels) const MAX_ROWS: usize = 1 + 2 * LOOKBACK;

/// The prompt tokens that each role's proposals cannot name, latest first, in ID order.
pub(in crate::kernels) struct Rescorer {
    seed: Vec<u32>,
    recursive: Vec<u32>,
}

impl Rescorer {
    pub(in crate::kernels) fn new(prompt: &[u32], heads: &HeadCoverage) -> Self {
        let uncovered = |role| {
            let head = heads.of(role);
            let mut ids = BTreeSet::new();
            for &id in prompt.iter().rev().filter(|&&id| head.misses(id)) {
                ids.insert(id);
                if ids.len() == LOOKBACK {
                    break;
                }
            }
            ids.into_iter().collect()
        };
        Self {
            seed: uncovered(HeadRole::Seed),
            recursive: uncovered(HeadRole::Recursive),
        }
    }

    /// The tokens to score against `choice`, or `None` when there is no other.
    pub(in crate::kernels) fn shortlist(
        &self,
        choice: u32,
        committed: &[u32],
        heads: &HeadCoverage,
        role: HeadRole,
    ) -> Result<Option<Shortlist>> {
        let head = heads.of(role);
        ensure!(
            !head.misses(choice),
            "the draft's head cannot name its choice"
        );
        let recent = committed[committed.len().saturating_sub(LOOKBACK)..].iter();
        let mut ids = vec![choice];
        match role {
            HeadRole::Seed => {
                ids.extend(&self.seed);
                ids.extend(recent.filter(|&&id| id != choice));
            }
            HeadRole::Recursive => {
                ids.extend(&self.recursive);
                ids.extend(recent.filter(|&&id| head.misses(id)));
            }
        }
        ids[1..].sort_unstable();
        ids.dedup();
        ensure!(
            ids.len() <= MAX_ROWS && ids.iter().all(|&id| (id as usize) < VOCAB),
            "invalid shortlist tokens"
        );
        Ok((ids.len() > 1).then_some(Shortlist(ids)))
    }
}

/// The draft's choice, then at least one other token in ID order.
pub(in crate::kernels) struct Shortlist(Vec<u32>);

impl Shortlist {
    pub(in crate::kernels) fn ids(&self) -> &[u32] {
        &self.0
    }

    /// The token with the highest BF16 score. The draft's choice wins a tie, then the
    /// lowest ID.
    pub(in crate::kernels) fn best(&self, scores: &[u16]) -> Result<u32> {
        ensure!(
            scores.len() == self.0.len(),
            "invalid shortlist score extent"
        );
        let mut best = (self.0[0], f32::NEG_INFINITY);
        for (&id, &bits) in self.0.iter().zip(scores) {
            let score = f32::from_bits(u32::from(bits) << 16);
            ensure!(score.is_finite(), "non-finite shortlist score");
            if score > best.1 {
                best = (id, score);
            }
        }
        Ok(best.0)
    }
}

#[cfg(test)]
mod tests {
    use super::{super::Coverage, *};
    use HeadRole::{Recursive, Seed};

    fn heads(seed: &[u32], recursive: &[u32], vocabulary: usize) -> HeadCoverage {
        HeadCoverage {
            seed: Coverage::new(seed, vocabulary).unwrap(),
            recursive: Coverage::new(recursive, vocabulary).unwrap(),
        }
    }

    #[test]
    fn each_role_scores_its_own_missing_tokens_and_the_seed_all_committed_ones() {
        let heads = heads(&[3, 7, 9, 12], &[3, 7, 9], 32);
        let rescorer = Rescorer::new(&[1, 5, 3, 5, 9, 12], &heads);
        let committed = [9, 3, 7, 5, 3];
        for (role, expected) in [(Seed, vec![9, 1, 3, 5, 7]), (Recursive, vec![9, 1, 5, 12])] {
            let shortlist = rescorer
                .shortlist(9, &committed, &heads, role)
                .unwrap()
                .unwrap();
            assert_eq!(shortlist.ids(), expected);
        }
        assert!(rescorer.shortlist(12, &[], &heads, Seed).is_ok());
        assert!(rescorer.shortlist(12, &[], &heads, Recursive).is_err());
    }

    #[test]
    fn a_choice_without_alternatives_is_not_scored() {
        let heads = heads(&[2, 3], &[2, 3], 8);
        let rescorer = Rescorer::new(&[2, 3], &heads);
        for role in [Seed, Recursive] {
            assert!(
                rescorer
                    .shortlist(2, &[2, 2], &heads, role)
                    .unwrap()
                    .is_none()
            );
        }
    }

    #[test]
    fn ties_keep_the_choice_and_then_the_lowest_token() {
        let shortlist = Shortlist(vec![9, 2, 4, 5]);
        assert_eq!(shortlist.best(&[0, 0, 0, 0]).unwrap(), 9);
        assert_eq!(shortlist.best(&[0x8000, 0, 0, 0]).unwrap(), 9, "-0 is 0");
        assert_eq!(
            shortlist.best(&[0xbf80, 0x3f80, 0x3f80, 0]).unwrap(),
            2,
            "2 and 4 tie"
        );
        assert_eq!(shortlist.best(&[0, 0x3f80, 0, 0x4000]).unwrap(), 5);
        assert!(shortlist.best(&[0, 0, 0]).is_err());
        for bits in [0x7f80, 0xff80, 0x7fc0] {
            assert!(shortlist.best(&[0, bits, 0, 0]).is_err());
        }
    }

    #[test]
    fn a_shortlist_is_bounded_by_the_latest_prompt_and_output_tokens() {
        let active: Vec<u32> = std::iter::once(0).chain(2000..=3024).collect();
        let heads = heads(&active, &[0], 4096);
        let prompt: Vec<u32> = std::iter::repeat_n(17, 38_910).chain(1..=1025).collect();
        let committed: Vec<u32> = (2000..=3024).collect();
        let rescorer = Rescorer::new(&prompt, &heads);
        let expected: Vec<u32> = std::iter::once(0)
            .chain(2..=1025)
            .chain(2001..=3024)
            .collect();
        for role in [Seed, Recursive] {
            let shortlist = rescorer
                .shortlist(0, &committed, &heads, role)
                .unwrap()
                .unwrap();
            assert_eq!(shortlist.ids(), expected);
            assert_eq!(shortlist.ids().len(), MAX_ROWS);
        }
        for choice in [2001, 2500, 3024] {
            let shortlist = rescorer
                .shortlist(choice, &committed, &heads, Seed)
                .unwrap()
                .unwrap();
            let (first, rest) = shortlist.ids().split_first().unwrap();
            assert_eq!((*first, rest.len()), (choice, MAX_ROWS - 2));
            assert!(!rest.contains(&choice) && rest.is_sorted());
        }
    }
}
