//! Optional long proposals from this request’s response or prompt. All tokens still
//! pass through the normal target verification and rollback path.

use crate::frontend::linear_proposal::LinearProposalExecution;
use skippy_runtime::DFlashProposal;

const SUFFIX: usize = 24;
const LOOKBACK: usize = 8192;
const MAX_ROWS: usize = 64;
const MIN_ROWS: usize = 4;

/// A target batch includes its anchor, so it holds one fewer draft than rows.
#[derive(Clone, Copy)]
pub(super) struct HistoryWindow {
    rows: usize,
    prompt_rows: usize,
    previous_miss: bool,
    resume_at: usize,
}

impl HistoryWindow {
    pub(super) fn configured(batch_size: usize) -> Option<Self> {
        let rows = std::env::var("SKIPPY_DFLASH_HISTORY_ROWS")
            .ok()?
            .parse()
            .ok()?;
        let mut window = Self::bounded(rows, batch_size)?;
        window.prompt_rows = std::env::var("SKIPPY_DFLASH_PROMPT_ROWS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0)
            .min(window.rows);
        Some(window)
    }

    pub(super) fn bounded(requested: usize, batch_size: usize) -> Option<Self> {
        let rows = requested.min(batch_size).min(MAX_ROWS);
        (rows >= MIN_ROWS).then_some(Self {
            rows,
            prompt_rows: 0,
            previous_miss: false,
            resume_at: 0,
        })
    }

    /// Even a fully rejected proposal commits a target token. Start the
    /// pause after those commits, before counting subsequent output.
    pub(super) fn record_verification(
        &mut self,
        decoded_before: usize,
        execution: &LinearProposalExecution,
    ) {
        self.record_outcome(
            execution.decision.accepted_proposal_tokens,
            decoded_before.saturating_add(execution.committed_tokens.len()),
        );
    }

    fn record_outcome(&mut self, accepted: usize, decoded: usize) {
        if accepted == 0 && self.previous_miss {
            self.resume_at = decoded.saturating_add(8);
            self.previous_miss = false;
        } else {
            self.previous_miss = accepted == 0;
        }
    }

    pub(super) fn lookup(
        &self,
        prompt: &[i32],
        generated: &[i32],
        decoded: usize,
        remaining: usize,
    ) -> Option<DFlashProposal> {
        if decoded < self.resume_at {
            return None;
        }
        self.propose(generated, remaining)
            .or_else(|| self.propose_prompt(prompt, generated, remaining))
    }

    /// A prompt match can be shorter than a response cycle: the continuation
    /// is already in the input. Never cycle through the end of a prompt.
    fn propose_prompt(
        &self,
        prompt: &[i32],
        generated: &[i32],
        remaining: usize,
    ) -> Option<DFlashProposal> {
        const MATCH: usize = 10;
        const MAX_LOOKBACK: usize = 65536;
        let rows = self.prompt_rows.min(remaining);
        if rows < MIN_ROWS || generated.len() < MATCH || prompt.len() <= MATCH {
            return None;
        }
        let suffix = &generated[generated.len() - MATCH..];
        let past = &prompt[prompt.len().saturating_sub(MAX_LOOKBACK)..];
        let start = past[..past.len() - 1]
            .windows(MATCH)
            .rposition(|w| w == suffix)?
            + MATCH;
        let count = (past.len() - start).min(rows - 1);
        if count < MIN_ROWS - 1 {
            return None;
        }
        Some(DFlashProposal {
            tokens: past[start..start + count].to_vec(),
            ..Default::default()
        })
    }

    fn propose(&self, generated: &[i32], remaining: usize) -> Option<DFlashProposal> {
        let rows = self.rows.min(remaining);
        if rows < MIN_ROWS || generated.len() <= SUFFIX {
            return None;
        }
        let past = &generated[generated.len().saturating_sub(LOOKBACK)..];
        let suffix = &past[past.len() - SUFFIX..];
        // Exclude the final token so a match always has a continuation.
        // For an overlapping match the continuation is a complete period.
        let index = past[..past.len() - 1]
            .windows(SUFFIX)
            .rposition(|w| w == suffix)?;
        let continuation = &past[index + SUFFIX..];
        Some(DFlashProposal {
            tokens: continuation
                .iter()
                .copied()
                .cycle()
                .take(rows - 1)
                .collect(),
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_full_rejections_pause_both_sources_until_eight_more_tokens_commit() {
        let mut window = HistoryWindow::bounded(64, 64).unwrap();
        window.prompt_rows = 16;
        let repeated = [7; 32];
        let prompt: Vec<_> = (0..15).collect();
        let prefix = &prompt[..10];
        window.record_outcome(0, 32);
        window.record_outcome(1, 34);
        window.record_outcome(0, 35);
        assert!(window.lookup(&[], &repeated, 35, 64).is_some());
        window.record_outcome(0, 36);
        assert!(window.lookup(&[], &repeated, 43, 64).is_none());
        assert!(window.lookup(&prompt, prefix, 43, 64).is_none());
        assert!(window.lookup(&[], &repeated, 44, 64).is_some());
        assert!(window.lookup(&prompt, prefix, 44, 64).is_some());
        window.record_outcome(0, 45);
        assert!(window.lookup(&[], &repeated, 45, 64).is_some());
    }

    #[test]
    fn prompt_proposals_are_local_and_stop_at_the_end_of_the_prompt() {
        let mut window = HistoryWindow::bounded(64, 64).unwrap();
        let mut prompt: Vec<i32> = (0..15).collect();
        let generated = &(0..10).collect::<Vec<_>>();
        assert!(window.propose_prompt(&prompt, generated, 20).is_none());
        window.prompt_rows = 16;
        assert_eq!(
            window
                .propose_prompt(&prompt, generated, 20)
                .unwrap()
                .tokens,
            [10, 11, 12, 13, 14]
        );
        assert_eq!(
            window.propose_prompt(&prompt, generated, 4).unwrap().tokens,
            [10, 11, 12]
        );
        assert!(window.propose_prompt(&prompt, generated, 3).is_none());
        assert!(
            window
                .propose_prompt(&prompt, &generated[..9], 20)
                .is_none()
        );
        assert!(window.propose_prompt(generated, generated, 20).is_none());
        prompt.extend(generated.iter().copied());
        prompt.extend([30, 31, 32]);
        assert_eq!(
            window
                .propose_prompt(&prompt, generated, 20)
                .unwrap()
                .tokens,
            [30, 31, 32]
        );
    }

    #[test]
    fn continuation_wraps_and_reserves_a_row_for_the_bonus_token() {
        let tokens: Vec<_> = (0..4).cycle().take(31).collect();
        let window = HistoryWindow::bounded(64, 8).unwrap();
        let proposal = window.propose(&tokens, 7).unwrap();
        assert_eq!(proposal.tokens, [3, 0, 1, 2, 3, 0]);
        assert!(proposal.confidences.is_empty());
        assert_eq!(window.propose(&tokens, 100).unwrap().tokens.len(), 7);
        assert!(window.propose(&tokens, 3).is_none());
    }

    #[test]
    fn no_match_or_insufficient_budget_leaves_the_neural_draft_alone() {
        let window = HistoryWindow::bounded(256, 256).unwrap();
        assert_eq!(window.propose(&[7; 25], 200).unwrap().tokens.len(), 63);
        assert!(window.propose(&[7; 24], 200).is_none());
        assert!(window.propose(&(0..64).collect::<Vec<_>>(), 100).is_none());
        assert!(HistoryWindow::bounded(3, 64).is_none());
        assert!(HistoryWindow::bounded(64, 3).is_none());
    }

    #[test]
    fn chooses_the_most_recent_occurrence_and_bounds_the_search() {
        let prefix: Vec<_> = (0..24).collect();
        let window = HistoryWindow::bounded(8, 8).unwrap();
        let mut tokens = prefix.clone();
        tokens.extend([50, 51, 52]);
        tokens.extend(&prefix);
        tokens.extend([60, 61, 62]);
        tokens.extend(&prefix);
        let proposal = window.propose(&tokens, 4).unwrap();
        assert_eq!(proposal.tokens, [60, 61, 62]);
        tokens.extend(std::iter::repeat_n(99, LOOKBACK));
        tokens.extend(&prefix);
        assert!(window.propose(&tokens, 8).is_none());
    }
}
