//! Cost and acceptance estimates for confidence-based DFlash windows.

pub(super) use skippy_protocol::AdaptiveBlockMode;
/// Positions tracked for per-position acceptance; longer blocks reuse the last.
const MAX_TRACKED_POSITIONS: usize = 64;
/// Weight kept per new observation by the decayed estimates.
pub(super) const DECAY: f64 = 0.97;
/// Prior acceptance and its weight in pseudo-observations.
const PRIOR_ACCEPTANCE: f64 = 0.6;
const PRIOR_WEIGHT: f64 = 2.0;
/// Measured serial steps needed before serial decoding may be chosen.
pub(super) const MIN_SERIAL_SAMPLES: f64 = 2.0;
/// Weight, in windows, a request gives the shared acceptance it starts from,
/// so its own text dominates within a few windows.
pub(super) const SEED_ACCEPTANCE_WEIGHT: f64 = 4.0;
/// Windows measured at one row count before their mean prices that count.
const MIN_ROW_SAMPLES: f64 = 2.0;

/// How a single-node request sizes its DFlash windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WindowSizing {
    /// Every window drafts and verifies the configured maximum.
    Fixed,
    /// The block length is chosen before drafting, from acceptance by
    /// position.
    BlockLength,
    /// A full block is drafted, then the rows to verify are chosen from the
    /// draft's own confidence in each token.
    VerifyRows,
}

/// The sizing `SKIPPY_DFLASH_ADAPTIVE` selects for a draft:
/// `0` is [`WindowSizing::Fixed`], `block` is [`WindowSizing::BlockLength`]
/// and `rows` is [`WindowSizing::VerifyRows`]. Anything else, or nothing,
/// sizes windows after drafting only for a draft that reports its confidence
/// in each token (a DFlash2 selector), and sizes blocks before drafting for
/// every other draft.
#[expect(
    clippy::disallowed_methods,
    reason = "legacy env knob; migrate to RuntimeConfig/StageConfig"
)]
pub(super) fn window_sizing(reports_confidences: bool) -> WindowSizing {
    window_sizing_by(
        std::env::var("SKIPPY_DFLASH_ADAPTIVE").ok().as_deref(),
        reports_confidences,
    )
}

fn window_sizing_by(setting: Option<&str>, reports_confidences: bool) -> WindowSizing {
    match setting {
        Some("0") => WindowSizing::Fixed,
        Some("block") => WindowSizing::BlockLength,
        Some("rows") => WindowSizing::VerifyRows,
        _ if reports_confidences => WindowSizing::VerifyRows,
        _ => WindowSizing::BlockLength,
    }
}

/// Decayed least-squares fit of `time = intercept + slope * rows`, plus the
/// mean cost of drafting one block and of one measured serial step.
///
/// The serial step is measured rather than read off the fit: extrapolating a
/// fit over verify windows down to one row is noisy, and a low estimate makes
/// serial decoding look free.
#[derive(Clone, Debug, Default)]
pub(super) struct BlockCost {
    weight: f64,
    sum_rows: f64,
    sum_time: f64,
    sum_rows_sq: f64,
    sum_rows_time: f64,
    draft_weight: f64,
    draft_time_sum: f64,
    serial_weight: f64,
    serial_time_sum: f64,
    /// Decayed weight and time sum of the windows seen at each row count.
    by_rows: Vec<(f64, f64)>,
}

impl BlockCost {
    pub(super) fn observe_serial(&mut self, micros: f64) {
        self.serial_weight = self.serial_weight * DECAY + 1.0;
        self.serial_time_sum = self.serial_time_sum * DECAY + micros;
    }

    /// Whether enough serial steps were measured to weigh serial decoding.
    pub(super) fn serial_measured(&self) -> bool {
        self.serial_weight >= MIN_SERIAL_SAMPLES * DECAY.powi(2)
    }

    pub(super) fn serial_micros(&self) -> Option<f64> {
        self.serial_measured()
            .then(|| self.serial_time_sum / self.serial_weight)
    }

    pub(super) fn observe_verify(&mut self, rows: usize, micros: f64) {
        let rows = rows as f64;
        self.weight = self.weight * DECAY + 1.0;
        self.sum_rows = self.sum_rows * DECAY + rows;
        self.sum_time = self.sum_time * DECAY + micros;
        self.sum_rows_sq = self.sum_rows_sq * DECAY + rows * rows;
        self.sum_rows_time = self.sum_rows_time * DECAY + rows * micros;
        let index = rows as usize;
        if index <= MAX_TRACKED_POSITIONS {
            if self.by_rows.len() <= index {
                self.by_rows.resize(index + 1, (0.0, 0.0));
            }
            let (weight, time) = &mut self.by_rows[index];
            *weight = *weight * DECAY + 1.0;
            *time = *time * DECAY + micros;
        }
    }

    /// Time of one target step over `rows` rows. One row is the measured
    /// serial step. More rows are the mean of the windows measured at that
    /// row count once there are a few, because the cost of a row falls as a
    /// window grows and a line through every count misprices short windows;
    /// counts not yet measured read the fitted line.
    pub(super) fn step_micros(&self, rows: usize) -> Option<f64> {
        if rows <= 1 {
            return self.serial_micros().or_else(|| self.verify_micros(1));
        }
        match self.by_rows.get(rows) {
            // `n` windows at one count weigh `1 + DECAY + ... + DECAY^(n-1)`:
            // one weighs 1.0 and two 1.97, so this threshold (1.88) means
            // "from the second window on". A lone window is often the one that
            // built the count's graph, so it does not price the count alone.
            Some(&(weight, time)) if weight >= MIN_ROW_SAMPLES * DECAY.powi(2) => {
                Some(time / weight)
            }
            _ => self.verify_micros(rows),
        }
    }

    pub(super) fn observe_draft(&mut self, micros: f64) {
        self.draft_weight = self.draft_weight * DECAY + 1.0;
        self.draft_time_sum = self.draft_time_sum * DECAY + micros;
    }

    pub(super) fn draft_micros(&self) -> f64 {
        if self.draft_weight > 0.0 {
            self.draft_time_sum / self.draft_weight
        } else {
            0.0
        }
    }

    /// Fitted verify time for `rows`, or `None` before two row counts were seen.
    fn verify_micros(&self, rows: usize) -> Option<f64> {
        if self.weight <= 0.0 {
            return None;
        }
        let mean_rows = self.sum_rows / self.weight;
        let mean_time = self.sum_time / self.weight;
        let variance = self.sum_rows_sq / self.weight - mean_rows * mean_rows;
        if variance < 1e-6 {
            return None;
        }
        let covariance = self.sum_rows_time / self.weight - mean_rows * mean_time;
        // Verifying more rows never costs less; a negative slope is noise.
        let slope = (covariance / variance).max(0.0);
        // A verify window always costs at least a fixed launch; a negative
        // intercept is the fit overreaching outside the rows it has seen.
        let intercept = (mean_time - slope * mean_rows).max(0.0);
        Some((intercept + slope * rows as f64).max(1.0))
    }
}

/// Per-position conditional acceptance: the chance draft `i` is accepted given
/// draft `i - 1` was.
#[derive(Clone, Debug)]
pub(super) struct Acceptance {
    accepted: Vec<f64>,
    reached: Vec<f64>,
}

impl Default for Acceptance {
    fn default() -> Self {
        Self {
            accepted: vec![PRIOR_ACCEPTANCE * PRIOR_WEIGHT; MAX_TRACKED_POSITIONS],
            reached: vec![PRIOR_WEIGHT; MAX_TRACKED_POSITIONS],
        }
    }
}

impl Acceptance {
    /// Records a window that drafted `drafts` tokens and accepted the first `accepted`.
    pub(super) fn observe(&mut self, drafts: usize, accepted: usize) {
        let reached = (accepted + 1).min(drafts).min(MAX_TRACKED_POSITIONS);
        for position in 0..reached {
            self.reached[position] = self.reached[position] * DECAY + 1.0;
            let hit = if position < accepted { 1.0 } else { 0.0 };
            self.accepted[position] = self.accepted[position] * DECAY + hit;
        }
    }

    /// The same estimates carrying at most `max_weight` windows of evidence
    /// per position, so a request starting from them adapts to its own text.
    pub(super) fn capped(mut self) -> Self {
        for (accepted, reached) in self.accepted.iter_mut().zip(self.reached.iter_mut()) {
            if *reached > SEED_ACCEPTANCE_WEIGHT {
                let scale = SEED_ACCEPTANCE_WEIGHT / *reached;
                *accepted *= scale;
                *reached = SEED_ACCEPTANCE_WEIGHT;
            }
        }
        self
    }

    pub(super) fn conditional(&self, position: usize) -> f64 {
        let position = position.min(MAX_TRACKED_POSITIONS - 1);
        (self.accepted[position] / self.reached[position]).clamp(0.0, 1.0)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn linear_cost(intercept: f64, slope: f64, draft: f64) -> BlockCost {
        let mut cost = BlockCost::default();
        for rows in [1, 3, 5, 8, 12, 16] {
            for _ in 0..4 {
                cost.observe_verify(rows, intercept + slope * rows as f64);
            }
        }
        for _ in 0..4 {
            cost.observe_draft(draft);
        }
        cost
    }

    #[test]
    fn the_setting_selects_how_windows_are_sized() {
        use WindowSizing::{BlockLength, Fixed, VerifyRows};
        // Unset, rows are chosen after drafting only for a draft that scores
        // its tokens; every other draft keeps block lengths chosen before.
        assert_eq!(window_sizing_by(None, true), VerifyRows);
        assert_eq!(window_sizing_by(None, false), BlockLength);
        assert_eq!(window_sizing_by(Some("1"), true), VerifyRows);
        assert_eq!(window_sizing_by(Some("1"), false), BlockLength);
        // Explicit settings apply to every draft.
        for scores in [true, false] {
            assert_eq!(window_sizing_by(Some("rows"), scores), VerifyRows);
            assert_eq!(window_sizing_by(Some("block"), scores), BlockLength);
            assert_eq!(window_sizing_by(Some("0"), scores), Fixed);
        }
    }

    #[test]
    fn measured_row_counts_price_themselves_and_others_read_the_fit() {
        // A concave cost: the second row is dear, later rows are cheap.
        let mut cost = BlockCost::default();
        for _ in 0..4 {
            cost.observe_verify(2, 21_000.0);
            cost.observe_verify(8, 38_000.0);
        }
        cost.observe_verify(4, 99_000.0);
        cost.observe_serial(16_000.0);
        cost.observe_serial(16_000.0);

        assert!((cost.step_micros(1).unwrap() - 16_000.0).abs() < 1e-6);
        assert!((cost.step_micros(2).unwrap() - 21_000.0).abs() < 1e-6);
        assert!((cost.step_micros(8).unwrap() - 38_000.0).abs() < 1e-6);
        // One window at four rows is not enough to price four rows.
        let fitted = cost.verify_micros(4).unwrap();
        assert!((cost.step_micros(4).unwrap() - fitted).abs() < 1e-6);
        assert!((cost.step_micros(6).unwrap() - cost.verify_micros(6).unwrap()).abs() < 1e-6);
    }

    #[test]
    fn fit_recovers_a_linear_cost() {
        let cost = linear_cost(20_000.0, 2_500.0, 3_000.0);
        let fitted = cost.verify_micros(10).unwrap();
        assert!((fitted - 45_000.0).abs() < 1.0, "{fitted}");
        assert!((cost.draft_micros() - 3_000.0).abs() < 1e-6);
    }

    #[test]
    fn acceptance_counts_the_rejected_position_once() {
        let mut acceptance = Acceptance {
            accepted: vec![0.0; MAX_TRACKED_POSITIONS],
            reached: vec![0.0; MAX_TRACKED_POSITIONS],
        };
        acceptance.observe(8, 2);
        // Positions 0 and 1 accepted, position 2 reached and rejected, later unreached.
        assert_eq!(acceptance.reached[..4], [1.0, 1.0, 1.0, 0.0]);
        assert_eq!(acceptance.accepted[..4], [1.0, 1.0, 0.0, 0.0]);
    }
}
