//! The ubatches that wrote the cells a stage's KV cache holds, and stamps
//! that tell whether the cells below a ubatch are still the ones it ran on.
//!
//! A client may challenge a position of a turn's cached prefix. The stage
//! opens it by replaying the one ubatch that wrote the position, seeded
//! with the cells the sequence holds below that ubatch. That reproduces the
//! ubatch only when those cells are the ones the ubatch read. A sequence's
//! cells change in few ways, so a number per sequence is enough to tell:
//!
//! - an empty sequence has the stamp [`EMPTY`];
//! - a ubatch that appends to a sequence notes the stamp it found
//!   ([`Run::before`]) and leaves a stamp of that one and of itself
//!   ([`Run::after`]);
//! - a sequence cut back to a position has the stamp its cells had when the
//!   ubatch of that position ended, or a stamp of that one and the position
//!   when the cut falls inside the ubatch ([`Runs::stamp_through`]);
//! - any other change leaves the sequence without a stamp
//!   ([`Shape::UNREPLAYABLE`]) until it is emptied.
//!
//! Two sequences with the same stamp hold cells written by the same
//! ubatches in the same order. So a prefix position can be replayed when
//! the stamp its ubatch found is the stamp of the cells below it now.
//!
//! A stage after the first keeps the input rows of every recorded ubatch,
//! one residual row per token, and a recurrent stage keeps the starting
//! recurrent state of continuation turns. Both share a byte budget: past it,
//! unprotected starting states are thinned first by dropping the state whose
//! removal leaves the smallest replay gap between its neighbouring
//! checkpoints (keeping ubatch records intact so contiguous chains still
//! replay from an earlier checkpoint or position 0), and only then are the
//! oldest ubatches with later-stage input rows dropped.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::ops::Range;
use std::sync::Arc;

use super::UbatchRecord;

/// Identifies the cells a sequence holds, in order.
pub(super) type Stamp = u64;

/// The stamp of a sequence that holds no cells.
pub(super) const EMPTY: Stamp = 0;

const STAMP_DOMAIN: &[u8] = b"skippy-receipt-cell-stamp-v1";
const APPENDED: u8 = 0;
const CUT: u8 = 1;
const UNFOLLOWED: u8 = 2;

fn stamp(kind: u8, a: u64, b: u64) -> Stamp {
    let mut h = blake3::Hasher::new();
    h.update(STAMP_DOMAIN);
    h.update(&[kind]);
    h.update(&a.to_le_bytes());
    h.update(&b.to_le_bytes());
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&h.finalize().as_bytes()[..8]);
    Stamp::from_le_bytes(bytes)
}

/// What the mirror knows of the cells a sequence holds, as a whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    pub stamp: Stamp,
    /// The sequence holds positions from 0 without a gap, each appended to
    /// the ones below it, so `stamp` identifies them.
    pub replayable: bool,
}

impl Shape {
    /// A sequence whose cells a replay of one ubatch cannot start from.
    pub const UNREPLAYABLE: Self = Self {
        stamp: EMPTY,
        replayable: false,
    };
}

/// The positions one ubatch computed for one sequence.
pub(super) struct Run {
    /// The ubatch as recorded, until the input budget drops it.
    pub record: Option<Arc<UbatchRecord>>,
    /// The positions of the sequence the ubatch computed, in column order.
    pub positions: Range<i32>,
    /// The stamp of the sequence's cells below the run when it was
    /// computed, or `None` when the run did not append to them.
    pub before: Option<Stamp>,
    /// The stamp of the sequence's cells through the run's last position.
    pub after: Stamp,
    /// Cells that still hold a position of the run.
    cells: usize,
    /// Recurrent state before this run's first position, when this run
    /// started a turn after position 0 on a hybrid stage.
    pub start_state: Option<Arc<[u8]>>,
    /// Bytes of later-stage input rows held by `record`.
    row_input_bytes: usize,
    /// Bytes of starting recurrent state held by `start_state`.
    state_bytes: usize,
}

/// The runs that wrote the cells of a mirror, by an id that grows with
/// time.
pub(super) struct Runs {
    runs: HashMap<u64, Run>,
    next: u64,
    /// Runs that hold later-stage input rows, oldest first. An id may name
    /// a run that is gone.
    with_input: VecDeque<u64>,
    /// Runs that hold a starting recurrent state, oldest first. An id may
    /// name a run that is gone.
    with_state: VecDeque<u64>,
    input_bytes: usize,
    input_budget: usize,
}

impl Default for Runs {
    fn default() -> Self {
        Self {
            runs: HashMap::new(),
            next: 0,
            with_input: VecDeque::new(),
            with_state: VecDeque::new(),
            input_bytes: 0,
            input_budget: super::DEFAULT_LINEAGE_INPUT_BYTES,
        }
    }
}

impl Runs {
    pub fn set_input_budget(&mut self, bytes: usize) {
        self.input_budget = bytes;
        self.enforce_budget(&BTreeSet::new());
    }

    pub fn get(&self, run: u64) -> Option<&Run> {
        self.runs.get(&run)
    }

    /// Forgets every run. Ids are not used again.
    pub fn clear(&mut self) {
        self.runs.clear();
        self.with_input.clear();
        self.with_state.clear();
        self.input_bytes = 0;
    }

    /// A ubatch computed `positions` of a sequence in `columns` of its
    /// columns, on cells stamped `before`, or on cells it did not append to.
    /// Returns the run's id and the stamp it leaves.
    pub fn begin(
        &mut self,
        record: &Arc<UbatchRecord>,
        columns: usize,
        positions: Range<i32>,
        before: Option<Stamp>,
        start_state: Option<Arc<[u8]>>,
    ) -> (u64, Stamp) {
        let id = self.next;
        self.next += 1;
        let after = match before {
            Some(before) => stamp(APPENDED, before, id),
            None => stamp(UNFOLLOWED, id, 0),
        };
        let row_input_bytes = record
            .input
            .as_ref()
            .map_or(0, |input| columns * input.row_bytes);
        let state_bytes = start_state.as_ref().map_or(0, |state| state.len());
        if row_input_bytes > 0 {
            self.with_input.push_back(id);
        }
        if state_bytes > 0 {
            self.with_state.push_back(id);
        }
        self.input_bytes += row_input_bytes + state_bytes;
        self.runs.insert(
            id,
            Run {
                record: Some(Arc::clone(record)),
                positions,
                before,
                after,
                cells: 0,
                start_state,
                row_input_bytes,
                state_bytes,
            },
        );
        (id, after)
    }

    /// One more cell holds a position of `run`.
    pub fn hold(&mut self, run: u64) {
        if let Some(run) = self.runs.get_mut(&run) {
            run.cells += 1;
        }
    }

    /// A cell that held a position of `run` holds it no longer. A run no
    /// cell holds is forgotten.
    pub fn release(&mut self, run: u64) {
        let Some(entry) = self.runs.get_mut(&run) else {
            return;
        };
        entry.cells = entry.cells.saturating_sub(1);
        if entry.cells == 0 {
            self.input_bytes -= entry.row_input_bytes + entry.state_bytes;
            self.runs.remove(&run);
        }
    }

    /// The stamp of a sequence that holds the cells `run` ran on and the
    /// run's positions through `position`.
    pub fn stamp_through(&self, run: u64, position: i32) -> Option<Stamp> {
        let run = self.runs.get(&run)?;
        Some(if position + 1 == run.positions.end {
            run.after
        } else {
            stamp(CUT, run.after, u64::from(position.unsigned_abs()))
        })
    }

    /// Enforces the lineage byte budget, skipping runs in `protected` (the
    /// lineage of turns a client can still challenge).
    ///
    /// Drops unprotected starting recurrent states first—preferring the state
    /// whose removal leaves the smallest replay gap between its neighbouring
    /// checkpoints—while keeping their ubatch records intact so contiguous
    /// runs can still replay from an earlier checkpoint or position 0. Drops
    /// oldest unprotected ubatch records with later-stage input rows only if
    /// the budget is still exceeded afterward.
    pub fn enforce_budget(&mut self, protected: &BTreeSet<u64>) {
        self.evict_states(protected);
        self.evict_input_rows(protected);
    }

    fn evict_states(&mut self, protected: &BTreeSet<u64>) {
        while self.input_bytes > self.input_budget {
            let Some(victim) = self.pick_state_victim(protected) else {
                break;
            };
            if let Some(run) = self.runs.get_mut(&victim)
                && run.start_state.take().is_some()
            {
                self.input_bytes -= run.state_bytes;
                run.state_bytes = 0;
            }
        }
        if self.with_state.len() > 2 * self.runs.len() + 64 {
            self.with_state
                .retain(|id| self.runs.get(id).is_some_and(|run| run.state_bytes > 0));
        }
    }

    /// Picks the unprotected run whose `start_state` removal leaves the
    /// smallest replay span (fewest runs, then fewest tokens, then oldest id)
    /// between its nearest earlier checkpoint (or position 0) and the next
    /// later checkpoint or live chain tip. A state with no contiguous anchor
    /// below it is only evicted if no replaceable state exists.
    fn pick_state_victim(&self, protected: &BTreeSet<u64>) -> Option<u64> {
        if !self.with_state.iter().any(|id| {
            !protected.contains(id) && self.runs.get(id).is_some_and(|run| run.state_bytes > 0)
        }) {
            return None;
        }
        let mut by_after: HashMap<Stamp, u64> = HashMap::with_capacity(self.runs.len());
        for (&id, run) in &self.runs {
            if run.record.is_some() {
                by_after.insert(run.after, id);
            }
        }
        let mut parent: HashMap<u64, u64> = HashMap::new();
        let mut children: HashMap<u64, Vec<u64>> = HashMap::new();
        for (&id, run) in &self.runs {
            if let Some(before) = run.before
                && let Some(&prev) = by_after.get(&before)
                && self.runs[&prev].positions.end == run.positions.start
            {
                parent.insert(id, prev);
                children.entry(prev).or_default().push(id);
            }
        }

        let mut best: Option<((bool, usize, i64, u64), u64)> = None;
        for &id in &self.with_state {
            if protected.contains(&id) {
                continue;
            }
            let Some(run) = self.runs.get(&id) else {
                continue;
            };
            if run.state_bytes == 0 || run.start_state.is_none() {
                continue;
            }
            let (irreplaceable, left_runs, left_tokens) = self.left_anchor_gap(id, &parent);
            let (right_runs, right_tokens) = self.right_span_gap(id, &children);
            let key = (
                irreplaceable,
                left_runs.saturating_add(right_runs),
                left_tokens.saturating_add(right_tokens),
                id,
            );
            if best.is_none_or(|(best_key, _)| key < best_key) {
                best = Some((key, id));
            }
        }
        best.map(|(_, id)| id)
    }

    /// Walks backward along contiguous parent runs from `id` to the nearest
    /// earlier kept checkpoint or position 0. Returns `(irreplaceable, runs, tokens)`.
    fn left_anchor_gap(&self, id: u64, parent: &HashMap<u64, u64>) -> (bool, usize, i64) {
        let start_pos = i64::from(self.runs[&id].positions.start);
        if start_pos == 0 {
            return (false, 0, 0);
        }
        let mut runs = 0usize;
        let mut cur = id;
        loop {
            let Some(&prev) = parent.get(&cur) else {
                return (true, usize::MAX, i64::MAX);
            };
            let prev_run = &self.runs[&prev];
            runs += 1;
            if prev_run.start_state.is_some() || prev_run.positions.start == 0 {
                let tokens = start_pos.saturating_sub(i64::from(prev_run.positions.start));
                return (false, runs, tokens);
            }
            cur = prev;
        }
    }

    /// Computes the longest uncheckpointed forward path starting at `id`
    /// (inclusive) before hitting a child that holds its own `start_state`.
    fn right_span_gap(&self, id: u64, children: &HashMap<u64, Vec<u64>>) -> (usize, i64) {
        let start_pos = i64::from(self.runs[&id].positions.start);
        let mut stack = vec![(id, 1usize)];
        let mut max_runs = 1usize;
        let mut max_tokens = i64::from(self.runs[&id].positions.end).saturating_sub(start_pos);
        while let Some((cur, depth)) = stack.pop() {
            let cur_tokens = i64::from(self.runs[&cur].positions.end).saturating_sub(start_pos);
            if depth > max_runs || (depth == max_runs && cur_tokens > max_tokens) {
                max_runs = depth;
                max_tokens = cur_tokens;
            }
            if let Some(kids) = children.get(&cur) {
                for &kid in kids {
                    if self.runs[&kid].start_state.is_none() {
                        stack.push((kid, depth + 1));
                    }
                }
            }
        }
        (max_runs, max_tokens)
    }

    fn evict_input_rows(&mut self, protected: &BTreeSet<u64>) {
        let mut kept = Vec::new();
        while self.input_bytes > self.input_budget {
            let Some(id) = self.with_input.pop_front() else {
                break;
            };
            if protected.contains(&id) {
                kept.push(id);
                continue;
            }
            if let Some(run) = self.runs.get_mut(&id)
                && run.record.take().is_some()
            {
                run.start_state = None;
                self.input_bytes -= run.row_input_bytes + run.state_bytes;
                run.row_input_bytes = 0;
                run.state_bytes = 0;
            }
        }
        for id in kept.into_iter().rev() {
            self.with_input.push_front(id);
        }
        // ids of runs that are gone would otherwise pile up
        if self.with_input.len() > 2 * self.runs.len() + 64 {
            self.with_input.retain(|id| {
                self.runs
                    .get(id)
                    .is_some_and(|run| run.record.is_some() && run.row_input_bytes > 0)
            });
        }
    }

    /// Bytes of input rows the runs hold.
    #[cfg(test)]
    pub fn input_bytes(&self) -> usize {
        self.input_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recorder::StageInput;

    fn record(columns: usize, row_bytes: usize) -> Arc<UbatchRecord> {
        Arc::new(UbatchRecord {
            token: vec![0; columns],
            seq: vec![1; columns],
            pos: (0..columns as i32).collect(),
            output: vec![0; columns],
            cell: (0..columns as u32).collect(),
            n_kv: 64,
            input: (row_bytes > 0).then(|| StageInput {
                rows: vec![0; columns * row_bytes],
                row_bytes,
                ggml_type: 0,
            }),
        })
    }

    #[test]
    fn a_stamp_names_the_runs_below_and_where_they_were_cut() {
        let mut runs = Runs::default();
        let (a, after_a) = runs.begin(&record(3, 0), 3, 0..3, Some(EMPTY), None);
        let (b, after_b) = runs.begin(&record(2, 0), 2, 3..5, Some(after_a), None);
        assert_eq!(runs.stamp_through(a, 2), Some(after_a));
        assert_eq!(runs.stamp_through(b, 4), Some(after_b));
        // a cut inside a run is a state of its own, one per position
        let cut = runs.stamp_through(a, 1).unwrap();
        assert_ne!(cut, after_a);
        assert_ne!(cut, runs.stamp_through(a, 0).unwrap());
        // the same ubatch on other cells leaves another stamp
        let (_, on_cut) = runs.begin(&record(2, 0), 2, 2..4, Some(cut), None);
        assert_ne!(on_cut, after_b);
        // a run that did not append has a stamp nothing else leaves
        let (c, alone) = runs.begin(&record(1, 0), 1, 9..10, None, None);
        assert_eq!(runs.get(c).unwrap().before, None);
        assert_ne!(alone, EMPTY);
        assert_eq!(runs.stamp_through(99, 0), None);
    }

    #[test]
    fn a_run_lives_while_a_cell_holds_it() {
        let mut runs = Runs::default();
        let (a, _) = runs.begin(&record(2, 8), 2, 0..2, Some(EMPTY), None);
        runs.hold(a);
        runs.hold(a);
        assert_eq!(runs.input_bytes(), 16);
        runs.release(a);
        assert!(runs.get(a).is_some());
        runs.release(a);
        assert!(runs.get(a).is_none());
        assert_eq!(runs.input_bytes(), 0);
    }

    #[test]
    fn the_oldest_input_rows_go_first_past_the_budget() {
        let mut runs = Runs::default();
        runs.set_input_budget(40);
        let ids: Vec<u64> = (0..3)
            .map(|i| {
                let (id, _) = runs.begin(&record(2, 8), 2, 2 * i..2 * i + 2, None, None);
                runs.hold(id);
                runs.enforce_budget(&BTreeSet::new());
                id
            })
            .collect();
        assert_eq!(runs.input_bytes(), 32);
        assert!(runs.get(ids[0]).unwrap().record.is_none());
        assert!(runs.get(ids[1]).unwrap().record.is_some());
        // a run without input rows costs nothing and is never dropped
        let (free, _) = runs.begin(&record(64, 0), 64, 6..70, None, None);
        runs.hold(free);
        runs.enforce_budget(&BTreeSet::new());
        assert!(runs.get(free).unwrap().record.is_some());
        // a dropped run frees nothing twice
        runs.release(ids[0]);
        assert_eq!(runs.input_bytes(), 32);
    }

    #[test]
    fn state_eviction_keeps_ubatch_records_and_later_stage_inputs() {
        let mut runs = Runs::default();
        runs.set_input_budget(40);
        // stage 0 continuation runs hold only start_state (no input rows)
        let (a, _) = runs.begin(
            &record(2, 0),
            2,
            0..2,
            Some(EMPTY),
            Some(Arc::from([1u8; 24])),
        );
        runs.hold(a);
        let (b, _) = runs.begin(&record(2, 8), 2, 2..4, None, Some(Arc::from([2u8; 20])));
        runs.hold(b);
        runs.enforce_budget(&BTreeSet::new());
        // `a`'s start_state is dropped first while its ubatch record stays intact
        assert!(runs.get(a).unwrap().record.is_some());
        assert!(runs.get(a).unwrap().start_state.is_none());
        // `b` keeps both its input rows (16 B) and start_state (20 B) = 36 B <= 40 B
        assert!(runs.get(b).unwrap().record.is_some());
        assert!(runs.get(b).unwrap().start_state.is_some());
        assert_eq!(runs.input_bytes(), 36);

        // protected states are preserved while unprotected states are evicted
        let (c, _) = runs.begin(&record(2, 0), 2, 4..6, None, Some(Arc::from([3u8; 20])));
        runs.hold(c);
        runs.enforce_budget(&BTreeSet::from([b]));
        assert!(runs.get(b).unwrap().start_state.is_some());
        assert!(runs.get(c).unwrap().start_state.is_none());
        assert!(runs.get(c).unwrap().record.is_some());
        assert_eq!(runs.input_bytes(), 36);

        runs.release(a);
        runs.release(b);
        runs.release(c);
        assert_eq!(runs.input_bytes(), 0);
    }
}
