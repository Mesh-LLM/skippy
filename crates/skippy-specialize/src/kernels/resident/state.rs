//! Commit only after eager completion and output validation. Abandonment poisons the cursor.
use super::{
    Region,
    layout::{KV_INNER, LAYERS, Layer, Layout, QKV, VALUE_HEADS, WIDTH},
};
use anyhow::{Context, Result, ensure};
use std::num::NonZeroUsize;

/// Most rows that a request can hold.
pub(crate) const MAX_CAPACITY: usize = 40_960;
pub(crate) const HISTORY_WORDS: usize = 3 * QKV;
pub(crate) const STATE_WORDS: usize = VALUE_HEADS * WIDTH * WIDTH;

fn gdn_regions(layout: &mut Layout) -> Result<[Region; 2]> {
    Ok([
        layout.place(HISTORY_WORDS * 2)?,
        layout.place(STATE_WORDS * 4)?,
    ])
}

pub(crate) fn kv_regions(layout: &mut Layout, capacity: NonZeroUsize) -> Result<[Region; 2]> {
    let bytes = capacity
        .get()
        .checked_mul(KV_INNER * 2)
        .context("K/V byte extent overflow")?;
    Ok([layout.place(bytes)?, layout.place(bytes)?])
}

pub(crate) struct ModelStateLayout {
    pub(crate) layers: Vec<[Region; 2]>,
    pub(crate) bytes: usize,
}

impl ModelStateLayout {
    pub(crate) fn new(capacity: NonZeroUsize) -> Result<Self> {
        ensure!(
            capacity.get() <= MAX_CAPACITY,
            "unsupported resident context capacity"
        );
        let mut layout = Layout::default();
        let layers = (0..LAYERS)
            .map(|index| match Layer::at(index) {
                Layer::Gdn => gdn_regions(&mut layout),
                Layer::Attention => kv_regions(&mut layout, capacity),
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            layers,
            bytes: layout.bytes(),
        })
    }
}

pub(crate) struct Cursor {
    capacity: NonZeroUsize,
    committed: Option<usize>,
}
impl Cursor {
    pub(crate) fn new(capacity: NonZeroUsize) -> Self {
        Self {
            capacity,
            committed: Some(0),
        }
    }

    pub(crate) fn past(&self) -> Result<usize> {
        self.committed.context("resident cursor is poisoned")
    }

    pub(crate) fn check_rows(&self, rows: NonZeroUsize) -> Result<usize> {
        let end = self
            .past()?
            .checked_add(rows.get())
            .context("resident cursor overflow")?;
        ensure!(
            end <= self.capacity.get(),
            "resident token capacity exceeded"
        );
        Ok(end)
    }

    /// Drop committed rows past `past`; their append-only K/V is never read again.
    pub(crate) fn rewind(&mut self, past: usize) -> Result<()> {
        ensure!(past <= self.past()?, "cursor rewind moves forward");
        self.committed = Some(past);
        Ok(())
    }

    pub(crate) fn begin(&mut self, rows: NonZeroUsize) -> Result<Step<'_>> {
        let next = self.check_rows(rows)?;
        self.committed = None;
        Ok(Step { cursor: self, next })
    }
}

#[must_use = "an uncommitted step leaves the resident cursor poisoned"]
pub(crate) struct Step<'a> {
    cursor: &'a mut Cursor,
    next: usize,
}
impl Step<'_> {
    pub(crate) fn commit(self) {
        self.cursor.committed = Some(self.next);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cursor_commits_whole_steps_and_is_poisoned_by_unfinished_ones() {
        let one = NonZeroUsize::MIN;
        let mut cursor = Cursor::new(one);
        assert_eq!(cursor.past().unwrap(), 0);
        cursor.begin(one).unwrap().commit();
        assert!(cursor.begin(one).is_err());
        assert_eq!(cursor.past().unwrap(), 1);

        let mut failed = Cursor::new(one);
        let _failed_step = failed.begin(one).unwrap();
        assert!(failed.past().is_err());
        assert!(failed.begin(one).is_err());
    }

    #[test]
    fn full_state_reserves_two_disjoint_regions_per_block_and_checks_capacity() {
        let capacity = NonZeroUsize::new(2049).unwrap();
        let layout = ModelStateLayout::new(capacity).unwrap();
        assert_eq!(layout.layers.len(), 64);
        for group in layout.layers.as_chunks::<4>().0 {
            for [history, recurrent] in &group[..3] {
                assert_eq!(history.bytes(), 61_440);
                assert_eq!(recurrent.bytes(), 3_145_728);
            }
            assert_eq!(group[3].map(Region::bytes), [4_196_352; 2]);
        }
        for pair in layout
            .layers
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .windows(2)
        {
            pair[0].disjoint(pair[1]).unwrap();
            assert!(pair[1].offset() + pair[1].bytes() <= layout.bytes);
        }
        assert!(ModelStateLayout::new(NonZeroUsize::new(40_961).unwrap()).is_err());
        let mut cursor = Cursor::new(capacity);
        cursor
            .begin(NonZeroUsize::new(2048).unwrap())
            .unwrap()
            .commit();
        assert!(cursor.begin(NonZeroUsize::new(2).unwrap()).is_err());
        assert_eq!(cursor.past().unwrap(), 2048);
        cursor.rewind(2045).unwrap();
        assert!(cursor.rewind(2046).is_err());
        assert_eq!(cursor.past().unwrap(), 2045);
        let _unfinished = cursor.begin(NonZeroUsize::MIN).unwrap();
        assert!(cursor.past().is_err());
    }
}
