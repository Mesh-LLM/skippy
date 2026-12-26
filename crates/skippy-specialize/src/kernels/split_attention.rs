//! Attention of decoded and recorded rows, split over blocks that each reduce a range of
//! the keys to one partial record. A second launch merges a query's records in order.
#[path = "../../kernels/nvptx/attention_compact_grid.rs"]
mod compact;
#[path = "../../kernels/nvptx/attention_split_layout.rs"]
mod layout;
#[cfg(test)]
mod tests;

use super::{
    entry::Entry,
    launch::Launch,
    resident::{
        draft::DRAFT_ROWS,
        layout::{ATTN_WIDTH, KV_HEADS},
    },
};
use anyhow::{Context, Result, ensure};
use layout::{QUERY_HEADS, RECORD};
use std::num::NonZeroUsize;

const MAX_CAPACITY: usize = 262_144;

const _: () = assert!(
    QUERY_HEADS == super::resident::layout::QUERY_HEADS && KV_HEADS == 4 && ATTN_WIDTH == 256
);

/// The rows after `past` cached keys, and the records each of their queries has.
#[derive(Clone, Copy, Debug)]
pub(super) struct Plan {
    rows: u32,
    past: u32,
    capacity: u32,
    slots: u32,
}

impl Plan {
    /// One decoded row.
    pub(super) fn step(past: usize, capacity: NonZeroUsize) -> Result<Self> {
        Self::new(1, past, capacity)
    }

    /// The rows of a verify.
    pub(super) fn recorded(rows: usize, past: usize, capacity: NonZeroUsize) -> Result<Self> {
        ensure!(
            (2..=DRAFT_ROWS).contains(&rows),
            "recorded attention takes 2..={DRAFT_ROWS} rows"
        );
        Self::new(rows, past, capacity)
    }

    fn new(rows: usize, past: usize, capacity: NonZeroUsize) -> Result<Self> {
        let capacity = capacity.get();
        ensure!(
            capacity <= MAX_CAPACITY && past.checked_add(rows).is_some_and(|end| end <= capacity),
            "attention rows exceed the K/V cache"
        );
        let slots = capacity
            .div_ceil(layout::DECODE_TILE / 2)
            .min(compact::SLOTS as usize);
        Ok(Self {
            rows: u32::try_from(rows)?,
            past: u32::try_from(past)?,
            capacity: u32::try_from(capacity)?,
            slots: u32::try_from(slots)?,
        })
    }

    /// Bytes of the partial records of all rows.
    pub(super) fn bytes(self) -> Result<usize> {
        (self.reduce_blocks() * self.slots as usize * RECORD)
            .checked_mul(size_of::<f32>())
            .context("attention partials overflow")
    }

    /// The partial reader and its grid. Recorded rows share a block for each range of keys
    /// that they all see; histories with unused slots need the reader that clears them.
    pub(super) fn reader(self) -> (Entry, [usize; 3]) {
        let every_slot = [KV_HEADS, self.slots as usize, self.rows as usize];
        if self.rows == 1 {
            return (Entry::AttentionDecodeV2, every_slot);
        }
        match compact::Grid::for_interval(self.past, self.rows, self.slots) {
            Some(grid) => (
                Entry::AttentionVerify,
                [KV_HEADS, grid.grouped_tasks() as usize, 1],
            ),
            None => (Entry::AttentionReuse, every_slot),
        }
    }

    pub(super) fn read(self, [q, k, v]: [u64; 3], partials: u64) -> Result<Launch> {
        ensure!(
            [q, k, v].iter().all(|&p| p != 0 && p.is_multiple_of(16))
                && partials != 0
                && partials.is_multiple_of(4),
            "unaligned attention reader operands"
        );
        let (entry, grid) = self.reader();
        let scale = 1.0 / (ATTN_WIDTH as f32).sqrt();
        let scalars = [
            self.rows,
            QUERY_HEADS as u32,
            KV_HEADS as u32,
            ATTN_WIDTH as u32,
            self.past,
            self.capacity,
            self.slots,
            scale.to_bits(),
        ];
        Ok(Launch::new(entry, grid, &[q, k, v, partials], &scalars))
    }

    /// Merge the records into the `[BF16, FP32]` attention rows.
    pub(super) fn reduce(self, partials: u64, [rounded, raw]: [u64; 2]) -> Launch {
        Launch::new(
            Entry::AttentionReduceScan,
            [self.reduce_blocks(), 1, 1],
            &[partials, rounded, raw],
            &[self.rows, self.slots],
        )
    }

    const fn reduce_blocks(self) -> usize {
        QUERY_HEADS * self.rows as usize
    }
}
