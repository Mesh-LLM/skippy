//! Geometry of the prompt recurrence that advances the state 16 rows at a time.

use crate::kernels::resident::{
    arena::MAX_ROWS,
    layout::{KEY_HEADS, VALUE_HEADS, WIDTH},
};

/// A prompt chunk split into 16-row tiles, the last of which may be short.
#[derive(Clone, Copy)]
pub(in crate::kernels) struct Chunk16 {
    tiles: usize,
}

impl Chunk16 {
    const ROWS: usize = 16;
    const COLUMNS: usize = 32;

    /// `None` when the chunk is too short for a full tile.
    pub(in crate::kernels) fn prompt(rows: usize) -> Option<Self> {
        const {
            assert!(KEY_HEADS == 16 && VALUE_HEADS == 48 && WIDTH == 128);
            assert!(MAX_ROWS == 2048);
        }
        (Self::ROWS..=MAX_ROWS).contains(&rows).then_some(Self {
            tiles: rows.div_ceil(Self::ROWS),
        })
    }

    pub(in crate::kernels) fn prepare_blocks(self) -> usize {
        KEY_HEADS * self.tiles
    }

    pub(in crate::kernels) const RECURRENCE_BLOCKS: usize = VALUE_HEADS * (WIDTH / Self::COLUMNS);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::resident::{
        Region,
        arena::{ArenaPlan, Slot},
    };
    use std::num::NonZeroUsize;

    /// The kernels' scratch space in `Raw`: scaled BF16 queries and keys per key head, and
    /// two triangular FP32 matrices and four vectors per value head.
    fn workspace_bytes(tiles: usize) -> usize {
        const QK: usize = 2 * Chunk16::ROWS * WIDTH * 2;
        const CONTROL: usize = (2 * Chunk16::ROWS + 4) * Chunk16::ROWS * 4;
        tiles * (KEY_HEADS * QK + VALUE_HEADS * CONTROL)
    }

    /// The gate projections are done with `Raw` before the preparation stages its tiles
    /// there. `G`, the log decay, is read by the preparation alone.
    fn check_arena(plan: &ArenaPlan, tiles: usize) {
        use Slot::*;
        let region = |slot| plan.region(slot).unwrap();
        let raw = region(Raw);
        assert!(raw.offset().is_multiple_of(16) && workspace_bytes(tiles) <= raw.bytes());
        let workspace = Region::new(raw.offset(), workspace_bytes(tiles), plan.bytes).unwrap();
        for slot in [Embed, RowIds, Z, Conv, G, Beta, Recurrent] {
            workspace.disjoint(region(slot)).unwrap();
        }
        // The convolution runs between the gates and the preparation.
        for slot in [Conv, Z, Embed, RowIds, Beta] {
            region(G).disjoint(region(slot)).unwrap();
        }
        for slot in [Conv, Recurrent] {
            assert!(
                region(slot).offset().is_multiple_of(16),
                "misaligned {slot:?}"
            );
        }
    }

    #[test]
    fn tiles_cover_the_rows_and_short_chunks_take_none() {
        assert_eq!(Chunk16::RECURRENCE_BLOCKS, 192);
        for rows in [0, 1, 15, MAX_ROWS + 1, usize::MAX] {
            assert!(Chunk16::prompt(rows).is_none());
        }
        for (rows, tiles) in [(16, 1), (17, 2), (33, 3), (2048, 128)] {
            let plan = Chunk16::prompt(rows).unwrap();
            assert_eq!(plan.prepare_blocks(), 16 * tiles);
            assert_eq!(workspace_bytes(plan.tiles), 241_664 * tiles);
        }
    }

    #[test]
    fn workspace_fits_both_target_arenas() {
        let capacity = NonZeroUsize::new(40_960).unwrap();
        for rows in [16, 17, 33, 512, 513, 1794, 2048] {
            let plan = Chunk16::prompt(rows).unwrap();
            for arena in [
                ArenaPlan::ordinary(rows, capacity).unwrap(),
                ArenaPlan::recorded(rows, capacity).unwrap(),
            ] {
                check_arena(&arena, plan.tiles);
            }
        }
    }
}
