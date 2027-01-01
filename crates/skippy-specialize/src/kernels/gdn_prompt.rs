//! Grids of the entries that only prompt chunks of a recurrent layer take.
pub(super) mod chunk16;
#[cfg(test)]
mod tests;

use super::{
    entry::Entry,
    resident::{arena::MAX_ROWS, layout::*},
};
use std::ops::RangeInclusive;

/// Rows of a chunk whose convolution takes the SiLU table entry.
pub(super) const CONV_ROWS: RangeInclusive<usize> = 9..=MAX_ROWS;
/// Most rows whose input norm and gates share one launch.
const FUSED_GATE_ROWS: usize = 8;
/// Rows that one convolution block covers.
const CONV_TILE: usize = 8;

/// Blocks of the convolution. Each thread covers a pair of channels.
pub(super) const fn conv_blocks(rows: usize) -> usize {
    rows.div_ceil(CONV_TILE) * (QKV / 2 / Entry::ConvTemporal.threads() as usize)
}

/// Blocks of the gated norm. Each warp normalizes one head of one row.
pub(super) const fn gated_norm_blocks(groups: usize) -> usize {
    groups.div_ceil(Entry::GatedNormPrompt.threads() as usize / 32)
}

/// Whether the gate projections of `rows` rows get their own launch.
pub(super) const fn projects_gates(rows: usize) -> bool {
    rows > FUSED_GATE_ROWS
}

/// Grid of the gate projections: row tiles, value-head tiles, and the parts of the hidden
/// width whose partial products the last arrival sums.
pub(super) const fn gate_grid(rows: usize) -> [usize; 3] {
    const { assert!(VALUE_HEADS == 48) }
    [rows.div_ceil(128), 3, if rows <= 1024 { 8 } else { 4 }]
}

/// Bytes of the arrival counters, one for each tile.
pub(super) const fn gate_arrival_bytes(rows: usize) -> usize {
    let [tiles, heads, _] = gate_grid(rows);
    tiles * heads * size_of::<u32>()
}
