//! Entries and grids of the attention over prompt chunks, which stage whole tiles of 64
//! keys. Shorter chunks take the exact causal reader.
use super::{entry::Entry, resident::layout::*};

/// Fewest rows that take these entries.
pub(super) const MIN_ROWS: usize = 9;
const TILE: usize = 64;

/// The reader of a value panel. A masked reader takes chunks that do not fill their
/// causal tiles.
pub(super) const fn panel_reader(rows: usize, past: usize) -> Entry {
    if rows.is_multiple_of(TILE) && past.is_multiple_of(TILE) {
        Entry::PromptPanelBalanced
    } else {
        Entry::PromptPanel
    }
}

pub(super) const fn reader_grid(rows: usize) -> [usize; 2] {
    [rows.div_ceil(TILE), QUERY_HEADS]
}

/// Blocks that prepare `heads` query or key heads, one per warp.
pub(super) const fn prepare_blocks(heads: usize) -> usize {
    heads.div_ceil(Entry::AttentionPreparePrompt.threads() as usize / 32)
}

/// Blocks that gate `count` channels, eight per thread.
pub(super) const fn gate_blocks(count: usize) -> usize {
    count.div_ceil(Entry::AttentionGatePrompt.threads() as usize * 8)
}

#[cfg(test)]
mod tests;
