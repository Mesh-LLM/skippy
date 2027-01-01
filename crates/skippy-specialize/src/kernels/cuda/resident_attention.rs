//! The attention layers.
mod launch;
mod prompt;
pub(super) mod state;

use std::num::NonZeroUsize;

/// Where a forward's rows start in the K/V cache.
#[derive(Clone, Copy)]
pub(super) struct RowPosition {
    pub(super) past: usize,
    pub(super) capacity: NonZeroUsize,
}
