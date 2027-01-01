//! The device state of one request.
use super::round_graph::RoundGraphs;
use crate::kernels::{
    cuda::driver::{Buffer, Context},
    resident::{
        Region,
        state::{Cursor, ModelStateLayout},
    },
};
use anyhow::Result;
use std::num::NonZeroUsize;

/// The recurrent states and the K/V of every layer.
pub(super) struct State<'ctx> {
    pub(super) buffer: Buffer<'ctx>,
    pub(super) layout: ModelStateLayout,
}

impl State<'_> {
    pub(super) fn addresses(&self, [first, second]: [Region; 2]) -> Result<[u64; 2]> {
        Ok([self.buffer.address(first)?, self.buffer.address(second)?])
    }
}

pub(super) struct Session<'ctx> {
    // Dropped before the state, whose addresses its graphs hold.
    pub(super) round: RoundGraphs<'ctx>,
    pub(super) state: State<'ctx>,
    pub(super) cursor: Cursor,
    pub(super) capacity: NonZeroUsize,
}

impl<'ctx> Session<'ctx> {
    /// Allocate the state of `capacity` rows. The caller zeroes it before the first chunk.
    pub(super) fn allocate(context: &'ctx Context, capacity: NonZeroUsize) -> Result<Self> {
        let layout = ModelStateLayout::new(capacity)?;
        Ok(Self {
            round: RoundGraphs::default(),
            state: State {
                buffer: Buffer::new(context, layout.bytes)?,
                layout,
            },
            cursor: Cursor::new(capacity),
            capacity,
        })
    }
}
