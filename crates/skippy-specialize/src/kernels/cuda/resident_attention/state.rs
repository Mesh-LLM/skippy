use super::super::driver::Buffer;
use super::super::driver::Context;
use crate::kernels::resident::{Region, rope::TextRope};
use anyhow::{Context as _, Result, ensure};
use std::num::NonZeroUsize;

pub(in crate::kernels::cuda) const ROTARY_DIM: usize = 64;
pub(in crate::kernels::cuda) const THETA: f32 = 1e7;

pub(in crate::kernels::cuda) struct Rope<'ctx> {
    arena: Buffer<'ctx>,
    table_bytes: usize,
}

impl<'ctx> Rope<'ctx> {
    pub(in crate::kernels::cuda) fn allocation_bytes(capacity: NonZeroUsize) -> Result<usize> {
        capacity
            .get()
            .checked_mul(2 * ROTARY_DIM)
            .context("RoPE byte extent overflow")
    }

    pub(in crate::kernels::cuda) fn new(
        context: &'ctx Context,
        capacity: NonZeroUsize,
    ) -> Result<Self> {
        let bytes = Self::allocation_bytes(capacity)?;
        let table_bytes = bytes / 2;
        let arena = Buffer::new(context, bytes)?;
        let rope = TextRope::new(ROTARY_DIM, THETA)?;
        for past in (0..capacity.get()).step_by(2048) {
            let tables = rope.tables(past, (capacity.get() - past).min(2048))?;
            for (offset, words) in [(0, tables.cos), (table_bytes, tables.sin)] {
                let bytes: Vec<_> = words.into_iter().flat_map(u16::to_le_bytes).collect();
                arena.upload_at(offset + past * ROTARY_DIM, &bytes)?;
            }
        }
        Ok(Self { arena, table_bytes })
    }

    pub(in crate::kernels::cuda) fn at(&self, position: usize, rows: usize) -> Result<[u64; 2]> {
        ensure!(
            rows > 0
                && position
                    .checked_add(rows)
                    .is_some_and(|end| end <= self.table_bytes / ROTARY_DIM),
            "RoPE rows outside capacity"
        );
        let at = |base| {
            self.arena.address(Region::new(
                base + position * ROTARY_DIM,
                rows * ROTARY_DIM,
                self.table_bytes * 2,
            )?)
        };
        Ok([at(0)?, at(self.table_bytes)?])
    }
}
