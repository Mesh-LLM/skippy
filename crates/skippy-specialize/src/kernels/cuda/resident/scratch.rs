//! The target forward's scratch allocation.
use super::super::driver::{Buffer, Context};
use crate::kernels::resident::{
    Region,
    arena::{ArenaPlan, SELECTION_BYTES},
};
use anyhow::{Context as _, Result, ensure};

pub(in crate::kernels::cuda) use crate::kernels::resident::arena::Slot;

pub(in crate::kernels::cuda) struct Scratch<'ctx> {
    pub(in crate::kernels::cuda) buffer: Buffer<'ctx>,
    plan: ArenaPlan,
}

impl<'ctx> Scratch<'ctx> {
    /// Allocate the planes for chunks of up to `rows` rows, with the row IDs and the zero
    /// arrival counters that launches expect to find there.
    pub(in crate::kernels::cuda) fn allocate(
        context: &'ctx Context,
        plan: ArenaPlan,
        rows: usize,
    ) -> Result<Self> {
        let scratch = Self {
            buffer: Buffer::new(context, plan.bytes)?,
            plan,
        };
        let ids: Vec<_> = (0..u32::try_from(rows)?).collect();
        scratch.upload(Slot::RowIds, &ids)?;
        if let Some(arrivals) = scratch.plan.gate_arrivals {
            let zeros = vec![0; arrivals.bytes()];
            scratch.buffer.upload_at(arrivals.offset(), &zeros)?;
        }
        Ok(scratch)
    }

    pub(in crate::kernels::cuda) fn region(&self, slot: Slot) -> Result<Region> {
        self.plan.region(slot)
    }

    /// The partials of a split attention reader, which needs `bytes` of them.
    pub(in crate::kernels::cuda) fn attention_partials(&self, bytes: usize) -> Result<u64> {
        let region = self.plan.attention_partials;
        ensure!(
            bytes <= region.bytes(),
            "attention partials exceed their workspace"
        );
        self.buffer.address(region)
    }

    /// The arrival counters of the projected gates, zero between launches.
    pub(in crate::kernels::cuda) fn gate_arrivals(&self) -> Result<u64> {
        let region = self
            .plan
            .gate_arrivals
            .context("no gate arrival counters")?;
        self.buffer.address(region)
    }

    pub(in crate::kernels::cuda) fn ptr(&self, slot: Slot) -> Result<u64> {
        self.buffer.address(self.region(slot)?)
    }

    /// The code and scale planes of a product that gate and up write already packed.
    pub(in crate::kernels::cuda) fn packed_product(&self, rows: usize) -> Result<[u64; 2]> {
        let [codes, scales] = self.plan.packed_product(rows)?;
        Ok([self.buffer.address(codes)?, self.buffer.address(scales)?])
    }

    /// Whether `Raw` holds the FP32 logits of every recorded row at once.
    pub(in crate::kernels::cuda) fn holds_recorded_logits(&self) -> Result<bool> {
        self.plan.holds_recorded_logits()
    }

    pub(in crate::kernels::cuda) fn upload(&self, slot: Slot, words: &[u32]) -> Result<()> {
        let region = self.region(slot)?;
        let bytes: Vec<_> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
        Region::new(0, bytes.len(), region.bytes())?;
        self.buffer.upload_at(region.offset(), &bytes)
    }

    /// The record of the last single-row selection.
    pub(in crate::kernels::cuda) fn selection(&self) -> Result<[u8; SELECTION_BYTES]> {
        let mut record = [0; SELECTION_BYTES];
        let offset = self.region(Slot::GreedyResult)?.offset();
        self.buffer.download_at(offset, &mut record)?;
        Ok(record)
    }
}
