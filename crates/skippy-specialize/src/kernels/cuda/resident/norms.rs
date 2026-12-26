//! RMS norms of the hidden rows.
use super::{
    launch::{Chunk, Enqueue},
    scratch::Slot,
};
use crate::kernels::{entry::Entry, resident::layout::*};
use anyhow::Result;

const DIMS: [u32; 2] = [HIDDEN as u32, EPSILON.to_bits()];

impl Enqueue<'_, '_, '_> {
    /// The input norm of the hidden rows, into `output`. A decoded row's entry also
    /// copies its input to `copy`, which may be the input itself.
    pub(in crate::kernels::cuda) fn input_norm(&self, copy: Slot, output: Slot) -> Result<()> {
        self.layer_norm(Slot::Embed, Tensor::Norm, copy, output)
    }

    /// The norm between a layer's first block and its MLP.
    pub(in crate::kernels::cuda) fn post_norm(&self) -> Result<()> {
        self.layer_norm(
            Slot::PostSum,
            Tensor::PostNorm,
            Slot::PostSum,
            Slot::PostNorm,
        )
    }

    fn layer_norm(&self, input: Slot, weight: Tensor, copy: Slot, output: Slot) -> Result<()> {
        match self.chunk {
            Chunk::Prompt => self.run(
                Entry::LayerNormPromptPairs,
                self.rows,
                &[self.p(input)?, self.w(weight)?, self.p(output)?],
                &DIMS,
            ),
            Chunk::Step | Chunk::Verify(_) => {
                self.indexed_norm(Entry::DecodeNormShort, input, weight, 0, [copy, output])
            }
        }
    }

    /// The final norm of hidden row `row` alone, into the first row of `Norm`.
    pub(super) fn final_norm(&self, row: usize) -> Result<()> {
        let entry = match self.chunk {
            Chunk::Prompt => Entry::EmbedNorm,
            Chunk::Step | Chunk::Verify(_) => Entry::DecodeNormShort,
        };
        Self { rows: 1, ..*self }.indexed_norm(
            entry,
            Slot::Embed,
            Tensor::FinalNorm,
            row,
            [Slot::NormCopy, Slot::Norm],
        )
    }

    /// The final norm of every row.
    pub(super) fn final_norms(&self) -> Result<()> {
        self.indexed_norm(
            Entry::DecodeNormShort,
            Slot::Embed,
            Tensor::FinalNorm,
            0,
            [Slot::NormCopy, Slot::Norm],
        )
    }

    /// Norm `self.rows` rows of `input` from row `first`.
    fn indexed_norm(
        &self,
        entry: Entry,
        input: Slot,
        weight: Tensor,
        first: usize,
        [copy, output]: [Slot; 2],
    ) -> Result<()> {
        // Row IDs hold the identity mapping of every scratch row.
        let ids = self.p(Slot::RowIds)? + u64::try_from(first * size_of::<u32>())?;
        self.run(
            entry,
            self.rows,
            &[
                self.p(input)?,
                ids,
                self.w(weight)?,
                self.p(copy)?,
                self.p(output)?,
                self.p(Slot::Raw)?,
            ],
            &DIMS,
        )
    }
}
