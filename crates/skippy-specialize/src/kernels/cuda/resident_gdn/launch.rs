//! One recurrent layer's first block.
use super::{
    super::driver::Buffer,
    record::RowPlanes,
    resident::{
        launch::{Chunk, Enqueue},
        scratch::Slot as S,
    },
};
use crate::kernels::{
    entry::Entry,
    gdn_prompt::{chunk16::Chunk16, gated_norm_blocks},
    gdn_transition,
    grouped_projections::Group,
    resident::{Region, draft::DRAFT_ROWS, layout::*},
};
use anyhow::{Result, ensure};

const _: () = assert!(KEY_HEADS == 16 && VALUE_HEADS == 48 && WIDTH == 128);

impl Enqueue<'_, '_, '_> {
    /// Advance the layer's `[history, recurrent]` state over the rows, and leave their
    /// residual sum in `PostSum` and its norm in `PostNorm`.
    pub(in crate::kernels::cuda) fn gdn(
        &self,
        state: &Buffer<'_>,
        [history, recurrent]: [Region; 2],
    ) -> Result<()> {
        if self.fuses_gates() {
            self.norm_and_gates()?;
        } else {
            self.input_norm(S::NormCopy, S::Norm)?;
        }
        match self.chunk {
            Chunk::Step => {
                self.fused_convolution(Entry::ConvDecodeWarp4, state.address(history)?)?;
            }
            Chunk::Prompt if self.rows == 1 => {
                self.fused_convolution(Entry::ConvDecode, state.address(history)?)?;
            }
            Chunk::Prompt => {
                self.fp8_gdn()?;
                if !self.fuses_gates() {
                    self.projected_gates()?;
                }
                self.prompt_convolution(state, history)?;
            }
            Chunk::Verify(record) => {
                self.recorded_projections(Group::FiveGdn, S::Norm, S::ConvRaw)?;
                self.recorded_convolution(record, state.address(history)?)?;
            }
        }
        self.recurrence(state.address(recurrent)?)?;
        self.gated_norm()?;
        self.finish_first_block([Tensor::GdnOut, Tensor::GdnOutScale])
    }

    /// Advance the recurrent state from the convolved rows and their gates.
    fn recurrence(&self, state: u64) -> Result<()> {
        if let Chunk::Prompt = self.chunk
            && let Some(plan) = Chunk16::prompt(self.rows)
        {
            return self.chunked_recurrence(plan, state);
        }
        let RowPlanes { keys, decay } = self.row_planes()?;
        let conv = self.p(S::Conv)?;
        let ptrs = [
            self.p(S::Q)?,
            keys,
            conv,
            self.p(S::Beta)?,
            decay,
            state,
            self.p(S::Recurrent)?,
            self.p(S::RecurrentRaw)?,
        ];
        ensure!(
            [ptrs[0], keys, state].iter().all(|p| p.is_multiple_of(16)) && conv.is_multiple_of(4),
            "unaligned GDN recurrence operands"
        );
        let rows = u32::try_from(self.rows)?;
        let dims = [rows, KEY_HEADS as u32, VALUE_HEADS as u32, WIDTH as u32];
        let head_rows = self.rows * KEY_HEADS;
        let grid = [VALUE_HEADS, 1, WIDTH / 16];
        let queries = [conv, ptrs[0], keys];
        match self.chunk {
            Chunk::Prompt => {
                self.run(Entry::QkRows, head_rows.div_ceil(8), &queries, &dims)?;
                self.launch(Entry::RecurrentNinfer, grid, &ptrs, &dims, &[])
            }
            Chunk::Step => self.run(
                Entry::GdnTransitionOne,
                gdn_transition::BLOCKS,
                &ptrs,
                &[rows],
            ),
            Chunk::Verify(record) => {
                let [pre_state, delta] = record.recurrence_outputs(self.layer)?;
                if self.rows == DRAFT_ROWS {
                    let mut all = Vec::from(ptrs);
                    all.extend([pre_state, delta]);
                    let entry = Entry::GdnTransitionFive;
                    return self.run(entry, gdn_transition::BLOCKS, &all, &[rows]);
                }
                self.run(Entry::Qk, head_rows, &queries, &dims)?;
                let entry = Entry::RecurrentNinferRecord;
                self.launch(entry, grid, &ptrs, &dims, &[pre_state, delta])
            }
        }
    }

    /// The recurrence of a long prompt chunk, in blocks of 16 rows. The preparation
    /// stages normalized queries and keys and the blocks' matrices in `Raw`.
    fn chunked_recurrence(&self, plan: Chunk16, state: u64) -> Result<()> {
        let workspace = self.p(S::Raw)?;
        let conv = self.p(S::Conv)?;
        let dims = [u32::try_from(self.rows)?];
        self.run(
            Entry::Chunk16Prepare,
            plan.prepare_blocks(),
            &[conv, self.p(S::Beta)?, self.p(S::G)?, workspace],
            &dims,
        )?;
        self.run(
            Entry::Chunk16Recurrence,
            Chunk16::RECURRENCE_BLOCKS,
            &[workspace, conv, state, self.p(S::Recurrent)?],
            &dims,
        )
    }

    /// Normalize each head of the recurrence's rows and gate it by the SiLU of `Z`.
    fn gated_norm(&self) -> Result<()> {
        let groups = self.rows * VALUE_HEADS;
        let mut ptrs = vec![
            self.p(S::Recurrent)?,
            self.p(S::Z)?,
            self.w(Tensor::GatedNorm)?,
            self.p(S::Gated)?,
        ];
        let (entry, blocks) = if self.fuses_gates() {
            (Entry::GatedNormNinfer, groups.div_ceil(4))
        } else {
            ptrs.push(self.program.silu_table());
            (Entry::GatedNormPrompt, gated_norm_blocks(groups))
        };
        self.run(entry, blocks, &ptrs, &[groups as u32, EPSILON.to_bits()])
    }
}
