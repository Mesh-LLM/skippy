//! The write (beta) and decay gates of a recurrent layer's rows.
use super::{
    record::RowPlanes,
    resident::{
        launch::{Chunk, Enqueue},
        scratch::Slot as S,
    },
};
use crate::kernels::{
    entry::Entry,
    gdn_prompt::{gate_grid, projects_gates},
    resident::layout::*,
};
use anyhow::{Result, ensure};

impl Enqueue<'_, '_, '_> {
    /// Whether the rows take the entries that fuse the input norm with the gates.
    pub(super) const fn fuses_gates(&self) -> bool {
        !projects_gates(self.rows)
    }

    /// The keys and decays of the rows, which a recorded verify keeps for its restore.
    pub(super) fn row_planes(&self) -> Result<RowPlanes> {
        match self.chunk {
            Chunk::Verify(record) => record.row_planes(self.layer),
            Chunk::Prompt | Chunk::Step => Ok(RowPlanes {
                keys: self.p(S::K)?,
                decay: self.p(S::Decay)?,
            }),
        }
    }

    pub(super) fn norm_and_gates(&self) -> Result<()> {
        const { assert!(HIDDEN == 5120 && VALUE_HEADS == 48) }
        let ptrs = [
            self.p(S::Embed)?,
            self.w(Tensor::Norm)?,
            self.w(Tensor::A)?,
            self.w(Tensor::B)?,
            self.w(Tensor::ALog)?,
            self.w(Tensor::DtBias)?,
            self.p(S::Norm)?,
            self.p(S::Beta)?,
            self.p(S::G)?,
            self.row_planes()?.decay,
        ];
        ensure!(
            ptrs[..4].iter().all(|p| p.is_multiple_of(16))
                && ptrs[4..].iter().all(|p| p.is_multiple_of(4)),
            "unaligned GDN norm and gate operands"
        );
        // The last scalar says that `ALog` and `DtBias` are FP32.
        self.run_grid(
            Entry::NormGatingNinfer,
            [VALUE_HEADS, self.rows],
            &ptrs,
            &[HIDDEN as u32, EPSILON.to_bits(), 1],
        )
    }

    /// Both gate projections of normalized prompt rows and their gates.
    pub(super) fn projected_gates(&self) -> Result<()> {
        self.launch(
            Entry::GdnAbTensor,
            gate_grid(self.rows),
            &[
                self.p(S::Norm)?,
                self.w(Tensor::A)?,
                self.w(Tensor::B)?,
                self.w(Tensor::ALog)?,
                self.w(Tensor::DtBias)?,
                self.p(S::Beta)?,
                self.p(S::G)?,
                self.p(S::Decay)?,
                self.p(S::Raw)?,
                self.scratch.gate_arrivals()?,
            ],
            // The projections enter the gates unrounded.
            &[u32::try_from(self.rows)?, 0],
            &[],
        )
    }
}
