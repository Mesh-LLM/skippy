//! The vocabulary head: final norm, projection and greedy selection.
use super::{
    super::driver::Buffer,
    launch::{Chunk, Enqueue},
    scratch::Slot,
};
use crate::kernels::{
    entry::Entry,
    resident::{
        arena::{GREEDY_TILES, MAX_ROWS, SELECTION_BYTES},
        draft::DRAFT_ROWS,
        layout::*,
    },
};
use anyhow::{Result, ensure};

/// The logits and selections of every recorded row.
#[derive(Clone, Copy)]
pub(in crate::kernels::cuda) struct RowSelections<'a, 'ctx> {
    pub(in crate::kernels::cuda) logits: &'a Buffer<'ctx>,
    pub(in crate::kernels::cuda) results: &'a Buffer<'ctx>,
}

impl Enqueue<'_, '_, '_> {
    /// Select the token after the last row, into `GreedyResult`.
    pub(in crate::kernels::cuda) fn select_last(&self) -> Result<()> {
        self.final_norm(self.rows - 1)?;
        match self.chunk {
            // A short prompt chunk's head reads A8 activations, as its body does.
            Chunk::Prompt if self.rows < MAX_ROWS => self.fp8_head()?,
            Chunk::Prompt | Chunk::Step | Chunk::Verify(_) => self.a16_head()?,
        }
        self.select_row()
    }

    /// Select the token after every row, into `selections`.
    pub(in crate::kernels::cuda) fn select_every(
        &self,
        selections: RowSelections<'_, '_>,
    ) -> Result<()> {
        if self.rows == DRAFT_ROWS && self.scratch.holds_recorded_logits()? {
            return self.select_five(selections);
        }
        (0..self.rows).try_for_each(|row| {
            self.final_norm(row)?;
            self.a16_head()?;
            self.select_row()?;
            // SAFETY: the scratch and both outputs outlive the drain that ends this forward.
            unsafe {
                self.stream.copy(
                    self.scratch_at(Slot::GreedyResult)?,
                    (selections.results, row * SELECTION_BYTES),
                    SELECTION_BYTES,
                )?;
                self.stream.copy(
                    self.scratch_at(Slot::Logits)?,
                    (selections.logits, row * VOCAB * 2),
                    VOCAB * 2,
                )
            }
        })
    }

    fn select_five(&self, selections: RowSelections<'_, '_>) -> Result<()> {
        const {
            assert!(DRAFT_ROWS == 5 && VOCAB == 248_320);
            assert!(GREEDY_TILES == 243 && SELECTION_BYTES == 16);
            assert!(GREEDY_TILES * SELECTION_BYTES <= VOCAB * size_of::<f32>());
        }
        ensure!(
            selections.results.bytes() >= DRAFT_ROWS * SELECTION_BYTES
                && selections.logits.bytes() >= DRAFT_ROWS * VOCAB * 2,
            "short grouped selection output"
        );
        let logits = selections.logits.pointer();
        self.final_norms()?;
        self.a16_heads(logits)?;
        // The projection's FP32 rows are dead once it completes.
        let partials = self.p(Slot::Raw)?;
        self.run_grid(
            Entry::GreedyRowsTiles,
            [GREEDY_TILES, DRAFT_ROWS],
            &[logits, partials],
            &[VOCAB as u32],
        )?;
        self.run_grid(
            Entry::GreedyRowsFinish,
            [1, DRAFT_ROWS],
            &[partials, selections.results.pointer()],
            &[GREEDY_TILES as u32],
        )
    }

    /// The greedy token of `Logits`, into `GreedyResult`.
    fn select_row(&self) -> Result<()> {
        let partials = self.p(Slot::GreedyPartials)?;
        self.run(
            Entry::GreedyTiles,
            GREEDY_TILES,
            &[self.p(Slot::Logits)?, partials],
            &[VOCAB as u32],
        )?;
        self.run(
            Entry::GreedyFinish,
            1,
            &[partials, self.p(Slot::GreedyResult)?],
            &[GREEDY_TILES as u32],
        )
    }
}
