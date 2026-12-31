//! FP8 projections of decoded and recorded rows, which read BF16 activations, and the
//! projection that ends a layer's first block.
use super::{
    launch::{Chunk, Enqueue},
    scratch::Slot,
};
use crate::kernels::{
    entry::Entry,
    grouped_projections::Group,
    resident::{
        draft::DRAFT_ROWS,
        layout::*,
        projections::{Fp8Projection, HEAD},
    },
    step_projections, verify_projections,
    verify_projections::AddWidth,
};
use anyhow::Result;

impl Enqueue<'_, '_, '_> {
    /// The projections of `group` for two to five recorded rows. Five rows take one
    /// launch. `raw` holds the FP32 rows of the last projection.
    pub(in crate::kernels::cuda) fn recorded_projections(
        &self,
        group: Group,
        input: Slot,
        raw: Slot,
    ) -> Result<()> {
        if self.rows == DRAFT_ROWS {
            self.grouped_projections(group, input, raw)
        } else {
            self.separate_projections(group.projections(), input, raw)
        }
    }

    pub(super) fn separate_projections(
        &self,
        projections: &[Fp8Projection],
        input: Slot,
        raw: Slot,
    ) -> Result<()> {
        projections.iter().try_for_each(|projection| {
            let [weight, scale] = projection.weights;
            self.submit(&verify_projections::project(
                self.rows,
                projection.channels,
                [
                    self.p(input)?,
                    self.w(weight)?,
                    self.w(scale)?,
                    self.p(projection.output)?,
                    self.p(raw)?,
                ],
            )?)
        })
    }

    /// One launch of all of the group's projections.
    pub(in crate::kernels::cuda) fn grouped_projections(
        &self,
        group: Group,
        input: Slot,
        raw: Slot,
    ) -> Result<()> {
        let planes = group
            .projections()
            .iter()
            .map(|projection| {
                let [weight, scale] = projection.weights;
                Ok([self.w(weight)?, self.w(scale)?, self.p(projection.output)?])
            })
            .collect::<Result<Vec<_>>>()?;
        self.submit(&group.launch(self.p(input)?, &planes, self.p(raw)?)?)
    }

    /// Project decoded or recorded rows to the hidden width and add their residual.
    pub(super) fn project_and_add(
        &self,
        width: AddWidth,
        input: Slot,
        [weight, scale]: [Tensor; 2],
        [residual, output]: [Slot; 2],
    ) -> Result<()> {
        let ptrs = [
            self.p(input)?,
            self.w(weight)?,
            self.w(scale)?,
            self.p(residual)?,
            self.p(output)?,
        ];
        self.submit(&match self.chunk {
            Chunk::Verify(_) => verify_projections::project_and_add(self.rows, width, ptrs)?,
            Chunk::Prompt | Chunk::Step => step_projections::project_and_add(width, ptrs)?,
        })
    }

    /// Project the gated rows of the layer's first block, add the hidden rows into
    /// `PostSum` and normalize the sum for the MLP.
    pub(in crate::kernels::cuda) fn finish_first_block(&self, weights: [Tensor; 2]) -> Result<()> {
        const { assert!(INNER == QUERY_INNER) }
        match self.chunk {
            Chunk::Prompt if self.fp8_projected_sum(weights, INNER)? => {}
            Chunk::Prompt => {
                let projection = Fp8Projection {
                    weights,
                    output: Slot::Out,
                    channels: HIDDEN,
                };
                self.fp8(Slot::Gated, &projection, INNER)?;
                return self.add_and_post_norm();
            }
            Chunk::Step | Chunk::Verify(_) => self.project_and_add(
                AddWidth::K6144,
                Slot::Gated,
                weights,
                [Slot::Embed, Slot::PostSum],
            )?,
        }
        self.post_norm()
    }

    /// The vocabulary projection of the first row of `Norm`.
    pub(super) fn a16_head(&self) -> Result<()> {
        let [weight, scale] = HEAD.weights;
        self.submit(&step_projections::head([
            self.p(Slot::Norm)?,
            self.w(weight)?,
            self.w(scale)?,
            self.p(Slot::Logits)?,
            self.p(Slot::HeadRaw)?,
        ])?)
    }

    /// Vocabulary projections of every row of `Norm` into `logits`.
    pub(super) fn a16_heads(&self, logits: u64) -> Result<()> {
        let [weight, scale] = HEAD.weights;
        self.submit(&verify_projections::project(
            self.rows,
            HEAD.channels,
            [
                self.p(Slot::Norm)?,
                self.w(weight)?,
                self.w(scale)?,
                logits,
                self.p(Slot::Raw)?,
            ],
        )?)
    }

    /// The sum and norm of separately projected prompt rows.
    fn add_and_post_norm(&self) -> Result<()> {
        self.run(
            Entry::ResidualNormPromptPairs,
            self.rows,
            &[
                self.p(Slot::Embed)?,
                self.p(Slot::Out)?,
                self.w(Tensor::PostNorm)?,
                self.p(Slot::PostSum)?,
                self.p(Slot::PostNorm)?,
            ],
            &[HIDDEN as u32, EPSILON.to_bits()],
        )
    }
}
