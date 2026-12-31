//! A layer's MLP: gate and up projections, SwiGLU, and the down projection added to the
//! residual. The first layers hold NVFP4 weights and the last ones FP8.
use super::{
    launch::{Chunk, Enqueue},
    scratch::Slot as S,
};
use crate::kernels::{
    entry::Entry,
    grouped_projections::Group,
    resident::{draft::DRAFT_ROWS, layout::*, projections},
    step_projections, verify_projections,
    verify_projections::AddWidth,
};
use anyhow::Result;

impl Enqueue<'_, '_, '_> {
    /// The MLP of the rows in `PostNorm` over the residual in `PostSum`, into `Embed`.
    pub(in crate::kernels::cuda) fn mlp(&self) -> Result<()> {
        let nvfp4 = self.layer < NVFP4_LAYERS;
        match self.chunk {
            Chunk::Prompt if nvfp4 => self.nvfp4_prompt_mlp(),
            Chunk::Prompt => self.fp8_prompt_mlp(),
            Chunk::Step | Chunk::Verify(_) if nvfp4 => self.nvfp4_mlp(),
            Chunk::Step | Chunk::Verify(_) => self.fp8_mlp(),
        }
    }

    fn fp8_prompt_mlp(&self) -> Result<()> {
        if !self.fp8_swiglu()? {
            for projection in &projections::MLP {
                self.fp8(S::PostNorm, projection, HIDDEN)?;
            }
            self.silu()?;
        }
        self.fp8(S::MlpProduct, &projections::DOWN, INTERMEDIATE)?;
        self.add_down()
    }

    fn nvfp4_mlp(&self) -> Result<()> {
        use Tensor as T;
        let inverse = |tensor| {
            self.weights
                .nvfp4_inverse_weight_divisor(self.layer, tensor)
        };
        let gate_up = [
            self.p(S::PostNorm)?,
            self.w(T::Gate)?,
            self.w(T::GateScale)?,
            self.w(T::Up)?,
            self.w(T::UpScale)?,
            self.p(S::MlpProduct)?,
        ];
        let divisors = [inverse(T::GateWeight)?, inverse(T::UpWeight)?];
        let down = [
            self.p(S::MlpProduct)?,
            self.w(T::Down)?,
            self.w(T::DownScale)?,
            self.p(S::PostSum)?,
            self.p(S::Embed)?,
        ];
        let divisor = inverse(T::DownWeight)?;
        if let Chunk::Verify(_) = self.chunk {
            self.submit(&verify_projections::nvfp4_swiglu(
                self.rows, gate_up, divisors,
            )?)?;
            self.submit(&verify_projections::nvfp4_down(self.rows, down, divisor)?)
        } else {
            self.submit(&step_projections::nvfp4_swiglu(gate_up, divisors)?)?;
            self.submit(&step_projections::nvfp4_down(down, divisor)?)
        }
    }

    fn fp8_mlp(&self) -> Result<()> {
        match self.chunk {
            Chunk::Verify(_) if self.rows == DRAFT_ROWS => {
                self.submit(&verify_projections::fp8_swiglu([
                    self.p(S::PostNorm)?,
                    self.w(Tensor::Fp8Gate)?,
                    self.w(Tensor::Fp8GateScale)?,
                    self.w(Tensor::Fp8Up)?,
                    self.w(Tensor::Fp8UpScale)?,
                    self.program.silu_table(),
                    self.p(S::MlpGate)?,
                    self.p(S::MlpUp)?,
                    self.p(S::Raw)?,
                    self.p(S::MlpSilu)?,
                    self.p(S::Raw2)?,
                    self.p(S::MlpProduct)?,
                ])?)?;
            }
            Chunk::Verify(_) => {
                // Up may reuse the gate's FP32 plane; the gate's rounded plane stays live.
                self.separate_projections(&projections::MLP, S::PostNorm, S::Raw)?;
                self.silu()?;
            }
            Chunk::Prompt | Chunk::Step => {
                self.grouped_projections(Group::StepMlp, S::PostNorm, S::Raw)?;
                self.silu()?;
            }
        }
        self.project_and_add(
            AddWidth::K17408,
            S::MlpProduct,
            projections::DOWN.weights,
            [S::PostSum, S::Embed],
        )
    }

    pub(super) fn silu(&self) -> Result<()> {
        let count = self.rows * INTERMEDIATE;
        self.run(
            Entry::Silu,
            count.div_ceil(256),
            &[
                self.p(S::MlpGate)?,
                self.p(S::MlpUp)?,
                self.p(S::MlpProduct)?,
                self.p(S::Raw)?,
                self.p(S::MlpSilu)?,
                self.p(S::Raw2)?,
            ],
            &[count as u32],
        )
    }

    /// Add the separate down projection to the residual.
    pub(super) fn add_down(&self) -> Result<()> {
        let count = self.rows * HIDDEN;
        self.run(
            Entry::ResidualAdd,
            count.div_ceil(256),
            &[self.p(S::PostSum)?, self.p(S::MlpDown)?, self.p(S::Embed)?],
            &[count as u32],
        )
    }
}
