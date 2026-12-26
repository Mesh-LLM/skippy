//! Prompt FP8 projections: activations are quantized to A8 once per shared input, then
//! multiplied by the exact, native or TMA entries, or by the fused SwiGLU.
use super::{launch::Enqueue, scratch::Slot};
use crate::kernels::{
    entry::Entry,
    fp8_prefill::{self, SEGMENTED_ATTENTION_BLOCKS, WAVE_BLOCKS, WAVE_SHARED_TILES},
    resident::{
        arena::MAX_ROWS,
        layout::*,
        projections::{self, Fp8Projection},
    },
};
use anyhow::{Result, ensure};

/// Device addresses of the quantized rows and of their scales.
#[derive(Clone, Copy)]
struct Quantized {
    codes: u64,
    scales: u64,
}

impl Enqueue<'_, '_, '_> {
    /// Project the gated rows and add the residual, writing only `PostSum`. `false` when
    /// the rows do not fill the projection's tiles.
    pub(super) fn fp8_projected_sum(
        &self,
        [weight, scale]: [Tensor; 2],
        width: usize,
    ) -> Result<bool> {
        let shape = [self.rows, HIDDEN, width];
        if !matches!(shape, [512 | 1024 | 2048, 5120, 6144]) {
            return Ok(false);
        }
        let sum = self.p(Slot::PostSum)?;
        let residual = self.p(Slot::Embed)?;
        let weight_scale = self.w(scale)?;
        let aligned = [
            self.p(Slot::Codes)?,
            self.w(weight)?,
            self.p(Slot::Out)?,
            sum,
            residual,
        ]
        .into_iter()
        .all(|p| p != 0 && p.is_multiple_of(16))
            && weight_scale.is_multiple_of(4);
        let (parent, grid) = fp8_prefill::projection(shape, aligned);
        let Some([tokens, _]) = parent
            .fp8_tma_boxes()
            .filter(|_| parent.fp8_weight_in_arena())
        else {
            return Ok(false);
        };
        let input = self.fp8_quantize(Slot::Gated, width)?;
        let map_a = self
            .program
            .maps
            .map(input.codes, [self.rows, width], tokens.into())?;
        let map_w = self.weights.fp8_large_map(self.layer, weight)?;
        self.run_grid(
            Entry::Fp8TmaPackedAddK6144,
            grid,
            &[input.scales, weight_scale, sum, residual, map_a, map_w],
            &shape.map(|x| x as u32),
        )?;
        Ok(true)
    }

    fn fp8_quantize(&self, input: Slot, width: usize) -> Result<Quantized> {
        let codes = self.p(Slot::Codes)?;
        let scales = self.p(Slot::Scales)?;
        let input = self.p(input)?;
        let entry = match width {
            5120 | 6144 => {
                ensure!(
                    input.is_multiple_of(16) && codes.is_multiple_of(8),
                    "unaligned FP8 quantize operands"
                );
                Entry::Fp8QuantRowsCorrected
            }
            17408 => Entry::Fp8QuantRows,
            _ => anyhow::bail!("unsupported FP8 activation width {width}"),
        };
        self.run(entry, self.rows, &[input, codes, scales], &[width as u32])?;
        Ok(Quantized { codes, scales })
    }

    /// The Q, K and V projections of the layer's normalized rows.
    pub(in crate::kernels::cuda) fn fp8_attention(&self) -> Result<()> {
        if self.rows == MAX_ROWS
            && let Some(args) = self.segmented_arguments(&projections::ATTENTION)?
        {
            return self.run(Entry::Fp8TmaQkv, SEGMENTED_ATTENTION_BLOCKS, &args, &[]);
        }
        self.fp8_shared(&projections::ATTENTION)
    }

    /// The QKV and Z projections of the layer's normalized rows.
    pub(in crate::kernels::cuda) fn fp8_gdn(&self) -> Result<()> {
        if self.rows == MAX_ROWS
            && let Some(mut args) = self.segmented_arguments(&projections::GDN)?
        {
            args.push(self.w(Tensor::Qkv)?);
            return self.run(
                Entry::Fp8TmaWave,
                WAVE_BLOCKS,
                &args,
                &[u32::try_from(WAVE_SHARED_TILES)?],
            );
        }
        self.fp8_shared(&projections::GDN)
    }

    /// Projections of the normalized rows, which are quantized once for all of them.
    fn fp8_shared(&self, projections: &[Fp8Projection]) -> Result<()> {
        let quantized = self.fp8_quantize(Slot::Norm, HIDDEN)?;
        projections
            .iter()
            .try_for_each(|projection| self.fp8_quantized(quantized, projection, HIDDEN))
    }

    /// Quantize a full chunk and list the arguments of the launch that runs all of
    /// `projections` as one grid: the activation scales and map, then each projection's
    /// scale, output and weight map. `None` when a plane is not 16-byte aligned.
    fn segmented_arguments(&self, projections: &[Fp8Projection]) -> Result<Option<Vec<u64>>> {
        let mut planes = vec![self.p(Slot::Codes)?];
        for projection in projections {
            let [weight, _] = projection.weights;
            planes.extend([self.w(weight)?, self.p(projection.output)?]);
        }
        if !planes.iter().all(|plane| plane.is_multiple_of(16)) {
            return Ok(None);
        }
        let input = self.fp8_quantize(Slot::Norm, HIDDEN)?;
        let map = self
            .program
            .maps
            .map(input.codes, [self.rows, HIDDEN], 128)?;
        let mut args = vec![input.scales, map];
        for projection in projections {
            let [weight, scale] = projection.weights;
            let matrix = self.weights.fp8_large_map(self.layer, weight)?;
            args.extend([self.w(scale)?, self.p(projection.output)?, matrix]);
        }
        Ok(Some(args))
    }

    pub(super) fn fp8(&self, input: Slot, projection: &Fp8Projection, width: usize) -> Result<()> {
        let quantized = self.fp8_quantize(input, width)?;
        self.fp8_quantized(quantized, projection, width)
    }

    /// The vocabulary projection of the first row of `Norm`.
    pub(super) fn fp8_head(&self) -> Result<()> {
        let e = Self { rows: 1, ..*self };
        let [codes, scales] = [self.p(Slot::Codes)?, self.p(Slot::Scales)?];
        let ptrs = [self.p(Slot::Norm)?, codes, scales];
        e.run(Entry::Fp8Quant, 1, &ptrs, &[HIDDEN as u32])?;
        e.fp8_quantized(Quantized { codes, scales }, &projections::HEAD, HIDDEN)
    }

    fn fp8_quantized(
        &self,
        Quantized { codes, scales }: Quantized,
        &Fp8Projection {
            weights: [weight_tensor, scale],
            output,
            channels,
        }: &Fp8Projection,
        width: usize,
    ) -> Result<()> {
        let rows = self.rows;
        let [weight, out] = [self.w(weight_tensor)?, self.p(output)?];
        let aligned = [codes, weight, out].iter().all(|p| p.is_multiple_of(16));
        let shape = [rows, channels, width];
        let (entry, grid) = fp8_prefill::projection(shape, aligned);
        let dims = shape.map(|x| x as u32);
        if let Some([tokens, columns]) = entry.fp8_tma_boxes() {
            let maps = &self.program.maps;
            let map_a = maps.map(codes, [rows, width], tokens.into())?;
            let map_w = if entry.fp8_weight_in_arena() {
                self.weights.fp8_large_map(self.layer, weight_tensor)?
            } else {
                maps.map(weight, [channels, width], columns.into())?
            };
            // A null FP32 plane: only the rounded output is written.
            let ptrs = [scales, self.w(scale)?, out, 0, map_a, map_w];
            return self.run_grid(entry, grid, &ptrs, &dims);
        }
        let ptrs = [
            codes,
            weight,
            scales,
            self.w(scale)?,
            out,
            self.p(if matches!(output, Slot::Logits) {
                Slot::HeadRaw
            } else {
                Slot::Raw
            })?,
        ];
        self.run_grid(entry, grid, &ptrs, &dims)
    }

    /// Fused gate/up SwiGLU into `MlpProduct` of an FP8 MLP layer. `false` when too few
    /// rows need the separate projections.
    pub(super) fn fp8_swiglu(&self) -> Result<bool> {
        use Slot as S;
        use Tensor as T;
        let rows = self.rows;
        let Some((entry, grid)) = fp8_prefill::swiglu(rows) else {
            return Ok(false);
        };
        let Quantized { codes, scales } = self.fp8_quantize(S::PostNorm, HIDDEN)?;
        let [gate, up] = [self.w(T::Fp8Gate)?, self.w(T::Fp8Up)?];
        let [gate_scales, up_scales] = [self.w(T::Fp8GateScale)?, self.w(T::Fp8UpScale)?];
        let out = self.p(S::MlpProduct)?;
        let dims = [rows, INTERMEDIATE, HIDDEN].map(|x| x as u32);
        if let Some([tokens, channels]) = entry.fp8_swiglu_boxes() {
            let maps = &self.program.maps;
            let ptrs = [
                gate_scales,
                up_scales,
                scales,
                out,
                maps.map(codes, [rows, HIDDEN], tokens.into())?,
                maps.map(gate, [INTERMEDIATE, HIDDEN], channels.into())?,
                maps.map(up, [INTERMEDIATE, HIDDEN], channels.into())?,
            ];
            self.run_grid(entry, grid, &ptrs, &dims)?;
        } else {
            let ptrs = [codes, gate, gate_scales, up, up_scales, scales, out];
            self.run_grid(entry, grid, &ptrs, &dims)?;
        }
        Ok(true)
    }
}
