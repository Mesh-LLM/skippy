//! Prompt NVFP4 MLP: activations are quantized to packed A4 planes, which tensor-map
//! entries multiply by the resident weights.
use super::{launch::Enqueue, scratch::Slot as S};
use crate::kernels::{
    cuda::driver::MapKind,
    entry::Entry,
    nvfp4_prefill,
    resident::layout::{Tensor as T, *},
};
use anyhow::{Result, ensure};

/// One NVFP4 projection of the separate path: `[codes, scales, input divisor, weight divisor]`.
type Projection = ([T; 4], S, S, [usize; 2]);

const GATE: [T; 4] = [T::Gate, T::GateScale, T::GateInput, T::GateWeight];
const UP: [T; 4] = [T::Up, T::UpScale, T::UpInput, T::UpWeight];
const DOWN: [T; 4] = [T::Down, T::DownScale, T::DownInput, T::DownWeight];

impl Enqueue<'_, '_, '_> {
    pub(super) fn nvfp4_prompt_mlp(&self) -> Result<()> {
        let [down_gain, down_factor] = self.nvfp4_scale(DOWN)?;
        let [gain, factor] = self.nvfp4_scale(GATE)?;
        ensure!(
            [gain, factor].map(f32::to_bits) == self.nvfp4_scale(UP)?.map(f32::to_bits),
            "gate and up need the same NVFP4 scales at layer {}",
            self.layer
        );
        let gate_up = nvfp4_prefill::gate_up(self.rows, factor, down_gain);
        if let Some(entry) = gate_up {
            self.nvfp4_quantize(S::PostNorm, HIDDEN, gain)?;
            self.nvfp4_gate_up(entry, factor, down_gain)?;
        } else {
            self.nvfp4((GATE, S::PostNorm, S::MlpGate, [HIDDEN, INTERMEDIATE]))?;
            self.nvfp4((UP, S::PostNorm, S::MlpUp, [HIDDEN, INTERMEDIATE]))?;
            self.silu()?;
        }
        let Some(entry) = nvfp4_prefill::down(self.rows) else {
            self.nvfp4((DOWN, S::MlpProduct, S::MlpDown, [INTERMEDIATE, HIDDEN]))?;
            return self.add_down();
        };
        let planes = if gate_up == Some(Entry::Nvfp4GateUpProductTable) {
            self.scratch.packed_product(self.rows)?
        } else {
            self.nvfp4_quantize(S::MlpProduct, INTERMEDIATE, down_gain)?;
            [self.p(S::Codes)?, self.p(S::Scales)?]
        };
        self.nvfp4_down(entry, planes, down_factor)
    }

    fn nvfp4_scale(&self, [_, _, input, weight]: [T; 4]) -> Result<[f32; 2]> {
        self.weights.nvfp4_scale(self.layer, [input, weight])
    }

    /// The fused gate and up projections and their SwiGLU, into `MlpProduct`. The
    /// product-table entry writes it already packed for the down projection.
    fn nvfp4_gate_up(&self, entry: Entry, factor: f32, down_gain: f32) -> Result<()> {
        let rows = self.rows;
        let [codes, scales] = [self.p(S::Codes)?, self.p(S::Scales)?];
        let out = self.p(S::MlpProduct)?;
        ensure!(
            out.is_multiple_of(16),
            "NVFP4 gate/up output is not 16-byte aligned"
        );
        let [tokens, channels] = nvfp4_prefill::gate_up_tile(entry);
        let [gate, gate_scales] = [self.w(T::Gate)?, self.w(T::GateScale)?];
        let [up, up_scales] = [self.w(T::Up)?, self.w(T::UpScale)?];
        let maps = &self.program.maps;
        let height = u32::try_from(tokens)?;
        let weight = |codes, scales| -> Result<[u64; 2]> {
            Ok([
                maps.map_bytes(
                    codes,
                    [INTERMEDIATE, HIDDEN / 2],
                    64,
                    MapKind::Nvfp4WeightCodes,
                )?,
                // One 8-row box is four 128 x 4 tiles, spanning a pair of 256-value groups.
                maps.map_bytes(
                    scales,
                    [2 * INTERMEDIATE.div_ceil(128) * (HIDDEN / 64), 256],
                    8,
                    MapKind::Nvfp4WeightScales,
                )?,
            ])
        };
        let activation_codes = maps.map_bytes(
            codes,
            [rows, HIDDEN / 2],
            height,
            MapKind::Nvfp4ActivationCodes,
        )?;
        let activation_scales = maps.map_bytes(
            scales,
            [rows, HIDDEN / 16],
            height,
            MapKind::Nvfp4ActivationScales,
        )?;
        let [gate_map, gate_scale_map] = weight(gate, gate_scales)?;
        let [up_map, up_scale_map] = weight(up, up_scales)?;
        let mut scalars = vec![
            rows as u32,
            INTERMEDIATE as u32,
            HIDDEN as u32,
            factor.to_bits(),
        ];
        if entry == Entry::Nvfp4GateUpProductTable {
            scalars.push(down_gain.to_bits());
        }
        self.run_with_maps(
            entry,
            [INTERMEDIATE / channels, rows.div_ceil(tokens)],
            &[codes, scales, gate, gate_scales, up, up_scales, out],
            &scalars,
            &[
                activation_codes,
                activation_scales,
                gate_map,
                gate_scale_map,
                up_map,
                up_scale_map,
                self.program.silu_table(),
            ],
        )
    }

    /// The down projection of packed `[codes, scales]` planes, added to the residual.
    fn nvfp4_down(&self, entry: Entry, [codes, scales]: [u64; 2], factor: f32) -> Result<()> {
        let rows = self.rows;
        let [residual, out] = [self.p(S::PostSum)?, self.p(S::Embed)?];
        ensure!(
            out.is_multiple_of(16) && residual.is_multiple_of(16),
            "NVFP4 down residual and output need 16-byte alignment"
        );
        let [weight, weight_scales] = [self.w(T::Down)?, self.w(T::DownScale)?];
        let maps = &self.program.maps;
        let descriptors = [
            maps.map_bytes(
                codes,
                [rows, INTERMEDIATE / 2],
                256,
                MapKind::Nvfp4ActivationCodes,
            )?,
            maps.map_bytes(
                scales,
                [rows, INTERMEDIATE / 16],
                256,
                MapKind::Nvfp4ActivationScales,
            )?,
            maps.map_bytes(
                weight,
                [HIDDEN, INTERMEDIATE / 2],
                128,
                MapKind::Nvfp4DownWeightCodes,
            )?,
            maps.map_bytes(
                weight_scales,
                [2 * (HIDDEN / 128) * (INTERMEDIATE / 64), 256],
                8,
                MapKind::Nvfp4WeightScales,
            )?,
        ];
        self.run_with_maps(
            entry,
            [HIDDEN / 128, rows.div_ceil(256)],
            &[codes, weight, scales, weight_scales, residual, out],
            &[
                rows as u32,
                HIDDEN as u32,
                INTERMEDIATE as u32,
                factor.to_bits(),
            ],
            &descriptors,
        )
    }

    /// One projection of row counts without a tensor-map entry.
    fn nvfp4(&self, (tensors, input, output, [width, channels]): Projection) -> Result<()> {
        let rows = self.rows;
        let [gain, factor] = self.nvfp4_scale(tensors)?;
        self.nvfp4_quantize(input, width, gain)?;
        let (entry, [columns, tokens]) = if rows == 1 {
            (Entry::Nvfp4Exact, [4, 1])
        } else {
            (Entry::Nvfp4Linear, [8, 16])
        };
        let [weight, scale, ..] = tensors;
        self.run_grid(
            entry,
            [channels.div_ceil(columns), rows.div_ceil(tokens)],
            &[
                self.p(S::Codes)?,
                self.w(weight)?,
                self.p(S::Scales)?,
                self.w(scale)?,
                self.p(output)?,
                self.p(S::Raw)?,
            ],
            &[rows as u32, channels as u32, width as u32, factor.to_bits()],
        )
    }

    fn nvfp4_quantize(&self, input: S, width: usize, gain: f32) -> Result<()> {
        // One thread quantizes a group of 16 values.
        self.run(
            Entry::Nvfp4QuantPacked,
            (self.rows * width / 16).div_ceil(256),
            &[
                self.p(input)?,
                self.p(S::Codes)?,
                self.p(S::Scales)?,
                self.p(S::Effective)?,
            ],
            &[self.rows as u32, width as u32, gain.to_bits()],
        )
    }
}
