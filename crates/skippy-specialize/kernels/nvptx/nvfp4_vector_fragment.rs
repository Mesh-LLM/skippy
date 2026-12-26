// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer dc60e8e9, src/ops/linear/kernels/nvfp4/nvfp4_a4_tma.cuh.
// Modification notice: keep Skippy's K128 tile and two paired scale slots.
// Broadcast scale loads across each quad and encode row offsets in LDSM.
use super::{Acc, Origin, Tile};
use crate::nvfp4_linear::mma_nvfp4;
use core::arch::asm;

#[derive(Clone, Copy)]
pub(crate) struct Lanes {
    a: u32,
    pub(super) b: u32,
    sa: u32,
    pub(super) sb: u32,
}

pub(crate) type Activation = ([u32; 4], u32);
pub(crate) type Weight = ([u32; 2], u32);

#[inline(always)]
pub(crate) fn accumulate_loaded(
    ([a, b, c, d], sa): Activation,
    ([x, y], sb): Weight,
    sum: Acc,
) -> Acc {
    mma_nvfp4(a, b, c, d, x, y, sa, sb, sum)
}

impl Lanes {
    #[inline(always)]
    pub(crate) fn new(lane: u32, origin: Origin) -> Self {
        let phase = (lane >> 1) & 3;
        let row_a = origin.token_row + (lane & 15);
        let row_b = origin.weight_row + (lane & 7);
        // Scale A uses lanes 0,1 of each quad and B uses lane 0. Other lanes
        // duplicate a valid scale load to avoid per-quad control flow.
        Self {
            a: row_a * 64 + (phase ^ (lane >> 4)) * 16,
            b: row_b * 64 + (phase ^ ((lane >> 3) & 1)) * 16,
            sa: (origin.token_row + lane / 4 + 8 * (lane & 1)) * 16,
            sb: (lane / 4) * 16 + origin.scale_block * 4,
        }
    }

    #[inline(always)]
    pub(crate) fn activation<const HALF: u32>(self, tile: Tile, rows: u32) -> Activation {
        let code = (tile.a + self.a) ^ (HALF * 32);
        let scale = tile.sa + self.sa + HALF * 4;
        macro_rules! load {
            ($row:literal) => {{
                let (a,b,c,d,s): (u32,u32,u32,u32,u32);
                // SAFETY: All lanes participate in one aligned 16-row load.
                // Each lane's scale is inside this same published K64 half.
                unsafe {
                    asm!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{a},{b},{c},{d}}}, [{src}+{offset}];",
                        "ld.shared.u32 {s}, [{scale}+{delta}];",
                        a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,s=out(reg32)s,
                        src=in(reg32)code,offset=const ($row*64),
                        scale=in(reg32)scale,delta=const ($row*16),options(nostack));
                }
                ([a,b,c,d],s)
            }};
        }
        match rows {
            0 => load!(0),
            16 => load!(16),
            32 => load!(32),
            _ => load!(48),
        }
    }

    #[inline(always)]
    pub(crate) fn weight<const HALF: u32>(self, tile: Tile, [rows, offset]: [u32; 2]) -> Weight {
        let code = (tile.b + self.b) ^ (HALF * 32);
        let scale = tile.sb + self.sb + HALF * 512;
        macro_rules! load {
            ($row:literal, $delta:literal) => {{
                let (x,y,s): (u32,u32,u32);
                // SAFETY: The complete warp reads an aligned eight-row
                // weight plane and one scale per quad in M128x4 layout.
                unsafe {
                    asm!(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{x},{y}}}, [{src}+{offset}];",
                        "ld.shared.u32 {s}, [{scale}+{delta}];",
                        x=out(reg32)x,y=out(reg32)y,s=out(reg32)s,
                        src=in(reg32)code,offset=const ($row*64),
                        scale=in(reg32)scale,delta=const $delta,options(nostack));
                }
                ([x,y],s)
            }};
        }
        match (rows, offset) {
            (0, 0) => load!(0, 0),
            (8, 128) => load!(8, 128),
            (16, 256) => load!(16, 256),
            (24, 384) => load!(24, 384),
            (32, 4) => load!(32, 4),
            (40, 132) => load!(40, 132),
            (48, 260) => load!(48, 260),
            (56, 388) => load!(56, 388),
            // Gate/up reads a separate 64-row code tile and a second
            // 2,048-byte weight-scale region for the four up fragments.
            (64, 2048) => load!(64, 2048),
            (72, 2176) => load!(72, 2176),
            (80, 2304) => load!(80, 2304),
            _ => load!(88, 2432),
        }
    }
}
