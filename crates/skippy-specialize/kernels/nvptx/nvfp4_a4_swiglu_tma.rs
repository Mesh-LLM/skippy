// SPDX-License-Identifier: Apache-2.0
// Gate/up TMA entry with `ldmatrix` operands, derived from NInfer d44ab584
// (Nvfp4A4TmaMmaSchedule<256,3,1>).
#[path = "nvfp4_a4_swiglu_tma_fragment.rs"]
pub(super) mod fragment;
#[path = "nvfp4_a4_swiglu_tma_ptx.rs"]
pub(super) mod ptx;

use fragment::WEIGHT_REGION_BYTES;

type Acc = (f32, f32, f32, f32);

const STAGES: u32 = 3;
const STAGE_A: u32 = 256 * 64;
const STAGE_B: u32 = 128 * 64;
const STAGE_BYTES: u32 = STAGE_A + STAGE_B;
/// Two scale slots spanning two K128 tiles each: 16 bytes per activation row, then
/// the gate and up weight-scale regions (four swizzled 512-byte tiles apiece).
const SCALE_BASE: u32 = STAGES * STAGE_BYTES;
const SCALE_A: u32 = 256 * 16;
const SLOT_BYTES: u32 = SCALE_A + 2 * WEIGHT_REGION_BYTES;
const BARRIER_BASE: u32 = SCALE_BASE + 2 * SLOT_BYTES;

/// Dynamic shared bytes: 1,024 alignment slack, three 24,576-byte stages (73,728),
/// two 8,192-byte scale slots (4,096 activation scales, then the gate and up
/// weight-scale regions of four 512-byte M128x4 tiles each), and 64 bytes of
/// mbarriers. The 256 x 72 BF16 epilogue tile (36,864) aliases the first stages
/// after the last MMA read.
pub const SHARED_BYTES: u32 = 1024 + BARRIER_BASE + 64;
const _: () = assert!(SHARED_BYTES == 91_200 && SHARED_BYTES <= 99 * 1024);
const _: () = assert!(
    256 * 72 * 2 <= SCALE_BASE && STAGE_BYTES.is_multiple_of(1024) && STAGE_A.is_multiple_of(1024)
);
