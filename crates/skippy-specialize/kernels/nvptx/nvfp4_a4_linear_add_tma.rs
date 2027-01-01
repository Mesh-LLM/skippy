// SPDX-License-Identifier: Apache-2.0
// Down-projection TMA entry with `ldmatrix` operands, derived from NInfer d44ab584
// (Nvfp4A4TmaMmaSchedule<256,3,1>). The epilogue rounds the projection to BF16
// before adding the residual.
#[path = "nvfp4_a4_linear_add_tma_epilogue.rs"]
mod epilogue;
#[path = "nvfp4_a4_linear_add_tma_rounding.rs"]
mod rounding;

use crate::nvfp4_a4_swiglu_tma::{
    fragment::{Lanes, Origin, Tile, WEIGHT_REGION_BYTES, Who, accumulate_loaded},
    ptx,
};

include!("nvfp4_a4_down_tile.rs");
use epilogue::Epilogue;
macro_rules! consumer_half {
    ($acc:ident,$lanes:ident,$tile:ident,$half:literal,$lane:ident) => {
        ldm_half!($acc, $lanes, $tile, $half);
    };
}
include!("nvfp4_a4_down_consume.rs");

/// Exact-rounding NVFP4 down GEMM plus residual, N5120/K17408 only.
///
/// # Safety
/// SM120a, grid `[40, ceil(m / 256), 1]`, block `[256, 1, 1]`, and
/// 87,104 dynamic shared bytes. `m` is in 1024..=2048. `residual` and `out`
/// are disjoint 16-byte-aligned BF16 planes of `m * 5120` elements. Inputs
/// and results are finite, and `global_factor` is positive and finite.
/// The first four pointers are unused (kept in donor argument order).
/// Live 64-byte-aligned tensor maps describe rank-2 byte planes in `[columns,
/// rows]` order, with zero OOB fill and unit element strides: A `[8704, m]`
/// box `[64, 256]`, W `[8704, 5120]` box `[64, 128]` (both 64B swizzle), SA
/// `[1088, m]` box `[16, 256]` and SW `[256, 21760]` box `[256, 8]` (both
/// unswizzled; SW is the native M128x4 scale plane). Read and write ranges
/// are disjoint and all referenced storage stays live through completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_tma_ldm(
    _a: *const u8,
    _w: *const u8,
    _sa: *const u8,
    _sw: *const u8,
    residual: *const u16,
    out: *mut u16,
    m: u32,
    n: u32,
    k: u32,
    global_factor: f32,
    map_a: *const u8,
    map_sa: *const u8,
    map_w: *const u8,
    map_sw: *const u8,
) {
    let [thread, block_x, block_y, grid_x, grid_y] = ptx::coordinates();
    let linear = block_y * grid_x + block_x;
    let (tile_m, tile_n) = (linear % grid_y, linear / grid_y);
    if !(1024..=2048).contains(&m)
        || n != 5120
        || k != 17408
        || tile_n * 128 >= n
        || tile_m * 256 >= m
    {
        return;
    }
    let base = (ptx::shared_base() + 1023) & !1023;
    let work = Work {
        base,
        row: tile_m * 256,
        column: tile_n * 128,
        k,
    };
    if thread == 0 {
        for stage in 0..STAGES {
            ptx::init_barrier(full(base, stage), 1);
            ptx::init_barrier(empty(base, stage), 8);
        }
        ptx::fence_barrier_init();
    }
    ptx::sync_all();
    let maps = Maps {
        a: map_a,
        sa: map_sa,
        w: map_w,
        sw: map_sw,
    };
    let epilogue = epilogue::Epilogue {
        shared: base,
        factor: global_factor,
        residual,
        out,
        shape: [m, n],
        origin: [work.row, work.column],
    };
    // SAFETY: Uniform call by all 256 threads; the contract covers maps and outputs.
    unsafe { consume(maps, work, epilogue, thread) };
}
