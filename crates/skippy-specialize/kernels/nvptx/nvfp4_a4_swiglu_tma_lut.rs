// SPDX-License-Identifier: Apache-2.0
// Gate/up TMA entry with `ldmatrix` operands and a SiLU table, derived from NInfer
// d44ab584 (Nvfp4A4TmaMmaSchedule<256,3,1>).
#[path = "nvfp4_a4_swiglu_tma_epilogue_lut.rs"]
pub(super) mod epilogue;
#[path = "nvfp4_a4_swiglu_tma_fragment.rs"]
pub(super) mod fragment;
#[path = "nvfp4_a4_swiglu_tma_ptx.rs"]
pub(super) mod ptx;

use fragment::{Lanes, Origin, Tile, WEIGHT_REGION_BYTES, Who, accumulate_loaded};

const TOKENS: u32 = 256;
const CHANNELS: u32 = 64;
const WEIGHT_BOX_ROWS: u32 = 64;
include!("nvfp4_a4_swiglu_tile.rs");

use epilogue::Epilogue;
include!("nvfp4_a4_swiglu_consume.rs");

/// `out[t * n + c] = bf16_rne(silu(gate(t, c) * f) * (up(t, c) * f))`; a CTA's 64
/// channels use 64 gate and 64 up weight rows, warp `w` taking channels `32w..32w+32`.
///
/// # Safety
/// SM120a. Grid `[n/64, ceil(m/256), 1]` (CTAs are re-rastered with the token tile
/// fastest), block `[256,1,1]` (thread 0 also issues the tiles), dynamic shared
/// 91,200 bytes (`SHARED_BYTES`) with the function's dynamic shared limit raised
/// before launch. Returns without work (CTA-uniform) when `m == 0`, `n % 64 != 0`,
/// `k % 256 != 0` or `k < 384`. Otherwise `out` covers m*n BF16, 16-byte aligned.
/// The first six pointers are kept for ABI parity and unused: operands are read only
/// through the maps, each a 64-byte-aligned, fully encoded 128-byte `CUtensorMap` in
/// global memory, live until completion, with element u8, rank 2, dims `[columns,
/// rows]`, zero OOB fill, no interleave, element strides 1, and:
/// `map_a` codes `[k/2, m]` stride `k/2` box `[64, 256]` swizzle 64B;
/// `map_gate`/`map_up` codes `[k/2, n]` stride `k/2` box `[64, 64]` swizzle 64B;
/// `map_sa` scales `[k/16, m]` stride `k/16` box `[16, 256]` swizzle none;
/// `map_gate_sw`/`map_up_sw` NInfer's M128x4 swizzled scale planes (`n` rounded up to
/// 128 rows) viewed as `[256, 2 * ceil(n/128) * (k/64)]` bytes, stride 256, box
/// `[256, 8]` (four 512-byte tiles, 2,048 bytes) swizzle none; L2 promotion 128B for weight codes only. (A 512-byte inner box would exceed the 256-element TMA box limit.) Map base addresses are 16-byte aligned. All
/// allocations are disjoint and live until completion. Factor is positive finite.
/// Numeric casts below widen u32 to NVPTX usize under these bounded extents.
/// The table points to the initialized 4-byte-aligned 393,216-byte SiLU table,
/// disjoint from the output and readable until completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_swiglu_prefill_tma_lut(
    _a: *const u8,
    _sa: *const u8,
    _gate_w: *const u8,
    _gate_sw: *const u8,
    _up_w: *const u8,
    _up_sw: *const u8,
    out: *mut u16,
    m: u32,
    n: u32,
    k: u32,
    global_factor: f32,
    map_a: *const u8,
    map_sa: *const u8,
    map_gate: *const u8,
    map_gate_sw: *const u8,
    map_up: *const u8,
    map_up_sw: *const u8,
    table: *const u32,
) {
    let [thread, block_x, block_y, grid_x, grid_y] = ptx::coordinates();
    // CUDA grids are nonzero; make this explicit so LLVM emits no panic call.
    if grid_y == 0 {
        return;
    }
    let linear = block_y * grid_x + block_x;
    let (tile_m, tile_n) = (linear % grid_y, linear / grid_y);
    if m == 0
        || !n.is_multiple_of(64)
        || !k.is_multiple_of(256)
        || k < 384
        || tile_n * 64 >= n
        || tile_m * 256 >= m
    {
        return;
    }
    let base = (ptx::shared_base() + 1023) & !1023;
    let work = Work {
        base,
        row: tile_m * 256,
        channel: tile_n * 64,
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
        w: [map_gate, map_up],
        sw: [map_gate_sw, map_up_sw],
    };
    let epilogue = epilogue::Epilogue {
        shared: base,
        factor: global_factor,
        out,
        shape: [m, n],
        origin: [work.row, work.channel],
        table,
    };
    // SAFETY: Uniform call by all 256 threads; the contract covers maps and `out`.
    unsafe { consume_ldm(maps, work, epilogue, thread) };
}
