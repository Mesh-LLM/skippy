// SPDX-License-Identifier: Apache-2.0
// NInfer dc60e8e9 segmented outputs, adapted to independent Skippy tensor
// maps. Every CTA still computes the complete K dimension of one tile.
use super::{Output, ROWS, TOKENS, Work, project, ptx};

struct Plane {
    scale: *const u16,
    out: *mut u16,
    map: *const u8,
    columns: u32,
    first: u32,
}

const TILES: u32 = 2048 / TOKENS;

/// # Safety
/// One plane contains the entire tile. Output, maps and scales satisfy
/// the 2048 by N by 5120 single projection contract for that plane.
#[inline(always)]
unsafe fn dispatch(thread: u32, block: u32, x: *const f32, map_a: *const u8, plane: Plane) {
    let output = Output {
        row_scales: x,
        weight_scales: plane.scale,
        out: plane.out,
        n: plane.columns,
        work: Work {
            base: ptx::shared_base(),
            token_begin: (block % TILES) * TOKENS,
            row_begin: (block / TILES - plane.first) * ROWS,
            k: 5120,
        },
    };
    // SAFETY: Plane boundaries are multiples of 256 channels. All lanes
    // select the same TMA map and write to exactly one BF16 output.
    unsafe { project(thread, [map_a, plane.map], output) };
}

/// # Safety
/// 896 CTAs of 288 threads with 99,392 dynamic bytes. One [2048,5120]
/// activation plane and three projection planes [12288,5120] and twice
/// [1024,5120]. Each plane has its own maps, scales and BF16 output.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a8_tma_qkv(
    x: *const f32,
    map_a: *const u8,
    qs: *const u16,
    q: *mut u16,
    qm: *const u8,
    ks: *const u16,
    k: *mut u16,
    km: *const u8,
    vs: *const u16,
    v: *mut u16,
    vm: *const u8,
) {
    let [thread, block] = ptx::coordinates();
    let plane = match block {
        0..768 => Plane {
            scale: qs,
            out: q,
            map: qm,
            columns: 12288,
            first: 0,
        },
        768..832 => Plane {
            scale: ks,
            out: k,
            map: km,
            columns: 1024,
            first: 48,
        },
        832..896 => Plane {
            scale: vs,
            out: v,
            map: vm,
            columns: 1024,
            first: 52,
        },
        _ => return,
    };
    // SAFETY: The three disjoint ranges cover 48, four and four full tiles.
    unsafe { dispatch(thread, block, x, map_a, plane) };
}
