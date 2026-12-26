// SPDX-License-Identifier: Apache-2.0
// Derived from Skippy's fp8_a8_swiglu_bulk.rs and NInfer dc60e8e9
// src/ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh.
// Modification notice: independent contiguous gate/up TMA boxes, one producer
// warp, fixed K order and a shared vector epilogue with Skippy's FP32 arithmetic.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

mod fp8_tma_ptx;
use crate::fp8_tma_ptx as ptx;
use core::arch::asm;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Stop the faulting thread without unwinding.
    unsafe { asm!("trap;", options(noreturn)) }
}

include!("fp8_a8_mxf8_ptx.rs");
include!("fp8_a8_large_geometry.rs");
include!("fp8_a8_producer_fragment.rs");
include!("fp8_a8_swiglu_math.rs");
include!("fp8_a8_swiglu_producer_output.rs");

const N: u32 = 17_408;
const K: u32 = 5120;
const CHANNELS: u32 = ROWS / 2;
type Maps = [*const u8; 3];

/// # Safety
/// The producer has exclusive use of the stage and three live maps.
#[inline(always)]
unsafe fn issue([map_a, gate, up]: Maps, work: Work, kt: u32) {
    let index = kt % STAGES;
    let barrier = full(work.base, index);
    let stage = work.base + index * STAGE_BYTES;
    ptx::expect_tx(barrier, STAGE_BYTES);
    let k = (kt * 128) as i32;
    let weight = [k, work.row_begin as i32];
    // SAFETY: The three boxes fill the disjoint, retired 48 KiB stage.
    unsafe {
        ptx::load_tile([stage, barrier], map_a, [k, work.token_begin as i32]);
        ptx::load_tile([stage + STAGE_A, barrier], gate, weight);
        ptx::load_tile([stage + STAGE_A + CHANNELS * 128, barrier], up, weight);
    }
}

#[inline(always)]
fn load(lane: Lane, [a, g]: [u32; 2], step: u32) -> Fragments {
    // Each warp covers 32 channels in both contiguous weight boxes.
    let lane = Lane {
        row0: lane.row0 / 2,
        ..lane
    };
    let u = g + CHANNELS * 128;
    (
        [
            lane.a(a, 0, step),
            lane.a(a, 1, step),
            lane.a(a, 2, step),
            lane.a(a, 3, step),
        ],
        [
            lane.b(g, 0, step),
            lane.b(g, 1, step),
            lane.b(g, 2, step),
            lane.b(g, 3, step),
            lane.b(u, 0, step),
            lane.b(u, 1, step),
            lane.b(u, 2, step),
            lane.b(u, 3, step),
        ],
    )
}

/// One K32 step on all 32 accumulators; literal indices keep them in registers.
#[inline(always)]
fn compute(acc: &mut Acc, (fa, fb): &Fragments) {
    macro_rules! row {
        ($t:literal) => {
            acc[$t][0] = mma_mxf8(fa[$t], fb[0], acc[$t][0]);
            acc[$t][1] = mma_mxf8(fa[$t], fb[1], acc[$t][1]);
            acc[$t][2] = mma_mxf8(fa[$t], fb[2], acc[$t][2]);
            acc[$t][3] = mma_mxf8(fa[$t], fb[3], acc[$t][3]);
            acc[$t][4] = mma_mxf8(fa[$t], fb[4], acc[$t][4]);
            acc[$t][5] = mma_mxf8(fa[$t], fb[5], acc[$t][5]);
            acc[$t][6] = mma_mxf8(fa[$t], fb[6], acc[$t][6]);
            acc[$t][7] = mma_mxf8(fa[$t], fb[7], acc[$t][7]);
        };
    }
    row!(0);
    row!(1);
    row!(2);
    row!(3);
}

include!("fp8_a8_producer_loop.rs");

/// # Safety
/// SM120a, block 288, dynamic shared 99,392 bytes. The three 128B-swizzled
/// maps encode [k,m], [k,n] and [k,n] E4M3 with [128,128] boxes. Gate and up
/// scales each hold n BF16 values aligned to four bytes. Row scales hold m
/// FP32 values. The disjoint m*n BF16 destination is 16-byte aligned. Keep
/// all allocations live to completion, including maps and their backing planes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a8_swiglu_producer(
    gate_scales: *const u16,
    up_scales: *const u16,
    row_scales: *const f32,
    out: *mut u16,
    map_a: *const u8,
    map_gate: *const u8,
    map_up: *const u8,
    m: u32,
    n: u32,
    k: u32,
) {
    let tiles = match m {
        512 => 4,
        1024 => 8,
        2048 => 16,
        _ => return,
    };
    if n != N || k != K {
        return;
    }
    let [thread, block] = ptx::coordinates();
    if block >= tiles * (N / CHANNELS) {
        return;
    }
    let work = Work {
        base: ptx::shared_base(),
        token_begin: (block % tiles) * TOKENS,
        row_begin: (block / tiles) * CHANNELS,
        k: K,
    };
    let output = Output {
        work,
        gate_scales,
        up_scales,
        row_scales,
        out,
    };
    // SAFETY: Uniform CTA with a full 128 by 128 output tile.
    unsafe { project(thread, [map_a, map_gate, map_up], output) };
}
