// SPDX-License-Identifier: Apache-2.0
// Full-tile down projection derived from NInfer dc60e8e9 and Skippy's
// paired scale slots. Both independent outputs use the same tile order.
#[path = "nvfp4_a4_swiglu_tma_lut.rs"]
mod nvfp4_a4_swiglu_tma;
mod nvfp4_decode_store;
mod nvfp4_linear;
mod nvfp4_vector_fragment;

use crate::nvfp4_a4_swiglu_tma::{
    fragment::{Origin, Tile, WEIGHT_REGION_BYTES, Who},
    ptx,
};
use Output as Epilogue;
use core::arch::asm;
use nvfp4_vector_fragment::{Lanes, accumulate_loaded};
include!("nvfp4_a4_down_tile.rs");
const SECOND_ROWS: u32 = 32;
include!("nvfp4_pair_ldm.rs");
include!("nvfp4_a4_down_consume.rs");

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Terminate this thread without unwinding.
    unsafe { asm!("trap;", options(noreturn)) }
}

include!("nvfp4_a4_down_stage.rs");

macro_rules! down_vector {
    ($symbol:ident) => {
        down_vector!($symbol, false);
    };
    ($symbol:ident, $paired:literal) => {
        const PAIRED_WEIGHTS: bool = $paired;
        /// # Safety
        /// SM120a. Grid [40, m/256, 1], block [256, 1, 1], dynamic shared 87,104.
        /// Same maps as nvfp4_a4_linear_add_prefill_tma_ldm for N5120 and K17408
        /// with m=1024 or 2048. Residual and out are disjoint 16-byte aligned
        /// BF16 planes of m*n elements. Use finite inputs, products and results.
        /// Keep all maps and allocations live, disjoint and immutable except out.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $symbol(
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
            if !matches!(m, 1024 | 2048) || n != N || k != K {
                return;
            }
            let [thread, x, y, gx, _] = ptx::coordinates();
            let block = y * gx + x;
            let tiles = m / 256;
            if block >= tiles * (N / 128) {
                return;
            }
            let base = (ptx::shared_base() + 1023) & !1023;
            let work = Work {
                base,
                row: (block % tiles) * 256,
                column: (block / tiles) * 128,
                k: K,
            };
            let maps = Maps {
                a: map_a,
                sa: map_sa,
                w: map_w,
                sw: map_sw,
            };
            if thread == 0 {
                for stage in 0..STAGES {
                    ptx::init_barrier(full(base, stage), 1);
                    ptx::init_barrier(empty(base, stage), 8);
                }
                ptx::fence_barrier_init();
            }
            ptx::sync_all();
            let output = Output {
                work: OutputTile {
                    base,
                    token_begin: work.row,
                    row_begin: work.column,
                },
                factor: global_factor,
                residual,
                sum: out,
            };
            // SAFETY: All eight warps consume the complete tile in lockstep.
            unsafe { consume(maps, work, output, thread) };
        }
    };
}
