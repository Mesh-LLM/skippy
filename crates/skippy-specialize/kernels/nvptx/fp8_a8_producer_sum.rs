// SPDX-License-Identifier: Apache-2.0
// Rust producer and residual ABI derived from NInfer dc60e8e9.
// Expand in the entry to preserve the existing JIT instruction stream.
mod fp8_tma_ptx;
use crate::fp8_tma_ptx as ptx;
use core::arch::asm;
use output::Output;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Terminate the faulting thread without unwinding.
    unsafe { asm!("trap;", options(noreturn)) }
}

include!("fp8_a8_mxf8_ptx.rs");
include!("fp8_a8_large_tile.rs");
include!("fp8_a8_producer_fragment.rs");
type Maps = [*const u8; 2];
include!("fp8_a8_producer_loop.rs");

const N: u32 = 5120;
const K: u32 = 6144;
const _: () =
    assert!(N.is_multiple_of(ROWS) && K.is_multiple_of(128) && 512_u32.is_multiple_of(TOKENS));

macro_rules! producer_sum {
    ($symbol:ident) => {
        /// # Safety
        /// SM120a. Grid [m/128 * 20, 1, 1], block [288, 1, 1], dynamic shared 99,392.
        /// The A and W maps describe E4M3 [k,m] and [k,n] with K stride, boxes
        /// [128,128] and [128,256], 128B swizzle and zero OOB fill. Scales cover
        /// m FP32 and n BF16 elements. Sum and residual are disjoint 16B-aligned
        /// [m,n] BF16 planes. Keep all allocations disjoint and live until done.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $symbol(
            row_scales: *const f32,
            weight_scales: *const u16,
            sum: *mut u16,
            residual: *const u16,
            map_a: *const u8,
            map_w: *const u8,
            m: u32,
            n: u32,
            k: u32,
        ) {
            if !matches!(m, 512 | 1024 | 2048) || n != N || k != K {
                return;
            }
            let [thread, block] = ptx::coordinates();
            let tiles = m / TOKENS;
            if block >= tiles * (N / ROWS) {
                return;
            }
            let output = Output {
                work: Work {
                    base: ptx::shared_base(),
                    token_begin: (block % tiles) * TOKENS,
                    row_begin: (block / tiles) * ROWS,
                    k: K,
                },
                row_scales,
                weight_scales,
                sum,
                residual,
            };
            // SAFETY: The entire grid is inside the full tile domain above.
            unsafe { project(thread, [map_a, map_w], output) };
        }
    };
}
