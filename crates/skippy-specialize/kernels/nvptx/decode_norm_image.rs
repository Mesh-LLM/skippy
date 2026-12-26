#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

mod embedding_norm;
mod warp_sum;

use core::arch::asm;
use embedding_norm::decode_bf16;
use embedding_norm::fp32_add_rn;
use embedding_norm::fp32_multiply_rn;
use embedding_norm::inverse_rms_rn;
use embedding_norm::load_partial;
use embedding_norm::reduction_barrier;
use embedding_norm::store_partial;
use embedding_norm::thread_and_row;
use warp_sum::warp_reduce_sum;

const WIDTH: u32 = 5120;
const THREADS: usize = 256;
const STRIPES: usize = 20;
const _: () = assert!(WIDTH as usize == STRIPES * THREADS);

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Terminate the kernel without unwinding.
    unsafe { asm!("trap;", options(noreturn)) }
}

// The literal stripe indices let LLVM scalarize both retained arrays.
macro_rules! stripes {
    ($i:ident, $body:block) => {
        stripes!(@expand $i, $body; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
            10, 11, 12, 13, 14, 15, 16, 17, 18, 19)
    };
    (@expand $i:ident, $body:block; $($index:literal),+) => {{
        $({ let $i = $index; $body })+
    }};
}

mod decode_norm_short;
