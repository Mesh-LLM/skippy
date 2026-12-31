// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' dc60e8e94c3562386389b3ded024223e7000ffd1,
// src/ops/linear_attention/gated_delta_net/recurrence/chunked/workspace.h.
// Modified for Skippy's interleaved QKV, BF16 beta and FP32 [head,key,value]
// state.

use core::arch::asm;

// Literal indices keep all eight 16x8 state fragments register-resident.
macro_rules! unroll8 {
    ($i:ident, $body:block) => {{
        {
            const $i: usize = 0;
            $body
        }
        {
            const $i: usize = 1;
            $body
        }
        {
            const $i: usize = 2;
            $body
        }
        {
            const $i: usize = 3;
            $body
        }
        {
            const $i: usize = 4;
            $body
        }
        {
            const $i: usize = 5;
            $body
        }
        {
            const $i: usize = 6;
            $body
        }
        {
            const $i: usize = 7;
            $body
        }
    }};
}

#[path = "gdn_chunk16_pipeline.rs"]
mod pipeline;
#[path = "gdn_chunk16_prepare.rs"]
mod prepare;
#[path = "gdn_chunk16_ptx.rs"]
mod ptx;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: CUDA errors terminate without unwinding.
    unsafe { asm!("trap;", options(noreturn)) }
}

const ROWS: u32 = 16;
const WIDTH: u32 = 128;
const KEYS: u32 = 16;
const VALUES: u32 = 48;
const GROUP: u32 = VALUES / KEYS;
const STRIDE: u32 = (2 * KEYS + VALUES) * WIDTH;
const DV: u32 = 32;
const QK_BYTES: u32 = 2 * ROWS * WIDTH * 2;
const K: u32 = QK_BYTES / 2;
const MQK: u32 = ROWS * ROWS * 4;
const PREFIX: u32 = 2 * MQK;
const SUFFIX: u32 = PREFIX + ROWS * 4;
const KEY_PREFIX: u32 = SUFFIX + ROWS * 4;
const QUERY_PREFIX: u32 = KEY_PREFIX + ROWS * 4;
const CONTROL_BYTES: u32 = QUERY_PREFIX + ROWS * 4;
const _: () = {
    assert!(GROUP == 3 && QK_BYTES == 8192 && CONTROL_BYTES == 2304);
    assert!(DV == 32 && WIDTH == 128);
};

/// Byte offset into one packed BF16 Q or K plane. Swizzle 16-byte groups.
#[inline(always)]
const fn vector(row: u32, col: u32) -> u32 {
    2 * (row * WIDTH + (col ^ (row * 8)))
}

/// Byte offset of one element in a 16x16 TF32 A operand packet.
#[inline(always)]
const fn fragment(row: u32, col: u32) -> u32 {
    let lane = row % 8 * 4 + col % 8 / 2;
    4 * ((col / 8 * 32 + lane) * 4 + (col % 2) * 2 + row / 8)
}
