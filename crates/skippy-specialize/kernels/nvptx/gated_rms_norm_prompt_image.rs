#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

mod prefill_small_ops;

use core::arch::asm;
use prefill_small_ops::{add, bf16, coordinates, div, load_pairs, mul, sqrt, square_sum, unroll};

const WIDTH: u32 = 128;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Terminate the kernel without unwinding.
    unsafe { asm!("trap;", options(noreturn)) }
}

#[inline(always)]
fn encode_bf16_rne(value: f32) -> u16 {
    if value.is_nan() {
        return 0x7fc0;
    }
    let bits = value.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// Exact gated RMSNorm for 128-wide prompt groups; writes only the BF16 output.
///
/// # Safety
/// Launch ceil(groups/8) CTAs of 256 threads. groups must be 1..=131072 and epsilon positive and finite. X, Z, and output
/// cover groups*128 BF16 elements, gamma covers 128, and table covers all
/// 65,536 T32 words. Buffers must be 4-byte aligned, disjoint, and live
/// through completion. Inputs and intermediate values must be finite.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_gated_rms_norm_prompt(
    x: *const u16,
    z: *const u16,
    weight: *const u16,
    output: *mut u32,
    table: *const u32,
    groups: u32,
    epsilon: f32,
) {
    let (block, thread) = coordinates();
    let group = block * 8 + thread / 32;
    if group >= groups {
        return;
    }
    let lane = thread & 31;
    let start = (group * WIDTH) as usize;
    // SAFETY: Each live warp owns one aligned row and lanes 0..32 load two pairs.
    let (values, gates, gamma) = unsafe {
        (
            load_pairs(x, start, lane, WIDTH),
            load_pairs(z, start, lane, WIDTH),
            load_pairs(weight, 0, lane, WIDTH),
        )
    };
    // The omitted stride 128 adds +0 to each square. Stride 64 joins
    // the two lane-local pairs, strides 32..2 shuffle the even and odd
    // subtrees separately, and stride 1 joins them in lane zero.
    let sum = square_sum(&values, WIDTH);
    let inverse = div(1.0, sqrt(add(div(sum, 128.0), epsilon)));
    unroll!(i in [0, 1] {
        let column = lane as usize + i * 32;
        let gated = |x: u16, z: u16, w: u16| -> u32 {
            let normalized = encode_bf16_rne(mul(bf16(x), inverse));
            let weighted = encode_bf16_rne(mul(bf16(w), bf16(normalized)));
            // SAFETY: Any raw BF16 gate word indexes a valid T32 slot.
            let s = f32::from_bits(unsafe { *table.add(usize::from(z)) });
            u32::from(encode_bf16_rne(mul(bf16(weighted), s)))
        };
        let low = gated(values[i] as u16, gates[i] as u16, gamma[i] as u16);
        let high = gated((values[i] >> 16) as u16, (gates[i] >> 16) as u16, (gamma[i] >> 16) as u16);
        // SAFETY: This lane alone owns the aligned output pair in this row.
        unsafe { output.add(start / 2 + column).write(low | (high << 16)) };
    });
}
