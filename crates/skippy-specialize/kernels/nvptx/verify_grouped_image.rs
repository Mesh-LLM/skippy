// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Combine independently weighted projections reading the same five rows.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

mod fp8_a16_decode;
mod fp8_bf16_pair;
mod fp8_streaming_codes;
mod verify_grouped_stream;
mod verify_interleave;

use core::arch::asm;
use fp8_a16_decode::{
    bf16_rn, chain_total, coordinates, e4m3x2_to_f32x2, fma_rn, load_activation_pairs, load_codes,
    load_scale, mul_rn,
};

const K: usize = 5120;
const ROWS: usize = 5;
const CHANNELS: usize = 16;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Terminate the kernel without unwinding.
    unsafe { asm!("trap;", options(noreturn)) }
}

struct Plane {
    codes: *const u8,
    scales: *const u16,
    output: *mut u16,
    channels: usize,
    start_block: usize,
    // In a serial execution a later launch overwrites this much of the
    // FP32 output. The last writer of each word is its only writer here.
    overwritten: usize,
}

#[inline(always)]
fn each<const N: usize>(mut f: impl FnMut(usize)) {
    const {
        assert!(N >= 2 && N <= 5);
    }
    f(0);
    f(1);
    if N > 2 {
        f(2);
    }
    if N > 3 {
        f(3);
    }
    if N > 4 {
        f(4);
    }
}

#[inline(always)]
unsafe fn accumulate(
    input: *const u16,
    codes: *const u8,
    channel: usize,
    lane: usize,
) -> [[[f32; 4]; 2]; ROWS] {
    let mut sums = [[[0.0f32; 4]; 2]; ROWS];
    for phase in 0..K / 256 {
        let col = (phase * 32 + lane) * 8;
        // SAFETY: Each warp covers a complete channel pair at K=5120,
        // reading one aligned code pack per channel, phase and lane.
        let packs = [channel, channel + 1].map(|c| unsafe {
            let ptr = codes.add(c * K + col);
            load_codes(ptr)
        });
        // SAFETY: The full-width entry reads five complete, 16-byte aligned rows.
        let values: [_; ROWS] =
            core::array::from_fn(|row| unsafe { load_activation_pairs(input.add(row * K + col)) });
        each::<4>(|pair| {
            let chain = pair % 2 * 2;
            each::<2>(|j| {
                let bits = packs[j][pair / 2] >> (pair % 2 * 16);
                let w = e4m3x2_to_f32x2(bits);
                each::<ROWS>(|r| {
                    let bits = values[r][pair];
                    let a = &mut sums[r][j];
                    a[chain] = fma_rn(w.0, f32::from_bits(bits << 16), a[chain]);
                    a[chain + 1] = fma_rn(w.1, f32::from_bits(bits & 0xffff0000), a[chain + 1]);
                });
            });
        });
    }
    sums
}

#[inline(always)]
unsafe fn project<const LEAD: bool>(
    input: *const u16,
    raw: *mut f32,
    plane: Plane,
    thread: u32,
    block: usize,
) {
    let first = (block - plane.start_block) * CHANNELS + thread as usize / 32 * 2;
    let lane = thread as usize % 32;
    // SAFETY: The entry's block range selects a full tile in this plane.
    let sums = unsafe {
        if LEAD {
            verify_grouped_stream::project(input, plane.codes, first, lane)
        } else {
            accumulate(input, plane.codes, first, lane)
        }
    };
    let mut totals = [[0.0f32; 2]; ROWS];
    each::<ROWS>(|r| {
        totals[r] = sums[r].map(chain_total);
    });
    let pair = verify_interleave::reduce_five(totals, lane);
    let r = ((lane as u32).reverse_bits() >> 27) as usize;
    if r < ROWS {
        // SAFETY: Each surviving lane owns this row of a complete channel pair.
        let scales = [first, first + 1].map(|c| unsafe { load_scale(plane.scales.add(c)) });
        each::<2>(|j| {
            let idx = r * plane.channels + first + j;
            let value = mul_rn(pair[j], scales[j]);
            // SAFETY: Retain the last serial writer of each FP32 word.
            unsafe {
                plane.output.add(idx).write(bf16_rn(value));
                if idx >= plane.overwritten {
                    raw.add(idx).write(value);
                }
            }
        });
    }
}

/// Evaluate Z and QKV from the same five normalized rows.
///
/// # Safety
/// Launch 2048 CTAs of 128 threads. Input holds 5 × 5120 BF16 values aligned
/// to 16. Each weight is N × 5120 E4M3 bytes aligned to 8, each scale covers N
/// BF16 elements and each BF16 output covers 5 × N, for N=6144 and 10240.
/// The raw FP32 plane holds 5 × 10240 words. All operands must be naturally
/// aligned, disjoint and live until completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_warp4_rows5_gdn_z_lead(
    input: *const u16,
    z: *const u8,
    zs: *const u16,
    zo: *mut u16,
    qkv: *const u8,
    qkvs: *const u16,
    qkvo: *mut u16,
    raw: *mut f32,
) {
    let (thread, block) = coordinates();
    // The two halves of a logical 16-channel tile share no
    // registers, barriers, raw writes or other mutable state.
    let (thread, block) = (thread + (block & 1) * 128, block / 2);
    let block = block as usize;
    let plane = if block < 384 {
        Plane {
            codes: z,
            scales: zs,
            output: zo,
            channels: 6144,
            start_block: 0,
            overwritten: ROWS * 6144,
        }
    } else {
        Plane {
            codes: qkv,
            scales: qkvs,
            output: qkvo,
            channels: 10240,
            start_block: 384,
            overwritten: 0,
        }
    };
    // SAFETY: The two contiguous ranges cover 6144 and 10240 channels.
    unsafe { project::<true>(input, raw, plane, thread, block) };
}

/// Evaluate the query/gate, key and value projections on the same five rows.
///
/// # Safety
/// Launch 896 CTAs of 256 threads. The input and each of three weight, scale
/// and output planes have the alignment and extent rules of `fp8_warp4_rows5_gdn_z_lead`
/// with N=12288, 1024 and 1024. The raw plane holds 5 × 12288 FP32 words.
/// All operands must be disjoint and live until completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_interleaved_rows5_attention(
    input: *const u16,
    q: *const u8,
    qs: *const u16,
    qo: *mut u16,
    k: *const u8,
    ks: *const u16,
    ko: *mut u16,
    v: *const u8,
    vs: *const u16,
    vo: *mut u16,
    raw: *mut f32,
) {
    let (thread, block) = coordinates();
    let block = block as usize;
    let plane = if block < 768 {
        Plane {
            codes: q,
            scales: qs,
            output: qo,
            channels: 12288,
            start_block: 0,
            overwritten: ROWS * 1024,
        }
    } else if block < 832 {
        Plane {
            codes: k,
            scales: ks,
            output: ko,
            channels: 1024,
            start_block: 768,
            overwritten: ROWS * 1024,
        }
    } else {
        Plane {
            codes: v,
            scales: vs,
            output: vo,
            channels: 1024,
            start_block: 832,
            overwritten: 0,
        }
    };
    // SAFETY: Q owns the raw suffix. V owns the first 5120 words.
    unsafe { project::<false>(input, raw, plane, thread, block) };
}
