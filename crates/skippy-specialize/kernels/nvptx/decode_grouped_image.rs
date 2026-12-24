// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Ordinary single-row A16 projections with a segmented CTA grid.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

mod fp8_a16_decode;

use core::arch::asm;
use fp8_a16_decode::{
    WarpRows, bf16_rn, chain_total, coordinates, load_scale, mainloop, mul_rn, warp_reduce_sum,
};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Terminate the kernel without unwinding.
    unsafe { asm!("trap;", options(noreturn)) }
}

struct Segment {
    codes: *const u8,
    scales: *const u16,
    out: *mut u16,
    channels: usize,
    block: usize,
    // Later serial launches overwrite this prefix of FP32 scratch.
    overwritten: usize,
}

#[inline(always)]
unsafe fn project(input: *const u16, raw: *mut f32, segment: Segment, thread: u32) {
    let first = segment.block * 16 + (thread as usize / 32) * 2;
    let warp = WarpRows {
        lane: thread as usize % 32,
        rows: [first, first + 1],
        n: segment.channels,
    };
    // SAFETY: Each full tile reads a legal pair of channels over K=5120.
    let acc = unsafe { mainloop(input, segment.codes, &warp, 5120) };
    for (ch, chains) in warp.rows.into_iter().zip(acc) {
        let dot = warp_reduce_sum(chain_total(chains));
        if warp.lane == 0 {
            // SAFETY: Each output channel has one writer. Serial scratch aliases
            // use only the last writer of each word in this combined launch.
            unsafe {
                let scale = load_scale(segment.scales.add(ch));
                let value = mul_rn(dot, scale);
                segment.out.add(ch).write(bf16_rn(value));
                if ch >= segment.overwritten {
                    raw.add(ch).write(value);
                }
            }
        }
    }
}

/// Ordinary query/gate, key and value with one launch.
///
/// # Safety
/// Exactly 896 CTAs of 256 threads. One input of 5120 BF16 values aligned to 16.
/// N=12288,1024,1024 in order. Each E4M3 code plane has N × 5120 bytes aligned to
/// 8, and its scale and output each have N BF16 elements. The FP32 scratch covers
/// 12288 channels. All operands are naturally aligned, disjoint and live to completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_decode_attention(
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
    let s = if block < 768 {
        Segment {
            codes: q,
            scales: qs,
            out: qo,
            channels: 12288,
            block,
            overwritten: 1024,
        }
    } else if block < 832 {
        Segment {
            codes: k,
            scales: ks,
            out: ko,
            channels: 1024,
            block: block - 768,
            overwritten: 1024,
        }
    } else {
        Segment {
            codes: v,
            scales: vs,
            out: vo,
            channels: 1024,
            block: block - 832,
            overwritten: 0,
        }
    };
    // SAFETY: The grid covers exactly the three declared segments.
    unsafe { project(input, raw, s, thread) };
}

/// Ordinary FP8 gate and up on one row, before the unchanged SiLU.
///
/// # Safety
/// Exactly 2176 CTAs of 256 threads. Same alignment and operand contracts as
/// `fp8_a16_decode_attention`, with two N=17408 segments and 17408 FP32 words.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_decode_gate_up(
    input: *const u16,
    gate: *const u8,
    gs: *const u16,
    go: *mut u16,
    up: *const u8,
    us: *const u16,
    uo: *mut u16,
    raw: *mut f32,
) {
    let (thread, block) = coordinates();
    let block = block as usize;
    let s = if block < 1088 {
        Segment {
            codes: gate,
            scales: gs,
            out: go,
            channels: 17408,
            block,
            overwritten: 17408,
        }
    } else {
        Segment {
            codes: up,
            scales: us,
            out: uo,
            channels: 17408,
            block: block - 1088,
            overwritten: 0,
        }
    };
    // SAFETY: The grid covers two complete, equally sized segments.
    unsafe { project(input, raw, s, thread) };
}
