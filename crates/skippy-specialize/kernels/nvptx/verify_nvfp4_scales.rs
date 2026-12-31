// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Native gate/up scale stripes for the five-row interleaved reductions.
use super::{
    coordinates, dots_with, nvfp4_decode_store::swizzled_scale_offset,
    verify_nvfp4_selected::store_ordered,
};

const HIDDEN: usize = 5120;
const ROWS: usize = 5;
const INTERMEDIATE: usize = 17408;

#[inline(always)]
unsafe fn gate(
    input: *const u16,
    codes: [*const u8; 2],
    scales: [*const u8; 2],
    inverse: [f32; 2],
    out: *mut u16,
) {
    let (thread, block) = coordinates();
    let (thread, block) = (thread as usize, block as usize);
    let warp = thread / 32;
    let lane = thread % 32;
    let ch = block * 4 + warp;
    if ch >= INTERMEDIATE {
        return;
    }
    let codes = codes.map(|p| p.wrapping_add(ch * (HIDDEN / 2)));
    let direct = scales.map(|p| p.wrapping_add(swizzled_scale_offset(ch, lane, HIDDEN)));
    let scale = |matrix: usize, phase: usize| {
        // SAFETY: Full-width matrix and in-bounds channel and K16 group.
        unsafe { u32::from(*direct[matrix].add(phase * 4096)) }
    };
    // SAFETY: The packed weights and five input rows remain live.
    let sums = unsafe {
        dots_with::<ROWS, true, 2, true>(input, codes, scale, inverse, HIDDEN, 0, ROWS, lane)
    };
    // SAFETY: The channel mapping is a bijection over the complete CTA grid.
    unsafe { store_ordered(sums, out, ch, lane) };
}

/// # Safety
/// Launch one warp per channel, in CTAs of four warps. Use disjoint live BF16 input [5,5120], aligned E2M1
/// matrices [17408,5120] with M128x4 scales and BF16 output [5,17408].
/// The input and code packets must be 16- and 8-byte aligned.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn verify_warp_scale_codes_rows5(
    input: *const u16,
    gate_codes: *const u8,
    gate_scale: *const u8,
    up_codes: *const u8,
    up_scale: *const u8,
    out: *mut u16,
    n: u32,
    rows: u32,
    gi: f32,
    ui: f32,
) {
    if rows == ROWS as u32 && n == INTERMEDIATE as u32 {
        // SAFETY: Exact full-width dispatch and the above contract.
        unsafe {
            gate(
                input,
                [gate_codes, up_codes],
                [gate_scale, up_scale],
                [gi, ui],
                out,
            )
        };
    }
}
