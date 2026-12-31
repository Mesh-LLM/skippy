// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Register-blocked lifts of the ordinary FP8/NVFP4 token-row schedules.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

mod fp8_a16_decode;
mod fp8_streaming_codes;
#[path = "nvfp4_scale_offset.rs"]
mod nvfp4_decode_store;
mod nvfp4_swiglu_loads_first;
mod verify_fp8_mlp;
mod verify_interleave;
mod verify_nvfp4_scales;
mod verify_nvfp4_selected;

use core::arch::asm;
use fp8_a16_decode::{
    add_rn, bf16_rn, chain_total, coordinates, e4m3x2_to_f32x2, fma_rn, load_activation_pairs,
    load_codes, load_scale, mul_rn, warp_reduce_sum,
};
use nvfp4_swiglu_loads_first::arithmetic::{code_pair, silu_ninfer};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    unsafe { asm!("trap;", options(noreturn)) }
}

#[inline(always)]
fn first_token<const R: usize>() -> usize {
    let pass: u32;
    unsafe { asm!("mov.u32 {pass}, %ctaid.y;", pass=out(reg32) pass, options(pure,nomem,nostack)) };
    pass as usize * R
}

// Constant indices keep LLVM from materializing variable-indexed accumulator arrays in local memory.
#[inline(always)]
fn each<const N: usize>(mut f: impl FnMut(usize)) {
    const {
        assert!(N > 0 && N <= 5);
    }
    f(0);
    if N > 1 {
        f(1)
    }
    if N > 2 {
        f(2)
    }
    if N > 3 {
        f(3)
    }
    if N > 4 {
        f(4)
    }
}

// Each warp owns two dot products, either two channels or gate and up of one channel.
// In the ragged final CTA, inactive slots read the last live input row but never store.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Pass the code, scale and inverse registers separately from the warp's row bounds."
)]
unsafe fn dots<const R: usize, const FP4: bool, const CH: usize>(
    input: *const u16,
    codes: [*const u8; CH],
    scales: [*const u8; CH],
    inverse: [f32; CH],
    k: usize,
    first: usize,
    tokens: usize,
    lane: usize,
) -> [[[f32; 4]; CH]; R] {
    // SAFETY: These are single-byte loads of the M128x4 scales. The FP8 case
    // omits the closure entirely.
    unsafe {
        dots_with::<R, FP4, CH, false>(
            input,
            codes,
            |ch, phase| u32::from(*scales[ch].add(phase * 4096)),
            inverse,
            k,
            first,
            tokens,
            lane,
        )
    }
}

// Keep the actual accumulation common across the direct and staged gate
// kernels. The two choices affect only the reads of codes and scale bytes.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the scale loader independent of the per-channel registers and lane coordinates."
)]
unsafe fn dots_with<const R: usize, const FP4: bool, const CH: usize, const STREAM: bool>(
    input: *const u16,
    codes: [*const u8; CH],
    scale: impl Fn(usize, usize) -> u32,
    inverse: [f32; CH],
    k: usize,
    first: usize,
    tokens: usize,
    lane: usize,
) -> [[[f32; 4]; CH]; R] {
    let values = if FP4 { 16 } else { 8 };
    let mut acc = [[[0.0; 4]; CH]; R];
    let mut phase = 0;
    while phase < k / (32 * values) {
        let offset = (phase * 32 + lane) * values;
        // Both formats encode this lane's slice in eight bytes. NVFP4 scales are M128x4.
        let packs = codes.map(|p| unsafe {
            let p = p.add(offset / if FP4 { 2 } else { 1 });
            if STREAM {
                fp8_streaming_codes::streaming_codes(p)
            } else {
                load_codes(p)
            }
        });
        let coeff = if FP4 {
            core::array::from_fn(|ch| mul_rn(e4m3x2_to_f32x2(scale(ch, phase)).0, inverse[ch]))
        } else {
            [1.0; CH]
        };
        let mut half_step = |half: usize| {
            let xs: [[u32; 4]; R] = core::array::from_fn(|r| unsafe {
                load_activation_pairs(
                    input.add((first + r).min(tokens - 1) * k + offset + half * 8),
                )
            });
            each::<4>(|pair| {
                each::<CH>(|ch| {
                    let (w0, w1) = if FP4 {
                        let (x, y) = code_pair(packs[ch][half] >> (pair * 8));
                        (mul_rn(x, coeff[ch]), mul_rn(y, coeff[ch]))
                    } else {
                        e4m3x2_to_f32x2(packs[ch][pair / 2] >> (pair % 2 * 16))
                    };
                    let c = pair % 2 * 2;
                    each::<R>(|r| {
                        let x = xs[r][pair];
                        acc[r][ch][c] = fma_rn(w0, f32::from_bits(x << 16), acc[r][ch][c]);
                        acc[r][ch][c + 1] =
                            fma_rn(w1, f32::from_bits(x & 0xffff0000), acc[r][ch][c + 1]);
                    });
                });
            });
        };
        half_step(0);
        if FP4 {
            half_step(1);
        }
        phase += 1;
    }
    acc
}

#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Preserve the FP8 PTX operand order with distinct residual and raw output slots."
)]
unsafe fn fp8<const R: usize, const ADD: bool, const FULL: bool>(
    input: *const u16,
    weight: *const u8,
    scale: *const u16,
    residual: *const u16,
    out: *mut u16,
    raw: *mut f32,
    n: u32,
    k: usize,
    tokens: u32,
) {
    let first = if FULL { 0 } else { first_token::<R>() };
    let Some(warp) = fp8_a16_decode::warp_rows(n) else {
        return;
    };
    if first >= tokens as usize {
        return;
    }
    let codes = warp
        .rows
        .map(|ch| weight.wrapping_add(ch.min(warp.n - 1) * k));
    let acc = unsafe {
        dots::<R, false, 2>(
            input,
            codes,
            [core::ptr::null(); 2],
            [1.0; 2],
            k,
            first,
            tokens as usize,
            warp.lane,
        )
    };
    each::<R>(|r| {
        let channels = acc[r];
        if first + r >= tokens as usize {
            return;
        }
        for (ch, chains) in warp.rows.into_iter().zip(channels) {
            let total = warp_reduce_sum(chain_total(chains));
            if warp.lane == 0 && ch < warp.n {
                unsafe {
                    let idx = (first + r) * warp.n + ch;
                    let scale = load_scale(scale.add(ch));
                    let result = if ADD {
                        fma_rn(
                            total,
                            scale,
                            f32::from_bits(u32::from(*residual.add(idx)) << 16),
                        )
                    } else {
                        let v = mul_rn(total, scale);
                        raw.add(idx).write(v);
                        v
                    };
                    out.add(idx).write(bf16_rn(result));
                }
            }
        }
    });
}

#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the two NVFP4 register packs separate from residual and output pointers."
)]
unsafe fn nvfp4<const R: usize, const GATE: bool, const FULL: bool>(
    input: *const u16,
    codes: [*const u8; 2],
    scales: [*const u8; 2],
    inverse: [f32; 2],
    residual: *const u16,
    out: *mut u16,
    n: u32,
    tokens: u32,
) {
    let first = if FULL { 0 } else { first_token::<R>() };
    let (thread, block) = coordinates();
    let warp = block as usize * 8 + thread as usize / 32;
    let lane = thread as usize % 32;
    let ch = if GATE {
        [warp, warp]
    } else {
        [warp * 2, warp * 2 + 1]
    };
    if first >= tokens as usize || ch[0] >= n as usize {
        return;
    }
    let k = if GATE { 5120 } else { 17408 };
    let codes = core::array::from_fn(|i| codes[i].wrapping_add(ch[i] * (k / 2)));
    let scales = core::array::from_fn(|i| {
        scales[i].wrapping_add(nvfp4_decode_store::swizzled_scale_offset(ch[i], lane, k))
    });
    let acc = unsafe {
        dots::<R, true, 2>(
            input,
            codes,
            scales,
            inverse,
            k,
            first,
            tokens as usize,
            lane,
        )
    };
    each::<R>(|r| {
        let channels = acc[r];
        if first + r >= tokens as usize {
            return;
        }
        let totals = channels.map(|chains| warp_reduce_sum(chain_total(chains)));
        if lane == 0 {
            unsafe {
                let idx = (first + r) * n as usize + ch[0];
                if GATE {
                    out.add(idx)
                        .write(bf16_rn(mul_rn(silu_ninfer(totals[0]), totals[1])));
                } else {
                    for (i, v) in totals.into_iter().enumerate() {
                        let skip = f32::from_bits(u32::from(*residual.add(idx + i)) << 16);
                        out.add(idx + i).write(bf16_rn(add_rn(v, skip)));
                    }
                }
            }
        }
    });
}

// Each pass on grid Y evaluates five token rows. The `_fixed` entries compile a separate
// loop for exactly five live rows; any other count takes the general loop.
macro_rules! add_entry {
    ($name:ident, $k:literal, $fixed:literal) => {
        /// # Safety
        /// Use K from the entry name. The runtime K argument is ignored.
        /// Launch grid `[n / 16, ceil(t / 5), 1]`, block `[256, 1, 1]`, with
        /// positive n divisible by 16 and 1..=5 tokens. Supply 16-byte-aligned
        /// BF16 input `[t,K]`, 8-byte-aligned row-major E4M3FN weights `[n,K]`,
        /// BF16 scales `[n]`, BF16 skip and writable output `[t,n]`. Keep inputs
        /// finite and immutable and all buffers naturally aligned, disjoint and
        /// live through completion, except that output may equal skip exactly.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            a: *const u16,
            w: *const u8,
            s: *const u16,
            skip: *const u16,
            o: *mut u16,
            n: u32,
            _k: u32,
            t: u32,
        ) {
            if $fixed && t == 5 {
                unsafe { fp8::<5, true, true>(a, w, s, skip, o, core::ptr::null_mut(), n, $k, 5) }
            } else {
                unsafe { fp8::<5, true, false>(a, w, s, skip, o, core::ptr::null_mut(), n, $k, t) }
            }
        }
    };
}
add_entry!(fp8_a16_add_rows5_k6144, 6144, false);
add_entry!(fp8_a16_add_rows5_k17408, 17408, false);
add_entry!(verify_fp8_a16_add_rows5_k6144_fixed, 6144, true);
add_entry!(verify_fp8_a16_add_rows5_k17408_fixed, 17408, true);

/// # Safety
/// Launch grid `[ceil(n / 16), ceil(t / 5), 1]`
/// and block `[256, 1, 1]` for positive n, positive k divisible by 256 and
/// 1..=5 tokens. Supply 16-byte-aligned BF16 input `[t,k]`, 8-byte-aligned
/// row-major E4M3FN weights `[n,k]`, BF16 scales `[n]` and writable BF16
/// and FP32 planes `[t,n]`. Keep inputs finite and immutable and all buffers
/// naturally aligned, disjoint and live through completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_rows5(
    a: *const u16,
    w: *const u8,
    s: *const u16,
    o: *mut u16,
    raw: *mut f32,
    n: u32,
    k: u32,
    t: u32,
) {
    unsafe { fp8::<5, false, false>(a, w, s, core::ptr::null(), o, raw, n, k as usize, t) }
}

/// # Safety
/// Launch grid `[n / 8, ceil(t / 5), 1]` and
/// block `[256, 1, 1]` for n in 8..=32768 divisible by 8 and 1..=5 tokens.
/// Supply 16-byte-aligned BF16 input `[t,5120]` and writable BF16 output
/// `[t,n]`. Gate and up each need 8-byte-aligned low-nibble-first E2M1
/// codes (n * 2560 bytes), M128x4 E4M3 scales (ceil(n / 128) * 128 * 320
/// bytes) and a positive finite inverse. Keep inputs finite and immutable
/// and all buffers naturally aligned, disjoint and live through completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_swiglu_a16_rows5_k5120(
    a: *const u16,
    g: *const u8,
    gs: *const u8,
    u: *const u8,
    us: *const u8,
    o: *mut u16,
    n: u32,
    t: u32,
    gi: f32,
    ui: f32,
) {
    unsafe { nvfp4::<5, true, false>(a, [g, u], [gs, us], [gi, ui], core::ptr::null(), o, n, t) }
}

macro_rules! down_entry {
    ($name:ident, $fixed:literal) => {
        /// # Safety
        /// Launch grid `[n / 16, ceil(t / 5), 1]` and
        /// block `[256, 1, 1]` for n in 16..=32768 divisible by 16 and 1..=5 tokens.
        /// Supply 16-byte-aligned BF16 input `[t,17408]`, 8-byte-aligned low-nibble-first
        /// E2M1 codes (n * 8704 bytes), M128x4 E4M3 scales (ceil(n / 128) * 128 * 1088
        /// bytes), a positive finite inverse, BF16 skip and writable output `[t,n]`.
        /// Keep inputs finite and immutable and all buffers naturally aligned,
        /// disjoint and live through completion, except that output may equal skip exactly.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            a: *const u16,
            w: *const u8,
            s: *const u8,
            skip: *const u16,
            o: *mut u16,
            n: u32,
            t: u32,
            inv: f32,
        ) {
            if $fixed && t == 5 {
                unsafe { nvfp4::<5, false, true>(a, [w, w], [s, s], [inv, inv], skip, o, n, 5) }
            } else {
                unsafe { nvfp4::<5, false, false>(a, [w, w], [s, s], [inv, inv], skip, o, n, t) }
            }
        }
    };
}

down_entry!(nvfp4_a16_linear_add_rows5_k17408, false);
down_entry!(verify_nvfp4_a16_linear_add_rows5_k17408_fixed, true);
