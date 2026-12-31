// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' FP8 linear-add decode at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d: src/ops/linear_add/fp8/fp8_linear_add_decode.cu,
// src/ops/linear/fp8/fp8_a16_gemv.cuh, and src/ops/linear/common/{epilogue,output}.cuh.
// Modification notice: Rust NVPTX port with explicit PTX arithmetic and separate
// residual and output pointers. K is fixed at compile time.
use core::arch::asm;

use super::{
    ACCUMULATOR_CHAINS, Accumulators, ROWS_PER_WARP, VALUES_PER_LANE, VALUES_PER_PHASE, WarpRows,
    accumulate_rows, bf16_rn, chain_total, fma_rn, load_scale, warp_reduce_sum, warp_rows,
};

const STATIC_VALUES_PER_ITERATION: usize = 2 * VALUES_PER_PHASE;

/// Like `load_codes`, but without `pure` so LLVM cannot sink the load to its first use.
#[inline(always)]
unsafe fn load_codes_ordered(pointer: *const u8) -> [u32; 2] {
    let low: u32;
    let high: u32;
    // SAFETY: The caller supplies an 8-byte aligned, readable span of immutable codes.
    unsafe {
        asm!(
            "ld.global.nc.v2.u32 {{{low}, {high}}}, [{pointer}];",
            low = out(reg32) low,
            high = out(reg32) high,
            pointer = in(reg64) pointer as u64,
            options(readonly, nostack),
        )
    };
    [low, high]
}

/// Coherent activation loads also stay ahead of the arithmetic.
#[inline(always)]
unsafe fn load_activation_pairs_ordered(pointer: *const u16) -> [u32; 4] {
    let (x, y, z, w): (u32, u32, u32, u32);
    // SAFETY: The caller supplies a 16-byte aligned, readable span of eight BF16 values.
    unsafe {
        asm!(
            "ld.global.v4.u32 {{{x}, {y}, {z}, {w}}}, [{pointer}];",
            x = out(reg32) x,
            y = out(reg32) y,
            z = out(reg32) z,
            w = out(reg32) w,
            pointer = in(reg64) pointer as u64,
            options(readonly, nostack),
        )
    };
    [x, y, z, w]
}

/// Keep the trip count opaque to LLVM so the loop stays rolled.
#[inline(always)]
fn opaque_u32(value: u32) -> u32 {
    let result: u32;
    // SAFETY: Register-only move.
    unsafe {
        asm!(
            "mov.u32 {result}, {value};",
            result = out(reg32) result,
            value = in(reg32) value,
            options(pure, nomem, nostack),
        )
    };
    result
}

/// Issue four code loads and two activation loads before accumulating two phases.
///
/// # Safety
/// Both warp rows are below N. Input covers K readable 16-byte aligned BF16
/// values; weight covers N * K readable 8-byte aligned immutable E4M3FN codes.
#[inline(always)]
unsafe fn mainloop_static<const K: usize>(
    input: *const u16,
    weight: *const u8,
    warp: &WarpRows,
) -> Accumulators {
    const {
        assert!(K > 0 && K.is_multiple_of(STATIC_VALUES_PER_ITERATION));
        assert!(K / STATIC_VALUES_PER_ITERATION <= u32::MAX as usize);
    };
    let lane_value = warp.lane * VALUES_PER_LANE;
    // SAFETY: Row 0 is below N, and lane offsets are below one 256-value phase.
    let (mut codes, mut activations) = unsafe {
        (
            weight.add(warp.rows[0] * K + lane_value),
            input.add(lane_value),
        )
    };
    let mut remaining = opaque_u32((K / STATIC_VALUES_PER_ITERATION) as u32);
    let mut acc: Accumulators = [[0.0; ACCUMULATOR_CHAINS]; ROWS_PER_WARP];
    const PHASE: usize = VALUES_PER_PHASE;
    loop {
        // SAFETY: At least two complete phases remain and both rows are below N.
        unsafe {
            let row0_phase0 = load_codes_ordered(codes);
            let row1_phase0 = load_codes_ordered(codes.add(K));
            let row0_phase1 = load_codes_ordered(codes.add(PHASE));
            let row1_phase1 = load_codes_ordered(codes.add(K + PHASE));
            let pairs0 = load_activation_pairs_ordered(activations);
            let pairs1 = load_activation_pairs_ordered(activations.add(PHASE));
            acc = accumulate_rows([row0_phase0, row1_phase0], pairs0, acc);
            acc = accumulate_rows([row0_phase1, row1_phase1], pairs1, acc);
        }
        // The lane-relative pointers can overshoot on the final, unused advance.
        codes = codes.wrapping_add(STATIC_VALUES_PER_ITERATION);
        activations = activations.wrapping_add(STATIC_VALUES_PER_ITERATION);
        remaining -= 1;
        if remaining == 0 {
            break;
        }
    }
    acc
}

#[inline(always)]
unsafe fn load_bf16(pointer: *const u16) -> f32 {
    let bits: u32;
    // SAFETY: The caller supplies one aligned, readable BF16 residual value.
    unsafe {
        asm!(
            "ld.global.u16 {bits}, [{pointer}];",
            bits = out(reg32) bits,
            pointer = in(reg64) pointer as u64,
            options(pure, readonly, nostack),
        )
    };
    f32::from_bits(bits << 16)
}

#[inline(always)]
unsafe fn linear_add_static<const K: usize>(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    residual: *const u16,
    out: *mut u16,
    n: u32,
) {
    let Some(warp) = warp_rows(n) else {
        return;
    };
    // SAFETY: Complete 16-channel tiles keep both rows below N.
    let acc = unsafe { mainloop_static::<K>(input, weight, &warp) };
    for (row, chains) in warp.rows.into_iter().zip(acc) {
        let total = warp_reduce_sum(chain_total(chains));
        if warp.lane == 0 && row < warp.n {
            // SAFETY: Lane 0 owns this row and reads residual before writing output.
            unsafe {
                let scale = load_scale(weight_scale.add(row));
                let sum = fma_rn(total, scale, load_bf16(residual.add(row)));
                out.add(row).write(bf16_rn(sum));
            }
        }
    }
}

/// One-row static K6144 A16 projection with `bf16_rn(fma(total, scale, residual))`.
///
/// # Safety
/// N is a positive multiple of 16. Launch grid `[N / 16, 1, 1]` with block
/// `[256, 1, 1]` and no dynamic shared memory. Input covers K=6144 BF16 values
/// aligned to 16 bytes, and weight covers N*K finite row-major E4M3FN bytes
/// aligned to 8 bytes. Scale and residual each cover N readable BF16 values;
/// out covers N writable BF16 values. All buffers must stay live and inputs
/// unmodified through completion, except that out may exactly equal residual.
/// All other buffers must be disjoint. The final K argument is ignored.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_linear_add_decode_k6144(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    _k: u32,
) {
    // SAFETY: Forwarded launch contract with K = 6144.
    unsafe { linear_add_static::<6144>(input, weight, weight_scale, residual, out, n) }
}

/// One-row static K17408 A16 projection with the same fused epilogue as K6144.
///
/// # Safety
/// Same contract as `fp8_a16_linear_add_decode_k6144`, with K=17408.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_linear_add_decode_k17408(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    _k: u32,
) {
    // SAFETY: Forwarded launch contract with K = 17408.
    unsafe { linear_add_static::<17408>(input, weight, weight_scale, residual, out, n) }
}
