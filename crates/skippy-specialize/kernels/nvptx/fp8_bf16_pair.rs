// SPDX-License-Identifier: Apache-2.0
// E4M3 pair widening as in NInfer dc60e8e9, src/ops/common/quant/fp8.cuh.
// Rust port with ordered FP32 accumulation on two chains.
use core::arch::asm;

/// Every finite E4M3 code, including its subnormals, is exact in BF16.
#[inline(always)]
pub(super) fn widen(bits: u32) -> u32 {
    let pair: u32;
    // SAFETY: Register-only pair widening on sm_120a, CUDA 13.2+.
    unsafe {
        asm!(
            "{{ .reg .b16 src; cvt.u16.u32 src, {bits};",
            "cvt.rn.bf16x2.e4m3x2 {pair}, src; }}",
            bits = in(reg32) bits, pair = out(reg32) pair,
            options(pure, nomem, nostack),
        );
    }
    pair
}

/// Independent low and high multiplies. No rounding to the input format
/// between FMAs, and no reassociation across the two accumulators.
#[inline(always)]
pub(super) fn accumulate(w: u32, x: u32, sums: &mut [f32; 4], first: usize) {
    let (a, b): (f32, f32);
    // SAFETY: Register-only, both operands packed low feature first.
    unsafe {
        asm!(
            "{{ .reg .b16 w0,w1,x0,x1;",
            "mov.b32 {{w0,w1}}, {w}; mov.b32 {{x0,x1}}, {x};",
            "fma.rn.f32.bf16 {a}, w0, x0, {s0};",
            "fma.rn.f32.bf16 {b}, w1, x1, {s1}; }}",
            w=in(reg32) w, x=in(reg32) x,
            s0=in(reg32) sums[first], s1=in(reg32) sums[first+1],
            a=out(reg32) a, b=out(reg32) b,
            options(pure, nomem, nostack),
        );
    }
    sums[first] = a;
    sums[first + 1] = b;
}
