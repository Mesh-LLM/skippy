// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer e31bc99b, src/ops/linear_swiglu/token_major_mma_epilogue.cuh.
// Shared FP32 arithmetic including the explicit round-to-nearest division.
#[inline(always)]
fn scale(acc: f32, activation: f32, weight: f32) -> f32 {
    let value: f32;
    // SAFETY: Explicit RN preserves (acc * row_scale) * weight_scale order.
    unsafe {
        asm!("mul.rn.f32 {value}, {acc}, {activation};", "mul.rn.f32 {value}, {value}, {weight};",
            value = out(reg32) value, acc = in(reg32) acc,
            activation = in(reg32) activation, weight = in(reg32) weight,
            options(nomem, nostack));
    }
    value
}

/// NInfer's FP32 `x / (1 + expf(-x))` times `up`; `expf` is `ex2.approx.f32(-x * log2(e))`.
#[inline(always)]
fn silu_times(x: f32, up: f32) -> f32 {
    let result: f32;
    // SAFETY: Scalar FP32 arithmetic with no memory or stack effects.
    unsafe {
        asm!("mul.rn.f32 {t}, {x}, 0fBFB8AA3B;",
            "ex2.approx.f32 {t}, {t};",
            "add.rn.f32 {t}, {t}, 0f3F800000;",
            "div.rn.f32 {t}, {x}, {t};",
            "mul.rn.f32 {result}, {t}, {up};",
            t = out(reg32) _, x = in(reg32) x, up = in(reg32) up, result = out(reg32) result,
            options(nomem, nostack));
    }
    result
}

/// `silu(gate) * up` with both branches scaled like the A8 projection; unrounded.
#[inline(always)]
pub(crate) fn swiglu(gate: f32, up: f32, activation: f32, weights: [f32; 2]) -> f32 {
    silu_times(
        scale(gate, activation, weights[0]),
        scale(up, activation, weights[1]),
    )
}
