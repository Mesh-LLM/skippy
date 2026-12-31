// SPDX-License-Identifier: Apache-2.0
//! FP32 SiLU with the base-2 approximate exponential of NInfer's decode path.

/// `x / (1 + 2^(-x·log2 e))`, each operation rounded to nearest.
#[inline(always)]
pub(super) fn silu_ninfer(x: f32) -> f32 {
    let result: f32;
    // SAFETY: Scalar FP32 arithmetic with no memory or stack effects.
    unsafe {
        core::arch::asm!("mul.rn.f32 {t}, {x}, 0fBFB8AA3B;",
            "ex2.approx.f32 {t}, {t};",
            "add.rn.f32 {t}, {t}, 0f3F800000;",
            "div.rn.f32 {result}, {x}, {t};",
            t = out(reg32) _, x = in(reg32) x, result = out(reg32) result,
            options(nomem, nostack));
    }
    result
}
