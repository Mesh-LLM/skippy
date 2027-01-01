// SPDX-License-Identifier: Apache-2.0
// NInfer e31bc99b A8 scale/vector epilogue, modified to also store FP32 output.

#[inline(always)]
pub(crate) fn scale(acc: f32, activation: f32, weight: f32) -> f32 {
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
