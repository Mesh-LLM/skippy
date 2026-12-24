use core::arch::asm;
#[path = "nvfp4_scale_offset.rs"]
mod offset;
pub(crate) use offset::swizzled_scale_offset;
#[inline(always)]
fn fp32_multiply_rn(left: f32, right: f32) -> f32 {
    let product: f32;
    // SAFETY: This scalar FP32 operation has no memory or stack effects.
    unsafe {
        asm!(
            "mul.rn.f32 {product}, {left}, {right};",
            product = out(reg32) product,
            left = in(reg32) left,
            right = in(reg32) right,
            options(nomem, nostack),
        )
    };
    product
}

#[inline(always)]
fn encode_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let exponent = bits & 0x7f80_0000;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0x7f80_0000 && mantissa != 0 {
        return 0x7fc0;
    }
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// Scale and store one in-range NVFP4 GEMM result.
///
/// # Safety
/// `out` and `unrounded` must each cover `m * n` writable elements. Their pointers
/// must be disjoint and output index arithmetic must fit `usize`.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Match the paired FP8 and NVFP4 register stores for row, column, extents and independent output planes."
)]
pub(super) unsafe fn store_scaled_output(
    out: *mut u16,
    unrounded: *mut f32,
    row: usize,
    column: usize,
    m: usize,
    n: usize,
    accumulator: f32,
    global_factor: f32,
) {
    if row >= m || column >= n {
        return;
    }

    let value = fp32_multiply_rn(accumulator, global_factor);
    let index = row * n + column;
    // SAFETY: The caller supplies disjoint row-major outputs covering m * n items.
    unsafe {
        unrounded.add(index).write(value);
        out.add(index).write(encode_bf16_rne(value));
    }
}
