// SPDX-License-Identifier: Apache-2.0
//! BF16 projection rounding before the residual sum of the TMA down epilogue.
#[cfg(target_arch = "nvptx64")]
use core::arch::asm;

#[cfg(test)]
fn multiply_rn(left: f32, right: f32) -> f32 {
    left * right
}

#[cfg(test)]
fn add_rn(left: f32, right: f32) -> f32 {
    left + right
}

#[cfg(target_arch = "nvptx64")]
#[inline(always)]
fn multiply_rn(left: f32, right: f32) -> f32 {
    let product: f32;
    // SAFETY: This scalar FP32 operation has no memory or stack effects.
    unsafe {
        asm!("mul.rn.f32 {product}, {left}, {right};",
            product = out(reg32) product, left = in(reg32) left,
            right = in(reg32) right, options(nomem, nostack));
    }
    product
}

#[cfg(target_arch = "nvptx64")]
#[inline(always)]
fn add_rn(left: f32, right: f32) -> f32 {
    let sum: f32;
    // SAFETY: This scalar FP32 operation has no memory or stack effects; the
    // explicit .rn asm keeps it separate from the multiply (no FMA contraction).
    unsafe {
        asm!("add.rn.f32 {sum}, {left}, {right};",
            sum = out(reg32) sum, left = in(reg32) left,
            right = in(reg32) right, options(nomem, nostack));
    }
    sum
}

/// Same integer round-to-nearest-even as `nvfp4_linear::encode_bf16_rne`.
#[inline(always)]
fn encode_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if bits & 0x7f80_0000 == 0x7f80_0000 && bits & 0x007f_ffff != 0 {
        return 0x7fc0;
    }
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// BF16 bits to FP32 (exact: BF16 is the high half of an FP32).
#[inline(always)]
fn decode_bf16(bits: u32) -> f32 {
    f32::from_bits((bits & 0xffff) << 16)
}

/// Materialize the same BF16 intermediate as the separate down projection.
#[inline(always)]
pub(super) fn fuse(acc: f32, factor: f32, residual: u32) -> u16 {
    let down = encode_bf16_rne(multiply_rn(acc, factor));
    encode_bf16_rne(add_rn(decode_bf16(residual), decode_bf16(u32::from(down))))
}

#[cfg(test)]
mod tests {
    use super::fuse;

    #[test]
    fn round_down_before_residual_then_round_output() {
        for (acc, factor, residual, expected) in [
            // Rounding once after the sum would store +/-1/256 instead of zero.
            (2.0078125, 0.5, 0xbf80, 0x0000),
            (-2.0078125, 0.5, 0x3f80, 0x0000),
            (1.0 + 3.0 / 256.0, 1.0, 0xbf80, 0x3c80), // Odd tie rounds up, leaving 1/64.
            (1.0078125, 1.0, 0x3b80, 0x3f82),         // Final add is an odd BF16 tie.
            (1.0, 1.0, 0x3b80, 0x3f80),               // Final add is an even BF16 tie.
            (-0.0, 1.0, 0x8000, 0x8000),
            // The real product is just above the BF16 midpoint, but FP32 rounds to the tie.
            (
                f32::from_bits(0x3f80_0001),
                f32::from_bits(0x3f80_7fff),
                0,
                0x3f80,
            ),
        ] {
            assert_eq!(fuse(acc, factor, residual), expected);
        }
    }
}
