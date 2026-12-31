// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer e31bc99b, src/ops/linear/nvfp4/{nvfp4_a4_quantize.cuh,nvfp4_codec.cuh}.
// Modification notice: shared Rust PTX scale, packed sign and E2M1 operations.
// The including image supplies the effective-scale division for magnitudes.
#[inline(always)]
fn divide_rn(numerator: f32, denominator: f32) -> f32 {
    let quotient: f32;
    // SAFETY: Scalar FP32 operation without memory or stack effects.
    unsafe {
        asm!(
            "div.rn.f32 {quotient}, {numerator}, {denominator};",
            quotient = out(reg32) quotient,
            numerator = in(reg32) numerator,
            denominator = in(reg32) denominator,
            options(nomem, nostack),
        )
    };
    quotient
}

#[inline(always)]
fn multiply_rn(left: f32, right: f32) -> f32 {
    let product: f32;
    // SAFETY: Scalar FP32 operation without memory or stack effects.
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

/// Nearest-even, saturating-finite E4M3FN code of a nonnegative finite value.
#[inline(always)]
fn encode_e4m3fn(value: f32) -> u8 {
    let pair: u32;
    // SAFETY: Register-only conversion; the low byte holds the second operand.
    unsafe {
        asm!(
            "{{",
            ".reg .b16 packed;",
            "cvt.rn.satfinite.e4m3x2.f32 packed, {zero}, {value};",
            "cvt.u32.u16 {pair}, packed;",
            "}}",
            pair = out(reg32) pair,
            zero = in(reg32) 0.0_f32,
            value = in(reg32) value,
            options(nomem, nostack),
        )
    };
    (pair & 0xff) as u8
}

#[inline(always)]
fn decode_e4m3fn(code: u8) -> f32 {
    let exponent = (code >> 3) as u32;
    let mantissa = (code & 7) as u32;
    if exponent == 0 {
        mantissa as f32 * (1.0_f32 / 512.0_f32)
    } else {
        f32::from_bits(((exponent + 120) << 23) | (mantissa << 20))
    }
}

/// Input-sign bits of the two BF16 values of `word` at their packed code positions:
/// the low value's sign at bit 3, the high value's at bit 7.
#[inline(always)]
fn sign_byte(word: u32) -> u32 {
    ((word >> 12) & 0x08) | ((word >> 24) & 0x80)
}

/// Saturating E2M1 codes of eight magnitudes in `[0, 8]`, ordered (low, high) per BF16
/// word: byte `i` is word `i`, its low value in the low nibble. `cvt` stores operand
/// `a` in the upper nibble, so the high value is `a`. On this domain `.rn` is the
/// software encoder's nearest-even (see `prefill-fused-quant-packed-20261107.md`).
#[inline(always)]
fn e2m1x8_magnitudes(m: [f32; 8]) -> u32 {
    let codes: u32;
    // SAFETY: Register-only conversions; the scoped `.b8` registers do not escape.
    unsafe {
        asm!(
            "{{",
            ".reg .b8 c0, c1, c2, c3;",
            "cvt.rn.satfinite.e2m1x2.f32 c0, {h0}, {l0};",
            "cvt.rn.satfinite.e2m1x2.f32 c1, {h1}, {l1};",
            "cvt.rn.satfinite.e2m1x2.f32 c2, {h2}, {l2};",
            "cvt.rn.satfinite.e2m1x2.f32 c3, {h3}, {l3};",
            "mov.b32 {codes}, {{c0, c1, c2, c3}};",
            "}}",
            codes = out(reg32) codes,
            l0 = in(reg32) m[0],
            h0 = in(reg32) m[1],
            l1 = in(reg32) m[2],
            h1 = in(reg32) m[3],
            l2 = in(reg32) m[4],
            h2 = in(reg32) m[5],
            l3 = in(reg32) m[6],
            h3 = in(reg32) m[7],
            options(nomem, nostack),
        )
    };
    codes
}

/// Four packed code bytes of four BF16 words.
#[inline(always)]
fn encode_words_packed(words: [u32; 4], effective: Divisor) -> u32 {
    let low = |word: u32| bounded_magnitude(word & 0xffff, effective);
    let high = |word: u32| bounded_magnitude(word >> 16, effective);
    let magnitudes = e2m1x8_magnitudes([
        low(words[0]),
        high(words[0]),
        low(words[1]),
        high(words[1]),
        low(words[2]),
        high(words[2]),
        low(words[3]),
        high(words[3]),
    ]);
    magnitudes
        | sign_byte(words[0])
        | (sign_byte(words[1]) << 8)
        | (sign_byte(words[2]) << 16)
        | (sign_byte(words[3]) << 24)
}

/// Group scale code of eight BF16 words, with zero replaced by 0x20.
#[inline(always)]
fn group_code([w0, w1, w2, w3]: [u32; 4], [w4, w5, w6, w7]: [u32; 4], global_scale: f32) -> u8 {
    let magnitude = |word: u32| ((word << 16) & 0x7fff_0000).max(word & 0x7fff_0000);
    let amax_bits = magnitude(w0)
        .max(magnitude(w1))
        .max(magnitude(w2))
        .max(magnitude(w3))
        .max(magnitude(w4))
        .max(magnitude(w5))
        .max(magnitude(w6))
        .max(magnitude(w7));
    let amax = f32::from_bits(amax_bits);

    let encoded = encode_e4m3fn(multiply_rn(divide_rn(amax, 6.0), global_scale));
    if encoded == 0 { 0x20 } else { encoded }
}

/// Group code and the separately rounded effective scale of eight BF16 words.
#[inline(always)]
fn group_scale(first: [u32; 4], second: [u32; 4], global_scale: f32) -> (u8, f32) {
    let scale_code = group_code(first, second, global_scale);
    (
        scale_code,
        divide_rn(decode_e4m3fn(scale_code), global_scale),
    )
}
