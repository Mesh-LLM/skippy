//! Scale once per row. Refine the reciprocal product by its fused residual,
//! so E4M3 ties agree with an FP32 division of each finite BF16 input.

#[derive(Clone, Copy)]
pub(crate) struct RowScale {
    pub(crate) scale: f32,
    denominator: f32,
    inverse: f32,
    stretch: f32,
}

impl RowScale {
    #[inline(always)]
    pub(crate) fn new(maximum: f32) -> Self {
        let raw = divide(maximum, 448.0);
        let scale = if raw == 0.0 { 1.0 } else { raw };
        // A subnormal BF16 maximum can give a subnormal scale whose
        // reciprocal overflows. Move both operands by the same exact power
        // of two for small scales. Store the unscaled value in every case.
        let stretch = if scale < f32::from_bits((127 - 64) << 23) {
            f32::from_bits((127 + 80) << 23)
        } else {
            1.0
        };
        let denominator = multiply(scale, stretch);
        Self {
            scale,
            denominator,
            inverse: divide(1.0, denominator),
            stretch,
        }
    }

    #[inline(always)]
    pub(crate) fn corrected(self, magnitude: f32) -> f32 {
        let x = multiply(magnitude, self.stretch);
        let estimate = multiply(x, self.inverse);
        let error = fused(-estimate, self.denominator, x);
        fused(error, self.inverse, estimate)
    }

    /// The conversion accepts nonnegative magnitudes. Align input signs
    /// explicitly to retain negative zero even on underflow.
    #[inline(always)]
    pub(crate) fn codes(self, word: u32, encode: impl FnOnce(f32, f32) -> u32) -> u32 {
        let lo = self.corrected(f32::from_bits((word & 0x7fff) << 16));
        let hi = self.corrected(f32::from_bits(word & 0x7fff_0000));
        let signs = ((word >> 8) & 0x80) | ((word >> 16) & 0x8000);
        (encode(hi.abs(), lo.abs()) & 0x7f7f) | signs
    }
}

#[cfg(test)]
fn divide(a: f32, b: f32) -> f32 {
    a / b
}
#[cfg(test)]
fn multiply(a: f32, b: f32) -> f32 {
    a * b
}
#[cfg(test)]
fn fused(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

#[cfg(target_arch = "nvptx64")]
#[inline(always)]
fn divide(a: f32, b: f32) -> f32 {
    let out: f32;
    // SAFETY: Register-only correctly rounded division, no FTZ.
    unsafe {
        core::arch::asm!("div.rn.f32 {out}, {a}, {b};",
            out=out(reg32) out,a=in(reg32) a,b=in(reg32) b,options(nomem,nostack));
    }
    out
}

#[cfg(target_arch = "nvptx64")]
#[inline(always)]
fn multiply(a: f32, b: f32) -> f32 {
    let out: f32;
    // SAFETY: Register-only rounded product. Do not contract with the correction.
    unsafe {
        core::arch::asm!("mul.rn.f32 {out}, {a}, {b};",
            out=out(reg32) out,a=in(reg32) a,b=in(reg32) b,options(nomem,nostack));
    }
    out
}

#[cfg(target_arch = "nvptx64")]
#[inline(always)]
fn fused(a: f32, b: f32, c: f32) -> f32 {
    let out: f32;
    // SAFETY: Register-only FMA with one explicit rounding, no FTZ.
    unsafe {
        core::arch::asm!("fma.rn.f32 {out}, {a}, {b}, {c};",
            out=out(reg32) out,a=in(reg32) a,b=in(reg32) b,c=in(reg32) c,options(nomem,nostack));
    }
    out
}
