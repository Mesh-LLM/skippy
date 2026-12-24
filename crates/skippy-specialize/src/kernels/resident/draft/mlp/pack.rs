//! Packs two adjacent groups of 32 signed Q8 codes into one group of 64 signed Q4 codes.
//! Both code planes are row-major, and the Q4 one holds the low nibble first.
use anyhow::{Result, ensure};
use std::{num::NonZeroUsize, thread};

mod partition;

#[cfg(test)]
mod tests;

/// Host buffers for one batch of groups, reused for both matrices.
pub(in crate::kernels) struct Staging {
    pub(in crate::kernels) q8: Vec<u8>,
    pub(in crate::kernels) q8_scales: Vec<u8>,
    pub(in crate::kernels) q4: Vec<u8>,
    pub(in crate::kernels) q4_scales: Vec<u8>,
    parallelism: NonZeroUsize,
}

impl Staging {
    pub(in crate::kernels) const GROUPS: usize = 16_384;

    pub(in crate::kernels) fn new() -> Self {
        Self {
            q8: vec![0; Self::GROUPS * 64],
            q8_scales: vec![0; Self::GROUPS * 4],
            q4: vec![0; Self::GROUPS * 32],
            q4_scales: vec![0; Self::GROUPS * 2],
            parallelism: thread::available_parallelism().unwrap_or(NonZeroUsize::MIN),
        }
    }

    /// Pack every staged Q8 group.
    pub(in crate::kernels) fn pack(&mut self) -> Result<()> {
        ensure!(
            self.q8.len() == Self::GROUPS * 64
                && self.q8_scales.len() == Self::GROUPS * 4
                && self.q4.len() == Self::GROUPS * 32
                && self.q4_scales.len() == Self::GROUPS * 2,
            "draft MLP staging extent changed"
        );
        self.convert_groups()
    }
}

fn unpack_scale(word: u16) -> Result<f32> {
    let exponent = u32::from(word >> 10) & 31;
    let fraction = u32::from(word & 1023);
    ensure!(exponent != 31, "non-finite draft MLP scale");
    let magnitude = if exponent == 0 {
        fraction as f32 / 16_777_216.0
    } else {
        f32::from_bits(((exponent + 112) << 23) | (fraction << 13))
    };
    Ok(if word & 0x8000 == 0 {
        magnitude
    } else {
        -magnitude
    })
}

fn pack_scale(x: f32) -> Result<u16> {
    let magnitude = x.abs();
    ensure!(
        magnitude.is_finite() && magnitude <= 65_504.0,
        "draft MLP scale overflow"
    );
    let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
    let bits = magnitude.to_bits();
    let rounded = if bits < 0x3880_0000 {
        (magnitude * 16_777_216.0).round_ties_even() as u16
    } else {
        // Bias 127 -> 15 and retain ten fraction bits, nearest ties even.
        ((bits - 0x3800_0000 + 0x0fff + ((bits >> 13) & 1)) >> 13) as u16
    };
    Ok(sign | rounded)
}

fn code(x: f32, scale: f32) -> i8 {
    (x / scale).round_ties_even().clamp(-8.0, 7.0) as i8
}

fn pack_group(codes: &[u8; 64], scales: [u16; 2], out: &mut [u8; 32]) -> Result<u16> {
    let scales = [unpack_scale(scales[0])?, unpack_scale(scales[1])?];
    let mut values = [0.0; 64];
    let mut peak = 0.0_f32;
    for (index, (&q, value)) in codes.iter().zip(&mut values).enumerate() {
        *value = f32::from(q as i8) * scales[index / 32];
        if value.abs() > peak.abs() {
            peak = *value;
        }
    }
    if peak == 0.0 {
        out.fill(0);
        return Ok(0);
    }
    // The first largest magnitude maps to -8. One least-squares update
    // adjusts its signed scale, then all codes use the stored FP16 value.
    let initial = peak / (-8.0);
    let mut dot = 0.0;
    let mut norm = 0.0;
    for &x in &values {
        let q = f32::from(code(x, initial));
        dot += x * q;
        norm += q * q;
    }
    let fit = dot / norm;
    let bits = pack_scale(fit)?;
    let bits = if bits & 0x7fff == 0 { bits | 1 } else { bits };
    let step = unpack_scale(bits)?;
    for (v, p) in values.as_chunks::<2>().0.iter().zip(out.iter_mut()) {
        *p = (code(v[0], step) as u8 & 15) | ((code(v[1], step) as u8) << 4);
    }
    Ok(bits)
}
