//! Turbo4 value blocks: the 4-bit polar code the native runtime writes for
//! `turbo4` value caches.
//!
//! One block covers 128 channels of one token. The block stores the row norm as
//! a half float and one 4-bit centroid index per channel. Indices address 16
//! fixed centroids for a unit-norm row after a signed 128-point Walsh-Hadamard
//! rotation, so the packed bytes are meaningful only in the rotated domain.
//!
//! The arithmetic follows the native CPU reference
//! (`quantize_row_turbo4_0_ref` and `dequantize_row_turbo4_0`) operation by
//! operation in `f32`, so both produce the same block bytes for the same row.

use skippy_protocol::binary::{f16_bits_to_f32, f32_to_f16_bits};

pub const QK_TURBO4: usize = 128;
/// `ggml_half norm` plus one nibble per channel.
pub const TURBO4_BLOCK_BYTES: usize = 2 + QK_TURBO4 / 2;

include!("wht_signs.rs");

/// Centroids of 16 equal-probability intervals of N(0, 1), evaluated at unit
/// row norm. A rotated unit-norm row has channel variance 1/128, which the
/// stored norm restores.
const CENTROIDS: [f32; 16] = [
    -0.241_529, -0.182_877, -0.143_016, -0.111_036, -0.083_292, -0.058_050, -0.034_299, -0.011_349,
    0.011_349, 0.034_299, 0.058_050, 0.083_292, 0.111_036, 0.143_016, 0.182_877, 0.241_529,
];

const INV_SQRT_128: f32 = 0.088_388_35;

/// Upper bounds of the positive centroid intervals.
const POSITIVE_UPPER_BOUNDS: [f32; 7] = [
    0.022_824, 0.046_174, 0.070_671, 0.097_164, 0.127_026, 0.162_947, 0.212_203,
];

/// The first of the 16 intervals a rotated value falls below, counted without
/// a data-dependent branch. A rotated value selects its interval by comparing
/// its magnitude with the positive bounds and then choosing the side its
/// sign is on.
fn nearest_centroid(value: f32) -> u8 {
    let magnitude = value.abs();
    let above = POSITIVE_UPPER_BOUNDS
        .iter()
        .map(|bound| u8::from(magnitude > *bound))
        .sum::<u8>();
    // Negative zero belongs to the first positive interval, as in the scan.
    if value < 0.0 {
        7 - above
    } else {
        8 + above + u8::from(POSITIVE_UPPER_BOUNDS.contains(&magnitude))
    }
}

/// Forward rotation: sign vector 1, butterfly stages, `1/sqrt(128)` and sign
/// vector 2.
fn forward_wht(values: &mut [f32]) {
    for (value, sign) in values.iter_mut().zip(TURBO_WHT_S1) {
        *value *= f32::from(sign);
    }
    butterfly_stages(values);
    for (value, sign) in values.iter_mut().zip(TURBO_WHT_S2) {
        *value *= INV_SQRT_128 * f32::from(sign);
    }
}

/// Inverse rotation: sign vector 2, butterfly stages, `1/sqrt(128)` and sign
/// vector 1. Both sign vectors are self-inverse, so this order undoes
/// [`forward_wht`].
pub fn inverse_wht(values: &mut [f32]) {
    for (value, sign) in values.iter_mut().zip(TURBO_WHT_S2) {
        *value *= f32::from(sign);
    }
    butterfly_stages(values);
    for (value, sign) in values.iter_mut().zip(TURBO_WHT_S1) {
        *value *= INV_SQRT_128 * f32::from(sign);
    }
}

/// Applies [`inverse_wht`] to every block of a decoded row.
pub fn inverse_wht_row(row: &mut [f32]) {
    for block in row.as_chunks_mut::<QK_TURBO4>().0 {
        inverse_wht(block);
    }
}

fn butterfly_stages(values: &mut [f32]) {
    let mut half = 1;
    while half < values.len() {
        for pair in values.chunks_mut(half * 2) {
            let (low, high) = pair.split_at_mut(half);
            for (low, high) in low.iter_mut().zip(high) {
                let sum = *low + *high;
                *high = *low - *high;
                *low = sum;
            }
        }
        half *= 2;
    }
}

/// Writes the Turbo4 blocks for one row. The row length must be a multiple of
/// [`QK_TURBO4`] and `output` must hold [`quantized_row_bytes`] bytes for it.
pub fn quantize_row(row: &[f32], output: &mut [u8]) {
    let mut cursor = 0;
    for block in row.as_chunks::<QK_TURBO4>().0 {
        let mut norm_squared = 0.0_f32;
        for value in block {
            norm_squared += value * value;
        }
        let norm = norm_squared.sqrt();
        output[cursor..cursor + 2].copy_from_slice(&f32_to_f16_bits(norm).to_le_bytes());

        let mut rotated = [0.0_f32; QK_TURBO4];
        if norm > 1e-10 {
            let inverse = 1.0 / norm;
            for (slot, value) in rotated.iter_mut().zip(block) {
                *slot = value * inverse;
            }
        }
        forward_wht(&mut rotated);

        let mut indices = [0_u8; QK_TURBO4 / 2];
        for (channel, value) in rotated.iter().enumerate() {
            let index = nearest_centroid(*value);
            indices[channel / 2] |= index << ((channel % 2) * 4);
        }
        output[cursor + 2..cursor + TURBO4_BLOCK_BYTES].copy_from_slice(&indices);
        cursor += TURBO4_BLOCK_BYTES;
    }
}

/// Number of bytes [`quantize_row`] writes for a row of `channels` values.
pub fn quantized_row_bytes(channels: usize) -> usize {
    (channels / QK_TURBO4) * TURBO4_BLOCK_BYTES
}

/// Decodes one row's Turbo4 blocks into the rotated domain, as `f32` values
/// scaled by the stored norm. Attention over packed values works in this
/// domain and applies [`inverse_wht`] to its output; a codec that reconstructs
/// the value row itself applies it per block.
///
/// `bytes` must hold whole blocks and `channels` must equal
/// `bytes.len() / TURBO4_BLOCK_BYTES * QK_TURBO4`.
pub fn dequantize_row_rotated(bytes: &[u8], channels: usize, output: &mut Vec<f32>) {
    for block in bytes.as_chunks::<TURBO4_BLOCK_BYTES>().0 {
        let norm = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let indices = &block[2..];
        for channel in 0..QK_TURBO4 {
            let packed = indices[channel / 2];
            let index = ((packed >> ((channel % 2) * 4)) & 0xF) as usize;
            output.push(CENTROIDS[index] * norm);
        }
    }
    debug_assert_eq!(output.len() % channels, 0);
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOLDEN_ROWS: &str = include_str!("fixtures/turbo4_rows.golden");
    /// Every interval bound, for the reference scan.
    const CENTROID_UPPER_BOUNDS: [f32; 15] = [
        -0.212_203, -0.162_947, -0.127_026, -0.097_164, -0.070_671, -0.046_174, -0.022_824, 0.0,
        0.022_824, 0.046_174, 0.070_671, 0.097_164, 0.127_026, 0.162_947, 0.212_203,
    ];

    fn encoded(row: &[f32]) -> Vec<u8> {
        let mut bytes = vec![0_u8; quantized_row_bytes(row.len())];
        quantize_row(row, &mut bytes);
        bytes
    }

    /// The first interval a value falls below, found by scanning every
    /// bound in order.
    fn nearest_centroid_by_scan(value: f32) -> u8 {
        for (index, bound) in CENTROID_UPPER_BOUNDS.iter().enumerate() {
            if value < *bound {
                return index as u8;
            }
        }
        15
    }

    #[test]
    fn interval_counting_selects_the_same_interval_as_scanning_every_bound() {
        let mut values: Vec<f32> = (-40..=40).map(|step| step as f32 / 100.0).collect();
        values.extend(CENTROID_UPPER_BOUNDS);
        values.extend(CENTROID_UPPER_BOUNDS.iter().map(|bound| -bound));
        values.extend([-0.0, 0.0, 1.0, -1.0, 0.212_203 * (1.0 + f32::EPSILON)]);
        for value in values {
            assert_eq!(
                nearest_centroid(value),
                nearest_centroid_by_scan(value),
                "interval of {value}"
            );
        }
    }

    #[test]
    fn sign_vectors_are_the_native_tables() {
        for signs in [TURBO_WHT_S1, TURBO_WHT_S2] {
            assert!(signs.iter().all(|sign| sign.abs() == 1));
        }
        assert_ne!(TURBO_WHT_S1, TURBO_WHT_S2);
    }

    #[test]
    fn inverse_rotation_undoes_the_forward_rotation() {
        let row: Vec<f32> = (0..QK_TURBO4)
            .map(|index| ((index * 37 % 101) as f32 - 50.0) / 7.0)
            .collect();
        let mut rotated = row.clone();
        forward_wht(&mut rotated);
        inverse_wht(&mut rotated);
        for (restored, original) in rotated.iter().zip(&row) {
            assert!(
                (restored - original).abs() < 1e-4,
                "{restored} vs {original}"
            );
        }
    }

    /// Deterministic pseudo-random rows: a small LCG keeps the fixture
    /// reproducible without a dependency.
    pub(super) fn sample_row(seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..QK_TURBO4)
            .map(|_| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                ((state >> 8) as f32 / 16_777_216.0 - 0.5) * 4.0
            })
            .collect()
    }

    #[test]
    fn quantize_row_stores_the_row_norm_as_a_half() {
        let row = [0.5_f32; QK_TURBO4];
        let bytes = encoded(&row);
        assert_eq!(bytes.len(), TURBO4_BLOCK_BYTES);
        let norm = f16_bits_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
        assert!((norm - (QK_TURBO4 as f32).sqrt() * 0.5).abs() < 2.0);
    }

    #[test]
    fn partial_blocks_are_never_encoded() {
        assert!(encoded(&[0.25, 0.5]).is_empty());
    }

    #[test]
    fn decoded_row_returns_to_the_original_domain() {
        for seed in 1..8 {
            let row = sample_row(seed);
            let bytes = encoded(&row);
            let mut decoded = Vec::new();
            dequantize_row_rotated(&bytes, QK_TURBO4, &mut decoded);
            inverse_wht(&mut decoded);
            let error: f32 = decoded
                .iter()
                .zip(&row)
                .map(|(restored, original)| (restored - original).powi(2))
                .sum();
            let energy: f32 = row.iter().map(|value| value.powi(2)).sum();
            assert!(
                error / energy < 0.06,
                "seed {seed}: NMSE {}",
                error / energy
            );
        }
    }

    #[test]
    fn quantized_row_bytes_matches_block_layout() {
        assert_eq!(quantized_row_bytes(256), 2 * TURBO4_BLOCK_BYTES);
    }

    /// Each fixture row is 128 input values followed by the 66 block bytes
    /// the native CPU reference produced for them. Rows cover ordinary values,
    /// a near-zero row, a basis vector and an all-zero row.
    #[test]
    fn quantize_row_matches_the_native_reference_bytes() {
        let lines: Vec<&str> = GOLDEN_ROWS
            .lines()
            .filter(|line| !line.starts_with('#'))
            .collect();
        for [label, values, expected] in lines.as_chunks::<3>().0 {
            let row: Vec<f32> = values
                .split_whitespace()
                .map(|value| value.parse().expect("fixture value"))
                .collect();
            assert_eq!(row.len(), QK_TURBO4, "{label}");
            let bytes = encoded(&row);
            let expected: Vec<u8> = (0..expected.len())
                .step_by(2)
                .map(|index| {
                    u8::from_str_radix(&expected[index..index + 2], 16).expect("fixture byte")
                })
                .collect();
            assert_eq!(bytes, expected, "{label}");
        }
    }
}
