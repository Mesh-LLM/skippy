//! TurboQuant Turbo4 groups for the activation wire.
//!
//! Each run of [`GROUP`] values in a row is encoded like one `GGML_TYPE_TURBO4_0`
//! block: a binary16 L2 norm, then the 4-bit nearest centroids of the normed
//! values after a forward Walsh-Hadamard rotation with the Turbo4 sign patterns.
//! Decoding reconstructs the rotated values and applies the inverse rotation, so
//! the receiver gets values back in the original domain.

use std::io;

use super::{ActivationShape, checked_wire_bytes, f16_bits, invalid_data, validate_payload_bytes};

/// Values per rotation group, and the padded size of a row's last group.
pub(super) const GROUP: usize = 128;
/// One encoded group: a binary16 norm and one nibble per value.
const BLOCK_BYTES: usize = 2 + GROUP / 2;
const INV_SQRT_GROUP: f32 = 0.088_388_346;
/// Groups at or below this norm skip the rotation and store the zero norm.
const ZERO_NORM_FLOOR: f32 = 1e-10;
/// Reconstruction points of a unit-normed, rotated value, in nibble order.
const CENTROIDS: [f32; 16] = [
    -0.241_529, -0.182_877, -0.143_016, -0.111_036, -0.083_292, -0.058_05, -0.034_299, -0.011_349,
    0.011_349, 0.034_299, 0.058_05, 0.083_292, 0.111_036, 0.143_016, 0.182_877, 0.241_529,
];

/// Sign pattern applied before the butterfly stages of the forward rotation.
const SIGNS_FIRST: [f32; 128] = [
    -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    -1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 1.0,
    1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0,
    -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0,
    -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0,
    1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0,
    1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, -1.0,
    -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0,
];

/// Sign pattern applied after the butterfly stages of the forward rotation.
const SIGNS_SECOND: [f32; 128] = [
    1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0,
    1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    -1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0,
    1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0,
    -1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0,
    -1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0,
    -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0,
    -1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, -1.0,
];

/// In-place rotation of one group. The inverse applies the sign patterns in
/// the opposite order; the butterfly stages are their own inverse up to the
/// `1 / sqrt(GROUP)` normalization that both directions apply once.
fn transform(values: &mut [f32; GROUP], inverse: bool) {
    let (first, second) = if inverse {
        (SIGNS_SECOND, SIGNS_FIRST)
    } else {
        (SIGNS_FIRST, SIGNS_SECOND)
    };
    for (value, sign) in values.iter_mut().zip(&first) {
        *value *= sign;
    }
    let mut half = 1;
    while half < GROUP {
        for start in (0..GROUP).step_by(half * 2) {
            for offset in 0..half {
                let low = start + offset;
                let (a, b) = (values[low], values[low + half]);
                values[low] = a + b;
                values[low + half] = a - b;
            }
        }
        half *= 2;
    }
    for (value, sign) in values.iter_mut().zip(&second) {
        *value = *value * INV_SQRT_GROUP * sign;
    }
}

/// Index of the nearest centroid; the midpoint thresholds sit below each
/// reconstruction point, so a value on a threshold rounds toward zero.
fn nearest_centroid(value: f32) -> usize {
    const THRESHOLDS: [f32; 15] = [
        -0.212_203, -0.162_947, -0.127_026, -0.097_164, -0.070_671, -0.046_174, -0.022_824, 0.0,
        0.022_824, 0.046_174, 0.070_671, 0.097_164, 0.127_026, 0.162_947, 0.212_203,
    ];
    let mut index = 0;
    while index < THRESHOLDS.len() && value >= THRESHOLDS[index] {
        index += 1;
    }
    index
}

fn encode_group(src: &[f32; GROUP], out: &mut Vec<u8>) -> io::Result<()> {
    let norm_sq = src.iter().fold(0.0_f32, |sum, value| sum + value * value);
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || norm > 65_504.0 {
        return Err(invalid_data("Turbo4 activation group norm is out of range"));
    }

    let norm_bits = f16_bits::f32_to_f16_bits(norm);
    let mut rotated = [0.0_f32; GROUP];
    if norm > ZERO_NORM_FLOOR {
        let inverse_norm = 1.0 / norm;
        rotated.copy_from_slice(src);
        for value in &mut rotated {
            *value *= inverse_norm;
        }
        transform(&mut rotated, false);
    }

    out.extend_from_slice(&norm_bits.to_le_bytes());
    let mut packed = [0_u8; GROUP / 2];
    for (index, value) in rotated.iter().enumerate() {
        packed[index / 2] |= (nearest_centroid(*value) as u8) << ((index % 2) * 4);
    }
    out.extend_from_slice(&packed);
    Ok(())
}

fn decode_group(block: &[u8]) -> io::Result<[f32; GROUP]> {
    let norm = f16_bits::f16_bits_to_f32(u16::from_le_bytes(
        block[..2].try_into().expect("Turbo4 block norm prefix"),
    ));
    if !norm.is_finite() || norm.is_sign_negative() {
        return Err(invalid_data(
            "Turbo4 activation group norm is not finite and non-negative",
        ));
    }
    let mut rotated = [0.0_f32; GROUP];
    for (index, value) in rotated.iter_mut().enumerate() {
        let nibble = (block[2 + index / 2] >> ((index % 2) * 4)) & 0xF;
        *value = CENTROIDS[usize::from(nibble)] * norm;
    }
    transform(&mut rotated, true);
    Ok(rotated)
}

#[cfg(test)]
fn decode_block(block: &[u8], out: &mut Vec<f32>) -> io::Result<()> {
    out.extend_from_slice(&decode_group(block)?);
    Ok(())
}

fn groups_per_row(shape: ActivationShape) -> usize {
    shape.columns.div_ceil(GROUP)
}

pub(super) fn encoded_len(shape: ActivationShape) -> io::Result<usize> {
    let row_bytes = groups_per_row(shape)
        .checked_mul(BLOCK_BYTES)
        .ok_or_else(|| invalid_data("Turbo4 row byte count overflow"))?;
    checked_wire_bytes(shape.rows()?, row_bytes)
}

pub(super) fn encode_bytes_into(
    shape: ActivationShape,
    bytes: &[u8],
    out: &mut Vec<u8>,
) -> io::Result<()> {
    encoded_len(shape)?;
    for row in bytes.as_chunks::<4>().0.chunks_exact(shape.columns) {
        for chunk in row.chunks(GROUP) {
            let mut values = [0.0; GROUP];
            for (value, raw) in values.iter_mut().zip(chunk) {
                *value = f32::from_le_bytes(*raw);
            }
            encode_group(&values, out)?;
        }
    }
    Ok(())
}

pub(super) fn decode_bytes_into(
    shape: ActivationShape,
    payload: &[u8],
    out: &mut Vec<u8>,
) -> io::Result<()> {
    validate_payload_bytes(payload.len(), encoded_len(shape)?)?;
    for row in payload
        .as_chunks::<BLOCK_BYTES>()
        .0
        .chunks_exact(groups_per_row(shape))
    {
        let mut remaining = shape.columns;
        for block in row {
            let values = decode_group(block)?;
            let count = remaining.min(GROUP);
            for value in &values[..count] {
                out.extend_from_slice(&value.to_le_bytes());
            }
            remaining -= count;
        }
    }
    Ok(())
}

#[cfg(test)]
/// Rows are self-contained, so concatenating independently encoded row chunks
/// is byte-identical to encoding the complete shape at once.
pub(super) fn encode(shape: ActivationShape, values: &[f32]) -> io::Result<Vec<u8>> {
    super::validate_finite(values)?;
    let mut out = Vec::with_capacity(encoded_len(shape)?);
    let mut group = [0.0_f32; GROUP];
    for row in values.chunks_exact(shape.columns) {
        for values in row.chunks(GROUP) {
            group.fill(0.0);
            group[..values.len()].copy_from_slice(values);
            encode_group(&group, &mut out)?;
        }
    }
    Ok(out)
}

#[cfg(test)]
pub(super) fn decode(shape: ActivationShape, payload: &[u8]) -> io::Result<Vec<f32>> {
    let row_bytes = groups_per_row(shape)
        .checked_mul(BLOCK_BYTES)
        .ok_or_else(|| invalid_data("Turbo4 row byte count overflow"))?;
    validate_payload_bytes(payload.len(), checked_wire_bytes(shape.rows()?, row_bytes)?)?;
    let mut out = Vec::with_capacity(shape.elements()?);
    for row in payload.chunks_exact(row_bytes) {
        let mut values = Vec::with_capacity(groups_per_row(shape) * GROUP);
        for block in row.as_chunks::<BLOCK_BYTES>().0 {
            decode_block(block, &mut values)?;
        }
        values.truncate(shape.columns);
        out.extend_from_slice(&values);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::StageActivationCodec;

    struct Case {
        norm_bits: u32,
        packed: [u8; GROUP / 2],
    }

    /// Norm and centroid bytes of five groups (unit scale, small scale, one
    /// large outlier, all zero, tiny scale) encoded by the native CPU reference
    /// `quantize_row_turbo4_0_ref` from `ggml-turbo4.c`, compiled without
    /// floating-point contraction.
    const NATIVE_REFERENCE: [Case; 5] = [
        Case {
            norm_bits: 0x40c9ab9c,
            packed: [
                0xad, 0xbc, 0xc9, 0x58, 0x66, 0x99, 0x55, 0x85, 0x81, 0x81, 0x68, 0x2a, 0x4b, 0xaa,
                0x32, 0x56, 0xb8, 0x63, 0x97, 0x7b, 0xdb, 0x49, 0x94, 0x38, 0x7d, 0x56, 0xd1, 0x6f,
                0x66, 0x57, 0x58, 0x73, 0x61, 0x23, 0xe9, 0xd7, 0x86, 0xa7, 0x48, 0xa9, 0x68, 0xc7,
                0x92, 0x46, 0x4a, 0x45, 0xac, 0x5d, 0xd7, 0x4b, 0x99, 0x24, 0x4d, 0xa4, 0x4d, 0x8d,
                0x78, 0xad, 0xc7, 0x54, 0x37, 0x87, 0x82, 0x2b,
            ],
        },
        Case {
            norm_bits: 0x3e4f1b7a,
            packed: [
                0xa9, 0xd6, 0x5b, 0xa8, 0x86, 0x85, 0x27, 0x68, 0xa9, 0x05, 0x83, 0x42, 0x2b, 0x62,
                0x64, 0xcc, 0x8d, 0x9e, 0x49, 0xba, 0x96, 0x52, 0xb4, 0x9a, 0xc4, 0x83, 0x18, 0x98,
                0x5a, 0xbd, 0x39, 0x45, 0x8c, 0x9b, 0x2a, 0x45, 0xa0, 0x27, 0x34, 0xd1, 0x75, 0xd9,
                0xc9, 0x37, 0xb4, 0x75, 0xa3, 0xc5, 0x4c, 0x47, 0xc4, 0xc5, 0xa8, 0xb7, 0x4b, 0x6b,
                0x65, 0xe5, 0x66, 0x65, 0x85, 0x3a, 0x29, 0xb5,
            ],
        },
        Case {
            norm_bits: 0x461c4000,
            packed: [
                0x4b, 0xb4, 0xbb, 0xbb, 0xbb, 0x4b, 0x44, 0xb4, 0x4b, 0x4b, 0x44, 0xbb, 0xbb, 0xbb,
                0xbb, 0x4b, 0x4b, 0x4b, 0xbb, 0xb4, 0xb4, 0x4b, 0xb4, 0xbb, 0xbb, 0xb4, 0x44, 0x44,
                0xb4, 0x4b, 0x4b, 0x4b, 0xbb, 0x44, 0x4b, 0x44, 0x44, 0xbb, 0x4b, 0x4b, 0x44, 0xbb,
                0x44, 0xbb, 0xb4, 0xbb, 0x4b, 0xbb, 0xbb, 0xb4, 0x44, 0x44, 0x44, 0xbb, 0x44, 0x44,
                0x44, 0xbb, 0x44, 0xbb, 0xbb, 0x4b, 0x4b, 0xbb,
            ],
        },
        Case {
            norm_bits: 0x00000000,
            packed: [
                0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88,
                0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88,
                0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88,
                0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88,
                0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88,
            ],
        },
        Case {
            norm_bits: 0x36dcc765,
            packed: [
                0x47, 0x24, 0xa9, 0xe7, 0x96, 0x87, 0xbb, 0xb2, 0x99, 0xc5, 0xc9, 0x4a, 0x88, 0x58,
                0x0b, 0x99, 0x67, 0x9c, 0xbc, 0xb7, 0x12, 0xb5, 0x49, 0x73, 0xb7, 0x97, 0x22, 0x96,
                0x92, 0xab, 0xb2, 0x88, 0x7a, 0x67, 0xf2, 0x7c, 0x55, 0x87, 0x53, 0x65, 0x8e, 0x7d,
                0xc9, 0x4b, 0x3a, 0xa8, 0x95, 0x41, 0xa1, 0xc7, 0x47, 0x07, 0xb3, 0x6c, 0xbc, 0x75,
                0xa6, 0x38, 0x76, 0x26, 0x67, 0x48, 0x64, 0x85,
            ],
        },
    ];

    fn reference_inputs() -> [[f32; GROUP]; 5] {
        let mut state = 0x9E37_79B9_u64;
        let mut lcg = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) & 0xFF_FFFF) as f32 / 8_388_608.0 - 1.0
        };
        let mut groups = [[0.0_f32; GROUP]; 5];
        for index in 0..GROUP {
            groups[0][index] = lcg();
            groups[1][index] = lcg() * 0.03;
            groups[2][index] = lcg();
            groups[4][index] = lcg() * 1e-6;
        }
        groups[2][7] = 1e4;
        groups
    }

    fn encode_group_bytes(src: &[f32; GROUP]) -> Vec<u8> {
        let mut out = Vec::new();
        encode_group(src, &mut out).unwrap();
        out
    }

    #[test]
    fn encode_matches_the_native_cpu_reference() {
        for (src, case) in reference_inputs().iter().zip(&NATIVE_REFERENCE) {
            let encoded = encode_group_bytes(src);
            let norm = sqrt_norm(src).to_bits();
            assert_eq!(norm, case.norm_bits, "group norm");
            assert_eq!(encoded[2..], case.packed);
        }
    }

    /// The native encoder (`quantize_row_turbo4_0_ref`) and decoder
    /// (`dequantize_row_turbo4_0` followed by the inverse `turbo_wht`) applied
    /// to 512 generated groups spanning eight value families. One line per
    /// group: the family, the 66 encoded bytes, an FNV-1a hash over the native
    /// decoded f32 bits, and the largest absolute error against the input.
    const NATIVE_ORACLE: &str = include_str!("fixtures/turbo4_native_oracle.txt");

    /// The oracle harness's `uint64_t` LCG; one stream shared by every group.
    struct OracleLcg(u64);

    impl OracleLcg {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 33) & 0xFF_FFFF) as f32 / 8_388_608.0 - 1.0
        }
    }

    /// The harness draws three values per element and keeps one per family.
    fn oracle_input(lcg: &mut OracleLcg, index: usize) -> [f32; GROUP] {
        let mut values = [0.0_f32; GROUP];
        for value in &mut values {
            let (a, b, c) = (lcg.next(), lcg.next(), lcg.next());
            *value = match index % 8 {
                0 => a,
                1 => (a + b + c) * 0.577,
                2 => a * 0.01,
                3 => a * 1000.0,
                4 => a * 0.001,
                5 => 0.0,
                6 => a * 0.05,
                _ => a * 1e-6,
            };
        }
        if index % 8 == 4 && index % 16 == 4 {
            values[7] = 3.0;
        }
        values
    }

    fn fnv1a_over_f32(values: &[f32]) -> u64 {
        values
            .iter()
            .flat_map(|value| value.to_bits().to_le_bytes())
            .fold(1_469_598_103_934_665_603_u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(1_099_511_628_211)
            })
    }

    #[test]
    fn encode_and_decode_match_the_native_oracle_on_generated_groups() {
        assert_eq!(NATIVE_ORACLE.lines().count(), 512);
        let mut lcg = OracleLcg(0x9E37_79B9);
        for (index, line) in NATIVE_ORACLE.lines().enumerate() {
            let mut fields = line.split(' ');
            let family: usize = fields.next().unwrap().parse().unwrap();
            let payload_hex = fields.next().unwrap();
            assert_eq!(
                payload_hex.len(),
                BLOCK_BYTES * 2,
                "group {index} payload length"
            );
            let payload: Vec<u8> = (0..BLOCK_BYTES)
                .map(|byte| u8::from_str_radix(&payload_hex[byte * 2..byte * 2 + 2], 16).unwrap())
                .collect();
            let native_hash = u64::from_str_radix(fields.next().unwrap(), 16).unwrap();
            let native_max_error =
                f32::from_bits(u32::from_str_radix(fields.next().unwrap(), 16).unwrap());
            assert_eq!(family, index % 8);

            let src = oracle_input(&mut lcg, index);
            let encoded = encode_group_bytes(&src);
            assert_eq!(encoded, payload, "group {index} (family {family}) payload");

            let mut decoded = Vec::with_capacity(GROUP);
            decode_block(&payload, &mut decoded).unwrap();
            assert_eq!(decoded.len(), GROUP);
            assert_eq!(
                fnv1a_over_f32(&decoded),
                native_hash,
                "group {index} (family {family}) decoded values"
            );
            let max_error = decoded
                .iter()
                .zip(&src)
                .map(|(decoded, source)| (decoded - source).abs())
                .fold(0.0_f32, f32::max);
            assert_eq!(
                max_error.to_bits(),
                native_max_error.to_bits(),
                "group {index} (family {family}) max error"
            );
        }
    }

    fn sqrt_norm(src: &[f32; GROUP]) -> f32 {
        src.iter()
            .fold(0.0_f32, |sum, value| sum + value * value)
            .sqrt()
    }

    #[test]
    fn inverse_rotation_restores_the_input() {
        let mut state = 1_u32;
        let mut values = [0.0_f32; GROUP];
        for value in &mut values {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            *value = (state & 0xFFFF) as f32 / 3_000.0 - 10.0;
        }
        let original = values;
        transform(&mut values, false);
        transform(&mut values, true);
        // The rotation is orthogonal, so the worst error scales with the group
        // norm rather than with each value.
        let norm = sqrt_norm(&original);
        for (restored, source) in values.iter().zip(&original) {
            let error = (restored - source).abs();
            assert!(
                error <= 1e-5 * norm,
                "{restored} vs {source}: {error} for norm {norm}"
            );
        }
    }

    #[test]
    fn decoded_values_stay_within_the_centroid_error_of_their_group_norm() {
        for src in reference_inputs()
            .into_iter()
            .filter(|src| sqrt_norm(src) > 0.0)
        {
            let encoded = encode_group_bytes(&src);
            let mut decoded = Vec::new();
            decode_block(&encoded, &mut decoded).unwrap();
            // Every rotated value is reconstructed within the outer centroid
            // spacing of its quantized value, so each original value is within
            // that absolute error times the group norm.
            let bound = 0.241_53 * sqrt_norm(&src);
            for (value, original) in decoded.iter().zip(&src) {
                assert!((value - original).abs() < bound, "{value} vs {original}");
            }
        }
    }

    #[test]
    fn rows_are_self_contained_and_the_last_group_is_padded() {
        let columns = 3 * GROUP + 100;
        let mut state = 7_u32;
        let values = (0..2 * columns)
            .map(|_| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                (state & 0xFFFF) as f32 / 2_000.0 - 8.0
            })
            .collect::<Vec<_>>();
        let shape = ActivationShape::new(2, 0, columns);
        let row_bytes = 4 * BLOCK_BYTES;
        assert_eq!(encoded_len(shape).unwrap(), 2 * row_bytes);
        assert_eq!(
            encoded_len(ActivationShape::new(1, 0, GROUP)).unwrap(),
            BLOCK_BYTES
        );

        let whole = encode(shape, &values).unwrap();
        let raw = values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let mut encoded = vec![42];
        encode_bytes_into(shape, &raw, &mut encoded).unwrap();
        assert_eq!(&encoded[1..], whole);
        let mut decoded_bytes = vec![42];
        decode_bytes_into(shape, &whole, &mut decoded_bytes).unwrap();
        let expected = decode(shape, &whole)
            .unwrap()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(&decoded_bytes[1..], expected);
        let split = ActivationShape::new(1, 0, columns);
        let halves = [
            encode(split, &values[..columns]).unwrap(),
            encode(split, &values[columns..]).unwrap(),
        ]
        .concat();
        assert_eq!(whole, halves);

        let decoded = decode(shape, &whole).unwrap();
        assert_eq!(decoded.len(), values.len());
        for (value, original) in decoded.iter().zip(&values) {
            assert!(
                (value - original).abs() <= 0.25 * 11.0 * 12.0,
                "{value} vs {original}"
            );
        }
    }

    #[test]
    fn codec_uses_the_kv_cache_block_ratio() {
        let columns = 2560;
        let shape = ActivationShape::new(1, 0, columns);
        assert_eq!(encoded_len(shape).unwrap(), columns / GROUP * BLOCK_BYTES);
        let raw = super::super::encoded_len(StageActivationCodec::RawF32V1, shape).unwrap();
        let turbo =
            super::super::encoded_len(StageActivationCodec::Turbo4Group128V1, shape).unwrap();
        assert_eq!(raw * BLOCK_BYTES, turbo * GROUP * 4);
    }

    #[test]
    fn checks_the_norm_limit_before_binary16_rounding() {
        let shape = ActivationShape::new(1, 0, GROUP);
        let mut values = [0.0; GROUP];
        values[0] = 65_504.0;
        assert!(encode(shape, &values).is_ok());
        values[0] = 65_505.0;
        assert_eq!(
            encode(shape, &values).unwrap_err().to_string(),
            "Turbo4 activation group norm is out of range"
        );
    }

    #[test]
    fn rejects_non_finite_inputs_overflowing_norms_and_malformed_payloads() {
        let shape = ActivationShape::new(1, 0, GROUP);
        let mut invalid = [0.5_f32; GROUP];
        invalid[3] = f32::NAN;
        assert_eq!(
            encode(shape, &invalid).unwrap_err().to_string(),
            "activation values must be finite"
        );
        invalid[3] = f32::MAX;
        assert_eq!(
            encode(shape, &invalid).unwrap_err().to_string(),
            "Turbo4 activation group norm is out of range"
        );
        assert_eq!(
            decode(shape, &[0_u8; BLOCK_BYTES - 1])
                .unwrap_err()
                .to_string(),
            "activation payload size mismatch"
        );
        let mut negative_norm = vec![0_u8; BLOCK_BYTES];
        negative_norm[..2].copy_from_slice(&0x8000_u16.to_le_bytes());
        assert_eq!(
            decode(shape, &negative_norm).unwrap_err().to_string(),
            "Turbo4 activation group norm is not finite and non-negative"
        );
        negative_norm[..2].copy_from_slice(&0x7C01_u16.to_le_bytes());
        assert_eq!(
            decode(shape, &negative_norm).unwrap_err().to_string(),
            "Turbo4 activation group norm is not finite and non-negative"
        );
    }
}
