//! Page sample conversion for the TurboQuant archive.
//!
//! A KV page stores each sample as an IEEE 754 binary16 or binary32. The
//! codec reads rows of samples as `f32` and writes rows back sample by
//! sample. Writing half floats is the largest single cost of a decode, so on
//! AArch64 it uses the hardware conversion, which rounds to nearest even like
//! the shared software conversion. NaN payloads are left to the software
//! conversion.

use std::sync::OnceLock;

use skippy_protocol::binary::{f16_bits_to_f32, f32_to_f16_bits};

use crate::cachegen::archive::ValueType;

pub(super) fn element_bytes(value_type: ValueType) -> usize {
    match value_type {
        ValueType::F16 => 2,
        ValueType::F32 => 4,
        ValueType::Q8_0 | ValueType::Q4_0 => 0,
    }
}

/// Reads one row of `value_type` samples into `f32` values.
pub(super) fn read_row(row: &[u8], value_type: ValueType, output: &mut Vec<f32>) {
    output.clear();
    match value_type {
        ValueType::F16 => {
            for part in row.as_chunks::<2>().0 {
                output.push(f16_bits_to_f32(u16::from_le_bytes(*part)));
            }
        }
        ValueType::F32 => {
            for part in row.as_chunks::<4>().0 {
                output.push(f32::from_le_bytes(*part));
            }
        }
        ValueType::Q8_0 | ValueType::Q4_0 => {}
    }
}

/// Reads the row of one token out of a layer whose samples are stored
/// channel-major.
pub(super) fn read_transposed_row(
    layer: &[u8],
    total_tokens: usize,
    token: usize,
    value_type: ValueType,
    output: &mut Vec<f32>,
) {
    output.clear();
    let element = element_bytes(value_type);
    let channels = layer.len() / total_tokens / element;
    for channel in 0..channels {
        let offset = (channel * total_tokens + token) * element;
        output.push(read_element(&layer[offset..offset + element], element));
    }
}

pub(super) fn read_element(bytes: &[u8], element: usize) -> f32 {
    match element {
        2 => f16_bits_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])),
        _ => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
    }
}

/// Writes one row of `f32` samples as `value_type` samples.
pub(super) fn write_row(output: &mut [u8], value_type: ValueType, row: &[f32]) {
    match value_type {
        ValueType::F16 => write_f16_row(output, row),
        ValueType::F32 => {
            for (part, value) in output.as_chunks_mut::<4>().0.iter_mut().zip(row) {
                *part = value.to_le_bytes();
            }
        }
        ValueType::Q8_0 | ValueType::Q4_0 => {}
    }
}

/// Scatters one row of `f32` samples into a layer whose samples are stored
/// channel-major.
pub(super) fn write_transposed_row(
    layer: &mut [u8],
    total_tokens: usize,
    token: usize,
    value_type: ValueType,
    row: &[f32],
) {
    let element = element_bytes(value_type);
    for (channel, value) in row.iter().enumerate() {
        let offset = (channel * total_tokens + token) * element;
        write_single(&mut layer[offset..offset + element], element, *value);
    }
}

fn write_single(output: &mut [u8], element: usize, value: f32) {
    match element {
        2 => output[..2].copy_from_slice(&f32_to_f16_bits(value).to_le_bytes()),
        _ => output[..4].copy_from_slice(&value.to_le_bytes()),
    }
}

fn write_f16_row(output: &mut [u8], row: &[f32]) {
    let (blocks, tail) = output.as_chunks_mut::<8>();
    let (samples, tail_samples) = row.as_chunks::<4>();
    for (block, sample) in blocks.iter_mut().zip(samples) {
        *block = f16x4(sample);
    }
    for (pair, value) in tail.as_chunks_mut::<2>().0.iter_mut().zip(tail_samples) {
        *pair = f32_to_f16_bits(*value).to_le_bytes();
    }
}

/// Four half floats, little-endian.
fn f16x4(samples: &[f32; 4]) -> [u8; 8] {
    #[cfg(target_arch = "aarch64")]
    if hardware_half_floats() && !samples.iter().any(|value| value.is_nan()) {
        // SAFETY: the target features were detected at run time and the
        // pointers address whole input and output arrays.
        return unsafe { pack_f16x4(samples) };
    }
    let mut packed = [0_u8; 8];
    for (pair, value) in packed.as_chunks_mut::<2>().0.iter_mut().zip(samples) {
        *pair = f32_to_f16_bits(*value).to_le_bytes();
    }
    packed
}

/// Whether the hardware half-float conversion is available.
#[cfg(target_arch = "aarch64")]
fn hardware_half_floats() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        std::arch::is_aarch64_feature_detected!("neon")
            && std::arch::is_aarch64_feature_detected!("fp16")
    })
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon", enable = "fp16")]
unsafe fn pack_f16x4(samples: &[f32; 4]) -> [u8; 8] {
    use std::arch::aarch64::{
        float16x4_t, float32x4_t, uint16x4_t, vcvt_f16_f32, vld1q_f32, vst1_u16,
    };

    // SAFETY: within this unsafe function, the load reads four whole samples.
    let (input, output) = unsafe {
        let input: float32x4_t = vld1q_f32(samples.as_ptr());
        let halves: float16x4_t = vcvt_f16_f32(input);
        (
            input,
            std::mem::transmute::<float16x4_t, uint16x4_t>(halves),
        )
    };
    let _ = input;
    let mut packed = [0_u16; 4];
    // SAFETY: the store writes four whole half floats.
    unsafe { vst1_u16(packed.as_mut_ptr(), output) };
    let mut bytes = [0_u8; 8];
    for (pair, half) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(packed) {
        *pair = half.to_le_bytes();
    }
    bytes
}

#[cfg(not(target_arch = "aarch64"))]
fn hardware_half_floats() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_half_floats_match_the_software_conversion() {
        let mut state = 0x2545_f491_u32;
        let mut samples = Vec::new();
        // Boundaries of binary16, subnormals, signed zeros and random values.
        for value in [
            0.0,
            -0.0,
            6.1e-5,
            6.104e-5,
            1.0e-8,
            -3.3e-5,
            65_504.0,
            65_519.99,
            65_520.0,
            1e30,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.0,
            -1.0,
            0.1,
            1024.0,
        ] {
            samples.push(value);
        }
        for _ in 0..1_000 {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            samples.push(f32::from_bits(state & 0x7fff_ffff | 0x3f80_0000) - 1.5);
            samples.push(f32::from_bits(state >> 9) * 1e-20);
        }
        for chunk in samples.as_chunks::<4>().0 {
            let mut expected = [0_u8; 8];
            for (pair, value) in expected.as_chunks_mut::<2>().0.iter_mut().zip(chunk) {
                *pair = f32_to_f16_bits(*value).to_le_bytes();
            }
            assert_eq!(f16x4(chunk), expected, "{chunk:?}");
        }
        let nan = [f32::NAN; 4];
        let mut expected = [0_u8; 8];
        for pair in expected.as_chunks_mut::<2>().0.iter_mut() {
            *pair = f32_to_f16_bits(f32::NAN).to_le_bytes();
        }
        assert_eq!(f16x4(&nan), expected);
    }

    #[test]
    fn row_writes_cover_every_sample_and_nothing_else() {
        let row: Vec<f32> = (0..1_007).map(|index| index as f32 / 3.0).collect();
        let mut output = vec![0_u8; row.len() * 2];
        write_row(&mut output, ValueType::F16, &row);
        let mut expected = vec![0_u8; row.len() * 2];
        for (pair, value) in expected.as_chunks_mut::<2>().0.iter_mut().zip(&row) {
            *pair = f32_to_f16_bits(*value).to_le_bytes();
        }
        assert_eq!(output, expected);
    }
}
