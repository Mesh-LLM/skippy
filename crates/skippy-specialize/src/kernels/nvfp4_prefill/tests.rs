//! Selection of the prompt NVFP4 entries, and models of the arithmetic and data layout of
//! their kernels.
use super::*;
use crate::{
    kernels::resident::layout::{HIDDEN, INTERMEDIATE},
    reference::{
        embedding_norm::round_bf16,
        nvfp4_linear::{self, Matrix, swizzled_scale_offset},
        nvfp4_quantize,
    },
};

#[test]
fn the_product_table_takes_only_full_tiles_with_bounded_scales() {
    let table = Entry::Nvfp4GateUpProductTable;
    let lut = Entry::Nvfp4GateUpLut;
    for rows in 0..=2049 {
        let expected = match rows {
            1024 | 2048 => Some(table),
            256..=2048 => Some(lut),
            _ => None,
        };
        for factor in [f32::from_bits(1), 1.0, 256.0] {
            assert_eq!(gate_up(rows, factor, 1.0), expected, "{rows} {factor}");
        }
        for factor in [-1.0, 0.0, 256.0_f32.next_up(), f32::NAN, f32::INFINITY] {
            assert_eq!(
                gate_up(rows, factor, 1.0),
                expected.map(|_| lut),
                "{rows} {factor}"
            );
        }
        assert_eq!(gate_up(rows, 1.0, 0.0), expected.map(|_| lut), "{rows}");
    }
    assert_eq!(gate_up_tile(table), [128, 128]);
    assert_eq!(gate_up_tile(lut), [256, 64]);
}

#[test]
fn the_packed_down_projection_takes_only_full_tiles() {
    for rows in 0..=2049 {
        let expected = match rows {
            1024 | 2048 => Some(Entry::Nvfp4DownPacked),
            1025..=2047 => Some(Entry::Nvfp4DownTma),
            _ => None,
        };
        assert_eq!(down(rows), expected, "{rows}");
    }
}

#[test]
fn product_down_gain_stays_in_the_corrected_reciprocal_domain() {
    let min = 2.0_f32.powi(-32);
    let max = 2.0_f32.powi(32);
    for gain in [min, 1.0, max] {
        assert!(admits_product_gain(gain));
    }
    for invalid in [
        -1.0,
        0.0,
        min.next_down(),
        max.next_up(),
        f32::NAN,
        f32::INFINITY,
    ] {
        assert!(!admits_product_gain(invalid));
    }
}

const MIDPOINTS: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];

fn e2m1(value: f32) -> usize {
    MIDPOINTS
        .iter()
        .enumerate()
        .filter(|&(i, &t)| value > t || (value == t && i % 2 == 1))
        .count()
}

fn corrected(x: f32, d: f32) -> f32 {
    let r = 1.0 / d;
    let x = x.min(8.0 * d);
    let p = x * r;
    (-p).mul_add(d, x).mul_add(r, p)
}

/// Near a rounding boundary all intermediates are normal (or zero).
/// For u=2^-24 the initial product has relative error ≤2u+u², and the
/// residual correction before final rounding has error ≤(2u+u²)².
/// Outside ±16 denominator ULPs the distance to the nearest midpoint
/// exceeds both rounding errors. Normalize d to [1,2) by an exact power
/// of two. All BF16 inputs near a possible midpoint then lie in [1/8,16).
#[test]
fn one_rn_reciprocal_and_residual_correction_preserve_every_e2m1_boundary() {
    let mut cases = [0; 7];
    let mut ties = 0;
    let mut without_correction = 0;
    for exponent in 124..131 {
        for fraction in 0..128 {
            let x = f32::from_bits(exponent << 23 | fraction << 16);
            for (i, &t) in MIDPOINTS.iter().enumerate() {
                let center = (x / t).to_bits();
                for bits in (center - 16)..=(center + 16) {
                    let d = f32::from_bits(bits);
                    if !(1.0..2.0).contains(&d) {
                        continue;
                    }
                    cases[i] += 1;
                    ties += usize::from(x / d == t);
                    let expected = e2m1(x / d);
                    without_correction += usize::from(e2m1(x * (1.0 / d)) != expected);
                    assert_eq!(e2m1(corrected(x, d)), expected);
                }
            }
        }
    }
    assert_eq!(cases, [4224; 7]);
    assert_eq!((ties, without_correction), (911, 258));
    for d in [2.0_f32.powi(-41), 1.0, 2.0_f32.powi(41)] {
        for bits in 0..0x7f80 {
            let x = f32::from_bits(bits << 16);
            assert_eq!(e2m1(corrected(x, d)), e2m1(x / d));
        }
    }
}

#[test]
fn paired_epilogue_and_vector_drains_cover_each_output_once() {
    for [tokens, channels] in [[128, 128], [256, 64]] {
        let mut staged = vec![0u8; tokens * channels];
        let mut written = staged.clone();
        for thread in 0..256 {
            let warp = thread / 32;
            let lane = thread % 32;
            let first_token = (warp / (channels / 32)) * 64 + lane / 4;
            let first_column = (warp % (channels / 32)) * 32 + (lane % 4) * 2;
            for offset in 0..8 {
                let row = first_token + offset * 8;
                let drain = thread + offset * 256;
                for c in 0..8 {
                    let col = first_column + (c / 2) * 8 + c % 2;
                    staged[row * channels + col] += 1;
                    written[drain * 8 + c] += 1;
                }
            }
        }
        assert!(staged.iter().all(|&count| count == 1));
        assert_eq!(written, staged);
    }
}

#[test]
fn both_gate_up_weight_regions_retain_their_m128_scale_layout() {
    for (tile, channels) in [(0, 64), (64, 64), (0, 128)] {
        for warp in 0..8 {
            let first = (warp % (channels / 32)) * 32;
            for lane in 0..32 {
                let phase = (lane >> 1) & 3;
                let matrix = lane >> 3;
                let b = (first + (lane & 7)) * 64 + (phase ^ (matrix & 1)) * 16;
                let sb = (lane / 4) * 16 + (tile + first) / 32 * 4;
                for half in 0..2 {
                    for (mr, delta) in [0, 128, 256, 384, 2048, 2176, 2304, 2432]
                        .into_iter()
                        .enumerate()
                    {
                        let offset = (mr / 4) * channels + (mr % 4) * 8;
                        let row = first + (lane & 7) + offset;
                        assert!(row < channels * 2);
                        assert_eq!(
                            (b ^ (half * 32)) + offset * 64,
                            row * 64 + ((half * 2 + (matrix & 1)) ^ phase) * 16
                        );
                        let scale_row = tile + first + lane / 4 + (mr % 4) * 8;
                        assert_eq!(
                            sb + delta + half * 512,
                            (scale_row % 32) * 16
                                + (scale_row / 32) * 4
                                + half * 512
                                + (mr / 4) * 2048
                        );
                        assert!(sb + delta + half * 512 + 1024 + 4 <= 4096);
                    }
                }
            }
        }
    }
}

#[test]
fn gate_up_reads_the_packed_codes_and_native_scale_tiles() {
    let [gain, weight_divisor] = [2.0, 4.0];
    let rows = 257;
    let mut input = vec![0; rows * HIDDEN];
    let group = [6.0, -6.0, 3.0, -3.0, 0.5, -0.5, 0.0, -0.0].map(round_bf16);
    for (row, k) in [(0, 0), (1, 128), (256, HIDDEN - 16)] {
        let offset = row * HIDDEN + k;
        input[offset..offset + 8].copy_from_slice(&group);
    }
    let a = nvfp4_quantize::run(&input, rows, HIDDEN, gain).unwrap();
    assert_eq!(a.packed.len(), rows * (HIDDEN / 2));
    assert_eq!(a.scales.len(), rows * (HIDDEN / 16));
    for (row, k) in [(0, 0), (1, 128), (256, HIDDEN - 16)] {
        let code = row * (HIDDEN / 2) + (k / 128) * 64 + (k % 128) / 2;
        let scale = row * (HIDDEN / 16) + (k / 256) * 16 + (k % 256) / 16;
        assert_eq!(
            &a.packed[code..code + 8],
            &[0xf7, 0xd5, 0x91, 0x80, 0, 0, 0, 0]
        );
        assert_eq!(a.scales[scale], 0x40);
        assert_eq!(a.effective[scale], 1.0);
    }
    assert_eq!(a.scales[1], 0x20);
    let mut weight_codes = vec![0; HIDDEN / 2];
    weight_codes[0] = 0xc4;
    let mut weight_scales = vec![0; HIDDEN / 16];
    weight_scales[0] = 0x38;
    let accum = nvfp4_linear::run(
        Matrix {
            packed: &a.packed[..HIDDEN / 2],
            scales: &a.scales[..HIDDEN / 16],
            rows: 1,
            global: gain,
        },
        Matrix {
            packed: &weight_codes,
            scales: &weight_scales,
            rows: 1,
            global: weight_divisor,
        },
        HIDDEN,
    )
    .unwrap();
    assert_eq!(accum.normalized, [round_bf16(6.0)]);
    let map_bytes = 2 * INTERMEDIATE.div_ceil(128) * (HIDDEN / 64) * 256;
    assert_eq!(map_bytes, INTERMEDIATE * (HIDDEN / 16));
    for channel in [0, 31, 32, 63, 64, 95, 127, 128, INTERMEDIATE - 1] {
        for k_group in 0..HIDDEN / 16 {
            let box_row = (channel / 128) * (HIDDEN / 32) + (k_group / 16) * 8;
            let ldm_offset = box_row * 256
                + ((k_group % 16) / 4) * 512
                + (channel % 32) * 16
                + ((channel % 128) / 32) * 4
                + k_group % 4;
            assert_eq!(ldm_offset, swizzled_scale_offset(channel, k_group, HIDDEN));
            assert!(ldm_offset < map_bytes);
        }
    }
}

#[test]
fn down_reads_native_k64_words_through_the_last_k256_pair() {
    let rows = 3;
    let mut input = vec![0; rows * INTERMEDIATE];
    let group = [6.0, -6.0, 3.0, -3.0, 0.5, -0.5, 0.0, -0.0].map(round_bf16);
    let coordinates = [(0, 0), (1, 128), (2, INTERMEDIATE - 16)];
    for (row, k) in coordinates {
        let offset = row * INTERMEDIATE + k;
        input[offset..offset + 8].copy_from_slice(&group);
    }
    let a = nvfp4_quantize::run(&input, rows, INTERMEDIATE, 2.0).unwrap();
    for (row, k) in coordinates {
        let code = row * 8704 + (k / 128) * 64 + k % 128 / 2;
        let scale = row * 1088 + (k / 256) * 16 + k % 256 / 16;
        assert_eq!(
            &a.packed[code..code + 8],
            &[0xf7, 0xd5, 0x91, 0x80, 0, 0, 0, 0]
        );
        assert_eq!(a.scales[scale], 0x40);
    }
    let map_rows = 2 * (HIDDEN / 128) * (INTERMEDIATE / 64);
    assert_eq!(map_rows * 256, HIDDEN * INTERMEDIATE / 16);
    for column in [0, 31, 32, 63, 64, 95, 96, 127, 128, HIDDEN - 1] {
        for k_tile in 0..INTERMEDIATE / 128 {
            let box_row = (column / 128) * (INTERMEDIATE / 32) + (k_tile / 2) * 8;
            assert!(box_row + 8 <= map_rows);
            let tile = box_row * 256 + (k_tile & 1) * 1024;
            for half in 0..2 {
                let warp = column % 128 / 64;
                let fragment = column % 64 / 8;
                let lane_group = column % 8;
                let offset = tile
                    + half * 512
                    + lane_group * 16
                    + warp * 8
                    + fragment % 4 * 128
                    + fragment / 4 * 4;
                assert_eq!(
                    offset,
                    swizzled_scale_offset(column, k_tile * 8 + half * 4, INTERMEDIATE)
                );
            }
        }
    }
}

#[test]
fn every_lane_reads_only_its_published_residual_vectors() {
    for (tokens, channels, writers) in [(128, 256, 288), (256, 128, 256)] {
        let vectors = channels / 8;
        let mut counts = vec![0_u8; tokens * vectors];
        let mut tails = 0;
        for lane in 0..writers {
            let row = lane / vectors;
            let column = lane % vectors;
            let step = writers / vectors;
            let full = if tokens == 128 { 14 } else { 16 };
            let extra = usize::from(row + full * step < tokens);
            tails += extra;
            for i in 0..full + extra {
                counts[(row + i * step) * vectors + column] += 1;
            }
        }
        assert_eq!(tails, if tokens == 128 { 64 } else { 0 });
        assert!(counts.iter().all(|&v| v == 1));
    }
}

#[test]
fn down_offsets_and_broadcast_scales_name_the_original_operands() {
    for warp in 0..8 {
        for lane in 0..32 {
            let origin_a = (warp / 2) * 64;
            let origin_b = (warp % 2) * 64;
            let phase = (lane >> 1) & 3;
            let matrix = lane >> 3;
            let quad = lane & 3;
            let a = (origin_a + (lane & 15)) * 64 + (phase ^ (lane >> 4)) * 16;
            let b = (origin_b + (lane & 7)) * 64 + (phase ^ ((lane >> 3) & 1)) * 16;
            let sa = (origin_a + lane / 4 + 8 * (lane & 1)) * 16;
            let sb = (lane / 4) * 16 + (warp % 2) * 8;
            for half in 0..2 {
                for mt in 0..4 {
                    let row = origin_a + (lane & 7) + 8 * (matrix & 1) + mt * 16;
                    assert_eq!(
                        (a ^ (half * 32)) + mt * 1024,
                        row * 64 + ((half * 2 + (matrix >> 1)) ^ phase) * 16
                    );
                    if quad < 2 {
                        assert_eq!(
                            sa + mt * 256 + half * 4,
                            (origin_a + lane / 4 + 8 * quad + mt * 16) * 16 + half * 4
                        );
                    }
                    assert!(sa + mt * 256 + half * 4 + 8 + 4 <= 4096);
                }
                for (mr, offset) in [0, 128, 256, 384, 4, 132, 260, 388].into_iter().enumerate() {
                    let row = origin_b + (lane & 7) + mr * 8;
                    assert_eq!(
                        (b ^ (half * 32)) + mr * 512,
                        row * 64 + ((half * 2 + (matrix & 1)) ^ phase) * 16
                    );
                    let scale_row = origin_b + lane / 4 + mr * 8;
                    assert_eq!(
                        sb + offset + half * 512,
                        (scale_row % 32) * 16 + (scale_row / 32) * 4 + half * 512
                    );
                    assert!(sb + offset + half * 512 + 1024 + 4 <= 2048);
                }
            }
        }
    }
}

#[test]
fn three_tma_stages_protect_both_scale_slot_readers_and_all_store_vectors() {
    let mut seen = [false; 256 * 16];
    for thread in 0..256 {
        for item in (thread..seen.len()).step_by(256) {
            assert!(!std::mem::replace(&mut seen[item], true));
        }
    }
    assert!(seen.into_iter().all(|x| x));
    for even in (4..136).step_by(2) {
        let previous_last = even - 4 + 1;
        assert_eq!(even % 3, previous_last % 3);
        assert_eq!((even / 2) % 2, (previous_last / 2) % 2);
        assert_ne!((even / 2) % 2, ((even - 1) / 2) % 2);
    }
}
