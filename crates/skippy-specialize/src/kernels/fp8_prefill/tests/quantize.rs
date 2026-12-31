//! The A8 quantizer's corrected reciprocal, against the division it replaces.
use crate::reference::{embedding_norm::bf16_to_f32, projections};

#[path = "../../../../kernels/nvptx/fp8_corrected_scale.rs"]
mod corrected_scale;
use corrected_scale::RowScale;

/// The codes of two magnitudes, `low` in the low byte.
fn reference_pair(high: f32, low: f32) -> u16 {
    let [high, low] = [high, low].map(|x| u16::from(projections::encode(x).unwrap()));
    low | (high << 8)
}

#[test]
fn every_normalized_bf16_significand_pair_agrees_near_all_fp8_boundaries() {
    // At a difference of 20 or more binades the ratio is below
    // 448*2^-19 < 2^-10, the first E4M3 rounding threshold.
    let mut pairs = 0;
    let mut plain_misses = 0;
    for m in 0x3f80..=0x3fff {
        let maximum = bf16_to_f32(m);
        let row = RowScale::new(maximum);
        assert_eq!(row.scale, maximum / 448.0);
        for delta in 0..20 {
            for fraction in 0..128 {
                let x = bf16_to_f32(0x3f80 - delta * 128 + fraction);
                if x > maximum {
                    continue;
                }
                let direct = x / row.scale;
                assert_eq!(row.corrected(x), direct);
                let estimate = x * row.scale.recip();
                if estimate != direct
                    && projections::encode(estimate).unwrap()
                        != projections::encode(direct).unwrap()
                {
                    plain_misses += 1;
                }
                pairs += 1;
            }
        }
    }
    assert_eq!(pairs, 319_552);
    assert_eq!(plain_misses, 140);
}

#[test]
fn paired_codes_preserve_input_signs_and_the_original_tiny_or_zero_scale() {
    for m in [
        0, 1, 2, 127, 128, 255, 0x0770, 0x227f, 0x2280, 0x3f8a, 0x7f7f,
    ] {
        let maximum = bf16_to_f32(m);
        let row = RowScale::new(maximum);
        let scale = if m == 0 { 1.0 } else { maximum / 448.0 };
        assert_eq!(row.scale, scale);
        for n in [0, 1.min(m), m / 2, m.saturating_sub(127), m] {
            let word = u32::from(n) | ((u32::from(n) | 0x8000) << 16);
            let actual = row.codes(word, |hi, lo| u32::from(reference_pair(hi, lo)));
            let expected = u32::from(projections::encode(bf16_to_f32(n) / scale).unwrap());
            assert_eq!(actual, expected | ((expected | 128) << 8));
        }
    }
}
