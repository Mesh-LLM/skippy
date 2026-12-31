//! no_std-compatible stable FP32 SiLU arithmetic.

use core::f64::consts::{LN_2, LOG2_E};

const EXP_TAYLOR_COEFFICIENTS: [f64; 17] = [
    1.0 / 20_922_789_888_000.0,
    1.0 / 1_307_674_368_000.0,
    1.0 / 87_178_291_200.0,
    1.0 / 6_227_020_800.0,
    1.0 / 479_001_600.0,
    1.0 / 39_916_800.0,
    1.0 / 3_628_800.0,
    1.0 / 362_880.0,
    1.0 / 40_320.0,
    1.0 / 5_040.0,
    1.0 / 720.0,
    1.0 / 120.0,
    1.0 / 24.0,
    1.0 / 6.0,
    1.0 / 2.0,
    1.0,
    1.0,
];

/// Evaluate SiLU with stable FP64 logistic arithmetic and a bounded exp polynomial.
#[inline(always)]
pub fn silu(value: f32) -> f32 {
    if value.is_nan() {
        return value;
    }
    if value == f32::INFINITY {
        return value;
    }
    if value == f32::NEG_INFINITY {
        return -0.0;
    }

    let wide = f64::from(value);
    let magnitude = wide.abs();
    if magnitude >= 128.0 {
        return if wide.is_sign_negative() { -0.0 } else { value };
    }

    let exponential = exp_negative_magnitude(magnitude);
    let sigmoid = if wide >= 0.0 {
        1.0 / (1.0 + exponential)
    } else {
        exponential / (1.0 + exponential)
    };
    (wide * sigmoid) as f32
}

#[inline(always)]
fn exp_negative_magnitude(magnitude: f64) -> f64 {
    let value = -magnitude;
    let exponent = (value * LOG2_E - 0.5) as i32;
    let reduced = value - f64::from(exponent) * LN_2;
    let mut polynomial = 0.0_f64;
    for coefficient in EXP_TAYLOR_COEFFICIENTS {
        polynomial = coefficient + reduced * polynomial;
    }
    let power_exponent = (1023 + exponent) as u64;
    let power_of_two = f64::from_bits(power_exponent << 52);
    polynomial * power_of_two
}
