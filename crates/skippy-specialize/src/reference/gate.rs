//! Independent scalar sigmoid and product reference for attention output gates.

use anyhow::{Context, Result, ensure};

use crate::reference::embedding_norm::{bf16_to_f32, round_bf16};

const MAX_ELEMENTS: usize = 67_108_864;

#[derive(Debug, PartialEq)]
pub struct Gate {
    /// Stable FP32 sigmoid before its BF16 rounding boundary.
    pub sigmoid: Vec<f32>,
    /// BF16-rounded sigmoid values used by the product.
    pub activated: Vec<u16>,
    /// FP32 product of decoded attention and decoded `activated` values.
    pub unrounded: Vec<f32>,
    /// BF16-rounded product.
    pub output: Vec<u16>,
}

/// Apply a stable sigmoid gate to BF16 attention values.
///
/// The sigmoid is computed in FP64, cast to FP32, then rounded to BF16 before
/// multiplication. Signed zero follows ordinary IEEE multiplication behavior.
pub fn run(attention: &[u16], gate: &[u16]) -> Result<Gate> {
    let count = validate(attention, gate)?;
    let mut result = Gate {
        sigmoid: reserve(count, "attention gate sigmoid")?,
        activated: reserve(count, "attention gate BF16 activation")?,
        unrounded: reserve(count, "attention gate FP32 product")?,
        output: reserve(count, "attention gate BF16 output")?,
    };

    for (&attention_bits, &gate_bits) in attention.iter().zip(gate) {
        let gate_value = bf16_to_f32(gate_bits);
        let sigmoid = sigmoid_f64(gate_value) as f32;
        ensure!(sigmoid.is_finite(), "attention sigmoid overflows FP32");
        let activated_bits = round_bf16(sigmoid);
        let activated = bf16_to_f32(activated_bits);
        ensure!(activated.is_finite(), "attention sigmoid overflows BF16");

        let product = bf16_to_f32(attention_bits) * activated;
        ensure!(
            product.is_finite(),
            "attention gated product overflows FP32"
        );
        let output_bits = round_bf16(product);
        ensure!(
            bf16_to_f32(output_bits).is_finite(),
            "attention gated product overflows BF16"
        );
        result.sigmoid.push(sigmoid);
        result.activated.push(activated_bits);
        result.unrounded.push(product);
        result.output.push(output_bits);
    }
    Ok(result)
}

fn validate(attention: &[u16], gate: &[u16]) -> Result<usize> {
    ensure!(
        (1..=MAX_ELEMENTS).contains(&attention.len()),
        "invalid attention gate element count"
    );
    ensure!(
        gate.len() == attention.len(),
        "attention gate input extent mismatch"
    );
    ensure!(
        attention
            .iter()
            .chain(gate)
            .all(|&bits| bf16_to_f32(bits).is_finite()),
        "attention gate inputs must be finite BF16 values"
    );
    Ok(attention.len())
}

fn sigmoid_f64(value: f32) -> f64 {
    let value = f64::from(value);
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();
        exponential / (1.0 + exponential)
    }
}

fn reserve<T>(count: usize, label: &str) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .with_context(|| format!("cannot reserve {label}"))?;
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::residual_add;

    #[test]
    fn sigmoid_rounds_before_product_and_skip_add() {
        let gated = run(&[0x3f00, 0x8000], &[0xbf80, 0x0000]).unwrap();
        assert!((gated.sigmoid[0] - 0.268_941_43).abs() < 1e-7);
        assert_eq!(gated.activated, [0x3e8a, 0x3f00]);
        assert_eq!(gated.unrounded[0].to_bits(), 0x3e0a_0000);
        assert_eq!(gated.output, [0x3e0a, 0x8000]);
        assert_eq!(
            residual_add::run(&[0x3f80, 0x8000], &gated.output).unwrap(),
            [0x3f91, 0x8000]
        );
    }
}
