//! Host model of `attention_gate_prompt`'s pack layout and tail, checked
//! against the scalar reference gate. The device's `ex2.approx` sigmoid is
//! replaced by the reference's FP64 sigmoid; the device check covers it.

use crate::{
    reference::embedding_norm::{bf16_to_f32, round_bf16},
    reference::gate,
};

#[derive(Clone, Copy)]
enum SigmoidRound {
    Bf16,
    Skipped,
}

fn sigmoid(gate: u16) -> f32 {
    let x = f64::from(bf16_to_f32(gate));
    (if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        x.exp() / (1.0 + x.exp())
    }) as f32
}

fn gated(attention: u16, gate: u16, round: SigmoidRound) -> u16 {
    let activated = match round {
        SigmoidRound::Bf16 => bf16_to_f32(round_bf16(sigmoid(gate))),
        SigmoidRound::Skipped => sigmoid(gate),
    };
    round_bf16(activated * bf16_to_f32(attention))
}

/// Little-endian words as `ld.global.v4.u32` reads eight BF16 values.
fn load8(plane: &[u16]) -> [u32; 4] {
    std::array::from_fn(|w| u32::from(plane[2 * w]) | (u32::from(plane[2 * w + 1]) << 16))
}

/// One kernel lane per eight channels: a full pack unpacks low then high
/// halves of each word; a partial final pack handles its channels one by one.
fn packed_gate(attention: &[u16], gates: &[u16], round: SigmoidRound) -> Vec<u16> {
    let count = attention.len();
    let mut output = vec![0xffff; count];
    for start in (0..count).step_by(8) {
        if count - start < 8 {
            for i in start..count {
                output[i] = gated(attention[i], gates[i], round);
            }
            continue;
        }
        let (a, g) = (load8(&attention[start..]), load8(&gates[start..]));
        let mut packed = [0_u32; 4];
        for i in 0..8 {
            let shift = (i & 1) * 16;
            let word = gated(
                (a[i / 2] >> shift) as u16,
                (g[i / 2] >> shift) as u16,
                round,
            );
            packed[i / 2] |= u32::from(word) << shift;
        }
        for (w, word) in packed.into_iter().enumerate() {
            output[start + 2 * w] = word as u16;
            output[start + 2 * w + 1] = (word >> 16) as u16;
        }
    }
    output
}

fn random_words(count: usize, state: &mut u32) -> Vec<u16> {
    (0..count)
        .map(|_| {
            *state ^= *state << 13;
            *state ^= *state >> 17;
            *state ^= *state << 5;
            // Signed finite BF16s with magnitudes 2^-16..2^8.
            let exponent = 0x6f + ((*state >> 8) % 24) as u16;
            ((*state >> 16) as u16 & 0x8000) | (exponent << 7) | (*state as u16 & 0x7f)
        })
        .collect()
}

#[test]
fn packed_gate_matches_scalar_reference_on_full_and_partial_packs() {
    let mut state = 0x9a7e_5eed;
    for count in [8, 9, 15, 16, 17, 6144, 9 * 6144, 2051] {
        let attention = random_words(count, &mut state);
        let mut gates = random_words(count, &mut state);
        // Edge gates: signed zeros, both sigmoid branches, saturation and the
        // smallest subnormal, at distinct lanes of the first pack.
        for (slot, word) in gates.iter_mut().zip([
            0x0000, 0x8000, 0x3f80, 0xbf80, 0x4300, 0xc300, 0x0001, 0x8001,
        ]) {
            *slot = word;
        }
        let expected = gate::run(&attention, &gates).unwrap().output;
        assert_eq!(
            packed_gate(&attention, &gates, SigmoidRound::Bf16),
            expected,
            "count {count}"
        );
    }
}

#[test]
fn packed_gate_rounds_the_sigmoid_before_the_product() {
    let (attention, gates) = ([0x3f07; 9], [0xbf80; 9]);
    let expected = gate::run(&attention, &gates).unwrap().output;
    assert_eq!(
        packed_gate(&attention, &gates, SigmoidRound::Bf16),
        expected
    );
    assert_eq!(expected, [0x3e12; 9]);
    assert_eq!(
        packed_gate(&attention, &gates, SigmoidRound::Skipped),
        [0x3e11; 9]
    );
}
