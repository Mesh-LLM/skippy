//! Grids, and the reduction order and rounding of the prompt gated norm.
use super::*;
use crate::reference::embedding_norm::round_bf16;

/// `x[1]` and `x[65]` meet before they reach 1.0, so the tree's sum gains one ULP.
const TREE_ROW: [u16; WIDTH] = {
    let mut row = [0; WIDTH];
    row[0] = 0x3f80; // 1.0
    row[1] = 0x3980; // 2^-12
    row[65] = row[1];
    row
};
/// With this epsilon the tree's sum normalizes `x[0]` to 0x4100, and a sequential sum,
/// one ULP lower, to 0x4101.
const TREE_EPSILON: f32 = f32::from_bits(0x3bfc_05f5);

/// With this epsilon the reciprocal RMS of an all-ones group is halfway between 1 and
/// the BF16 value below it.
const TIE_EPSILON: f32 = f32::from_bits(0x3b80_6000);
/// 0x3f81 inputs that the same norm rounds back to 0x3f81.
const TIE_ROW: [u16; WIDTH] = {
    let mut row = [0x3f80; WIDTH];
    row[0] = 0x3f81;
    row[1] = 0x3f81;
    row
};

#[test]
fn convolution_blocks_own_every_channel_pair_and_a_short_last_tile() {
    for rows in CONV_ROWS {
        let tiles = (0..rows).step_by(CONV_TILE).count();
        assert_eq!(conv_blocks(rows), tiles * 20);
    }
    assert_eq!(20 * Entry::ConvTemporal.threads() as usize * 2, QKV);
}

#[test]
fn norm_and_gate_grids_cover_the_rows() {
    assert_eq!(gated_norm_blocks(9 * VALUE_HEADS - 1), 54);
    assert_eq!(gated_norm_blocks(MAX_ROWS * VALUE_HEADS), 12_288);
    for (rows, grid) in [
        (9, [1, 3, 8]),
        (129, [2, 3, 8]),
        (1024, [8, 3, 8]),
        (1025, [9, 3, 4]),
        (2048, [16, 3, 4]),
    ] {
        assert_eq!(gate_grid(rows), grid);
    }
}

fn square(word: u16) -> f32 {
    let x = f32::from_bits(u32::from(word) << 16);
    x * x
}

fn slot_tree(row: &[u16; WIDTH]) -> f32 {
    let mut slots = [0.0; 256];
    for (slot, &word) in slots.iter_mut().zip(row) {
        *slot = square(word);
    }
    for stride in [128, 64, 32, 16, 8, 4, 2, 1] {
        for i in 0..stride {
            slots[i] += slots[i + stride];
        }
    }
    slots[0]
}

fn warp_tree(row: &[u16; WIDTH]) -> f32 {
    let mut lanes: [[f32; 2]; 32] = std::array::from_fn(|lane| {
        std::array::from_fn(|parity| {
            let col = lane * 2 + parity;
            square(row[col]) + square(row[col + 64])
        })
    });
    for offset in [16, 8, 4, 2, 1] {
        let before = lanes;
        for (lane, [even, odd]) in lanes.iter_mut().enumerate() {
            let [other_even, other_odd] = before[lane ^ offset];
            *even += other_even;
            *odd += other_odd;
        }
    }
    lanes[0][0] + lanes[0][1]
}

#[test]
fn warp_tree_sums_in_the_order_of_a_256_slot_tree() {
    let expected = slot_tree(&TREE_ROW).to_bits();
    let sequential = TREE_ROW.iter().copied().map(square).sum::<f32>().to_bits();
    assert_eq!(warp_tree(&TREE_ROW).to_bits(), expected);
    assert_eq!(expected, 0x3f80_0001);
    assert_eq!(sequential, 0x3f80_0000);
    let normalize = |sum| round_bf16((f32::from_bits(sum) / 128.0 + TREE_EPSILON).sqrt().recip());
    assert_eq!(
        (normalize(expected), normalize(sequential)),
        (0x4100, 0x4101)
    );

    let mut rng = 0xa941_b623_u32;
    for row_index in 0..10_000 {
        let row = std::array::from_fn(|_| {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            // Random signed BF16s across 160 binades, without FP32 square overflow.
            let sign = (rng >> 16) as u16 & 0x8000;
            let exponent = ((rng >> 7) % 160) as u16;
            sign | (exponent << 7) | (rng as u16 & 0x007f)
        });
        assert_eq!(
            warp_tree(&row).to_bits(),
            slot_tree(&row).to_bits(),
            "row {row_index}"
        );
    }
}

#[test]
fn fixtures_hit_each_bf16_rounding_tie() {
    let inverse = |row| (slot_tree(row) / 128.0 + TIE_EPSILON).sqrt().recip();
    let norm = inverse(&[0x3f80; WIDTH]);
    assert_eq!(norm.to_bits(), 0x3f7f_8000);
    assert_eq!(round_bf16(norm), 0x3f80);

    let norm = f32::from_bits(0x3f81_0000) * inverse(&TIE_ROW);
    assert_eq!(round_bf16(norm), 0x3f81);
    let rounded = f32::from_bits(u32::from(round_bf16(norm)) << 16);
    assert_eq!((1.5 * rounded).to_bits(), 0x3fc1_8000);
    assert_eq!(round_bf16(1.5 * rounded), 0x3fc2);

    // SiLU is the identity for positive gates >= 128.
    assert_eq!((rounded * 192.0).to_bits(), 0x4341_8000);
    assert_eq!(round_bf16(rounded * 192.0), 0x4342);
}
