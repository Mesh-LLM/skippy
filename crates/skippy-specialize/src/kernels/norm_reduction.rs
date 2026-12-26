//! A model of the FP32 arithmetic of the RMS norm kernels.
//!
//! 256 chains each sum the squares of every 256th value. One warp then adds the chains in
//! the order of a halving tree: strides 128, 64 and 32 from shared memory, the rest by
//! shuffles. The order decides the rounded sum, so every norm entry must keep it. Each step
//! here is a separately rounded IEEE operation, as the kernels' `.rn` instructions are.
use crate::{
    kernels::resident::layout::{EPSILON, HIDDEN},
    reference::{
        embedding_norm::{bf16_to_f32, embedding_norm, round_bf16},
        residual_norm as reference,
    },
};

const CHAINS: usize = 256;

fn square(word: u16) -> f32 {
    let x = bf16_to_f32(word);
    x * x
}

fn chains(row: &[u16]) -> [f32; CHAINS] {
    std::array::from_fn(|chain| {
        row.iter()
            .skip(chain)
            .step_by(CHAINS)
            .fold(0.0, |sum, &word| sum + square(word))
    })
}

/// The sum as the first warp computes it.
fn warp_sum(row: &[u16]) -> f32 {
    let chains = chains(row);
    let mut lanes: [f32; 32] = std::array::from_fn(|lane| {
        let x = |offset: usize| chains[lane + offset];
        let low = (x(0) + x(128)) + (x(64) + x(192));
        let high = (x(32) + x(160)) + (x(96) + x(224));
        low + high
    });
    for offset in [16, 8, 4, 2, 1] {
        let before = lanes;
        for (lane, value) in lanes.iter_mut().enumerate() {
            // shfl.sync.down with clamp 0x1f returns the caller's value past lane 31.
            *value += before.get(lane + offset).copied().unwrap_or(before[lane]);
        }
    }
    lanes[0]
}

/// The sum of a halving tree over all chains.
fn tree_sum(row: &[u16]) -> f32 {
    let mut slots = chains(row);
    for stride in [128, 64, 32, 16, 8, 4, 2, 1] {
        for i in 0..stride {
            slots[i] += slots[i + stride];
        }
    }
    slots[0]
}

fn left_to_right_sum(row: &[u16]) -> f32 {
    row.iter().fold(0.0, |sum, &word| sum + square(word))
}

fn normalize(words: &[u16], weight: &[u16], sum: f32) -> Vec<u16> {
    let factor = 1.0 / (sum / words.len() as f32 + EPSILON).sqrt();
    words
        .iter()
        .zip(weight)
        .map(|(&x, &w)| round_bf16(bf16_to_f32(x) * factor * (1.0 + bf16_to_f32(w))))
        .collect()
}

fn layer_norm(row: &[u16], weight: &[u16]) -> Vec<u16> {
    normalize(row, weight, warp_sum(row))
}

/// The rounded BF16 sum and its norm.
fn residual_norm(residual: &[u16], branch: &[u16], weight: &[u16]) -> [Vec<u16>; 2] {
    let sum: Vec<u16> = residual
        .iter()
        .zip(branch)
        .map(|(&a, &b)| round_bf16(bf16_to_f32(a) + bf16_to_f32(b)))
        .collect();
    let normalized = layer_norm(&sum, weight);
    [sum, normalized]
}

struct Words(u32);

impl Words {
    /// A signed BF16 word whose biased exponent lies in `exponents`.
    fn next(&mut self, exponents: std::ops::Range<u32>) -> u16 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        let exponent = exponents.start + (self.0 >> 8) % exponents.len() as u32;
        ((self.0 >> 16) as u16 & 0x8000) | ((exponent as u16) << 7) | (self.0 as u16 & 0x7f)
    }

    fn row(&mut self, width: usize, exponents: std::ops::Range<u32>) -> Vec<u16> {
        (0..width).map(|_| self.next(exponents.clone())).collect()
    }
}

fn bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

#[test]
fn one_warp_adds_the_chains_in_the_order_of_the_whole_tree() {
    let mut words = Words(0x51ed_270b);
    for (width, count) in [(1, 8), (31, 8), (256, 8), (257, 8), (HIDDEN, 1_000)] {
        for _ in 0..count {
            // Exponents up to 2^32 keep squares and 5,120-wide sums finite.
            let row = words.row(width, 0..160);
            let [warp, tree] = [warp_sum(&row), tree_sum(&row)];
            assert_eq!(warp.to_bits(), tree.to_bits(), "width {width}");
        }
    }
}

fn pattern(words: &[u16]) -> Vec<u16> {
    words.iter().copied().cycle().take(HIDDEN).collect()
}

/// The FP64 sum of squares rounded once to FP32, as the CPU references compute it.
fn fp64_sum(row: &[u16]) -> f32 {
    row.iter()
        .map(|&word| f64::from(bf16_to_f32(word)).powi(2))
        .sum::<f64>() as f32
}

fn rounded_sum(residual: &[u16], branch: &[u16]) -> Vec<u16> {
    residual_norm(residual, branch, &vec![0; HIDDEN])[0].clone()
}

/// `[tree, left-to-right, FP64 cast]` bits of the sum of squares.
fn sums(row: &[u16]) -> [u32; 3] {
    [tree_sum(row), left_to_right_sum(row), fp64_sum(row)].map(f32::to_bits)
}

// Branch 2^-8 ties to even onto 1.0 and is absorbed by 2.0; -0 keeps signs.
const BRANCH: [u16; 3] = [0x3b80, 0x8000, 0x3b80];
// Weights -1, 0, 0.5, -0.5 and 2^-7 multiply by 0, 1, 1.5, 0.5 and 1 + 2^-7.
const WEIGHT: [u16; 5] = [0xbf80, 0x0000, 0x3f00, 0xbf00, 0x3c00];

/// Residual and branch rows whose norm inputs have the same FP32 sum of squares
/// in every order; the test proves it before using the FP64 references.
fn order_independent_fixtures() -> Vec<[Vec<u16>; 2]> {
    let zero = vec![0; HIDDEN];
    let mut last_two = vec![0; HIDDEN];
    last_two[HIDDEN - 1] = 0x4000;
    vec![
        [pattern(&[0x3f80]), zero.clone()],
        [pattern(&[0x3f80, 0xbf80]), zero.clone()],
        [pattern(&[0x0000, 0x8000]), zero.clone()],
        [pattern(&[0x3f80, 0xc000, 0x3f00, 0x0000]), zero.clone()],
        [last_two.clone(), zero],
        [pattern(&[0x3f80]), pattern(&BRANCH)],
        [pattern(&[0x0000, 0x8000]), pattern(&BRANCH)],
        [last_two, pattern(&BRANCH)],
    ]
}

/// Rows whose rounded residual sums square to values FP32 cannot add exactly,
/// so the tree and left-to-right sums disagree; neither is FP64 reference material.
fn order_dependent_fixtures() -> [[Vec<u16>; 2]; 2] {
    [
        [pattern(&[0x3f80, 0xbf80]), pattern(&BRANCH)],
        [pattern(&[0x3f80, 0xc000, 0x3f00, 0x0000]), pattern(&BRANCH)],
    ]
}

#[test]
fn norms_match_the_references_on_rows_whose_sum_has_no_order() {
    let weight = pattern(&WEIGHT);
    for (index, [residual, branch]) in order_independent_fixtures().iter().enumerate() {
        for row in [residual.clone(), rounded_sum(residual, branch)] {
            let [tree, sequential, fp64] = sums(&row);
            assert!(tree == sequential && tree == fp64, "fixture {index}");
        }
        let entry =
            embedding_norm(&bytes(residual), &[0], &bytes(&weight), HIDDEN, EPSILON).unwrap();
        assert_eq!(layer_norm(residual, &weight), entry.normalized);
        let expected = reference::run(residual, branch, &weight, 1, HIDDEN, EPSILON).unwrap();
        let [sum, normalized] = residual_norm(residual, branch, &weight);
        assert_eq!((sum, normalized), (expected.residual, expected.normalized));
    }
    for [residual, branch] in &order_dependent_fixtures() {
        let expected = reference::run(residual, branch, &weight, 1, HIDDEN, EPSILON).unwrap();
        let sum = rounded_sum(residual, branch);
        assert_eq!(sum, expected.residual);
        let [tree, sequential, _] = sums(&sum);
        assert_ne!(tree, sequential);
    }
}

#[test]
fn another_order_of_additions_changes_normalized_words() {
    // 64.0, then 5,119 values in [2^-7, 2^-6): left to right, each small square
    // is under half an ulp of the 4,096 accumulator and vanishes, while the tree
    // sums the small squares together first and keeps them. Weight 2^-16 moves
    // the products next to BF16 rounding boundaries, where the factors split.
    let row: Vec<u16> = (0..HIDDEN)
        .map(|i| {
            if i == 0 {
                0x4280
            } else {
                0x3c00 | (i as u16 & 0x7f)
            }
        })
        .collect();
    let weight = vec![0x37a7; HIDDEN];
    let [tree, sequential] = [warp_sum(&row), left_to_right_sum(&row)];
    let bits = (tree.to_bits(), sequential.to_bits());
    assert_eq!(bits, (0x4580_05cb, 0x4580_0000));
    let reordered = normalize(&row, &weight, sequential);
    let differing = layer_norm(&row, &weight)
        .iter()
        .zip(&reordered)
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(differing, 40);
}
