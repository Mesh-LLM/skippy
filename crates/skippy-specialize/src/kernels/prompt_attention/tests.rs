//! Reader selection, tile ownership and the reduction order of the prompt attention.
mod gate_model;

use super::*;
use crate::kernels::entry::Entry;

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/kernels/nvptx/attention_balanced_order.rs"
));

/// `x[1]` and `x[129]` meet before they reach 1.0, so the tree's sum gains one ULP that
/// a pairwise sum of neighbors loses.
const TREE_HEAD: [u16; ATTN_WIDTH] = {
    let mut head = [0; ATTN_WIDTH];
    head[0] = 0x3f80; // 1.0
    head[1] = 0x3980; // 2^-12
    head[129] = head[1];
    head
};

#[test]
fn only_whole_causal_tiles_take_the_balanced_reader() {
    for rows in MIN_ROWS..=2048 {
        for past in [0, 1, 63, 64, 1984, 2048, 6144, 38_912] {
            let expected = if rows % 64 == 0 && past % 64 == 0 {
                Entry::PromptPanelBalanced
            } else {
                Entry::PromptPanel
            };
            assert!(panel_reader(rows, past) == expected);
        }
    }
    assert_eq!(reader_grid(9), [1, 24]);
    assert_eq!(reader_grid(2048), [32, 24]);
}

#[test]
fn preparation_and_gate_grids_cover_every_head_and_channel() {
    assert_eq!(prepare_blocks(9 * 24), 27);
    assert_eq!(prepare_blocks(9 * 4 + 1), 5);
    assert_eq!(gate_blocks(9 * 6144), 27);
    assert_eq!(gate_blocks(2048 * 6144), 6144);
    assert_eq!(gate_blocks(9), 1);
    assert_eq!(gate_blocks(2049), 2);
}

#[test]
fn balanced_order_is_a_permutation_in_every_wave() {
    for blocks in 1..=32 {
        for past in [0, 64, 1984, 2048, 2112, 4096, 6144, 38912] {
            let rows = blocks * 64;
            let mut seen = vec![[false; 24]; blocks as usize];
            for index in 0..blocks * 24 {
                let logical = order(index, rows, past);
                if rows != 2048 || past < 2048 {
                    assert_eq!(logical, index);
                } else if index % 170 < 98 {
                    assert!((288..768).contains(&logical));
                } else {
                    assert!(logical < 288);
                }
                let head = (logical % 24) as usize;
                let tile = (blocks - 1 - logical / 24) as usize;
                assert!(!std::mem::replace(&mut seen[tile][head], true));
            }
            assert!(seen.into_iter().flatten().all(|written| written));
        }
    }
}

#[test]
fn masked_blocks_run_in_descending_causal_order() {
    for blocks in 1..=32 {
        let mut seen = vec![[false; 24]; blocks];
        let mut previous = blocks;
        for y in 0..24 {
            for x in 0..blocks {
                let index = y * blocks + x;
                let head = index % 24;
                let tile = blocks - 1 - index / 24;
                assert!(tile <= previous);
                previous = tile;
                assert!(!std::mem::replace(&mut seen[tile][head], true));
            }
        }
        assert!(seen.into_iter().flatten().all(|owner| owner));
    }
}

#[test]
fn unrolled_copy_and_fragment_offsets_match_the_masked_panel() {
    let swizzle = |row: usize, lane: usize| row * 32 + (lane ^ (row & 7));
    let mut seen = [false; 64 * 32];
    for tid in 0..128 {
        let (warp, lane) = (tid >> 5, tid & 31);
        for first in [warp, warp + 4] {
            for i in 0..8 {
                let address = swizzle(first, lane) + i * 8 * 32;
                assert_eq!(address, swizzle(first + i * 8, lane));
                assert!(!std::mem::replace(&mut seen[address], true));
            }
        }
        let row = (lane & 7) * 16;
        for chunk in [(lane >> 4) * 16, ((lane >> 3) & 1) * 16] {
            for col in 0..16 {
                let masked = ((col * 32) | chunk) ^ row;
                let base = (((col % 4) * 32) | chunk) ^ row;
                assert_eq!(masked, base + (col / 4) * 128);
            }
        }
    }
    assert!(seen.into_iter().all(|v| v));
}

fn square(word: u16) -> f32 {
    let x = f32::from_bits(u32::from(word) << 16);
    x * x
}

fn slot_tree(head: &[u16; ATTN_WIDTH]) -> f32 {
    let mut slots = head.map(square);
    for stride in [128, 64, 32, 16, 8, 4, 2, 1] {
        for i in 0..stride {
            slots[i] += slots[i + stride];
        }
    }
    slots[0]
}

/// `prefill_small_ops::square_sum(&values, 256)` with `values[i]` the pair at
/// word `lane + 32 * i`, as `load_pairs` reads it.
fn warp_tree(head: &[u16; ATTN_WIDTH]) -> f32 {
    let mut lanes: [[f32; 2]; 32] = std::array::from_fn(|lane| {
        std::array::from_fn(|parity| {
            let at = |i: usize| square(head[2 * (lane + 32 * i) + parity]);
            (at(0) + at(2)) + (at(1) + at(3))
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

fn pairwise_adjacent(head: &[u16; ATTN_WIDTH]) -> f32 {
    let mut sums: Vec<f32> = head
        .chunks(2)
        .map(|p| square(p[0]) + square(p[1]))
        .collect();
    while sums.len() > 1 {
        sums = sums.chunks(2).map(|p| p[0] + p[1]).collect();
    }
    sums[0]
}

#[test]
fn warp_tree_sums_in_the_order_of_a_256_slot_tree() {
    let expected = slot_tree(&TREE_HEAD).to_bits();
    let adjacent = pairwise_adjacent(&TREE_HEAD).to_bits();
    let warp = warp_tree(&TREE_HEAD).to_bits();
    assert_eq!(warp, expected);
    assert_eq!((expected, adjacent), (0x3f80_0001, 0x3f80_0000));

    let mut rng = 0x5eed_a771_u32;
    for head_index in 0..10_000 {
        let head = std::array::from_fn(|_| {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            // Random signed BF16s across 160 binades, without FP32 square overflow.
            let sign = (rng >> 16) as u16 & 0x8000;
            let exponent = ((rng >> 7) % 160) as u16;
            sign | (exponent << 7) | (rng as u16 & 0x007f)
        });
        assert_eq!(
            warp_tree(&head).to_bits(),
            slot_tree(&head).to_bits(),
            "head {head_index}"
        );
    }
}
