// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Keep two E4M3 weight packs across the rows of each K256 step.
use super::{
    K, ROWS, each,
    fp8_bf16_pair::{accumulate, widen},
    fp8_streaming_codes::streaming_codes,
    load_activation_pairs,
};

type WeightPair = [[u32; 2]; 2];
type Accumulators = [[[f32; 4]; 2]; ROWS];

#[inline(always)]
unsafe fn load(codes: *const u8, col: usize) -> WeightPair {
    // SAFETY: The caller advances by 256 columns per phase. The final
    // 8-byte load of lane 31 ends exactly at this channel's extent.
    unsafe {
        [
            streaming_codes(codes.add(col)),
            streaming_codes(codes.add(K + col)),
        ]
    }
}

#[inline(always)]
unsafe fn consume(input: *const u16, col: usize, codes: WeightPair, sums: &mut Accumulators) {
    let weights: [[u32; 4]; 2] =
        codes.map(|words| core::array::from_fn(|pair| widen(words[pair / 2] >> (pair % 2 * 16))));
    each::<ROWS>(|r| {
        // SAFETY: Only a full five-row verifier selects this entry. The K
        // alignment is a multiple of eight BF16 elements for all rows.
        let x = unsafe { load_activation_pairs(input.add(r * K + col)) };
        each::<4>(|pair| {
            each::<2>(|j| accumulate(weights[j][pair], x[pair], &mut sums[r][j], pair % 2 * 2));
        });
    });
}

/// # Safety
/// The caller provides two complete weight channels beginning at `first`,
/// five full-width activation rows, and a lane in the range 0..32.
#[inline(always)]
pub(super) unsafe fn project(
    input: *const u16,
    codes: *const u8,
    first: usize,
    lane: usize,
) -> Accumulators {
    let codes = codes.wrapping_add(first * K);
    let mut sums = [[[0.0f32; 4]; 2]; ROWS];
    let mut col = lane * 8;
    // SAFETY: 20 complete pairs of coalesced K256 weight tiles. The last iteration consumes without another fetch.
    unsafe {
        let mut current = load(codes, col);
        for _ in 1..K / 256 {
            let next = load(codes, col + 256);
            consume(input, col, current, &mut sums);
            current = next;
            col += 256;
        }
        consume(input, col, current, &mut sums);
    }
    sums
}
