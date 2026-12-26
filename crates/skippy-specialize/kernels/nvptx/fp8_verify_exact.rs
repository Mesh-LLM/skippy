use core::arch::asm;

use super::fp8_prefill_exact::{
    accumulate_digit_pair, load_e4m3x4, split_e4m3x4, store_scaled_output,
};

const TILE_CHANNELS: usize = 16;
const TILE_ROWS: usize = 8;
const TILE_K: usize = 32;

type Totals = (i64, i64, i64, i64);

#[inline(always)]
fn lane_and_tiles() -> (u32, u32, u32) {
    let lane: u32;
    let tile_channel: u32;
    let tile_row: u32;
    // SAFETY: Reads the calling thread's lane and CTA coordinates without memory effects.
    unsafe {
        asm!(
            "mov.u32 {lane}, %laneid;",
            "mov.u32 {tile_channel}, %ctaid.x;",
            "mov.u32 {tile_row}, %ctaid.y;",
            lane = out(reg32) lane,
            tile_channel = out(reg32) tile_channel,
            tile_row = out(reg32) tile_row,
            options(nomem, nostack),
        )
    };
    (lane, tile_channel, tile_row)
}

#[inline(always)]
unsafe fn partial_totals(
    a: *const u8,
    w: *const u8,
    shape: [usize; 3],
    coordinates: [usize; 3],
) -> Totals {
    let [m_usize, n_usize, k_usize] = shape;
    let [lane, channel_start, row_start] = coordinates;
    let lane_group = lane >> 2;
    let thread_in_group = lane & 3;
    let mut totals = (0_i64, 0_i64, 0_i64, 0_i64);

    for k_tile in 0..k_usize.div_ceil(TILE_K) {
        let k_start = k_tile * TILE_K;
        let k_column = k_start + thread_in_group * 4;
        let a_channel0 = channel_start + lane_group;
        let a_channel1 = a_channel0 + 8;
        let b_row = row_start + lane_group;
        // SAFETY: The launch contract provides row-major extents. The loader zero-fills
        // channel/K tails so every lane can participate in all nine MMA instructions.
        let (a0, a1, a2, a3, b0, b1) = unsafe {
            (
                load_e4m3x4(w, a_channel0, n_usize, k_usize, k_column),
                load_e4m3x4(w, a_channel1, n_usize, k_usize, k_column),
                load_e4m3x4(w, a_channel0, n_usize, k_usize, k_column + 16),
                load_e4m3x4(w, a_channel1, n_usize, k_usize, k_column + 16),
                load_e4m3x4(a, b_row, m_usize, k_usize, k_column),
                load_e4m3x4(a, b_row, m_usize, k_usize, k_column + 16),
            )
        };
        let (a0d0, a0d1, a0d2) = split_e4m3x4(a0);
        let (a1d0, a1d1, a1d2) = split_e4m3x4(a1);
        let (a2d0, a2d1, a2d2) = split_e4m3x4(a2);
        let (a3d0, a3d1, a3d2) = split_e4m3x4(a3);
        let (b0d0, b0d1, b0d2) = split_e4m3x4(b0);
        let (b1d0, b1d1, b1d2) = split_e4m3x4(b1);
        let a_d0 = (a0d0, a1d0, a2d0, a3d0);
        let a_d1 = (a0d1, a1d1, a2d1, a3d1);
        let a_d2 = (a0d2, a1d2, a2d2, a3d2);
        let b_d0 = (b0d0, b1d0);
        let b_d1 = (b0d1, b1d1);
        let b_d2 = (b0d2, b1d2);

        totals = accumulate_digit_pair(totals, a_d0, b_d0, 0);
        totals = accumulate_digit_pair(totals, a_d0, b_d1, 7);
        totals = accumulate_digit_pair(totals, a_d0, b_d2, 14);
        totals = accumulate_digit_pair(totals, a_d1, b_d0, 7);
        totals = accumulate_digit_pair(totals, a_d1, b_d1, 14);
        totals = accumulate_digit_pair(totals, a_d1, b_d2, 21);
        totals = accumulate_digit_pair(totals, a_d2, b_d0, 14);
        totals = accumulate_digit_pair(totals, a_d2, b_d1, 21);
        totals = accumulate_digit_pair(totals, a_d2, b_d2, 28);
    }

    totals
}

/// Compute the exact E4M3 projection with weights as MMA rows and input rows as MMA columns.
///
/// Each warp computes a 16-channel by 8-token tile. Three signed base-128 digits
/// and nine signed-INT8 MMAs per K32 tile reconstruct each exact dot before the
/// existing scale order and BF16 RNE. The result is stored in token-major order.
///
/// # Safety
/// Launch `grid = [ceil(n / 16), ceil(m / 8), 1]`, `block = [32, 1, 1]`, with
/// `m in 1..=2048`, `n in 1..=262144`, and `k in 1..=32768`. `a` and `w` must
/// cover row-major matrices of `m * k` and `n * k` readable E4M3FN bytes. Codes
/// must be finite (not `0x7f` or `0xff`). `sa` must cover `m` readable finite
/// positive FP32 scales; `sw` must cover `n` readable finite positive BF16
/// scales. `out` and `unrounded` must cover `m * n` writable BF16 and FP32
/// values. All products and index arithmetic must fit the device address space.
/// Pointers must have element alignment, be pairwise disjoint, and remain live
/// until kernel completion. Every warp lane must execute the same K loop and all
/// nine MMA instructions for each K tile. The exact dot fits signed 64-bit.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_verify_exact(
    a: *const u8,
    w: *const u8,
    sa: *const f32,
    sw: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
    m: u32,
    n: u32,
    k: u32,
) {
    let (lane, tile_channel, tile_row) = lane_and_tiles();
    let lane_group = (lane >> 2) as usize;
    let thread_in_group = (lane & 3) as usize;
    let channel_start = tile_channel as usize * TILE_CHANNELS;
    let row_start = tile_row as usize * TILE_ROWS;
    let m_usize = m as usize;
    let n_usize = n as usize;
    let k_usize = k as usize;
    // SAFETY: This entry's validated launch and extents cover every K32 tile.
    let totals = unsafe {
        partial_totals(
            a,
            w,
            [m_usize, n_usize, k_usize],
            [lane as usize, channel_start, row_start],
        )
    };

    let token_row0 = row_start + thread_in_group * 2;
    let channel0 = channel_start + lane_group;
    let channel1 = channel0 + 8;
    let shape = [m_usize, n_usize];
    // SAFETY: The helper guards token-row and channel tails before loading scales or storing.
    unsafe {
        store_scaled_output(
            sa,
            sw,
            out,
            unrounded,
            [token_row0, channel0],
            shape,
            totals.0,
        );
        store_scaled_output(
            sa,
            sw,
            out,
            unrounded,
            [token_row0 + 1, channel0],
            shape,
            totals.1,
        );
        store_scaled_output(
            sa,
            sw,
            out,
            unrounded,
            [token_row0, channel1],
            shape,
            totals.2,
        );
        store_scaled_output(
            sa,
            sw,
            out,
            unrounded,
            [token_row0 + 1, channel1],
            shape,
            totals.3,
        );
    }
}
