//! Group queries with identical split bounds, including on the final tile.
use super::{
    attention_prompt_ops as ops, attention_split_layout as layout, attention_split_math as math,
    attention_split_shared_query as query,
    attention_split_v2::{
        Inputs, KEYS, ROW_BYTES, State, TILE_BYTES, V_OFFSET, load_shared_v4, shuffle_index,
        stage_tile, unpack,
    },
};

impl<const M: usize> State<M> {
    /// The visible lengths are first, first+1, ... first+M-1. Each warp
    /// preserves the serial FMA count and order even for zero weights.
    #[inline(always)]
    pub(super) fn accumulate_tail(
        &mut self,
        vbuf: u32,
        lane: usize,
        first: usize,
        p: &[f32; M],
        alpha: &[f32; M],
    ) {
        for r in 0..M {
            for value in &mut self.acc[r] {
                *value *= alpha[r];
            }
        }
        for key in 0..first + M - 1 {
            let words = load_shared_v4(vbuf + key as u32 * ROW_BYTES + lane as u32 * 16);
            let v = unpack(words);
            for r in 0..M {
                if key < first + r {
                    let weight = shuffle_index(p[r], key as u32);
                    for i in 0..8 {
                        self.acc[r][i] = ops::fma(weight, v[i], self.acc[r][i]);
                    }
                }
            }
        }
    }
}

/// # Safety
/// All M rows, two to four, have the same tile count and split bounds. Every
/// row can see every key except on the terminal tile.
/// Shared tiles are private to the CTA and partial records to this task.
#[inline(always)]
pub(super) unsafe fn compute_rows<const M: usize>(
    input: Inputs,
    head: usize,
    split: usize,
    thread: usize,
    active: usize,
    base: u32,
) {
    let lane = thread % 32;
    let qhead = head * 6 + thread / 32;
    let total = input.past + input.rows;
    let tiles = total.div_ceil(KEYS);
    let range = layout::tiles_for_split(tiles, active, split);
    let (begin, end) = (range.start, range.end);
    let vbuf = base + V_OFFSET;
    let mut state = State::<M>::new();
    // A closure here emitted a call and local parameter storage in PTX.
    macro_rules! stage {
        ($src:expr, $dst:expr, $tile:expr, $swizzle:expr) => {{
            let index = $tile;
            // SAFETY: Every tile except the last is fully visible. The last
            // one zero-fills beyond the group's highest visible position.
            unsafe {
                if index + 1 < tiles {
                    stage_tile::<true>($src, total, $dst, index * KEYS, head, thread, $swizzle);
                } else {
                    stage_tile::<false>($src, total, $dst, index * KEYS, head, thread, $swizzle);
                }
            }
        }};
    }
    stage!(input.k, base, begin, true);
    let qbuf = base + TILE_BYTES + thread as u32 / 32 * ROW_BYTES;
    // SAFETY: The second K tile becomes the immutable Q plane. Each warp
    // owns one head in every row, independent of the first K and V tiles.
    unsafe { query::stage::<M>(input.q, qhead, qbuf, lane) };
    ops::commit();
    ops::wait_all();
    math::barrier();
    for tile in begin..end {
        let start = tile * KEYS;
        stage!(input.v, vbuf, tile, false);
        ops::commit();
        // SAFETY: K was published on the previous barrier. All queries are live.
        let mut s = query::scores::<M>(base, lane, qbuf);
        // The scale is positive and finite. Each row has a live key even on
        // the last tile, so update can keep its multi-row reduction order.
        for (r, score) in s.iter_mut().enumerate() {
            if start + lane > input.past + r {
                *score = f32::NEG_INFINITY;
            }
        }
        let (p, alpha) = state.update(input, start + lane, s);
        ops::wait_all();
        math::barrier();
        // The V-ready barrier also retires all current K reads. Only then
        // can the single-buffered reader copy the following K over this one.
        if tile + 1 < end {
            stage!(input.k, base, tile + 1, true);
            ops::commit();
        }
        if tile + 1 == tiles {
            state.accumulate_tail(vbuf, lane, input.past + 1 - start, &p, &alpha);
        } else {
            state.accumulate(vbuf, lane, KEYS, &p, &alpha);
        }
        if tile + 1 < end {
            ops::wait_all();
        }
        math::barrier();
    }
    // SAFETY: Each CTA owns unique rows at this (head, split).
    unsafe { state.store(input, qhead, split, lane) };
}
