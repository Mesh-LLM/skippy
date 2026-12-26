//! Full five-row groups on the grouped reader's shared layout.
use super::{
    attention_prompt_ops as ops, attention_split_layout as layout, attention_split_math as math,
    attention_split_shared_query as query,
    attention_split_v2::{Inputs, KEYS, ROW_BYTES, State, TILE_BYTES, V_OFFSET, stage_tile},
    attention_split_write as write,
};

/// # Safety
/// M is five. The CTA owns the group's split. All six complete warps must
/// execute together and share the declared K, Q and V tile storage.
#[inline(always)]
pub(super) unsafe fn five<const M: usize>(
    input: Inputs,
    head: usize,
    split: usize,
    thread: usize,
    base: u32,
) {
    let lane = thread % 32;
    let qhead = head * 6 + thread / 32;
    let total = input.past + M;
    let tiles = total.div_ceil(KEYS);
    let range = layout::tiles_for_split(tiles, input.slots, split);
    let (begin, end) = (range.start, range.end);
    let vbuf = base + V_OFFSET;
    let mut state = State::<M>::new();
    macro_rules! stage {
        ($src:expr,$dst:expr,$tile:expr,$swizzle:expr) => {{
            let index = $tile;
            // SAFETY: Only the terminal tile can contain uninitialized keys.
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
    // SAFETY: All five rows are live. Each warp stages one distinct head.
    unsafe { query::stage::<M>(input.q, qhead, qbuf, lane) };
    ops::commit();
    ops::wait_all();
    math::barrier();
    for tile in begin..end {
        let start = tile * KEYS;
        stage!(input.v, vbuf, tile, false);
        ops::commit();
        // SAFETY: The preceding barrier published all K and Q.
        let mut s = query::scores::<M>(base, lane, qbuf);
        for (r, score) in s.iter_mut().enumerate() {
            if start + lane > input.past + r {
                *score = f32::NEG_INFINITY;
            }
        }
        let (p, alpha) = state.update(input, start + lane, s);
        ops::wait_all();
        math::barrier();
        if tile + 1 < end {
            stage!(input.k, base, tile + 1, true);
            ops::commit();
        }
        if tile + 1 != tiles {
            state.accumulate(vbuf, lane, KEYS, &p, &alpha);
        } else {
            state.accumulate_tail(vbuf, lane, input.past + 1 - start, &p, &alpha);
        }
        if tile + 1 < end {
            ops::wait_all();
        }
        math::barrier();
    }
    // SAFETY: The final V-ready barrier retired all K and Q reads. No
    // further K load is pending. V remains disjoint from the warp-private
    // transpose storage, even as other warps finish their last V reads.
    unsafe { write::store(&state, input, head, split, thread, base) };
}
