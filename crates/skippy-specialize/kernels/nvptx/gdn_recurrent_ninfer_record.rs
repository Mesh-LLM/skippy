use super::gdn_recurrent_ninfer::{
    BLOCK_DV, Coordinates, DV_PER_WARP, MAX_ROWS, QK_PER_LANE, STATE_DIM, apply_gdn_transition,
    coordinates, decode_bf16, encode_bf16_rne, lane_value, load_state_tile, load4, readout,
    store_state_tile,
};

/// `gdn_recurrent_ninfer` that also records what a speculative fold needs.
///
/// The first twelve arguments, launch shape and arithmetic are exactly those of
/// `gdn_recurrent_ninfer`, so `state`, `out` and `unrounded` are bit-identical to
/// it. In addition, before the first row the loaded register tile is stored to
/// `pre_state` (the pre-verify recurrent state, same `[value_heads, width, width]`
/// layout), and after each row's transition the per-column update `delta` is stored
/// to `delta` as row-major `[rows, value_heads, width]` FP32. Replaying
/// `state = fma(decay, state, delta * k)` over the first `a` rows from `pre_state`
/// with `gdn_fold_batched_fma` reproduces this kernel's state after row `a` bit for bit,
/// because every state element is updated independently with the same operands.
///
/// # Safety
/// Every `gdn_recurrent_ninfer` requirement holds. `pre_state` must cover
/// `value_heads * width * width` writable 16-byte-aligned `f32` values and `delta`
/// `rows * value_heads * width` writable `f32` values; both must be disjoint from
/// every other argument and live until completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_recurrent_ninfer_record(
    q: *const f32,
    k: *const f32,
    qkv: *const u16,
    beta: *const u16,
    decay: *const f32,
    state: *mut f32,
    out: *mut u16,
    unrounded: *mut f32,
    rows: u32,
    key_heads: u32,
    value_heads: u32,
    width: u32,
    pre_state: *mut f32,
    delta: *mut f32,
) {
    let (value_head, state_tile, lane, warp) = coordinates();
    let rows = rows as usize;
    if !(1..=MAX_ROWS).contains(&rows) || width as usize != STATE_DIM || value_head >= value_heads {
        return;
    }
    let (key_heads, value_heads) = (key_heads as usize, value_heads as usize);
    let at = Coordinates {
        value_head: value_head as usize,
        dv_base: state_tile as usize * BLOCK_DV + warp as usize * DV_PER_WARP,
        dqk_base: lane as usize * QK_PER_LANE,
    };
    if at.dv_base >= STATE_DIM {
        return;
    }
    let key_head = at.value_head / (value_heads / key_heads);
    let qk_lane = key_head * STATE_DIM + at.dqk_base;
    let qk_stride = key_heads * STATE_DIM;
    let qkv_stride = (2 * key_heads + value_heads) * STATE_DIM;
    let value_row = (2 * key_heads + at.value_head) * STATE_DIM + at.dv_base;
    let output_index = at.value_head * STATE_DIM + at.dv_base + lane as usize;
    let output_stride = value_heads * STATE_DIM;
    let head_offset = at.value_head * STATE_DIM * STATE_DIM;

    // SAFETY: `state` and `pre_state` each cover `value_heads` heads of state.
    let (head, pre_head) = unsafe { (state.add(head_offset), pre_state.add(head_offset)) };
    // SAFETY: `head` covers this value head's `STATE_DIM * STATE_DIM` state.
    let mut tile = unsafe { load_state_tile(head, &at) };
    // SAFETY: This lane exclusively owns these pre-state keys and value columns.
    unsafe { store_state_tile(pre_head, &at, &tile) };
    let mut row = 0;
    while row < rows {
        let gate_index = row * value_heads + at.value_head;
        // SAFETY: Host-validated extents cover this row's Q/K lane slices, gates and V.
        let (key, query, alpha, beta_value, v_local) = unsafe {
            let v_local = if (lane as usize) < DV_PER_WARP {
                decode_bf16(*qkv.add(row * qkv_stride + value_row + lane as usize))
            } else {
                0.0
            };
            (
                load4(k.add(row * qk_stride + qk_lane)),
                load4(q.add(row * qk_stride + qk_lane)),
                *decay.add(gate_index),
                decode_bf16(*beta.add(gate_index)),
                v_local,
            )
        };
        let deltas = apply_gdn_transition::<true>(&mut tile, &key, v_local, alpha, beta_value);
        let attention = readout::<true>(&tile, &query, lane);
        if (lane as usize) < DV_PER_WARP {
            let index = row * output_stride + output_index;
            // SAFETY: Each (row, head, column) element has exactly one writing lane;
            // `delta` shares the `[rows, value_heads, width]` output indexing.
            unsafe {
                unrounded.add(index).write(attention);
                out.add(index).write(encode_bf16_rne(attention));
                delta.add(index).write(lane_value(&deltas, lane));
            }
        }
        row += 1;
    }
    // SAFETY: This lane exclusively owns its keys for this warp's value columns.
    unsafe { store_state_tile(head, &at, &tile) };
}
