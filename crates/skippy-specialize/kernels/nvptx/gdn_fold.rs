use super::gdn_recurrent_ninfer::{fma_rn, multiply_rn};
use core::arch::asm;

/// `u64` words in one `gdn_fold_batched_fma` table entry, in this order: `k`, `decay`,
/// `delta`, `pre_state`, `state`, `pre_history`, `qkv`, `history`. The host mirror is
/// `resident_gdn/record.rs::TABLE_FIELDS`.
const FOLD_TABLE_FIELDS: usize = 8;
/// Largest accepted row count a batched fold replays (the verify row count).
const FOLD_MAX_ROWS: usize = 5;
/// Rows of the `[3, channels]` convolution history.
const FOLD_HISTORY_ROWS: usize = 3;

#[inline(always)]
fn fold_coordinates() -> (u32, u32, u32) {
    let value_head: u32;
    let layer: u32;
    let column: u32;
    // SAFETY: Reads the calling thread's CTA and thread coordinates without memory effects.
    unsafe {
        asm!(
            "mov.u32 {value_head}, %ctaid.x;",
            "mov.u32 {layer}, %ctaid.y;",
            "mov.u32 {column}, %tid.x;",
            value_head = out(reg32) value_head,
            layer = out(reg32) layer,
            column = out(reg32) column,
            options(nomem, nostack),
        )
    };
    (value_head, layer, column)
}

/// One element update: `fma.rn(decay, state, mul.rn(delta, k))`.
#[inline(always)]
fn replay_step(state: f32, decay: f32, key: f32, delta: f32) -> f32 {
    let update = multiply_rn(delta, key);
    fma_rn(decay, state, update)
}

/// Replay the accepted rows of every recurrent layer from its saved state.
///
/// Each state element's recurrence depends only on that element and the row's
/// decay, key and delta, so loading `pre_state` once, applying rows `0..rows` in
/// order with the recurrence's rounded operations, and storing once into `state`
/// produces the bits of copying the state and replaying it in place.
///
/// # Safety
/// The contract of `gdn_fold_batched_fma`.
#[inline(always)]
unsafe fn fold_batched(
    table: *const u64,
    layers: u32,
    rows: u32,
    key_heads: u32,
    value_heads: u32,
    width: u32,
) {
    let (value_head, layer, column) = fold_coordinates();
    if value_head >= value_heads
        || layer >= layers
        || column >= width
        || rows == 0
        || rows as usize > FOLD_MAX_ROWS
    {
        return;
    }

    let value_head = value_head as usize;
    let column = column as usize;
    let key_heads = key_heads as usize;
    let value_heads = value_heads as usize;
    let width = width as usize;
    let rows = rows as usize;
    let entry = layer as usize * FOLD_TABLE_FIELDS;
    // SAFETY: The table holds `layers` entries of `FOLD_TABLE_FIELDS` device addresses.
    let field = |index: usize| -> usize { unsafe { *table.add(entry + index) as usize } };
    let k = field(0) as *const f32;
    let decay = field(1) as *const f32;
    let delta = field(2) as *const f32;
    let pre_state = field(3) as *const f32;
    let state = field(4) as *mut f32;
    let pre_history = field(5) as *const u16;
    let qkv = field(6) as *const u16;
    let history = field(7) as *mut u16;

    let key_head = value_head / (value_heads / key_heads);
    let state_head_start = value_head * width * width;
    let key_row_width = key_heads * width;

    // Constant trip counts keep both row arrays in registers after unrolling.
    let mut decays = [0.0_f32; FOLD_MAX_ROWS];
    let mut deltas = [0.0_f32; FOLD_MAX_ROWS];
    let mut row = 0;
    while row < FOLD_MAX_ROWS {
        if row < rows {
            let decay_index = row * value_heads + value_head;
            let delta_index = (row * value_heads + value_head) * width + column;
            // SAFETY: Row/head indices and host-validated extents cover these inputs.
            unsafe {
                decays[row] = *decay.add(decay_index);
                deltas[row] = *delta.add(delta_index);
            }
        }
        row += 1;
    }

    let mut key_index = 0;
    while key_index < width {
        let state_index = state_head_start + key_index * width + column;
        // SAFETY: This CTA/thread exclusively owns this layer's state column; the
        // saved pre-verify state is read only.
        let mut current_state = unsafe { *pre_state.add(state_index) };
        let mut row = 0;
        while row < FOLD_MAX_ROWS {
            if row < rows {
                let qk_head_start = row * key_row_width + key_head * width;
                // SAFETY: K contains the mapped unrepeated key head for this row.
                let key_value = unsafe { *k.add(qk_head_start + key_index) };
                current_state = replay_step(current_state, decays[row], key_value, deltas[row]);
            }
            row += 1;
        }
        // SAFETY: This CTA/thread exclusively owns this layer's state column.
        unsafe { state.add(state_index).write(current_state) };
        key_index += 1;
    }

    // History after `rows` accepted rows is the last three rows of
    // `[pre_history(3), qkv(rows)]`; destination row `r` is combined row `rows + r`.
    let channels = (2 * key_heads + value_heads) * width;
    let threads = value_heads * width;
    let elements = FOLD_HISTORY_ROWS * channels;
    let mut index = value_head * width + column;
    while index < elements {
        let destination_row = index / channels;
        let channel = index - destination_row * channels;
        let combined = rows + destination_row;
        // SAFETY: `combined < 3` indexes the saved history; otherwise
        // `combined - 3 < rows` indexes a recorded QKV row. Each history element is
        // written by exactly one thread of this layer.
        unsafe {
            let value = if combined < FOLD_HISTORY_ROWS {
                *pre_history.add(combined * channels + channel)
            } else {
                *qkv.add((combined - FOLD_HISTORY_ROWS) * channels + channel)
            };
            history.add(index).write(value);
        }
        index += threads;
    }
}

/// Fold the rows recorded by `gdn_recurrent_ninfer_record` that verification accepted.
///
/// # Safety
/// Launch `grid = [value_heads, layers, 1]` and `block = [width, 1, 1]`. `rows`
/// must be 1..=5 and no more than the recorded rows, `key_heads` 1..=64,
/// `value_heads` 1..=256 and divisible by `key_heads`, `width` a power of two in
/// 1..=256, and `layers` at least 1. Every table address must be aligned, cover
/// its stated extent, and live until completion; each layer's `state` and
/// `history` must be disjoint from every other range of every layer.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_fold_batched_fma(
    table: *const u64,
    layers: u32,
    rows: u32,
    key_heads: u32,
    value_heads: u32,
    width: u32,
) {
    // SAFETY: Forwarded unchanged under this kernel's contract.
    unsafe { fold_batched(table, layers, rows, key_heads, value_heads, width) }
}
