//! Split-attention reader for verified rows that share their split bounds.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

mod attention_compact_grid;
mod attention_prompt;
mod attention_prompt_ops;
mod attention_split_five;
mod attention_split_grouped_tail;
mod attention_split_layout;
mod attention_split_math;
mod attention_split_mma;
mod attention_split_shared_query;
mod attention_split_v2;
mod attention_split_write;
mod grid_dependency;

use attention_compact_grid::{Grid, SLOTS};
use attention_split_five::five;
use attention_split_grouped_tail::compute_rows;
use attention_split_layout as layout;
use attention_split_math as math;
use attention_split_v2::{Inputs, compute, shared_base};
use core::arch::asm;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Stop the thread without unwinding.
    unsafe { asm!("trap;", options(noreturn)) }
}

/// # Safety
/// BF16 Q [rows,24,256] and K/V [capacity,4,256] aligned to 16 bytes,
/// finite and initialized through past+rows. Disjoint FP32 partials
/// [rows,24,85,258]. Use [4,85*groups,1] grid of 192-thread blocks.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_verify_write_transpose(
    q: *const u16,
    k: *const u16,
    v: *const u16,
    partial: *mut f32,
    rows: u32,
    query_heads: u32,
    kv_heads: u32,
    width: u32,
    past: u32,
    capacity: u32,
    slots: u32,
    scale: f32,
) {
    let (thread, head, y) = math::coordinates();
    let (z, threads): (u32, u32);
    // SAFETY: Only read launch coordinates.
    unsafe {
        asm!("mov.u32 {z}, %ctaid.z; mov.u32 {n}, %ntid.x;",
            z=out(reg32)z,n=out(reg32)threads,options(nomem,nostack));
    }
    if z != 0
        || threads != 192
        || head >= 4
        || capacity > 262144
        || past > capacity
        || rows > capacity - past
        || (query_heads, kv_heads, width) != (24, 4, 256)
        || !(scale > 0. && scale <= f32::MAX)
        || (q as usize | k as usize | v as usize) & 15 != 0
    {
        return;
    }
    let Some(task) = Grid::for_interval(past, rows, slots).and_then(|g| g.grouped_task(y)) else {
        return;
    };
    let query = task.first as usize * layout::QUERY_HEADS;
    let slots = SLOTS as usize;
    let input = Inputs {
        q: q.wrapping_add(query * 256),
        k,
        v,
        partial: partial.wrapping_add(layout::offset(query, slots, 0)),
        rows: task.count as usize,
        past: (past + task.first) as usize,
        capacity: capacity as usize,
        slots,
        scale,
    };
    let (head, split, thread) = (head as usize, task.split as usize, thread as usize);
    let base = shared_base();
    // SAFETY: Grouping ensures all rows in a CTA have identical tile
    // bounds and at least one valid key in each owned split.
    unsafe {
        match task.count {
            5 => five::<5>(input, head, split, thread, base),
            4 => compute_rows::<4>(input, head, split, thread, slots, base),
            3 => compute_rows::<3>(input, head, split, thread, slots, base),
            2 => compute_rows::<2>(input, head, split, thread, slots, base),
            _ => compute::<1>(input, head, split, thread, slots, base),
        }
    }
}
