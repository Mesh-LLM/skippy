//! Share K and V staging for up to five causal verification queries.
//! Preserve the ordinary reader, including tile partitioning and causal tails.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

// Compile the inputs of the canonical reader together. Only the new entry
// below is appended to the device image.
mod attention_prompt;
mod attention_prompt_ops;
mod attention_split_layout;
mod attention_split_math;
mod attention_split_mma;
mod attention_split_v2;
mod grid_dependency;

use attention_split_layout as layout;
use attention_split_math as math;
use attention_split_v2::{Inputs, clear_inactive, compute, shared_base};
use core::arch::asm;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Stop the thread without unwinding.
    unsafe { asm!("trap;", options(noreturn)) }
}

/// # Safety
/// Canonical reader ABI. Grid [4,slots,rows], block [192,1,1]. Q is aligned
/// BF16 [rows,24,256], K/V aligned BF16 [capacity,4,256] with past+rows
/// initialized rows. Partials are disjoint FP32 [rows,24,slots,258].
/// Finite causal keys, queries and values. Buffers live until the drain.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_split_reuse(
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
    split_slots: u32,
    scale: f32,
) {
    let (z, threads): (u32, u32);
    // SAFETY: Read-only launch dimensions.
    unsafe {
        asm!("mov.u32 {z}, %ctaid.z; mov.u32 {n}, %ntid.x;", z=out(reg32)z,n=out(reg32)threads,options(nomem,nostack))
    };
    let (thread, head, split) = math::coordinates();
    if !(1..=5).contains(&rows)
        || z >= rows
        || threads != 192
        || head >= 4
        || split >= split_slots
        || !(1..=262144).contains(&capacity)
        || past > capacity
        || rows > capacity - past
        || !(1..=85).contains(&split_slots)
        || (query_heads, kv_heads, width) != (24, 4, 256)
        || !(scale > 0. && scale <= f32::MAX)
        || (q as usize | k as usize | v as usize) & 15 != 0
    {
        return;
    }
    // The five rows can span at most two different tile counts. Within each
    // group, all non-final live splits have identical complete ranges.
    let boundary = rows.min(32 - past % 32);
    let (group, len) = if z < boundary {
        (0, boundary)
    } else {
        (boundary, rows - boundary)
    };
    let active = (past + z + 1).div_ceil(32).min(split_slots);
    let shared = split + 1 < active && len > 1;
    if shared && z != group {
        return;
    }
    let (first, count) = if shared { (group, len) } else { (z, 1) };
    let query = first as usize * layout::QUERY_HEADS;
    let slots = split_slots as usize;
    let input = Inputs {
        q: q.wrapping_add(query * 256),
        k,
        v,
        partial: partial.wrapping_add(layout::offset(query, slots, 0)),
        rows: count as usize,
        past: (past + first) as usize,
        capacity: capacity as usize,
        slots,
        scale,
    };
    let live = layout::active_splits(input.past + input.rows, slots, layout::DECODE_TILE);
    let (head, split, thread) = (head as usize, split as usize, thread as usize);
    let base = shared_base();
    // SAFETY: Disjoint groups of exact row count. Every shared tile lies
    // wholly inside each query's causal interval. Other groups use M=1.
    unsafe {
        if split >= live {
            clear_inactive(input, head, split, thread);
        } else if count == 5 {
            compute::<5>(input, head, split, thread, live, base);
        } else if count == 4 {
            compute::<4>(input, head, split, thread, live, base);
        } else if count == 3 {
            compute::<3>(input, head, split, thread, live, base);
        } else if count == 2 {
            compute::<2>(input, head, split, thread, live, base);
        } else {
            compute::<1>(input, head, split, thread, live, base);
        }
    }
}
