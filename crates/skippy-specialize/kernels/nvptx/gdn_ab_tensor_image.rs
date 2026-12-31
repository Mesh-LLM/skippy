// SPDX-License-Identifier: Apache-2.0
//! Adapted from NInfer dc60e8e9, gated_delta_net/control/kernels/mma.cuh.
//! Rust NVPTX version for 48 heads, 5120 hidden columns and prompt rows only.
//! A split publishes its partials before arriving. Only the last CTA for this
//! output tile reduces them, so no CTA waits for an unscheduled block.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

mod gdn_ab_tensor_tile;
mod gdn_prepare;

use core::arch::asm;
use gdn_ab_tensor_tile::{Operand, TILES, project};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: A device panic cannot unwind.
    unsafe { asm!("trap;", options(noreturn)) }
}

#[inline(always)]
fn rounded(x: f32) -> f32 {
    let result: f32;
    // SAFETY: Round in registers, matching the BF16 projection boundary.
    unsafe {
        asm!("{{ .reg .b16 b; cvt.rn.bf16.f32 b, {x}; cvt.f32.bf16 {y}, b; }}",
            x=in(reg32) x, y=out(reg32) result, options(nomem, nostack));
    }
    result
}

#[inline(always)]
unsafe fn arrive(counter: *mut u32, last: u32, tid: u32) -> bool {
    // SAFETY: All threads publish their partials before the CTA leader's
    // release. The acq_rel RMW chain orders every split before the winner.
    // inc wraps the counter back to zero for the next stream-ordered layer.
    unsafe { asm!("bar.sync 0;", options(nostack)) };
    let mut winner = 0u32;
    if tid == 0 {
        let old: u32;
        // SAFETY: One aligned, zero-initialized u32 per independent output tile.
        unsafe {
            asm!("{{ .reg .b64 p; cvta.to.global.u64 p, {addr};",
                 "atom.acq_rel.gpu.global.inc.u32 {old}, [p], {limit}; }}",
                 addr=in(reg64) counter, old=out(reg32) old, limit=in(reg32) last,
                 options(nostack));
        }
        winner = u32::from(old == last);
    }
    let result: u32;
    // SAFETY: The entire block participates. This barrier also propagates the
    // leader's acquire to the lanes which read the other splits' partials.
    unsafe {
        asm!("{{ .reg .pred p, q; setp.ne.u32 p, {win}, 0;",
             "bar.red.or.pred q, 0, p; selp.u32 {out}, 1, 0, q; }}",
            win=in(reg32) winner, out=out(reg32) result, options(nostack));
    }
    result != 0
}

#[inline(always)]
unsafe fn reduce(p: *const [f32; 2], splits: u32) -> [f32; 2] {
    let mut sum = [0.0f32; 2];
    // The physical arrival order never determines the floating-point order.
    for s in 0..splits {
        let (a, b): (f32, f32);
        // SAFETY: All disjoint split slots are initialized and published.
        unsafe {
            let src = p.add(s as usize * 2048);
            asm!("{{ .reg .b64 p; cvta.to.global.u64 p, {addr};",
                 "ld.global.cg.v2.f32 {{{a}, {b}}}, [p]; }}",
                 addr=in(reg64) src, a=out(reg32) a, b=out(reg32) b, options(nostack));
        }
        sum[0] += a;
        sum[1] += b;
    }
    sum
}

/// Paired BF16 MMA with a single FP32 split reduction and fused gate epilogue.
///
/// # Safety
/// Launch [ceil(rows/128), 3, splits] blocks of 512 threads on a single
/// ordered stream. Inputs are 16-byte aligned BF16 [rows,5120], [48,5120]
/// and [48,5120]. Parameters each have 48 f32 values. Outputs have rows*48
/// elements, partials have ceil(rows/128)*3*splits*2048 aligned float pairs,
/// and counters have ceil(rows/128)*3 initially zero words. All allocations
/// are disjoint, finite where read, and live through stream completion.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_ab_tensor(
    input: *const u16,
    a: *const u16,
    b: *const u16,
    a_log: *const f32,
    bias: *const f32,
    beta: *mut u16,
    g: *mut f32,
    decay: *mut f32,
    partials: *mut [f32; 2],
    counters: *mut u32,
    rows: u32,
    round_projection: u32,
) {
    let (x, y, z, tid, splits, nx, ny, threads): (u32, u32, u32, u32, u32, u32, u32, u32);
    // SAFETY: Read launch coordinates and dimensions only.
    unsafe {
        asm!("mov.u32 {x}, %ctaid.x; mov.u32 {y}, %ctaid.y; mov.u32 {z}, %ctaid.z;",
            "mov.u32 {tid}, %tid.x; mov.u32 {splits}, %nctaid.z; mov.u32 {nx}, %nctaid.x;",
            "mov.u32 {ny}, %nctaid.y; mov.u32 {t}, %ntid.x;",
            x=out(reg32) x,y=out(reg32) y,z=out(reg32) z,tid=out(reg32) tid,
            splits=out(reg32) splits,nx=out(reg32) nx,ny=out(reg32) ny,t=out(reg32) threads,
            options(nomem,nostack));
    }
    if !(9..=2048).contains(&rows)
        || nx != rows.div_ceil(128)
        || ny != 3
        || threads != 512
        || round_projection > 1
    {
        return;
    }
    let tile = x * 3 + y;
    if !splits.is_power_of_two() || splits > 8 {
        return;
    }
    let count = TILES >> splits.trailing_zeros();
    let inputs = Operand {
        input,
        a,
        b,
        rows,
        token: x * 128,
        head: y * 16,
    };
    // SAFETY: Each CTA owns one split of these 128 tokens and 16 heads.
    let [aa, bb] = unsafe { project(&inputs, tid, z, count) };
    let base = (tile * splits * 2048 + tid) as usize;
    for i in 0..4 {
        // SAFETY: The (tile,split,fragment index,tid) slot has one writer.
        unsafe {
            let ptr = partials.add(base + z as usize * 2048 + i * 512);
            asm!("{{ .reg .b64 p; cvta.to.global.u64 p, {addr};",
                "st.global.v2.f32 [p], {{{va}, {vb}}}; }}",
                addr=in(reg64) ptr,va=in(reg32) aa[i],vb=in(reg32) bb[i],options(nostack));
        }
    }
    // SAFETY: All 512 threads arrive on the same output-tile counter.
    if !unsafe { arrive(counters.add(tile as usize), splits - 1, tid) } {
        return;
    }
    for i in 0..4 {
        let token = x * 128 + (tid / 32) * 8 + (tid % 4) * 2 + (i % 2);
        if token >= rows {
            continue;
        }
        let head = (y * 16 + (tid % 32) / 4 + (i / 2) * 8) as usize;
        let out = token as usize * 48 + head;
        // SAFETY: Only the winning block reads the published split slots.
        let [mut av, mut bv] = unsafe { reduce(partials.add(base + i as usize * 512), splits) };
        if round_projection != 0 {
            av = rounded(av);
            bv = rounded(bv);
        }
        // SAFETY: Each valid (token,head) belongs to one winning thread.
        unsafe {
            let (be, log_decay, d) =
                gdn_prepare::gate_values(av, bv, *a_log.add(head), *bias.add(head));
            beta.add(out).write(be);
            g.add(out).write(log_decay);
            decay.add(out).write(d);
        }
    }
}
