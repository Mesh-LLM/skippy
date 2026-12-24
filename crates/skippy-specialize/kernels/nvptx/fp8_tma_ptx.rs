// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer d44ab584, src/ops/linear/nvfp4/nvfp4_a4_tma.cuh and common/mbarrier.cuh.
// Modification notice: Rust inline PTX for NInfer's mbarrier helpers and its
// cp.async.bulk.tensor load. The TMA destination is `.shared::cta`; tensor maps are addressed
// through a generic global pointer rather than a `__grid_constant__` parameter; mbarrier waits
// poll `try_wait` without the suspend-time hint.
use core::arch::{asm, global_asm};

// 1,024-byte alignment makes the entries' `(base + 1023) & !1023` rounding a no-op.
global_asm!(".extern .shared .align 1024 .b8 fp8_tma_shared[];");

/// `[tid.x, ctaid.x]`.
#[inline(always)]
pub(crate) fn coordinates() -> [u32; 2] {
    let (thread, block): (u32, u32);
    // SAFETY: Special-register reads with no memory or stack effects.
    unsafe {
        asm!("mov.u32 {thread}, %tid.x;", "mov.u32 {block}, %ctaid.x;",
            thread = out(reg32) thread, block = out(reg32) block, options(nomem, nostack));
    }
    [thread, block]
}

/// The launch's dynamic shared window rounded up to 1,024 bytes (the 128-byte swizzle unit).
#[inline(always)]
pub(crate) fn shared_base() -> u32 {
    let base: u32;
    // SAFETY: Address-of an extern dynamic shared array; the launch supplies it.
    unsafe {
        asm!("mov.u32 {base}, fp8_tma_shared;", base = out(reg32) base, options(nomem, nostack));
    }
    (base + 1023) & !1023
}

#[inline(always)]
pub(crate) fn init_barrier(address: u32, arrivals: u32) {
    // SAFETY: Callers pass an 8-byte-aligned mbarrier slot inside the dynamic window,
    // initialized once by one thread before the CTA-wide barrier.
    unsafe {
        asm!("mbarrier.init.shared::cta.b64 [{address}], {arrivals};",
            address = in(reg32) address, arrivals = in(reg32) arrivals, options(nostack));
    }
}

#[inline(always)]
pub(crate) fn fence_barrier_init() {
    // SAFETY: Publishes mbarrier initialization to the async proxy; no operands.
    unsafe { asm!("fence.mbarrier_init.release.cluster;", options(nostack)) };
}

#[inline(always)]
pub(crate) fn sync_all() {
    // SAFETY: Reached by every thread of the CTA.
    unsafe { asm!("bar.sync 0;", options(nostack)) };
}

#[inline(always)]
pub(crate) fn sync_warp() {
    // SAFETY: Called with the full warp converged.
    unsafe { asm!("bar.warp.sync 0xffffffff;", options(nostack)) };
}

/// Spin until the mbarrier phase with `parity` has completed.
#[inline(always)]
pub(crate) fn wait_barrier(address: u32, parity: u32) {
    loop {
        let done: u32;
        // SAFETY: `address` is an initialized mbarrier in the dynamic window; the braced
        // block scopes its predicate, and the retry loop is plain Rust.
        unsafe {
            asm!("{{",
                ".reg .pred ready;",
                "mbarrier.try_wait.parity.shared::cta.b64 ready, [{address}], {parity};",
                "selp.u32 {done}, 1, 0, ready;",
                "}}",
                address = in(reg32) address, parity = in(reg32) parity,
                done = out(reg32) done, options(nostack));
        }
        if done != 0 {
            return;
        }
    }
}

#[inline(always)]
pub(crate) fn arrive(address: u32) {
    // SAFETY: `address` is an initialized mbarrier sized for the arrivals of each phase.
    unsafe {
        asm!("mbarrier.arrive.shared::cta.b64 _, [{address}];",
            address = in(reg32) address, options(nostack));
    }
}

#[inline(always)]
pub(crate) fn expect_tx(address: u32, bytes: u32) {
    // SAFETY: `address` is an initialized full barrier; `bytes` equals the sum of the TMA
    // boxes issued against it in this phase.
    unsafe {
        asm!("mbarrier.arrive.expect_tx.shared::cta.b64 _, [{address}], {bytes};",
            address = in(reg32) address, bytes = in(reg32) bytes, options(nostack));
    }
}

/// Issue one 2-D tiled TMA load that completes on `shared[1]`.
///
/// # Safety
/// `map` points to a 64-byte-aligned, encoded 128-byte `CUtensorMap` in global memory that
/// stays live until completion; `shared[0]` is a 1,024-byte-aligned destination inside the
/// dynamic window with no readers, `shared[1]` an initialized mbarrier, and `coordinates`
/// are `[column, row]` of the box origin.
#[inline(always)]
pub(crate) unsafe fn load_tile(shared: [u32; 2], map: *const u8, coordinates: [i32; 2]) {
    // SAFETY: Forwarded from the function contract.
    unsafe {
        asm!("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes \
              [{destination}], [{map}, {{{column}, {row}}}], [{barrier}];",
            destination = in(reg32) shared[0], barrier = in(reg32) shared[1],
            map = in(reg64) map as u64, column = in(reg32) coordinates[0],
            row = in(reg32) coordinates[1], options(nostack));
    }
}

/// Four 8x8 b16 matrices from the addresses of lanes `8i..8i+8`; called converged with
/// 16-byte-aligned rows of a waited stage.
#[inline(always)]
pub(crate) fn ldmatrix_x4(address: u32) -> [u32; 4] {
    let (d0, d1, d2, d3): (u32, u32, u32, u32);
    // SAFETY: Aligned in-stage row address per lane; the warp is converged.
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{d0}, {d1}, {d2}, {d3}}}, [{address}];",
            d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
            address = in(reg32) address, options(nostack));
    }
    [d0, d1, d2, d3]
}

/// Two 8x8 b16 matrices from the addresses of lanes 0..16 (the rest are ignored).
#[inline(always)]
pub(crate) fn ldmatrix_x2(address: u32) -> [u32; 2] {
    let (d0, d1): (u32, u32);
    // SAFETY: Aligned in-stage row address per lane; the warp is converged.
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{d0}, {d1}}}, [{address}];",
            d0 = out(reg32) d0, d1 = out(reg32) d1, address = in(reg32) address, options(nostack));
    }
    [d0, d1]
}
