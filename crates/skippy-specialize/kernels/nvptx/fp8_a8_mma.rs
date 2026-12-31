// SPDX-License-Identifier: Apache-2.0
// NInfer e31bc99b A8 fragment mapping, modified for Rust inline PTX and SM120.
use core::arch::asm;

/// `(tid.x, ctaid.x, static shared base)` of the 49,152-byte cp.async A8 tile.
#[inline(always)]
pub(crate) fn coordinates() -> (u32, u32, u32) {
    let (thread, block, shared): (u32, u32, u32);
    // SAFETY: Declares exactly one aligned static CTA scratch buffer.
    unsafe {
        asm!(
            ".shared .align 16 .b8 fp8_a8_tile[49152];",
            "mov.u32 {shared}, fp8_a8_tile;",
            "mov.u32 {thread}, %tid.x;", "mov.u32 {block}, %ctaid.x;",
            shared = out(reg32) shared, thread = out(reg32) thread,
            block = out(reg32) block, options(nostack),
        );
    }
    (thread, block, shared)
}

#[inline(always)]
pub(crate) fn barrier() {
    // SAFETY: Every CTA thread reaches barriers in the same order.
    unsafe { asm!("bar.sync 0;", options(nostack)) };
}

#[inline(always)]
pub(crate) fn wait(two_groups: bool) {
    // SAFETY: Uniform K loop; wait_group 0 drains the final outstanding copies.
    unsafe {
        if two_groups {
            asm!("cp.async.wait_group 1;", options(nostack));
        } else {
            asm!("cp.async.wait_group 0;", options(nostack));
        }
    }
}

include!("fp8_a8_mxf8_ptx.rs");

pub(crate) struct Layout {
    pub lane: u32,
    pub warp_token: u32,
    pub warp_row: u32,
}

pub(crate) struct Fragments {
    pub a0: [u32; 4],
    pub a1: [u32; 4],
    pub b0: [u32; 2],
    pub b1: [u32; 2],
    pub b2: [u32; 2],
    pub b3: [u32; 2],
}

impl Layout {
    #[inline(always)]
    fn a<const TOKEN: u32>(&self, base: u32, step: u32) -> [u32; 4] {
        let matrix = self.lane >> 3;
        let row = self.warp_token * 32 + TOKEN * 16 + (self.lane & 7) + ((matrix & 1) * 8);
        let address = base + row * 128 + swizzle(row, step * 32 + (matrix >> 1) * 16);
        let (r0, r1, r2, r3): (u32, u32, u32, u32);
        // SAFETY: All 32 lanes load four aligned 8x8 matrices from a completed stage.
        unsafe {
            asm!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{r0}, {r1}, {r2}, {r3}}}, [{address}];",
                r0 = out(reg32) r0, r1 = out(reg32) r1,
                r2 = out(reg32) r2, r3 = out(reg32) r3,
                address = in(reg32) address, options(nostack));
        }
        [r0, r1, r2, r3]
    }

    #[inline(always)]
    fn b<const ROW: u32>(&self, base: u32, step: u32) -> [u32; 2] {
        let row = self.warp_row * 32 + ROW * 8 + (self.lane & 7);
        let address = base + row * 128 + swizzle(row, step * 32 + ((self.lane >> 3) & 1) * 16);
        let (r0, r1): (u32, u32);
        // SAFETY: All lanes execute x2; lanes 0..15 provide the two aligned matrices.
        unsafe {
            asm!("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{r0}, {r1}}}, [{address}];",
                r0 = out(reg32) r0, r1 = out(reg32) r1,
                address = in(reg32) address, options(nostack));
        }
        [r0, r1]
    }

    #[inline(always)]
    pub(crate) fn load(&self, activation: u32, weight: u32, step: u32) -> Fragments {
        Fragments {
            a0: self.a::<0>(activation, step),
            a1: self.a::<1>(activation, step),
            b0: self.b::<0>(weight, step),
            b1: self.b::<1>(weight, step),
            b2: self.b::<2>(weight, step),
            b3: self.b::<3>(weight, step),
        }
    }
}

/// Eight accumulators of a 32x32 warp tile, one K32 step: literal indices keep them in
/// registers. Per-output K order is the caller's step order.
#[inline(always)]
pub(crate) fn compute(acc: &mut [[f32; 4]; 8], f: &Fragments) {
    acc[0] = mma_mxf8(f.a0, f.b0, acc[0]);
    acc[1] = mma_mxf8(f.a0, f.b1, acc[1]);
    acc[2] = mma_mxf8(f.a0, f.b2, acc[2]);
    acc[3] = mma_mxf8(f.a0, f.b3, acc[3]);
    acc[4] = mma_mxf8(f.a1, f.b0, acc[4]);
    acc[5] = mma_mxf8(f.a1, f.b1, acc[5]);
    acc[6] = mma_mxf8(f.a1, f.b2, acc[6]);
    acc[7] = mma_mxf8(f.a1, f.b3, acc[7]);
}

/// One K128 stage: four K32 steps, loading the next step's fragments before computing the
/// current one.
#[inline(always)]
pub(crate) fn stage(acc: &mut [[f32; 4]; 8], layout: &Layout, activation: u32, weight: u32) {
    let f0 = layout.load(activation, weight, 0);
    let f1 = layout.load(activation, weight, 1);
    compute(acc, &f0);
    let f2 = layout.load(activation, weight, 2);
    compute(acc, &f1);
    let f3 = layout.load(activation, weight, 3);
    compute(acc, &f2);
    compute(acc, &f3);
}
