// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' dc60e8e94c3562386389b3ded024223e7000ffd1,
// src/ops/linear_attention/gated_delta_net/recurrence/chunked/chunk_recurrence.cuh.
// Rust inline PTX for the four-stage register-direct pipeline. The producer
// gathers V from interleaved convolution rows and uses static CTA storage.
use super::{CONTROL_BYTES, DV, GROUP, KEYS, QK_BYTES, ROWS, STRIDE, WIDTH, ptx::*};
use core::arch::asm;

pub(super) const CONSUMERS: u32 = DV / 8;
pub(super) const VALUE: u32 = QK_BYTES + CONTROL_BYTES;
const STAGE: u32 = VALUE + ROWS * DV * 2;
const STAGES: u32 = 4;
const FULL: u32 = STAGES * STAGE;
const EMPTY: u32 = FULL + STAGES * 8;
const BYTES: u32 = EMPTY + STAGES * 8;
const _: () = {
    assert!(BYTES == 46_144);
    assert!(STAGE.is_multiple_of(256) && BYTES <= 48 * 1024);
};

#[derive(Clone, Copy)]
pub(super) struct Ring(u32);

#[inline(always)]
fn wait(address: u32, phase: u32) {
    loop {
        let ready: u32;
        // SAFETY: Aligned initialized CTA mbarrier, acquired for this phase.
        unsafe {
            asm!("{{ .reg .pred done;",
                "mbarrier.try_wait.parity.shared::cta.b64 done, [{address}], {phase};",
                "selp.u32 {ready}, 1, 0, done; }}",
                address=in(reg32) address, phase=in(reg32) phase, ready=out(reg32) ready,
                options(nostack));
        }
        if ready != 0 {
            return;
        }
    }
}

impl Ring {
    #[inline(always)]
    pub(super) fn new(thread: u32) -> Self {
        let base;
        // SAFETY: Declares the aligned static ring in this entry's shared space.
        unsafe {
            asm!(".shared .align 16 .b8 chunk16_stages[{bytes}];",
                "mov.u32 {base}, chunk16_stages;", bytes=const BYTES, base=out(reg32) base,
                options(nostack));
        }
        let sm = Self(base);
        if thread == 0 {
            for slot in 0..STAGES {
                // SAFETY: One initializer. Each producer lane signals full via
                // cp.async. Every consumer lane signals its own last read.
                unsafe {
                    asm!("mbarrier.init.shared::cta.b64 [{full}], 32;",
                        "mbarrier.init.shared::cta.b64 [{empty}], {consumers};",
                        full=in(reg32) sm.full(slot), empty=in(reg32) sm.empty(slot),
                        consumers=const { CONSUMERS * 32 }, options(nostack));
                }
            }
            // SAFETY: Publish initialization to the async proxy before CTA sync.
            unsafe { asm!("fence.mbarrier_init.release.cluster;", options(nostack)) }
        }
        bar_sync();
        sm
    }

    #[inline(always)]
    fn full(self, chunk: u32) -> u32 {
        self.0 + FULL + (chunk % STAGES) * 8
    }

    #[inline(always)]
    fn empty(self, chunk: u32) -> u32 {
        self.0 + EMPTY + (chunk % STAGES) * 8
    }

    #[inline(always)]
    fn stage(self, chunk: u32) -> u32 {
        self.0 + (chunk % STAGES) * STAGE
    }

    #[inline(always)]
    pub(super) fn acquire(self, chunk: u32) -> u32 {
        wait(self.full(chunk), (chunk / STAGES) & 1);
        self.stage(chunk)
    }

    #[inline(always)]
    pub(super) fn release(self, chunk: u32) {
        warp_sync();
        // SAFETY: Each reader releases its own accesses, without relying on
        // a representative lane. The producer acquires all 128 arrivals
        // before overwriting this slot in the next generation.
        unsafe {
            asm!("mbarrier.arrive.shared::cta.b64 _, [{empty}];",
                empty=in(reg32) self.empty(chunk), options(nostack));
        }
    }

    #[inline(always)]
    pub(super) unsafe fn produce(self, source: &Source, lane: u32) {
        let chunks = source.rows.div_ceil(ROWS);
        let qk = source.head / GROUP * chunks * QK_BYTES;
        let ctrl = KEYS * chunks * QK_BYTES + source.head * chunks * CONTROL_BYTES;
        for chunk in 0..chunks {
            if chunk >= STAGES {
                wait(self.empty(chunk), ((chunk / STAGES) - 1) & 1);
            }
            let stage = self.stage(chunk);
            // SAFETY: The producer owns the recycled slot and the global source
            // packets cover all chunks. Each lane writes disjoint 16-byte runs.
            unsafe {
                let input = source.workspace.add((qk + chunk * QK_BYTES) as usize);
                let control = source
                    .workspace
                    .add((ctrl + chunk * CONTROL_BYTES) as usize);
                for i in 0..QK_BYTES / 512 {
                    let off = lane * 16 + i * 512;
                    cp_async_cg16(stage + off, input.add(off as usize));
                }
                for i in 0..CONTROL_BYTES.div_ceil(512) {
                    let off = lane * 16 + i * 512;
                    if off < CONTROL_BYTES {
                        cp_async_cg16(stage + QK_BYTES + off, control.add(off as usize));
                    }
                }
                for i in 0..ROWS * DV / 256 {
                    let off = lane * 8 + i * 256;
                    let token = chunk * ROWS + off / DV;
                    let valid = token < source.rows;
                    let row = if valid { token } else { 0 };
                    let col = (2 * KEYS + source.head) * WIDTH + source.column + off % DV;
                    let src = source.conv.add((row * STRIDE + col) as usize);
                    cp_async_cg16_zfill(
                        stage + VALUE + off * 2,
                        src.cast(),
                        if valid { 16 } else { 0 },
                    );
                }
                asm!("cp.async.mbarrier.arrive.noinc.shared.b64 [{full}];",
                    full=in(reg32) self.full(chunk), options(nostack));
            }
        }
    }
}

pub(super) struct Source {
    pub workspace: *const u8,
    pub conv: *const u16,
    pub rows: u32,
    pub head: u32,
    pub column: u32,
}
