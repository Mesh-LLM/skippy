// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer d44ab584 and e31bc99b, src/ops/linear/fp8.
// Modification notice: full-tile Rust BF16 epilogue without a raw FP32 plane.
use super::{Lane, ROWS, THREADS, TOKENS, Work};
use core::arch::asm;

include!("fp8_a8_scale_ptx.rs");

pub(super) struct Output {
    pub(super) row_scales: *const f32,
    pub(super) weight_scales: *const u16,
    pub(super) out: *mut u16,
    pub(super) n: u32,
    pub(super) work: Work,
}

include!("fp8_a8_producer_stage.rs");

impl Output {
    /// # Safety
    /// All 288 threads call after every pair was staged and published.
    #[inline(always)]
    pub(super) unsafe fn finish(&self, thread: u32) {
        // SAFETY: The producer and eight consumer warps all participate.
        unsafe { self.drain::<{ THREADS + 32 }>(thread) };
    }

    /// # Safety
    /// The entire CTA participates after publishing its 128×256 tile.
    /// STRIDE equals the launched block width, including any extra warp.
    #[inline(always)]
    pub(super) unsafe fn drain<const STRIDE: u32>(&self, thread: u32) {
        let mut task = thread;
        while task < TOKENS * (ROWS / 8) {
            let row = task / (ROWS / 8);
            let column = (task % (ROWS / 8)) * 8;
            let source = self.work.base + (row * (ROWS + 8) + column) * 2;
            let offset = u64::from(self.work.token_begin + row) * u64::from(self.n)
                + u64::from(self.work.row_begin + column);
            // SAFETY: Full, unique 16-byte vectors. Both row strides and the
            // column origin preserve the entry's 16-byte alignment.
            unsafe {
                asm!(
                    "{{ .reg .b32 v0,v1,v2,v3;",
                    "ld.shared.v4.b32 {{v0,v1,v2,v3}}, [{source}];",
                    "st.global.v4.b32 [{dest}], {{v0,v1,v2,v3}}; }}",
                    source = in(reg32) source, dest = in(reg64) self.out.add(offset as usize),
                    options(nostack));
            }
            task += STRIDE;
        }
    }
}
