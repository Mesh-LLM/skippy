// SPDX-License-Identifier: Apache-2.0
// Common rounded BF16 stage shared by both producer residual paths.
use super::{Lane, N, ROWS, THREADS, TOKENS, Work};
use core::arch::asm;

pub(super) struct Output {
    pub(super) work: Work,
    pub(super) row_scales: *const f32,
    pub(super) weight_scales: *const u16,
    pub(super) sum: *mut u16,
    pub(super) residual: *const u16,
}

include!("fp8_a8_scale_ptx.rs");
include!("fp8_a8_producer_stage.rs");
