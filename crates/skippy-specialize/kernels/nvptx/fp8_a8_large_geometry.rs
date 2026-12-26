// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer d44ab584, src/ops/linear/fp8/fp8_a8_tma_mma.cuh.
// Shared 128-token × 256-weight-row geometry for full and paired projections.
const TOKENS: u32 = 128;
const ROWS: u32 = 256;
const STAGES: u32 = 2;
const WARPS_ROWS: u32 = 4;
const WARPS: u32 = 8;
const THREADS: u32 = WARPS * 32;
const WARP_TOKENS: u32 = 64;
const WARP_ROWS: u32 = 64;
const STAGE_A: u32 = TOKENS * 128;
const STAGE_BYTES: u32 = STAGE_A + ROWS * 128;
const BARRIER_BASE: u32 = STAGES * STAGE_BYTES;
const _: () = assert!(1024 + BARRIER_BASE + 64 == 99_392);
const _: () = assert!(TOKENS * (ROWS + 8) * 2 <= BARRIER_BASE && 2 * STAGES * 8 <= 64);

#[derive(Clone, Copy)]
struct Work {
    base: u32,
    token_begin: u32,
    row_begin: u32,
    k: u32,
}

/// Per-lane origin of a warp's sub-tile inside the CTA tile.
#[derive(Clone, Copy)]
struct Lane {
    lane: u32,
    token0: u32,
    row0: u32,
}

type Acc = [[[f32; 4]; 8]; 4];
type Fragments = ([[u32; 4]; 4], [[u32; 2]; 8]);

#[inline(always)]
fn full(base: u32, stage: u32) -> u32 {
    base + BARRIER_BASE + 8 * stage
}

#[inline(always)]
fn empty(base: u32, stage: u32) -> u32 {
    base + BARRIER_BASE + 8 * (STAGES + stage)
}
