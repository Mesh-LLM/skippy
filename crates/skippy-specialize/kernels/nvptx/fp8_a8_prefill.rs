// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' src/ops/linear/fp8/fp8_a8_mma.cuh (e31bc99b) and
// fp8_a8_tma_mma.cuh (d44ab584).
// Modification notice: Rust NVPTX port of Fp8A8T64R128K128 (two cp.async stages) and of
// `Fp8A8TmaMmaSchedule<64,128,128,2,4,3,1>` (three TMA + mbarrier stages, no producer warp:
// thread 0 issues tiles after its own empty-barrier wait), guarded token tails (TMA zero fill),
// existing runtime A8 quantization, an optional FP32 output plane, and pointer-first ABIs.
use crate::fp8_a8_epilogue::Output;
use crate::fp8_a8_mma as mma;
use crate::fp8_a8_mma::Layout;
use crate::fp8_tma_ptx as ptx;

/// 64 tokens x 128 K bytes.
const STAGE_A: u32 = 64 * 128;
/// Activation box plus 128 weight rows x 128 K bytes.
const STAGE_BYTES: u32 = STAGE_A + 128 * 128;
const STAGES: u32 = 3;
/// Dynamic shared bytes of the TMA entries: 1,024 of alignment slack, three stages and six
/// mbarriers rounded to 64. The 64 x 136 BF16 epilogue tile aliases stage 0.
pub const SHARED_BYTES: u32 = 1024 + STAGES * STAGE_BYTES + 64;
const _: () = assert!(SHARED_BYTES == 74_816 && 64 * 136 * 2 <= 2 * STAGE_BYTES);

#[derive(Clone, Copy)]
struct Work {
    base: u32,
    token_begin: u32,
    row_begin: u32,
    map_a: *const u8,
    map_w: *const u8,
}

impl Work {
    fn full(self, stage: u32) -> u32 {
        self.base + STAGES * STAGE_BYTES + 8 * stage
    }

    fn empty(self, stage: u32) -> u32 {
        self.base + STAGES * STAGE_BYTES + 8 * (STAGES + stage)
    }

    /// Issue K128 tile `k_tile`: one 64-token activation box and one 128-row weight box.
    ///
    /// # Safety
    /// Thread 0 only, after barrier init and (for `k_tile >= STAGES`) after the empty barrier
    /// of tile `k_tile - STAGES` completed; maps encoded per the entry contract.
    #[inline(always)]
    unsafe fn issue(self, k_tile: u32) {
        let barrier = self.full(k_tile % STAGES);
        // The full box bytes count toward the transaction even where OOB rows are zero filled.
        ptx::expect_tx(barrier, STAGE_BYTES);
        let stage = self.base + (k_tile % STAGES) * STAGE_BYTES;
        let k = (k_tile * 128) as i32;
        // SAFETY: The empty wait retired every reader of this stage; both destinations are
        // 1,024-aligned boxes inside it and `barrier` is its initialized full barrier.
        unsafe {
            ptx::load_tile([stage, barrier], self.map_a, [k, self.token_begin as i32]);
            ptx::load_tile(
                [stage + STAGE_A, barrier],
                self.map_w,
                [k, self.row_begin as i32],
            );
        }
    }
}

/// Tile `block` (TokenFast raster) of one matrix on three TMA stages: barrier init, pipeline,
/// epilogue.
///
/// # Safety
/// Called uniformly by all 256 threads with block-uniform operands that meet the entry
/// contract and `block < ceil(m/64) * n/128`.
#[inline(always)]
unsafe fn tile<const MXF8: bool>(
    [thread, block]: [u32; 2],
    [row_scales, weight_scales]: [usize; 2],
    [out, unrounded]: [usize; 2],
    [m, n, k]: [u32; 3],
    [map_a, map_w]: [*const u8; 2],
) {
    let token_tiles = m.div_ceil(64);
    let base = ptx::shared_base();
    let work = Work {
        base,
        token_begin: (block % token_tiles) * 64,
        row_begin: (block / token_tiles) * 128,
        map_a,
        map_w,
    };
    if thread == 0 {
        for stage in 0..STAGES {
            ptx::init_barrier(work.full(stage), 1);
            ptx::init_barrier(work.empty(stage), 8);
        }
        ptx::fence_barrier_init();
    }
    ptx::sync_all();
    let (lane, warp) = (thread & 31, thread / 32);
    let layout = Layout {
        lane,
        warp_token: warp / 4,
        warp_row: warp % 4,
    };
    let tiles = k / 128;
    if thread == 0 {
        for k_tile in 0..STAGES.min(tiles) {
            // SAFETY: Fresh stages have no readers; thread 0 after the init barrier.
            unsafe { work.issue(k_tile) };
        }
    }
    ptx::sync_warp();
    let mut acc = [[0.0_f32; 4]; 8];
    for k_tile in 0..tiles {
        let stage = k_tile % STAGES;
        ptx::wait_barrier(work.full(stage), (k_tile / STAGES) & 1);
        let activation = base + stage * STAGE_BYTES;
        mma::stage(&mut acc, &layout, activation, activation + STAGE_A);
        // Release only after every lane of this warp has finished its shared reads.
        ptx::sync_warp();
        if lane == 0 {
            ptx::arrive(work.empty(stage));
        }
        if thread == 0 && k_tile + STAGES < tiles {
            ptx::wait_barrier(work.empty(stage), (k_tile / STAGES) & 1);
            // SAFETY: The empty wait retired every reader of tile `k_tile`.
            unsafe { work.issue(k_tile + STAGES) };
        }
        ptx::sync_warp();
    }
    let output = Output {
        row_scales: row_scales as *const f32,
        weight_scales: weight_scales as *const u16,
        out: out as *mut u16,
        unrounded: unrounded as *mut f32,
        m,
        n,
        shared: base,
        token_begin: work.token_begin,
        row_begin: work.row_begin,
        lane,
        warp_token: warp / 4,
        warp_row: warp % 4,
    };
    // SAFETY: The entry contract covers this tile's scales; loaded before the barrier so the
    // global reads overlap it.
    let scales = unsafe { output.scales() };
    // The epilogue aliases the stages: every warp finishes reading first. Every issued TMA load
    // was waited on by every thread, so none is still in flight.
    ptx::sync_all();
    // SAFETY: Every MMA read retired at the barrier above.
    unsafe { output.stage_all(&scales, &acc) };
    ptx::sync_all();
    // SAFETY: All BF16 pairs are staged; vector stores guard the public token extent.
    unsafe { output.finish(thread) };
}

/// One 64x128 output tile per CTA with the block-scaled `kind::mxf8f6f4` MMA at unit
/// UE8M0 scales.
///
/// # Safety
/// SM120a. Grid `[n/128 * ceil(m/64),1,1]`, block `[256,1,1]`, dynamic shared 74,816 bytes
/// with the function limit raised. Returns CTA-uniformly when `m == 0`, `n % 128 != 0`,
/// `k % 128 != 0`, `k == 0`, or the block is outside the grid. Scales cover m FP32 and n BF16,
/// `out` m*n BF16 (16-byte aligned), `unrounded` m*n FP32 or null, all disjoint and live
/// until completion. Maps are 64-byte-aligned encoded `CUtensorMap`s in global memory (u8,
/// rank 2, zero OOB fill, 128B swizzle): `map_a` `[k, m]` box `[128, 64]`, `map_w` `[k, n]`
/// box `[128, 128]`, both with row stride k bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a8_prefill_tma_mxf8(
    row_scales: *const f32,
    weight_scales: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
    map_a: *const u8,
    map_w: *const u8,
    m: u32,
    n: u32,
    k: u32,
) {
    if m == 0 || n % 128 != 0 || k % 128 != 0 || k == 0 {
        return;
    }
    let [thread, block] = ptx::coordinates();
    if block >= m.div_ceil(64) * (n / 128) {
        return;
    }
    // SAFETY: Uniform call by all 256 threads with an in-grid block; the entry contract
    // covers maps and outputs.
    unsafe {
        tile::<true>(
            [thread, block],
            [row_scales as usize, weight_scales as usize],
            [out as usize, unrounded as usize],
            [m, n, k],
            [map_a, map_w],
        )
    };
}
