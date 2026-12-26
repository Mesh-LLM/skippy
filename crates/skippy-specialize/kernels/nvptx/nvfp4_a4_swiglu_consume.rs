// SPDX-License-Identifier: Apache-2.0
// Shared 256-thread K128 gate/up loop, derived from NInfer d44ab584 (Nvfp4A4TmaMmaSchedule<256,3,1>).
/// Thread 0 issues the tiles. Hoisted `ldmatrix` loads preserve each accumulator's
/// (K128 tile, K64 half) order.
///
/// # Safety
/// Called uniformly by all 256 threads after barrier initialization; thread 0 also
/// issues the tiles. The entry contract covers `maps` and `epilogue.out`.
#[inline(always)]
unsafe fn consume_ldm(maps: Maps, work: Work, epilogue: Epilogue, thread: u32) {
    let lane = thread & 31;
    let warp = thread / 32;
    let who = Who {
        warp_n: warp % 2,
        token: (warp / 2) * 64 + lane / 4,
    };
    let origin = Origin {
        token_row: (warp / 2) * 64,
        weight_row: who.warp_n * 32,
        scale_block: (work.channel % 128) / 32 + who.warp_n,
    };
    let lanes = Lanes::new(lane, origin);
    let mut acc = [[ZERO; 8]; 4];
    let tiles = work.k / 128;
    if thread == 0 {
        for k_tile in 0..STAGES {
            // SAFETY: Fresh stages have no readers; thread 0 after the init barrier.
            unsafe { issue(maps, work, k_tile) };
        }
    }
    ptx::sync_warp();
    for k_tile in 0..tiles {
        let stage = k_tile % STAGES;
        ptx::wait_barrier(full(work.base, stage), (k_tile / STAGES) & 1);
        // `ldmatrix.sync.aligned` needs the warp converged after the per-lane spin.
        ptx::sync_warp();
        let tile = tile_at(work.base, k_tile);
        ldm_half!(acc, lanes, tile, 0);
        ldm_half!(acc, lanes, tile, 1);
        ptx::sync_warp();
        if lane == 0 {
            ptx::arrive(empty(work.base, stage));
        }
        if thread == 0 && k_tile + STAGES < tiles {
            ptx::wait_barrier(empty(work.base, stage), (k_tile / STAGES) & 1);
            // SAFETY: The empty wait retired every reader of tile `k_tile`.
            unsafe { issue(maps, work, k_tile + STAGES) };
        }
        ptx::sync_warp();
    }
    ptx::sync_consumers();
    let channel = who.warp_n * 32 + (lane & 3) * 2;
    channels!(stage_pair, acc, epilogue, who, channel, 0);
    channels!(stage_pair, acc, epilogue, who, channel, 1);
    channels!(stage_pair, acc, epilogue, who, channel, 2);
    channels!(stage_pair, acc, epilogue, who, channel, 3);
    ptx::sync_consumers();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish::<256>(thread) };
}
