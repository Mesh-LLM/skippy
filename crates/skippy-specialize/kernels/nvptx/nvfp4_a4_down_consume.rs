// SPDX-License-Identifier: Apache-2.0
// Eight-warp issuer and consumer loop, derived from NInfer d44ab584.
include!("nvfp4_a4_down_ldm.rs");

/// `consume` with `ldmatrix` operands and hoisted lane offsets; thread 0 still issues the
/// tiles, the block stays 256 threads and the entry has no register cap.
///
/// # Safety
/// Called uniformly by all 256 threads after barrier initialization; thread 0 also
/// issues the tiles. The entry contract covers `maps`, `residual` and `out`.
#[inline(always)]
unsafe fn consume(maps: Maps, work: Work, epilogue: Epilogue, thread: u32) {
    let lane = thread & 31;
    let warp = thread / 32;
    let who = Who {
        warp_n: warp % 2,
        token: (warp / 2) * 64 + lane / 4,
    };
    let origin = Origin {
        token_row: (warp / 2) * 64,
        weight_row: who.warp_n * 64,
        scale_block: who.warp_n * 2,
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
        consumer_half!(acc, lanes, tile, 0, lane);
        consumer_half!(acc, lanes, tile, 1, lane);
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
    let column = who.warp_n * 64 + (lane & 3) * 2;
    columns!(stage, acc, epilogue, who, column, 0);
    columns!(stage, acc, epilogue, who, column, 1);
    columns!(stage, acc, epilogue, who, column, 2);
    columns!(stage, acc, epilogue, who, column, 3);
    ptx::sync_consumers();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish(thread) };
}
