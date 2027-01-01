// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer dc60e8e9, src/ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh.
// Modification notice: explicit Rust producer with all-warp retirement,
// Skippy's unsplit K order, global tensor maps and whole-CTA alias barriers.

/// # Safety
/// Lane zero of the ninth warp only, after all four barriers are initialized.
#[inline(always)]
unsafe fn produce(work: Work, maps: Maps) {
    for kt in 0..work.k / 128 {
        if kt >= STAGES {
            ptx::wait_barrier(empty(work.base, kt % STAGES), 1 ^ ((kt / STAGES) & 1));
        }
        // SAFETY: This stage is either new or retired by all eight consumer warps.
        unsafe { issue(maps, work, kt) };
    }
}

#[inline(always)]
fn multiply(work: Work, lane: Lane, acc: &mut Acc) {
    for kt in 0..work.k / 128 {
        let index = kt % STAGES;
        ptx::wait_barrier(full(work.base, index), (kt / STAGES) & 1);
        let start = work.base + index * STAGE_BYTES;
        let tile = [start, start + STAGE_A];
        // Limit live operand registers alongside the 128 accumulators.
        compute(acc, &load(lane, tile, 0));
        compute(acc, &load(lane, tile, 1));
        compute(acc, &load(lane, tile, 2));
        let f3 = load(lane, tile, 3);
        // The final MMA has only register inputs. All lanes retire their
        // shared reads before the elected lane publishes the empty stage.
        ptx::sync_warp();
        if lane.lane == 0 {
            ptx::arrive(empty(work.base, index));
        }
        compute(acc, &f3);
    }
}

/// # Safety
/// Uniform block, full 128 by 256 output, disjoint live scales and maps,
/// and the exact same dynamic shared allocation as the single projection.
#[inline(always)]
unsafe fn project(thread: u32, maps: Maps, output: Output) {
    let work = output.work;
    let base = work.base;
    if thread == THREADS {
        for stage in 0..STAGES {
            ptx::init_barrier(full(base, stage), 1);
            ptx::init_barrier(empty(base, stage), WARPS);
        }
        ptx::fence_barrier_init();
    }
    ptx::sync_all();
    let warp = thread / 32;
    let lane = Lane {
        lane: thread & 31,
        token0: (warp / WARPS_ROWS) * WARP_TOKENS,
        row0: (warp % WARPS_ROWS) * WARP_ROWS,
    };
    let mut acc: Acc = [[[0.0; 4]; 8]; 4];
    if thread == THREADS {
        // SAFETY: Exactly one producer and disjoint stage boxes.
        unsafe { produce(work, maps) };
    } else if thread < THREADS {
        multiply(work, lane, &mut acc);
    }
    // Every warp, including the producer, participates in both CTA barriers.
    ptx::sync_all();
    if thread < THREADS {
        // SAFETY: The guarded grid contains only full rows. All stage reads
        // and pending loads have finished before reusing their shared bytes.
        unsafe { stage(&output, lane, &acc) };
    }
    // All 288 threads drain the tile. Branching on the same consumer
    // predicate across this barrier can duplicate the BAR.SYNC in SASS,
    // separating the producer and consumer arrival PCs.
    ptx::sync_all();
    // SAFETY: Each thread owns disjoint 16-byte vectors of a full tile.
    unsafe { output.finish(thread) };
}
