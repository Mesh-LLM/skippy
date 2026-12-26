// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer d44ab584, src/ops/linear/fp8/fp8_a8_tma_mma.cuh
// (+ common/mbarrier.cuh, fp8_a8_mma_common.cuh) and NInfer e31bc99b fp8_a8_mma.cuh.
// Modification notice: Rust NVPTX port of the 128x256 bulk tile for a single matrix,
// with Skippy's pointer-first ABI.
// Shared K128 fragment mapping, mbarriers and TMA issue for 128 x 256 projections.
include!("fp8_a8_large_geometry.rs");

// Literal fragment indices keep the per-lane accumulator tile in registers.
macro_rules! fragments {
    ($(($i:literal, $j:literal)),+ $(,)?) => {
        #[inline(always)]
        fn compute(acc: &mut Acc, (a, b): &Fragments) {
            $(acc[$i][$j] = mma_mxf8(a[$i], b[$j], acc[$i][$j]);)+
        }

        #[inline(always)]
        unsafe fn stage(output: &Output, lane: Lane, acc: &Acc) {
            // SAFETY: The caller retired all stage readers and each lane owns its fragments.
            unsafe { $(output.fragment(lane, $i, $j, acc[$i][$j]);)+ }
        }
    };
}

fragments!(
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (0, 5),
    (0, 6),
    (0, 7),
    (1, 0),
    (1, 1),
    (1, 2),
    (1, 3),
    (1, 4),
    (1, 5),
    (1, 6),
    (1, 7),
    (2, 0),
    (2, 1),
    (2, 2),
    (2, 3),
    (2, 4),
    (2, 5),
    (2, 6),
    (2, 7),
    (3, 0),
    (3, 1),
    (3, 2),
    (3, 3),
    (3, 4),
    (3, 5),
    (3, 6),
    (3, 7),
);

#[inline(always)]
fn load(lane: Lane, [a, w]: [u32; 2], step: u32) -> Fragments {
    (
        [
            lane.a(a, 0, step),
            lane.a(a, 1, step),
            lane.a(a, 2, step),
            lane.a(a, 3, step),
        ],
        [
            lane.b(w, 0, step),
            lane.b(w, 1, step),
            lane.b(w, 2, step),
            lane.b(w, 3, step),
            lane.b(w, 4, step),
            lane.b(w, 5, step),
            lane.b(w, 6, step),
            lane.b(w, 7, step),
        ],
    )
}

/// Issues K128 tile `k_tile`: one `TOKENS`-row activation box and one `ROWS`-row
/// weight box.
///
/// # Safety
/// Thread 0 only, after barrier init, and (for `k_tile >= STAGES`) after the empty
/// barrier of tile `k_tile - STAGES` completed; maps encoded per the entry contract.
#[inline(always)]
unsafe fn issue([map_a, map_w]: [*const u8; 2], work: Work, k_tile: u32) {
    let barrier = full(work.base, k_tile % STAGES);
    // The full box bytes count toward the transaction even where OOB rows are zero.
    ptx::expect_tx(barrier, STAGE_BYTES);
    let stage = work.base + (k_tile % STAGES) * STAGE_BYTES;
    let k = (k_tile * 128) as i32;
    // SAFETY: The empty wait retired every reader of this stage; both destinations
    // are 1,024-aligned boxes inside it and `barrier` is its full barrier.
    unsafe {
        ptx::load_tile([stage, barrier], map_a, [k, work.token_begin as i32]);
        ptx::load_tile(
            [stage + STAGE_A, barrier],
            map_w,
            [k, work.row_begin as i32],
        );
    }
}
