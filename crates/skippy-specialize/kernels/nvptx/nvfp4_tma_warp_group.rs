// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer dc60e8e9, src/ops/linear/kernels/nvfp4/nvfp4_a4_tma.cuh.
// Modification notice: three stages with paired scale slots and eight
// complete consumer warps. Only the CTA issuer submits TMA operations.

// Expand in the entry so the producer's return remains an explicit
// kernel exit. All three groups must reach this point, with the exact
// 384 x 168 allocation. The caller supplies all live stage descriptors.
macro_rules! claim_consumer {
    ($maps:ident, $work:ident, $thread:ident, $base:ident) => {{
        let (maps, work, thread, base) = ($maps, $work, $thread, $base);
        if thread == 0 {
            for stage in 0..STAGES {
                ptx::init_barrier(full(base, stage), 1);
                ptx::init_barrier(empty(base, stage), 8);
            }
            ptx::fence_barrier_init();
        }
        ptx::sync_all();
        if thread < 128 {
            // SAFETY: All 128 producer threads deallocate before any stage
            // wait or divergence. 384*168 == 128*40 + 256*232.
            unsafe {
                asm!("setmaxnreg.dec.sync.aligned.u32 40;", options(nostack));
            }
            if thread == 0 {
                for kt in 0..K_TILES {
                    if kt >= STAGES {
                        ptx::wait_barrier(empty(work.base, kt % STAGES), 1 ^ ((kt / STAGES) & 1));
                    }
                    // SAFETY: A fresh stage or all eight readers retired it.
                    unsafe { issue(maps, work, kt) };
                }
            }
            return;
        }
        // SAFETY: Two complete groups each claim half the registers released
        // by the producer. Both reach the same acquisition instruction.
        unsafe {
            asm!("setmaxnreg.inc.sync.aligned.u32 232;", options(nostack));
        }
    }};
}
