// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer dc60e8e9, src/ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh.
// Modification notice: Rust K6144 producer with packed residual reads and BF16 sums.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

include!("fp8_a8_producer_sum.rs");
producer_sum!(fp8_a8_tma_packed_add_k6144);

mod output {
    include!("fp8_a8_producer_add_stage.rs");
    const WRITERS: u32 = THREADS + 32;
    include!("prompt_packed_add.rs");
}
