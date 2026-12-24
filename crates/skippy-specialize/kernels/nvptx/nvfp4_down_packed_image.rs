// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer dc60e8e9, src/ops/linear/kernels/nvfp4/nvfp4_a4_tma.cuh.
// Modification notice: Skippy's 256-thread pipeline and paired scale
// slots, broadcast loads, packed BF16 residual sums after split rounding.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

include!("nvfp4_a4_down_vector.rs");
const WRITERS: u32 = 256;
const TOKENS: u32 = 256;
include!("prompt_packed_add.rs");
down_vector!(nvfp4_a4_down_packed);
