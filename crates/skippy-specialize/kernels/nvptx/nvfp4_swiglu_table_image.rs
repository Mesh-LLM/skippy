// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer dc60e8e9, src/ops/linear/kernels/nvfp4/nvfp4_a4_tma.cuh.
// Modification notice: share rounded scales and their reciprocals inside a
// 128x128 CTA while converting the staged BF16 product to NVFP4.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

const TOKENS: u32 = 128;
const CHANNELS: u32 = 128;
const CACHED_DIVISORS: bool = true;
include!("nvfp4_swiglu_warp_group.rs");
include!("nvfp4_swiglu_product.rs");
swiglu_warp_group!(nvfp4_a4_swiglu_product_table, gain);
