// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer dc60e8e9, src/ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh.
// Modification notice: explicit Rust producer with all-warp retirement,
// Skippy's unsplit K order, global tensor maps and whole-CTA alias barriers.
//! Full-tile alternative to the 128 x 256 single projection.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

mod fp8_tma_ptx;
#[path = "fp8_a8_producer_output.rs"]
mod output;

use crate::fp8_tma_ptx as ptx;
use core::arch::asm;
use output::Output;

#[path = "fp8_a8_segmented.rs"]
mod segmented;

#[path = "fp8_a8_wave.rs"]
mod wave;

include!("fp8_a8_producer_common.rs");
