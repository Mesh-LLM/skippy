// SPDX-License-Identifier: Apache-2.0
//! Unit root of the fused GDN projection and convolution.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

mod fp8_a16_decode;
mod gdn_conv_warp4;
mod gdn_convolve;
mod silu_approximate;
mod warp_sum;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Terminate the kernel without unwinding.
    unsafe { core::arch::asm!("trap;", options(noreturn)) }
}
