//! Isolated LUT specialization of the NVFP4 gate/up TMA LDM kernel.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

mod nvfp4_a4_swiglu_tma_lut;
mod nvfp4_decode_store;
mod nvfp4_linear;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Terminate without unwinding.
    unsafe { core::arch::asm!("trap;", options(noreturn)) }
}
