// SPDX-License-Identifier: Apache-2.0
//! Derived from the NInfer BF16 causal tiled schedule at dc60e8e9. Modified to overlap different history lengths
//! across five waves of blocks on a 170-SM GPU.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

mod attention_prompt_ops;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Terminate this thread without unwinding.
    unsafe { core::arch::asm!("trap;", options(noreturn)) }
}

mod prompt {
    include!("attention_balanced_order.rs");
    include!("attention_aligned_reader.rs");

    /// # Safety
    /// Grid [rows / 64, 24, 1], block [128, 1, 1], 96 KiB dynamic shared.
    /// Same ABI and lifetime as attention_prompt_panel. Q and both outputs
    /// span [rows, 24, 256], with raw allowed to be null. K is token-major
    /// BF16 [capacity, 4, 256], with a live prefix of past+rows. The FP16
    /// panel is [4, past+rows, 256]. All arrays are disjoint and 16B aligned.
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn attention_prompt_panel_balanced(
        q: *const u16,
        cache_k: *const u16,
        panel: *const u16,
        output: *mut u16,
        raw: *mut f32,
        rows: u32,
        past: u32,
        capacity: u32,
        scale: f32,
    ) {
        // SAFETY: This entry forwards the aligned panel contract unchanged.
        unsafe { read_panel(q, cache_k, panel, output, raw, rows, past, capacity, scale) };
    }
}
