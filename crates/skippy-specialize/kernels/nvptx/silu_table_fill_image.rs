// SPDX-License-Identifier: Apache-2.0 OR MIT
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

mod silu;
use core::arch::asm;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Terminate the kernel without unwinding.
    unsafe { asm!("trap;", options(noreturn)) }
}

#[inline(always)]
fn encode_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let exponent = bits & 0x7f80_0000;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0x7f80_0000 && mantissa != 0 {
        return 0x7fc0;
    }
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// Fill T32 then T16, both indexed by the raw BF16 word.
///
/// # Safety
/// Launch exactly [256, 1, 1] blocks of [256, 1, 1] threads. The table must
/// point to a live, exclusive, 4-byte-aligned 393,216-byte device allocation.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn silu_table_fill(table: *mut u32) {
    let (block, thread): (u32, u32);
    // SAFETY: Read-only launch coordinates, no memory effects.
    unsafe {
        asm!("mov.u32 {block}, %ctaid.x; mov.u32 {thread}, %tid.x;",
            block = out(reg32) block, thread = out(reg32) thread,
            options(nomem, nostack));
    }
    let word = block * 256 + thread;
    let value = silu::silu(f32::from_bits(word << 16));
    // SAFETY: The launch assigns one thread to each word, and both derived
    // addresses are aligned and within the caller's allocation.
    unsafe {
        table.add(word as usize).write(value.to_bits());
        table
            .add(65_536)
            .cast::<u16>()
            .add(word as usize)
            .write(encode_bf16_rne(value));
    }
}
