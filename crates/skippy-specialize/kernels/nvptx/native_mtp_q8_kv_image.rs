// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Wide draft K/V, 32 K + 32 V channels by 128 tokens, BF16 scaled Q8.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

// Share the FC operand staging, dequantization, swizzle and MMA arithmetic.
// The image builder appends only native_mtp_q8_kv_mma to the device image.
include!("native_mtp_q8_fc_mma.rs");

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Device programs terminate instead of unwinding.
    unsafe { core::arch::asm!("trap;", options(noreturn)) }
}

/// KV-only wide draft-prefill projection from the unsliced QKV parent.
///
/// # Safety
/// SM80+, grid [32,ceil(tokens/128),1], block [256,1,1], tokens=1..=2048.
/// Complete disjoint 16-byte aligned buffers codes[14336,5120] i8,
/// scales[14336,160] FP16, input[tokens,5120] BF16 and each output
/// [tokens,1024] BF16. All values and intermediates must be finite.
/// Static shared memory is 46080 bytes. No warp skips an MMA or barrier.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn native_mtp_q8_kv_mma(
    codes: *const u8,
    scales: *const u16,
    input: *const u16,
    key: *mut u16,
    value: *mut u16,
    tokens: u32,
) {
    let operands = Operands {
        codes,
        scales,
        input,
        output: key,
        tokens: pipe::widen(tokens),
    };
    let (thread, block, window) = pipe::coordinates();
    let tile = Tile {
        shared: pipe::base(),
        thread,
        row0: block * 32,
        token0: window * 128,
    };
    let mut sums = [[[0.0; 4]; 2]; 4];
    // SAFETY: The two 1024-row slices are [6144,7168) and [13312,14336).
    unsafe { stage::<5120, 6144, 13312>(&tile, &operands, 0) };
    for step in 0..80 {
        pipe::wait();
        pipe::barrier();
        dequantize(&tile, step);
        pipe::barrier();
        if step + 1 < 80 {
            // SAFETY: All lanes consumed current codes and scales, and staged
            // inputs alternate between two disjoint 128 by 64 planes.
            unsafe { stage::<5120, 6144, 13312>(&tile, &operands, step + 1) };
        }
        consume(&tile, step, &mut sums);
    }
    let lane = thread % 32;
    for (mi, row) in sums.iter().enumerate() {
        let output = if mi < 2 { key } else { value };
        for (ni, group) in row.iter().enumerate() {
            for (i, &sum) in group.iter().enumerate() {
                let channel = tile.row0 + (mi % 2) * 16 + lane / 4 + i / 2 * 8;
                let token = tile.token0 + thread / 32 * 16 + ni * 8 + lane % 4 * 2 + i % 2;
                if token < operands.tokens {
                    // SAFETY: Each m16n8 fragment has unique live row/column owners.
                    unsafe { output.add(token * 1024 + channel).write(pipe::bf16(sum)) };
                }
            }
        }
    }
}
