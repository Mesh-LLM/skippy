// SPDX-License-Identifier: Apache-2.0
//! Selected FP8 A16 output rows over one completed MTP hidden row.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

mod fp8_a16_decode;
use fp8_a16_decode::{
    WarpRows, bf16_rn, chain_total, coordinates, load_scale, mainloop, mul_rn, warp_reduce_sum,
};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: The device aborts this thread without unwinding.
    unsafe { core::arch::asm!("trap;", options(noreturn)) }
}

/// Use the native single-row A16 schedule, including its four-chain
/// FMA order, shuffle reduction and BF16 epilogue. A CTA is one warp.
///
/// # Safety
/// Grid [ceil(count/2),1,1], block [32,1,1]. Input is 5,120 BF16 values
/// aligned to 16 bytes. The immutable head has contiguous rows of 5,120
/// finite E4M3 codes aligned to 8 bytes plus BF16 row scales, through
/// the largest selected ID. IDs and output cover count elements, 1..=2049.
/// Every ID is below 248,320 and inside both supplied head planes.
/// Planes are naturally aligned and disjoint until drain.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn native_mtp_shortlist_a16(
    input: *const u16,
    weight: *const u8,
    scale: *const u16,
    ids: *const u32,
    output: *mut u16,
    count: u32,
) {
    let (lane, block) = coordinates();
    let first = block * 2;
    if first >= count {
        return;
    }
    let slots = [first, first + 1];
    // SAFETY: Duplicate the first ID on a final odd pair. Only in-range
    // slot owners write, and both rows execute all warp operations.
    let rows = slots.map(|slot| unsafe { *ids.add(slot.min(count - 1) as usize) as usize });
    let warp = WarpRows {
        lane: lane as usize,
        rows,
        n: 248_320,
    };
    // SAFETY: Each selected row belongs to the supplied weight matrix.
    let sums = unsafe { mainloop(input, weight, &warp, 5_120) };
    for ((slot, id), chains) in slots.into_iter().zip(rows).zip(sums) {
        let total = warp_reduce_sum(chain_total(chains));
        if lane == 0 && slot < count {
            // SAFETY: Lane zero owns this valid output slot exclusively.
            unsafe {
                let value = mul_rn(total, load_scale(scale.add(id)));
                output.add(slot as usize).write(bf16_rn(value));
            }
        }
    }
}
