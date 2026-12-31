// SPDX-License-Identifier: Apache-2.0
//! Weight loads that leave the L1 to the reused activations.
use core::arch::asm;

/// # Safety
/// An aligned, live 8-byte pack of immutable weight codes.
#[inline(always)]
pub(super) unsafe fn streaming_codes(ptr: *const u8) -> [u32; 2] {
    let (x, y): (u32, u32);
    // SAFETY: This is the same read-only span as load_codes. Only its L1
    // allocation hint changes. Reused activations keep the default policy.
    unsafe {
        asm!(
            "ld.global.nc.L1::no_allocate.v2.u32 {{{x}, {y}}}, [{ptr}];",
            x=out(reg32) x, y=out(reg32) y, ptr=in(reg64) ptr,
            options(pure, readonly, nostack),
        );
    }
    [x, y]
}
