//! SM120 split-attention primitives. All shared addresses are CTA-local byte addresses.
use core::arch::asm;

#[inline(always)]
pub(super) fn coordinates() -> (u32, u32, u32) {
    let (t, h, s): (u32, u32, u32);
    // SAFETY: Special-register reads have no memory effects.
    unsafe {
        asm!("mov.u32 {t}, %tid.x;", "mov.u32 {h}, %ctaid.x;", "mov.u32 {s}, %ctaid.y;",
        t=out(reg32)t, h=out(reg32)h, s=out(reg32)s, options(nomem, nostack));
    }
    (t, h, s)
}

#[inline(always)]
pub(super) fn barrier() {
    // SAFETY: All 192 threads execute each call in the partial kernel.
    unsafe {
        asm!("bar.sync 0;", options(nostack));
    }
}

#[inline(always)]
pub(super) fn warp_sum(mut value: f32) -> f32 {
    let mut mask = 16;
    while mask != 0 {
        let other: f32;
        // SAFETY: All 32 lanes in each query-head warp participate, full warp width.
        unsafe {
            asm!("shfl.sync.bfly.b32 {other}, {value}, {mask}, 31, -1;",
            other=out(reg32)other, value=in(reg32)value, mask=in(reg32)mask,
            options(nomem, nostack));
        }
        value += other;
        mask >>= 1;
    }
    value
}

#[inline(always)]
pub(super) fn store_word(address: u32, value: u32) {
    // SAFETY: Callers bound aligned addresses within their published CTA scratch.
    unsafe {
        asm!("st.shared.b32 [{a}], {v};", a=in(reg32)address, v=in(reg32)value, options(nostack));
    }
}

#[inline(always)]
pub(super) fn load_word(address: u32) -> u32 {
    let value: u32;
    // SAFETY: Callers bound aligned addresses within their published CTA scratch.
    unsafe {
        asm!("ld.shared.b32 {v}, [{a}];", v=out(reg32)value, a=in(reg32)address, options(nostack));
    }
    value
}
