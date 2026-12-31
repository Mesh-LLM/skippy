//! Register operations for corrected FP8 prompt quantization.
use core::arch::asm;

#[inline(always)]
pub(crate) fn pair_max(word: u32) -> u32 {
    // Positive finite BF16 bits are monotonic, including subnormals.
    (word & 0x7fff).max((word >> 16) & 0x7fff)
}

#[inline(always)]
pub(crate) fn warp_max(word: u32) -> u32 {
    let out: u32;
    // SAFETY: All 32 lanes participate with a full active mask.
    unsafe {
        asm!("redux.sync.max.u32 {out}, {word}, 0xffffffff;",
            out=out(reg32) out,word=in(reg32) word,options(nostack));
    }
    out
}

#[inline(always)]
pub(crate) fn encode(hi: f32, lo: f32) -> u32 {
    let pair: u32;
    // SAFETY: Register-only conversion with the second value in the low byte.
    unsafe {
        asm!(
            "{{ .reg .b16 bits;",
            "cvt.rn.satfinite.e4m3x2.f32 bits, {hi}, {lo};",
            "cvt.u32.u16 {pair}, bits; }}",
            hi=in(reg32) hi,lo=in(reg32) lo,pair=out(reg32) pair,
            options(nomem,nostack),
        );
    }
    pair
}
