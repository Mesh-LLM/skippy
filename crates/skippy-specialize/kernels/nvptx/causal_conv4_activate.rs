/// # Safety
/// All T16 words in the bound SiLU table are initialized, including
/// 0x7fc0 for every NaN argument. The two finite conversions are RNE.
#[inline(always)]
unsafe fn activate(table: *const u32, lo: f32, hi: f32) -> u32 {
    let index: u32;
    // SAFETY: Register-only conversion, preserving BF16 subnormals.
    unsafe {
        asm!("cvt.rn.bf16x2.f32 {index}, {hi}, {lo};",
             index=out(reg32) index,hi=in(reg32) hi,lo=in(reg32) lo,options(nomem,nostack));
    }
    // SAFETY: Both indices name initialized entries in the T16 suffix.
    unsafe {
        let t = table.add(65_536).cast::<u16>();
        let low = u32::from(*t.add((index & 0xffff) as usize));
        let high = u32::from(*t.add((index >> 16) as usize));
        low | (high << 16)
    }
}
