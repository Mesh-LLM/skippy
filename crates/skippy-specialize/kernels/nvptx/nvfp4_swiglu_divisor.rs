// SPDX-License-Identifier: Apache-2.0
// The BF16 product and these 128 entries share the retired input ring.
const DIVISOR_BASE: u32 = TOKENS * STRIDE * 2;
const _: () = assert!(DIVISOR_BASE.is_multiple_of(8) && DIVISOR_BASE + 128 * 8 <= SCALE_BASE);

impl Output {
    /// # Safety
    /// The input ring has retired and each consumer has a distinct number.
    /// The next counted consumer barrier must precede any table read.
    #[inline(always)]
    unsafe fn stage_divisors(&self, consumer: u32, gain: f32) {
        if consumer < 128 {
            // Zero is replaced in group_code. Saturation never produces NaN.
            let code = if matches!(consumer, 0 | 127) {
                0x20
            } else {
                consumer as u8
            };
            let scale = divide_rn(decode_e4m3fn(code), gain);
            let reciprocal = divide_rn(1.0, scale);
            let address = self.work.base + DIVISOR_BASE + consumer * 8;
            // SAFETY: A unique eight-byte slot outside the padded BF16 tile.
            unsafe {
                asm!("st.shared.v2.f32 [{addr}], {{{s}, {r}}};",
                    addr=in(reg32) address, s=in(reg32) scale, r=in(reg32) reciprocal,
                    options(nostack));
            }
        }
    }

    /// # Safety
    /// The table was published and code is a positive finite E4M3 encoding.
    #[inline(always)]
    unsafe fn read_divisor(&self, code: u8) -> Divisor {
        let address = self.work.base + DIVISOR_BASE + u32::from(code) * 8;
        let (scale, reciprocal): (f32, f32);
        // SAFETY: This aligned table is immutable after the publication barrier.
        unsafe {
            asm!("ld.shared.v2.f32 {{{s}, {r}}}, [{addr}];",
                addr=in(reg32) address, s=out(reg32) scale, r=out(reg32) reciprocal,
                options(nostack));
        }
        Divisor {
            scale,
            reciprocal,
            limit: multiply_rn(8.0, scale),
        }
    }
}
