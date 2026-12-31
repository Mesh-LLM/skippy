// SPDX-License-Identifier: Apache-2.0
// Derived from Skippy's NVFP4 activation quantizer (NInfer e31bc99b).
// Keep its RN group scale and sign convention, sharing one corrected
// reciprocal within the group and writing only the two live planes.
const STRIDE: u32 = CHANNELS + 8;
const _: () = assert!(TOKENS * STRIDE * 2 <= SCALE_BASE && N.is_multiple_of(16));

struct Output {
    work: Work,
    factor: f32,
    table: *const u32,
    out: *mut u16,
    rows: u32,
    gain: f32,
}

include!("nvfp4_swiglu_stage.rs");
include!("nvfp4_quantize_group.rs");

#[derive(Clone, Copy)]
struct Divisor {
    scale: f32,
    reciprocal: f32,
    limit: f32,
}

include!("nvfp4_swiglu_divisor.rs");

/// For gains in [2^-32,2^32], d is in [2^-41,2^41]. Clip |x| at 8d,
/// above every E2M1 threshold, before forming the initial quotient.
/// The two FMAs correct a rounded reciprocal product. The E2M1 tests
/// cover the neighboring denominators at all seven rounding boundaries.
#[inline(always)]
fn bounded_magnitude(bits: u32, d: Divisor) -> f32 {
    let value = f32::from_bits((bits << 16) & 0x7fff_ffff);
    let result: f32;
    // SAFETY: Register-only arithmetic. satfinite.e2m1x2 handles [6,8].
    unsafe {
        asm!(
            "{{ .reg .f32 x, p, n, e;",
            "min.f32 x, {value}, {limit};",
            "mul.rn.f32 p, x, {inv};",
            "neg.f32 n, p;",
            "fma.rn.f32 e, n, {scale}, x;",
            "fma.rn.f32 {out}, e, {inv}, p; }}",
            value=in(reg32) value, limit=in(reg32) d.limit, scale=in(reg32) d.scale,
            inv=in(reg32) d.reciprocal, out=out(reg32)result, options(nomem, nostack),
        );
    }
    result
}

#[inline(always)]
unsafe fn read_group(address: u32) -> [[u32; 4]; 2] {
    let (a, b, c, d, e, f, g, h): (u32, u32, u32, u32, u32, u32, u32, u32);
    // SAFETY: One published group of sixteen BF16 values. Both halves
    // are 16-byte aligned, including on rows with eight padding words.
    unsafe {
        asm!(
            "ld.shared.v4.b32 {{{a},{b},{c},{d}}}, [{src}];",
            "ld.shared.v4.b32 {{{e},{f},{g},{h}}}, [{src}+16];",
            src=in(reg32) address, a=out(reg32)a, b=out(reg32)b,
            c=out(reg32)c, d=out(reg32)d, e=out(reg32)e, f=out(reg32)f,
            g=out(reg32)g, h=out(reg32)h, options(nostack),
        );
    }
    [[a, b, c, d], [e, f, g, h]]
}

impl Output {
    /// # Safety
    /// All product words were published before this epilogue. Each of
    /// the 256 consumers owns four groups of 16 channels in complete rows.
    #[inline(always)]
    unsafe fn finish<const THREADS: u32>(&self, consumer: u32) {
        let mut group = consumer;
        while group < TOKENS * (CHANNELS / 16) {
            let token = group / (CHANNELS / 16);
            let channel = (group % (CHANNELS / 16)) * 16;
            let src = self.work.base + (token * STRIDE + channel) * 2;
            let index = (self.work.row + token) * (N / 16) + (self.work.channel + channel) / 16;
            // SAFETY: This group lies entirely within a staged output row.
            let [first, second] = unsafe { read_group(src) };
            let (code, divisor) = if CACHED_DIVISORS {
                let code = group_code(first, second, self.gain);
                // SAFETY: All valid E4M3 codes were published with the BF16 groups.
                (code, unsafe { self.read_divisor(code) })
            } else {
                let (code, scale) = group_scale(first, second, self.gain);
                (
                    code,
                    Divisor {
                        scale,
                        reciprocal: divide_rn(1.0, scale),
                        limit: multiply_rn(8.0, scale),
                    },
                )
            };
            let packed = u64::from(encode_words_packed(first, divisor))
                | (u64::from(encode_words_packed(second, divisor)) << 32);
            // SAFETY: The aligned codes occupy m*n/2 bytes, immediately
            // followed by m*n/16 scales. This consumer alone writes index.
            unsafe {
                self.out.cast::<u64>().add(index as usize).write(packed);
                self.out
                    .cast::<u8>()
                    .add((self.rows * (N / 2) + index) as usize)
                    .write(code);
            }
            group += THREADS;
        }
    }
}
