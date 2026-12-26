// SPDX-License-Identifier: Apache-2.0
// Rust vector-store variant of the NInfer dc60e8e9 down epilogue with
// Skippy's split intermediate BF16 rounding.
const N: u32 = 5120;
const K: u32 = 17_408;
const K_TILES: u32 = K / 128;
const ROWS: u32 = 128;
const STRIDE: u32 = ROWS + 8;
const _: () = assert!(K_TILES == 136 && N.is_multiple_of(128) && 256 * STRIDE * 2 <= SCALE_BASE);

/// The same padded BF16 rows and residual vectors as the FP8 projections,
/// with 128 columns per tile and a 256-token extent.
struct OutputTile {
    base: u32,
    token_begin: u32,
    row_begin: u32,
}

struct Output {
    work: OutputTile,
    factor: f32,
    residual: *const u16,
    sum: *mut u16,
}

impl Output {
    #[inline(always)]
    unsafe fn stage(&self, [row, col]: [u32; 2], acc: Acc) {
        let address = self.work.base + (row * STRIDE + col) * 2;
        // SAFETY: Two adjacent elements in each of two distinct aligned
        // rows. The finite FP32 products round to nearest-even BF16.
        unsafe {
            asm!(
                "{{ .reg .f32 a,b,c,d; .reg .b32 first,second;",
                "mul.rn.f32 a, {x}, {scale}; mul.rn.f32 b, {y}, {scale};",
                "mul.rn.f32 c, {z}, {scale}; mul.rn.f32 d, {w}, {scale};",
                "cvt.rn.bf16x2.f32 first, b, a; cvt.rn.bf16x2.f32 second, d, c;",
                "st.shared.b32 [{addr}], first; st.shared.b32 [{addr}+{delta}], second; }}",
                x=in(reg32) acc.0, y=in(reg32) acc.1, z=in(reg32) acc.2, w=in(reg32) acc.3,
                scale=in(reg32) self.factor, addr=in(reg32) address, delta=const (8*STRIDE*2),
                options(nostack),
            );
        }
    }
}
