// SPDX-License-Identifier: Apache-2.0
// Shared vector geometry and packed arithmetic for full-tile residual drains.
const VECTORS: u32 = ROWS / 8;
const ROW_STEP: u32 = WRITERS / VECTORS;
const _: () = assert!(
    N == 5120
        && ((ROWS == 256 && TOKENS == 128 && WRITERS == 288)
            || (ROWS == 128 && TOKENS == 256 && WRITERS == 256))
);

impl Output {
    #[inline(always)]
    fn index(&self, row: u32, column: u32) -> usize {
        ((self.work.token_begin + row) * N + self.work.row_begin + column) as usize
    }

    #[inline(always)]
    unsafe fn residual_vector(&self, row: u32, column: u32) -> [u32; 4] {
        let (a, b, c, d): (u32, u32, u32, u32);
        // SAFETY: The caller selects an initialized and aligned eight-value vector.
        unsafe {
            asm!(
                "ld.global.v4.b32 {{{a},{b},{c},{d}}}, [{src}];",
                a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,
                src=in(reg64) self.residual.add(self.index(row,column)), options(nostack),
            );
        }
        [a, b, c, d]
    }

    #[inline(always)]
    unsafe fn publish(&self, row: u32, column: u32, [a, b, c, d]: [u32; 4]) {
        let source = self.work.base + (row * (ROWS + 8) + column) * 2;
        // A pair of finite BF16 inputs at exponent gap <=9 has an exact sum
        // with at most 18 significant bits. A wider gap rounds to the larger
        // operand in both paths. Preserve both subnormals and signed zero.
        // SAFETY: The published shared tile has 16-byte-aligned padded rows,
        // and every output segment is exclusive to its lane.
        unsafe {
            asm!(
                "{{ .reg .b32 x,y,z,w;",
                "ld.shared.v4.b32 {{x,y,z,w}}, [{src}];",
                "add.rn.bf16x2 x, {a}, x; add.rn.bf16x2 y, {b}, y;",
                "add.rn.bf16x2 z, {c}, z; add.rn.bf16x2 w, {d}, w;",
                "st.global.v4.b32 [{dst}], {{x,y,z,w}}; }}",
                a=in(reg32)a,b=in(reg32)b,c=in(reg32)c,d=in(reg32)d,
                src=in(reg32)source,dst=in(reg64) self.sum.add(self.index(row,column)), options(nostack),
            );
        }
    }
}
