// SPDX-License-Identifier: Apache-2.0
// NInfer e31bc99b A8 fragment mapping, modified for Rust inline PTX and SM120.

#[inline(always)]
pub(crate) const fn swizzle(row: u32, byte: u32) -> u32 {
    ((byte / 16) ^ (row & 7)) * 16 + (byte & 15)
}

/// `mma` through `kind::mxf8f6f4.block_scale.scale_vec::1X` with UE8M0 scale byte 0x7F
/// (2^0 = 1) on both operands: the same A/B fragment registers as `mma`.
#[inline(always)]
pub(crate) fn mma_mxf8(a: [u32; 4], b: [u32; 2], c: [f32; 4]) -> [f32; 4] {
    let [mut d0, mut d1, mut d2, mut d3] = c;
    // SAFETY: Complete warp executes the SM120a block-scaled E4M3 m16n8k32 MMA. The braced
    // block scopes the scale register, four UE8M0 bytes of 0x7F, so whichever byte the
    // `{0, 0}` selectors pick, the scale is exactly 1.0.
    unsafe {
        asm!(
            "{{ .reg .b32 unit; mov.b32 unit, 0x7f7f7f7f;",
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 ",
            "{{{d0}, {d1}, {d2}, {d3}}}, {{{a0}, {a1}, {a2}, {a3}}}, ",
            "{{{b0}, {b1}}}, {{{d0}, {d1}, {d2}, {d3}}}, unit, {{0, 0}}, unit, {{0, 0}}; }}",
            d0 = inout(reg32) d0, d1 = inout(reg32) d1,
            d2 = inout(reg32) d2, d3 = inout(reg32) d3,
            a0 = in(reg32) a[0], a1 = in(reg32) a[1],
            a2 = in(reg32) a[2], a3 = in(reg32) a[3],
            b0 = in(reg32) b[0], b1 = in(reg32) b[1], options(nomem, nostack),
        );
    }
    [d0, d1, d2, d3]
}
