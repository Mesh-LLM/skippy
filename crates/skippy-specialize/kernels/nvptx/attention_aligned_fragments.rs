// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer dc60e8e9 causal/bf16/tiled_mma.inl. This version
// separates XOR bits from the constant row and high column offsets.

/// A swizzle depends on three low chunk bits. Only four base addresses
/// are needed per operand because the low bit comes from the lane. Keep
/// everything above bit 6 in the ldmatrix immediate, including tile rows.
#[inline(always)]
fn panel_matrix<const OFFSET: u32, const TRANSPOSE: bool>(address: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    macro_rules! load {
        ($op:literal) => {{
            // SAFETY: All lanes issue the same aligned ldmatrix after wait
            // and CTA publication. The lane base plus OFFSET names one
            // initialized sixteen-byte row fragment in the indicated tile.
            unsafe {
                core::arch::asm!(
                    concat!($op, " {{{a}, {b}, {c}, {d}}}, [{base}+{offset}];"),
                    a=out(reg32) a, b=out(reg32) b, c=out(reg32) c, d=out(reg32) d,
                    base=in(reg32) address, offset=const OFFSET, options(nostack),
                )
            }
        }};
    }
    if TRANSPOSE {
        load!("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16");
    } else {
        load!("ldmatrix.sync.aligned.m8n8.x4.shared.b16");
    }
    [a, b, c, d]
}

#[inline(always)]
fn panel_values<const PAIRS: usize>(b: Bases, p: &[[u32; 4]; 4], acc: &mut [[f32; 4]; 32]) {
    const { assert!(PAIRS == 8 || PAIRS == 16) };
    self::unroll!(K in [0,1,2,3] {
        self::unroll!(N in [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15] {
            if N < PAIRS {
                const LO: u32 = (N as u32 % 4) * 32;
                const HI: u32 = K as u32 * 8192 + (N as u32 / 4) * 128;
                let address = ops::swizzle_address(b.v,LO,b.v_as,b.v_r);
                let v = panel_matrix::<HI,true>(address);
                ops::mma_f16(&mut acc[N*2],p[K],v[0],v[1]);
                ops::mma_f16(&mut acc[N*2+1],p[K],v[2],v[3]);
            }
        });
    });
}
