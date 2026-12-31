// SPDX-License-Identifier: Apache-2.0
// Fragment loads derived from NInfer d44ab584, src/ops/linear/fp8/fp8_a8_tma_mma.cuh.
// The swizzle uses row mod 8. Encode the remaining row displacement
// directly in each instruction so it need not live in a register.
impl Lane {
    #[inline(always)]
    fn a(self, stage: u32, mt: u32, step: u32) -> [u32; 4] {
        let row = self.token0 + (self.lane & 15);
        let col = (self.lane >> 4) * 16;
        // The pitch and stage are multiples of 128. XOR the K32 position
        // into the completed address to share the base across all four steps.
        let base = (stage + row * 128 + swizzle(row, col)) ^ (step * 32);
        macro_rules! fetch {
            ($offset:literal) => {{
                let (a, b, c, d): (u32, u32, u32, u32);
                // SAFETY: Uniform warp. Each offset selects a full aligned
                // 16-row submatrix inside the waited activation box.
                unsafe {
                    asm!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{ {a}, {b}, {c}, {d} }}, [{base}+{off}];",
                        a=out(reg32)a, b=out(reg32)b, c=out(reg32)c, d=out(reg32)d,
                        base=in(reg32)base, off=const $offset, options(nostack));
                }
                [a,b,c,d]
            }};
        }
        match mt {
            0 => ptx::ldmatrix_x4(base),
            1 => fetch!(2048),
            2 => fetch!(4096),
            _ => fetch!(6144),
        }
    }

    #[inline(always)]
    fn b(self, stage: u32, mr: u32, step: u32) -> [u32; 2] {
        let row = self.row0 + (self.lane & 7);
        let col = ((self.lane >> 3) & 1) * 16;
        let base = (stage + row * 128 + swizzle(row, col)) ^ (step * 32);
        macro_rules! fetch {
            ($offset:literal) => {{
                let (a, b): (u32, u32);
                // SAFETY: Uniform warp. Each offset selects one aligned
                // eight-row submatrix inside the waited weight box.
                unsafe {
                    asm!("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{ {a}, {b} }}, [{base}+{off}];",
                        a=out(reg32)a, b=out(reg32)b, base=in(reg32)base,
                        off=const $offset, options(nostack));
                }
                [a,b]
            }};
        }
        match mr {
            0 => ptx::ldmatrix_x2(base),
            1 => fetch!(1024),
            2 => fetch!(2048),
            3 => fetch!(3072),
            4 => fetch!(4096),
            5 => fetch!(5120),
            6 => fetch!(6144),
            _ => fetch!(7168),
        }
    }
}
