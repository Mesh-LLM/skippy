// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer dc60e8e9, src/ops/linear/swiglu/token_major_mma_epilogue.cuh.
// Stage Skippy's rounded T16 product before either direct or packed stores.
impl Output {
    #[inline(always)]
    fn scaled(&self, first: f32, second: f32) -> u32 {
        let packed: u32;
        // SAFETY: Scalar projection products have magnitude below 2^100.
        // Both rounds are nearest-even, as in the integer conversion of finite values.
        unsafe {
            asm!(
                "{{ .reg .f32 x,y;",
                "mul.rn.f32 x, {first}, {factor}; mul.rn.f32 y, {second}, {factor};",
                "cvt.rn.bf16x2.f32 {packed}, y, x; }}",
                first=in(reg32) first, second=in(reg32) second, factor=in(reg32) self.factor,
                packed=out(reg32) packed, options(nomem, nostack),
            );
        }
        packed
    }

    #[inline(always)]
    unsafe fn pair(&self, address: u32, gate: u32, up: u32) {
        // SAFETY: Both indices fit the initialized 65,536-word T16 suffix.
        let activation = unsafe {
            let t16 = self.table.add(65_536).cast::<u16>();
            let first = t16.add((gate & 0xffff) as usize).read();
            let second = t16.add((gate >> 16) as usize).read();
            u32::from(first) | (u32::from(second) << 16)
        };
        // A finite BF16 product needs at most 16 significant bits. At or
        // above the BF16 halfway-to-zero threshold 2^-134, FP32's smallest
        // bit 2^-149 suffices. Below it, even a rounded tie goes to zero.
        // SAFETY: The two elements at address are aligned and lane-exclusive.
        unsafe {
            asm!(
                "{{ .reg .b32 pair;",
                "mul.rn.bf16x2 pair, {a}, {up}; st.shared.b32 [{dst}], pair; }}",
                a=in(reg32) activation, up=in(reg32) up,
                dst=in(reg32) address, options(nostack),
            );
        }
    }

    #[inline(always)]
    unsafe fn stage(&self, [token, channel]: [u32; 2], [gate, up]: [Acc; 2]) {
        let first = self.work.base + (token * STRIDE + channel) * 2;
        let second = first + 8 * STRIDE * 2;
        // SAFETY: The lane owns two adjacent channels at both tokens,
        // and the preceding barrier retired all tile readers.
        unsafe {
            self.pair(first, self.scaled(gate.0, gate.1), self.scaled(up.0, up.1));
            self.pair(second, self.scaled(gate.2, gate.3), self.scaled(up.2, up.3));
        }
    }
}
