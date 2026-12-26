// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer d44ab584 and e31bc99b, src/ops/linear/fp8.
// Modification notice: full-tile Rust BF16 epilogue without a raw FP32 plane.

impl Output {
    /// # Safety
    /// Every lane has a full 8-token by 16-channel fragment. The accumulator
    /// mapping gives each staged pair a unique writer after the CTA barrier.
    #[inline(always)]
    pub(super) unsafe fn fragment(&self, lane: Lane, mt: u32, mr: u32, acc: [f32; 4]) {
        let token = lane.token0 + mt * 16 + (lane.lane >> 2);
        let column = lane.row0 + mr * 8 + 2 * (lane.lane & 3);
        let index = (self.work.row_begin + column) as usize;
        // SAFETY: Both column scales lie in the same full N256 tile.
        let [w0, w1] = unsafe { *self.weight_scales.add(index).cast::<[u16; 2]>() }
            .map(|v| f32::from_bits(u32::from(v) << 16));
        let pair = |row: u32, [a, b]: [f32; 2]| {
            // SAFETY: Both token rows lie in the full M128 tile.
            let x = unsafe { *self.row_scales.add((self.work.token_begin + row) as usize) };
            let dst = self.work.base + (row * (ROWS + 8) + column) * 2;
            let v0 = scale(a, x, w0);
            let v1 = scale(b, x, w1);
            // SAFETY: First argument goes in the high half as required for a
            // little-endian BF16 pair. The padded row has 4-byte alignment.
            unsafe {
                asm!(
                    "{{ .reg .b32 pair; cvt.rn.bf16x2.f32 pair, {v1}, {v0};",
                    "st.shared.b32 [{dst}], pair; }}",
                    dst = in(reg32) dst, v0 = in(reg32) v0, v1 = in(reg32) v1,
                    options(nostack));
            }
        };
        pair(token, [acc[0], acc[1]]);
        pair(token + 8, [acc[2], acc[3]]);
    }
}
