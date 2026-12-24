// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors at e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d:
// src/ops/linear_swiglu/token_major_mma_epilogue.cuh (SwiGluTokenMajorMmaEpilogue)
// and nvfp4/nvfp4_linear_swiglu_epilogue.cuh.
// Modification notice: scales and rounds gate and up like the split projections,
// applies the split MLP activation arithmetic, and stages a 256x64 tile through
// shared memory (row stride 72).
use super::Acc;
use core::arch::asm;

/// BF16 row stride in elements (64 channels + 8 padding), as NInfer's `rows + 8`.
const STRIDE: u32 = 72;

#[inline(always)]
fn multiply_rn(left: f32, right: f32) -> f32 {
    let product: f32;
    // SAFETY: This scalar FP32 operation has no memory or stack effects.
    unsafe {
        asm!("mul.rn.f32 {product}, {left}, {right};",
            product = out(reg32) product, left = in(reg32) left,
            right = in(reg32) right, options(nomem, nostack));
    }
    product
}

/// Same integer round-to-nearest-even as the split projection store.
#[inline(always)]
fn encode_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if bits & 0x7f80_0000 == 0x7f80_0000 && bits & 0x007f_ffff != 0 {
        return 0x7fc0;
    }
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

#[inline(always)]
fn round_bf16(value: f32) -> f32 {
    f32::from_bits(u32::from(encode_bf16_rne(value)) << 16)
}

/// Preserve the BF16 boundaries of `store_scaled_output` and `mlp_silu_product`.
#[inline(always)]
pub(crate) unsafe fn swiglu(gate: f32, up: f32, factor: f32, table: *const u32) -> u16 {
    let g16 = encode_bf16_rne(multiply_rn(gate, factor));
    let up = round_bf16(multiply_rn(up, factor));
    // SAFETY: T16 follows 65,536 u32 words; g16 is in range for all bit patterns.
    let a16 = unsafe { table.add(65_536).cast::<u16>().add(usize::from(g16)).read() };
    let activated = f32::from_bits(u32::from(a16) << 16);
    encode_bf16_rne(multiply_rn(activated, up))
}

pub(super) struct Epilogue {
    pub shared: u32,
    pub factor: f32,
    pub out: *mut u16,
    /// `[m, n]`.
    pub shape: [u32; 2],
    /// `[first token, first channel]` of this CTA.
    pub origin: [u32; 2],
    pub table: *const u32,
}

impl Epilogue {
    #[inline(always)]
    unsafe fn put(&self, [token, channel]: [u32; 2], pair: [u16; 2]) {
        let address = self.shared + (token * STRIDE + channel) * 2;
        let word = u32::from(pair[0]) | (u32::from(pair[1]) << 16);
        // SAFETY: Unique aligned BF16 pair in the window after the last MMA read.
        unsafe {
            asm!("st.shared.b32 [{address}], {word};",
                address = in(reg32) address, word = in(reg32) word, options(nostack));
        }
    }

    /// Stage one fragment pair: gate `acc` and up `acc` of the same channels.
    ///
    /// # Safety
    /// Every MMA stage read has retired, and `token + 8 < TOKENS`, `channel + 8 <= 64` are
    /// CTA-local with `channel` even; each lane owns four distinct elements.
    /// The entry must supply the initialized SiLU table.
    #[inline(always)]
    pub(super) unsafe fn stage(&self, [token, channel]: [u32; 2], [gate, up]: [Acc; 2]) {
        let factor = self.factor;
        let table = self.table;
        // SAFETY: Forward the caller's disjoint-ownership and table contracts.
        unsafe {
            self.put(
                [token, channel],
                [
                    swiglu(gate.0, up.0, factor, table),
                    swiglu(gate.1, up.1, factor, table),
                ],
            );
            self.put(
                [token + 8, channel],
                [
                    swiglu(gate.2, up.2, factor, table),
                    swiglu(gate.3, up.3, factor, table),
                ],
            );
        }
    }

    /// Copy the staged `TOKENS` x 64 tile to `out` as 16-byte vectors, guarding M tails.
    ///
    /// # Safety
    /// A CTA barrier separates all `stage` calls from this call; `out` covers
    /// `m * n` BF16 values, is 16-byte aligned, and `n % 64 == 0`.
    #[inline(always)]
    pub(super) unsafe fn finish<const TOKENS: u32>(&self, thread: u32) {
        // SAFETY: Forwarded contract; 256 threads cover the tile at stride 256.
        unsafe { self.finish_by::<TOKENS, 256>(thread) }
    }

    /// `finish` for a `THREADS`-thread CTA (same vectors, stride `THREADS`).
    ///
    /// # Safety
    /// As `finish`, called by all `THREADS` threads.
    #[inline(always)]
    pub(super) unsafe fn finish_by<const TOKENS: u32, const THREADS: u32>(&self, thread: u32) {
        let mut task = thread;
        while task < TOKENS * 8 {
            let token = task / 8;
            let vector = task % 8;
            let row = self.origin[0] + token;
            if row < self.shape[0] {
                let source = self.shared + token * STRIDE * 2 + vector * 16;
                let index = u64::from(row) * u64::from(self.shape[1])
                    + u64::from(self.origin[1] + vector * 8);
                // SAFETY: A full in-range 8-channel vector inside the m * n output.
                let destination = unsafe { self.out.add(index as usize) };
                // SAFETY: Row stride 144 B and vector offset keep shared reads 16-byte
                // aligned; every task writes a distinct aligned global vector.
                unsafe {
                    asm!("{{ .reg .b32 v0, v1, v2, v3;",
                        "ld.shared.v4.b32 {{v0, v1, v2, v3}}, [{source}];",
                        "st.global.v4.b32 [{destination}], {{v0, v1, v2, v3}}; }}",
                        source = in(reg32) source, destination = in(reg64) destination,
                        options(nostack));
                }
            }
            task += THREADS;
        }
    }
}
