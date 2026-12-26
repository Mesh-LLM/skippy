//! BF16 query heads staged once in shared memory and scored against each K tile
//! in the ordinary reader's accumulation order.
use super::{
    attention_prompt_ops as ops,
    attention_split_v2::{ROW_BYTES, load_shared_v4},
};
use core::arch::asm;

/// Two ordered scalar FFMA operations, each with a single FP32 rounding.
/// No dot-product contraction and no BF16 intermediate accumulators.
#[inline(always)]
fn pair(q: u32, k: u32, mut sum: f32) -> f32 {
    // SAFETY: Pure register arithmetic over two packed pairs. The
    // high-half product consumes the low-half result in the same chain.
    unsafe {
        asm!(
            "{{ .reg .b16 qlo, qhi, klo, khi;",
            "mov.b32 {{qlo, qhi}}, {q};",
            "mov.b32 {{klo, khi}}, {k};",
            "fma.rn.f32.bf16 {sum}, qlo, klo, {sum};",
            "fma.rn.f32.bf16 {sum}, qhi, khi, {sum}; }}",
            q=in(reg32)q, k=in(reg32)k, sum=inout(reg32)sum,
            options(nomem, nostack)
        )
    };
    sum
}

/// Distance between two query rows of the same head in the shared tile.
const STRIDE: u32 = 6 * ROW_BYTES;

/// # Safety
/// Q is a complete BF16 [M,24,256] plane. Each warp owns one of six
/// query heads. qbuf addresses that head in the first row of a disjoint,
/// 16-byte aligned 16 KiB shared tile. The caller commits and waits.
#[inline(always)]
pub(super) unsafe fn stage<const M: usize>(q: *const u16, qhead: usize, qbuf: u32, lane: usize) {
    const { assert!(M * 6 * 512 <= 16_384) }
    for row in 0..M {
        let offset = (row * 24 + qhead) * 256 + lane * 8;
        let address = qbuf + row as u32 * STRIDE + lane as u32 * 16;
        // SAFETY: Each lane copies one distinct aligned vector in this head.
        unsafe { ops::copy_16(address, q.add(offset)) };
    }
}

/// `qbuf` locates the warp's M staged query heads and `kbuf` 32 swizzled K
/// rows, both published by the last barrier.
#[inline(always)]
pub(super) fn scores<const M: usize>(kbuf: u32, lane: usize, qbuf: u32) -> [f32; M] {
    let mut sums = [0.0; M];
    let row = kbuf + lane as u32 * ROW_BYTES;
    let swizzle = (lane & 7) as u32;
    for chunk in 0..32_u32 {
        let k = load_shared_v4(row + ((chunk ^ swizzle) << 4));
        #[allow(
            clippy::needless_range_loop,
            reason = "Enumerating sums swaps the two BF16 QK accumulator registers in the M=2 tail."
        )]
        for r in 0..M {
            // Rebuilding the array keeps one register order for all row counts.
            let [a, b, c, d] = load_shared_v4(qbuf + r as u32 * STRIDE + chunk * 16);
            let x = [a, b, c, d];
            for i in 0..4 {
                sums[r] = pair(x[i], k[i], sums[r]);
            }
        }
    }
    sums
}
