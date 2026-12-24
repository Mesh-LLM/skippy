//! Five-row NVFP4 schedules sharing four ordered FP32 chains.
use super::bf16_rn;
use super::chain_total;
use super::each;
use super::mul_rn;
use super::silu_ninfer;

const ROWS: usize = 5;
const INTERMEDIATE: usize = 17408;

/// # Safety
/// All lanes in this warp have evaluated their four ordered chains for
/// one unique output channel, with full BF16 storage for the five rows.
#[inline(always)]
pub(super) unsafe fn store_ordered(
    sums: [[[f32; 4]; 2]; ROWS],
    out: *mut u16,
    ch: usize,
    lane: usize,
) {
    let mut totals = [[0.0; 2]; ROWS];
    each::<ROWS>(|r| totals[r] = sums[r].map(chain_total));
    let [g, u] = super::verify_interleave::reduce_five(totals, lane);
    let row = (lane as u32).reverse_bits() as usize >> 27;
    if row < ROWS {
        // SAFETY: Bit reversal permutes the five lane bits. Exactly one lane
        // writes each row after its ordered reduction is complete.
        unsafe {
            out.add(row * INTERMEDIATE + ch)
                .write(bf16_rn(mul_rn(silu_ninfer(g), u)))
        };
    }
}
