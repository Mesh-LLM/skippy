// SPDX-License-Identifier: Apache-2.0
// Full-tile producer and vector-down residual drain. Keep the rounded
// projection boundary. Issue four independent residual reads before the
// stores and consume the BF16 shared tile in packed pairs.

include!("prompt_residual_vectors.rs");
const BATCHES: u32 = TOKENS / (4 * ROW_STEP);

impl Output {
    /// # Safety
    /// All WRITERS participate after the common publication barrier.
    /// The tile is full and residual and sum are disjoint BF16 planes.
    #[inline(always)]
    pub(crate) unsafe fn finish(&self, thread: u32) {
        let column = (thread % VECTORS) * 8;
        let mut row = thread / VECTORS;
        for _ in 0..BATCHES {
            // SAFETY: BATCHES counts complete groups of four ROW_STEP rows.
            unsafe {
                let a = self.residual_vector(row, column);
                let b = self.residual_vector(row + ROW_STEP, column);
                let c = self.residual_vector(row + 2 * ROW_STEP, column);
                let d = self.residual_vector(row + 3 * ROW_STEP, column);
                self.publish(row, column, a);
                self.publish(row + ROW_STEP, column, b);
                self.publish(row + 2 * ROW_STEP, column, c);
                self.publish(row + 3 * ROW_STEP, column, d);
            }
            row += 4 * ROW_STEP;
        }
        if TOKENS == 128 {
            // SAFETY: The nine-warp producer has 20 rows left at this
            // point. Every warp owns two, and the first two own a third.
            unsafe {
                let a = self.residual_vector(row, column);
                let b = self.residual_vector(row + ROW_STEP, column);
                self.publish(row, column, a);
                self.publish(row + ROW_STEP, column, b);
                row += 2 * ROW_STEP;
                if row < TOKENS {
                    self.publish(row, column, self.residual_vector(row, column));
                }
            }
        }
    }
}
