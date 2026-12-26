//! The draft's Q8 projections.
use super::weights::Q8;
use crate::kernels::{
    cuda::resident::launch::Enqueue,
    entry::Entry,
    resident::{draft::Q8Launch, layout::HIDDEN},
};
use anyhow::{Result, ensure};

/// A Q8 matrix and the entries that multiply rows by it.
#[derive(Clone, Copy)]
pub(super) struct Projection {
    pub(super) row: Entry,
    pub(super) windows: Entry,
    pub(super) weights: Q8,
    /// Values in an input row and in an output row.
    pub(super) widths: [usize; 2],
}

impl Projection {
    /// Project `e.rows` BF16 rows at `input` into `output`.
    pub(super) fn enqueue(
        self,
        e: &Enqueue<'_, '_, '_>,
        launch: Q8Launch,
        [input, output]: [u64; 2],
    ) -> Result<()> {
        let [k, n] = self.widths;
        let rows = u32::try_from(e.rows)?;
        let blocks = n / 16;
        let args = |input, output| [self.weights.codes, self.weights.scales, input, output];
        match launch {
            Q8Launch::Rows => (0..e.rows).try_for_each(|row| {
                let input = input + u64::try_from(row * k * 2)?;
                let output = output + u64::try_from(row * n * 2)?;
                e.run_grid(self.row, [blocks, 1], &args(input, output), &[1])
            }),
            Q8Launch::Windows => e.run_grid(
                self.windows,
                [blocks, e.rows.div_ceil(5)],
                &args(input, output),
                &[rows],
            ),
            Q8Launch::Mma => {
                ensure!(
                    self.windows == Entry::Q8FcC8,
                    "only the input projection has a whole-chunk entry"
                );
                e.run_grid(
                    Entry::Q8FcMma,
                    [HIDDEN / 64, e.rows.div_ceil(128)],
                    &args(input, output),
                    &[rows],
                )
            }
        }
    }
}
