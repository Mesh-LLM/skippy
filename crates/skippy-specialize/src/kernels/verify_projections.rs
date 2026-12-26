//! Launches of the recorded verify rows' projections, which read BF16 activations.
//!
//! Every launch covers all of its rows, so they share each weight load. Five rows,
//! the usual verify, have their own entries.
use super::{
    entry::Entry,
    launch::Launch,
    resident::{draft::DRAFT_ROWS, layout::*},
    silu_table::TABLE_BYTES,
};
use anyhow::{Result, ensure};

/// Input width of an FP8 projection that adds the residual to its output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AddWidth {
    K6144,
    K17408,
}

impl AddWidth {
    pub(super) const fn channels(self) -> usize {
        match self {
            Self::K6144 => INNER,
            Self::K17408 => INTERMEDIATE,
        }
    }
}

const _: () = assert!(
    DRAFT_ROWS == 5
        && HIDDEN == 5120
        && INNER == 6144
        && INNER == QUERY_INNER
        && INTERMEDIATE == 17_408
);

fn check_rows(rows: usize) -> Result<u32> {
    ensure!(
        (2..=DRAFT_ROWS).contains(&rows),
        "recorded projections take 2..={DRAFT_ROWS} rows"
    );
    Ok(u32::try_from(rows)?)
}

/// K5120 FP8 projection of `[input, weight, scale, output, raw]`.
pub(super) fn project(rows: usize, channels: usize, ptrs: [u64; 5]) -> Result<Launch> {
    let row_count = check_rows(rows)?;
    Launch::checked(
        (Entry::Fp8RowsA16, channels.div_ceil(16)),
        ptrs,
        [
            (rows * HIDDEN * 2, 16),
            (channels * HIDDEN, 8),
            (channels * 2, 2),
            (rows * channels * 2, 2),
            (rows * channels * 4, 4),
        ],
        &[u32::try_from(channels)?, HIDDEN as u32, row_count],
    )
}

/// FP8 projection to the hidden width of `[input, weight, scale, residual, output]`.
pub(super) fn project_and_add(rows: usize, width: AddWidth, ptrs: [u64; 5]) -> Result<Launch> {
    let row_count = check_rows(rows)?;
    let entry = match (width, rows) {
        (AddWidth::K6144, DRAFT_ROWS) => Entry::Fp8FiveAddK6144,
        (AddWidth::K6144, _) => Entry::Fp8RowsAddK6144,
        (AddWidth::K17408, DRAFT_ROWS) => Entry::Fp8FiveAddK17408,
        (AddWidth::K17408, _) => Entry::Fp8RowsAddK17408,
    };
    let width = width.channels();
    Launch::checked(
        (entry, HIDDEN / 16),
        ptrs,
        [
            (rows * width * 2, 16),
            (HIDDEN * width, 8),
            (HIDDEN * 2, 2),
            (rows * HIDDEN * 2, 2),
            (rows * HIDDEN * 2, 2),
        ],
        &[HIDDEN as u32, u32::try_from(width)?, row_count],
    )
}

/// Fused FP8 gate/up projections and SwiGLU of five rows: `[input, gate, gate scale, up,
/// up scale, SiLU table, gate out, up out, raw, SiLU, raw SiLU, product]`.
pub(super) fn fp8_swiglu(ptrs: [u64; 12]) -> Result<Launch> {
    let codes = (INTERMEDIATE * HIDDEN, 8);
    let scale = (INTERMEDIATE * 2, 2);
    let rounded = (DRAFT_ROWS * INTERMEDIATE * 2, 2);
    let raw = (DRAFT_ROWS * INTERMEDIATE * 4, 4);
    Launch::checked(
        (Entry::Fp8FiveMlp, INTERMEDIATE / 8),
        ptrs,
        [
            (DRAFT_ROWS * HIDDEN * 2, 16),
            codes,
            scale,
            codes,
            scale,
            (TABLE_BYTES, 4),
            rounded,
            rounded,
            raw,
            rounded,
            raw,
            rounded,
        ],
        &[DRAFT_ROWS as u32],
    )
}

/// Fused NVFP4 gate/up projections and SwiGLU of `[input, gate, gate scales, up, up
/// scales, product]`, with the reciprocal gate and up weight divisors.
pub(super) fn nvfp4_swiglu(rows: usize, ptrs: [u64; 6], [gate, up]: [f32; 2]) -> Result<Launch> {
    let row_count = check_rows(rows)?;
    let codes = (INTERMEDIATE * HIDDEN / 2, 8);
    let scales = (INTERMEDIATE * HIDDEN / 16, 4);
    let target = if rows == DRAFT_ROWS {
        (Entry::Nvfp4FiveGateUp, INTERMEDIATE / 4)
    } else {
        (Entry::Nvfp4RowsGateUp, INTERMEDIATE / 8)
    };
    Launch::checked(
        target,
        ptrs,
        [
            (rows * HIDDEN * 2, 16),
            codes,
            scales,
            codes,
            scales,
            (rows * INTERMEDIATE * 2, 2),
        ],
        &[INTERMEDIATE as u32, row_count, gate.to_bits(), up.to_bits()],
    )
}

/// NVFP4 down projection of `[product, weight, scales, residual, output]`, with the
/// reciprocal weight divisor.
pub(super) fn nvfp4_down(rows: usize, ptrs: [u64; 5], inverse: f32) -> Result<Launch> {
    let row_count = check_rows(rows)?;
    let entry = if rows == DRAFT_ROWS {
        Entry::Nvfp4FiveDown
    } else {
        Entry::Nvfp4RowsDown
    };
    Launch::checked(
        (entry, HIDDEN / 16),
        ptrs,
        [
            (rows * INTERMEDIATE * 2, 16),
            (HIDDEN * INTERMEDIATE / 2, 8),
            (HIDDEN * INTERMEDIATE / 16, 4),
            (rows * HIDDEN * 2, 2),
            (rows * HIDDEN * 2, 2),
        ],
        &[HIDDEN as u32, row_count, inverse.to_bits()],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Addresses too far apart to overlap.
    fn apart<const N: usize>() -> [u64; N] {
        std::array::from_fn(|i| (i as u64 + 1) << 32)
    }

    /// Every operand must be present, aligned to `alignments` and disjoint from the others.
    fn refuses_bad_operands<const N: usize>(
        build: impl Fn([u64; N]) -> Result<Launch>,
        alignments: [u64; N],
    ) {
        build(apart()).unwrap();
        for (index, alignment) in alignments.into_iter().enumerate() {
            let good: [u64; N] = apart();
            for bad in [
                0,
                good[index] + alignment / 2,
                good[(index + 1) % N],
                u64::MAX - 15,
            ] {
                let mut ptrs = good;
                ptrs[index] = bad;
                assert!(build(ptrs).is_err(), "operand {index} at {bad:#x}");
            }
        }
    }

    #[test]
    fn projections_cover_all_rows_with_one_launch() {
        for rows in 2..=5 {
            let count = u32::try_from(rows).unwrap();
            for (channels, blocks) in [(12_288, 768), (1024, 64), (17_408, 1088), (10_240, 640)] {
                let launch = project(rows, channels, apart()).unwrap();
                assert_eq!(launch.entry, Entry::Fp8RowsA16);
                assert_eq!(launch.grid, [blocks, 1, 1]);
                assert_eq!(launch.scalars, [channels as u32, 5120, count]);
            }
            for (width, channels) in [(AddWidth::K6144, 6144), (AddWidth::K17408, 17_408)] {
                let launch = project_and_add(rows, width, apart()).unwrap();
                assert_eq!(launch.grid, [320, 1, 1]);
                assert_eq!(launch.scalars, [5120, channels, count]);
            }
            let down = nvfp4_down(rows, apart(), 0.5).unwrap();
            assert_eq!(down.grid, [320, 1, 1]);
            assert_eq!(down.scalars, [5120, count, 0.5_f32.to_bits()]);
        }
    }

    #[test]
    fn five_rows_take_their_own_entries() {
        for rows in 2..=5 {
            let five = rows == 5;
            let entries = [
                project_and_add(rows, AddWidth::K6144, apart()),
                project_and_add(rows, AddWidth::K17408, apart()),
                nvfp4_swiglu(rows, apart(), [1.0, 2.0]),
                nvfp4_down(rows, apart(), 1.0),
            ]
            .map(|launch| launch.unwrap().entry);
            assert_eq!(
                entries,
                if five {
                    [
                        Entry::Fp8FiveAddK6144,
                        Entry::Fp8FiveAddK17408,
                        Entry::Nvfp4FiveGateUp,
                        Entry::Nvfp4FiveDown,
                    ]
                } else {
                    [
                        Entry::Fp8RowsAddK6144,
                        Entry::Fp8RowsAddK17408,
                        Entry::Nvfp4RowsGateUp,
                        Entry::Nvfp4RowsDown,
                    ]
                }
            );
            // Each warp projects one channel.
            let gate = nvfp4_swiglu(rows, apart(), [1.0, 2.0]).unwrap();
            let warps = usize::try_from(gate.entry.threads() / 32).unwrap();
            assert_eq!(gate.grid[0] * warps, 17_408);
        }
        assert_eq!(fp8_swiglu(apart()).unwrap().grid, [2176, 1, 1]);
    }

    #[test]
    fn refuses_other_row_counts() {
        for rows in [0, 1, 6, 2048] {
            assert!(project(rows, 1024, apart()).is_err());
            assert!(project_and_add(rows, AddWidth::K6144, apart()).is_err());
            assert!(nvfp4_swiglu(rows, apart(), [1.0; 2]).is_err());
            assert!(nvfp4_down(rows, apart(), 1.0).is_err());
        }
    }

    #[test]
    fn refuses_absent_misaligned_and_overlapping_operands() {
        refuses_bad_operands(|p| project(5, 12_288, p), [16, 8, 2, 2, 4]);
        refuses_bad_operands(|p| project_and_add(5, AddWidth::K6144, p), [16, 8, 2, 2, 2]);
        refuses_bad_operands(|p| nvfp4_swiglu(5, p, [1.0; 2]), [16, 8, 4, 8, 4, 2]);
        refuses_bad_operands(|p| nvfp4_down(5, p, 1.0), [16, 8, 4, 2, 2]);
        refuses_bad_operands(fp8_swiglu, [16, 8, 2, 8, 2, 4, 2, 2, 4, 2, 4, 2]);
    }
}
