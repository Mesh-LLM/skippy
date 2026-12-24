//! FP8 projections of one BF16 input that a single launch computes together.
use super::{
    entry::Entry,
    launch::{Launch, Operand, check_operands},
    resident::{draft::DRAFT_ROWS, layout::*, projections},
};
use anyhow::{Result, ensure};

/// The planes one launch projects together, and how many rows it takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Group {
    StepMlp,
    StepAttention,
    FiveGdn,
    FiveAttention,
}

impl Group {
    const fn entry(self) -> Entry {
        match self {
            Self::StepMlp => Entry::Fp8DecodeGateUp,
            Self::StepAttention => Entry::Fp8DecodeAttention,
            Self::FiveGdn => Entry::Fp8FiveGdn,
            Self::FiveAttention => Entry::Fp8FiveAttention,
        }
    }

    pub(super) const fn rows(self) -> usize {
        match self {
            Self::StepMlp | Self::StepAttention => 1,
            Self::FiveGdn | Self::FiveAttention => DRAFT_ROWS,
        }
    }

    /// The projections in the entry's parameter order.
    pub(super) const fn projections(self) -> &'static [projections::Fp8Projection] {
        const Z_THEN_QKV: [projections::Fp8Projection; 2] =
            [projections::GDN[1], projections::GDN[0]];
        match self {
            Self::StepMlp => &projections::MLP,
            Self::StepAttention | Self::FiveAttention => &projections::ATTENTION,
            Self::FiveGdn => &Z_THEN_QKV,
        }
    }

    /// The launch over `input`, each projection's `[weight, scale, output]` and the
    /// FP32 plane of the widest one.
    pub(super) fn launch(self, input: u64, planes: &[[u64; 3]], raw: u64) -> Result<Launch> {
        let projections = self.projections();
        ensure!(
            planes.len() == projections.len(),
            "grouped projections need one set of planes each"
        );
        let rows = self.rows();
        let operand = |address, bytes, alignment| Operand {
            address,
            bytes,
            alignment,
        };
        let mut operands = vec![operand(input, rows * HIDDEN * 2, 16)];
        let mut ptrs = vec![input];
        let [mut total, mut widest] = [0; 2];
        for (&[weight, scale, output], projection) in planes.iter().zip(projections) {
            let channels = projection.channels;
            operands.extend([
                operand(weight, HIDDEN * channels, 8),
                operand(scale, channels * 2, 2),
                operand(output, rows * channels * 2, 2),
            ]);
            ptrs.extend([weight, scale, output]);
            total += channels;
            widest = widest.max(channels);
        }
        operands.push(operand(raw, rows * widest * 4, 4));
        ptrs.push(raw);
        check_operands(&operands)?;
        let entry = self.entry();
        // Each warp projects two channels.
        let block_channels = entry.threads() as usize / 32 * 2;
        Ok(Launch::new(
            entry,
            [total.div_ceil(block_channels), 1, 1],
            &ptrs,
            &[],
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GROUPS: [(Group, usize, usize); 4] = [
        (Group::StepMlp, 2, 2176),
        (Group::StepAttention, 3, 896),
        (Group::FiveGdn, 2, 2048),
        (Group::FiveAttention, 3, 896),
    ];

    fn planes(count: usize) -> Vec<[u64; 3]> {
        (0..count as u64)
            .map(|i| [1, 2, 3].map(|plane| (i * 3 + plane) << 32))
            .collect()
    }

    #[test]
    fn grids_cover_every_channel_and_arguments_follow_the_abi() {
        for (group, count, blocks) in GROUPS {
            let launch = group.launch(1 << 30, &planes(count), 1 << 40).unwrap();
            assert_eq!(launch.grid, [blocks, 1, 1], "{group:?}");
            assert_eq!(launch.entry.parameters(), [launch.ptrs.len(), 0, 0]);
            assert_eq!(launch.ptrs[1..4], planes(1)[0]);
        }
    }

    #[test]
    fn refuses_missing_misaligned_and_overlapping_planes() {
        for (group, count, _) in GROUPS {
            let (input, raw) = (1 << 30, 1 << 40);
            assert!(group.launch(input, &planes(count - 1), raw).is_err());
            assert!(group.launch(input + 8, &planes(count), raw).is_err());
            assert!(group.launch(input, &planes(count), raw + 2).is_err());
            assert!(group.launch(input, &planes(count), input).is_err());
            for plane in 0..3 {
                let mut bad = planes(count);
                bad[0][plane] = bad[1][plane];
                assert!(group.launch(input, &bad, raw).is_err());
                bad[0][plane] = [4, 1, 1][plane] + planes(count)[0][plane];
                assert!(group.launch(input, &bad, raw).is_err());
            }
        }
    }
}
