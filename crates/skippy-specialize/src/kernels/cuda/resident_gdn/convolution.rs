//! The causal four-row convolution of a recurrent layer's projected rows.
use super::{
    super::driver::Buffer,
    record::GdnRecord,
    resident::{launch::Enqueue, scratch::Slot as S},
};
use crate::kernels::{
    entry::Entry,
    gdn_prompt::{CONV_ROWS, conv_blocks},
    resident::{Region, layout::*},
};
use anyhow::{Result, ensure};

const _: () = assert!(HIDDEN == 5120 && QKV == 10_240 && INNER == 6144);

impl Enqueue<'_, '_, '_> {
    /// One row's QKV and Z projections and its convolution, which also shifts the history.
    pub(super) fn fused_convolution(&self, entry: Entry, history: u64) -> Result<()> {
        let ptrs = [
            self.p(S::Norm)?,
            self.w(Tensor::Qkv)?,
            self.w(Tensor::QkvScale)?,
            self.w(Tensor::Conv)?,
            history,
            self.p(S::Conv)?,
            self.w(Tensor::Z)?,
            self.w(Tensor::ZScale)?,
            self.p(S::Z)?,
        ];
        ensure!(
            ptrs[0].is_multiple_of(16)
                && [ptrs[1], ptrs[6]].iter().all(|p| p.is_multiple_of(8))
                && ptrs.iter().all(|p| p.is_multiple_of(2)),
            "unaligned GDN convolution operands"
        );
        // Each warp writes two channels.
        let block_channels = entry.threads() as usize / 32 * 2;
        self.run(
            entry,
            (QKV + INNER).div_ceil(block_channels),
            &ptrs,
            &[QKV as u32, HIDDEN as u32, INNER as u32],
        )
    }

    /// Convolve projected prompt rows and copy the last three into the state's history.
    pub(super) fn prompt_convolution(&self, state: &Buffer<'_>, history: Region) -> Result<()> {
        let mut ptrs = vec![
            self.p(S::Qkv)?,
            self.w(Tensor::Conv)?,
            state.address(history)?,
            self.p(S::NextHistory)?,
            self.p(S::Conv)?,
        ];
        let (entry, blocks) = if CONV_ROWS.contains(&self.rows) {
            ptrs.push(self.program.silu_table());
            (Entry::ConvTemporal, conv_blocks(self.rows))
        } else {
            ptrs.extend([self.p(S::ConvRaw)?, self.p(S::ConvSilu)?]);
            (Entry::Conv, (self.rows * QKV).div_ceil(256))
        };
        self.run(entry, blocks, &ptrs, &[self.rows as u32, QKV as u32])?;
        let next = self.scratch.region(S::NextHistory)?;
        history.require_written(next.bytes())?;
        // SAFETY: the caller drains the stream before releasing either allocation.
        unsafe {
            self.stream.copy(
                self.scratch_at(S::NextHistory)?,
                (state, history.offset()),
                next.bytes(),
            )
        }
    }

    /// Convolve recorded rows in place of the history, whose earlier rows and the
    /// rounded projections go to the record.
    pub(super) fn recorded_convolution(&self, record: &GdnRecord<'_>, history: u64) -> Result<()> {
        let [pre_history, qkv] = record.convolution_outputs(self.layer)?;
        let ptrs = [
            self.p(S::ConvRaw)?,
            self.w(Tensor::Conv)?,
            history,
            pre_history,
            qkv,
            self.p(S::Conv)?,
            // No FP32 or unrounded SiLU planes.
            0,
            0,
        ];
        ensure!(
            ptrs[0].is_multiple_of(4) && ptrs[1..6].iter().all(|p| p.is_multiple_of(2)),
            "unaligned recorded GDN convolution planes"
        );
        self.run(
            Entry::GdnCanonicalConv,
            QKV.div_ceil(64),
            &ptrs,
            &[u32::try_from(self.rows)?, QKV as u32],
        )
    }
}
