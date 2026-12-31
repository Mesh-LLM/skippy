//! The draft's tensors on the device, and the views that its launches read.
use super::{Buffer, Context, PROPOSAL_ROWS, Region};
use crate::{
    kernels::resident::layout::{HIDDEN, Layout},
    packages::qwen3_8_27b::{
        native_mtp_views::{Bf16NormView, Q4MatrixView, Q8MatrixView},
        native_source::NativeModelSource,
    },
};
use anyhow::{Context as _, Result, ensure};
use std::{collections::BTreeMap, io::Write};

/// Addresses of a Q8 matrix's codes and of its two FP16 scales per 64 columns.
#[derive(Clone, Copy)]
pub(super) struct Q8 {
    pub(super) codes: u64,
    pub(super) scales: u64,
}

impl Q8 {
    /// The rows from `first` on of a matrix with `k` columns.
    pub(super) fn rows_from(self, first: usize, k: usize) -> Result<Self> {
        Ok(Self {
            codes: self.codes + u64::try_from(first * k)?,
            scales: self.scales + u64::try_from(first * (k / 32) * 2)?,
        })
    }
}

/// Address of a Q4 matrix's codes, and the offset of its scales from them.
#[derive(Clone, Copy)]
pub(super) struct Q4 {
    pub(super) codes: u64,
    pub(super) scale_offset: u32,
}

/// The stored tensors that hold the draft, in one allocation.
pub(super) struct Parents<'ctx> {
    arena: Buffer<'ctx>,
    regions: BTreeMap<String, Region>,
}

impl<'ctx> Parents<'ctx> {
    pub(super) fn upload(context: &'ctx Context, source: &mut NativeModelSource) -> Result<Self> {
        let mut layout = Layout::default();
        let regions: BTreeMap<_, _> = source
            .native_mtp_parents()
            .map(|(id, bytes)| Ok((id.to_owned(), layout.place(usize::try_from(bytes)?)?)))
            .collect::<Result<_>>()?;
        let arena = Buffer::new(context, layout.bytes())?;
        for (id, &region) in &regions {
            let mut sink = Sink {
                arena: &arena,
                region,
                written: 0,
            };
            let copied = source.copy_native_mtp_parent(id, &mut sink)?;
            ensure!(
                copied == u64::try_from(region.bytes())?,
                "short copy of draft tensor {id}"
            );
            region.require_written(sink.written)?;
        }
        Ok(Self { arena, regions })
    }

    pub(super) fn bytes(&self) -> usize {
        self.arena.bytes()
    }

    pub(super) const fn arena(&self) -> &Buffer<'ctx> {
        &self.arena
    }

    pub(super) fn region(&self, id: &str) -> Result<Region> {
        self.regions
            .get(id)
            .copied()
            .with_context(|| format!("draft tensor {id} was not uploaded"))
    }

    /// A Q8 matrix that is the whole of its stored tensor.
    pub(super) fn q8(&self, view: &Q8MatrixView, rows: usize) -> Result<Q8> {
        let region = self.region(&view.object_id)?;
        let k = view.shape[1];
        let codes = rows * k;
        let scales = rows * (k / 32) * 2;
        let offset = codes.next_multiple_of(256);
        ensure!(
            view.padded_k == k
                && view.group_size == 32
                && view.codes.offset == 0
                && view.codes.bytes == u64::try_from(codes)?
                && view.scale_bits.offset == u64::try_from(offset)?
                && view.scale_bits.bytes == u64::try_from(scales)?
                && region.bytes() == offset + scales,
            "the Q8 view does not cover all of {}",
            view.object_id
        );
        let codes = self.arena.address(region)?;
        Ok(Q8 {
            codes,
            scales: codes + view.scale_bits.offset,
        })
    }

    /// The Q4 proposal head, which is the whole of its stored tensor.
    pub(super) fn q4(&self, view: &Q4MatrixView) -> Result<Q4> {
        let region = self.region(&view.object_id)?;
        let codes = PROPOSAL_ROWS * HIDDEN / 2;
        let scales = PROPOSAL_ROWS * (HIDDEN / 64) * 2;
        let offset = codes.next_multiple_of(256);
        ensure!(
            view.shape == [PROPOSAL_ROWS, HIDDEN]
                && view.padded_k == HIDDEN
                && view.group_size == 64
                && view.source_rows.iter().copied().eq(0..PROPOSAL_ROWS)
                && view.codes.offset == 0
                && view.codes.bytes == u64::try_from(codes)?
                && view.scale_bits.offset == u64::try_from(offset)?
                && view.scale_bits.bytes == u64::try_from(scales)?
                && region.bytes() == offset + scales,
            "the Q4 view does not cover all of the proposal head"
        );
        Ok(Q4 {
            codes: self.arena.address(region)?,
            scale_offset: u32::try_from(offset)?,
        })
    }

    pub(super) fn norm(&self, view: &Bf16NormView) -> Result<u64> {
        let region = self.region(&view.object_id)?;
        ensure!(
            view.bytes == u64::try_from(region.bytes())? && region.bytes() == view.elements * 2,
            "the norm view does not cover all of {}",
            view.object_id
        );
        self.arena.address(region)
    }
}

struct Sink<'a, 'ctx> {
    arena: &'a Buffer<'ctx>,
    region: Region,
    written: usize,
}

impl Write for Sink<'_, '_> {
    fn write(&mut self, source: &[u8]) -> std::io::Result<usize> {
        Region::new(self.written, source.len(), self.region.bytes())
            .and_then(|_| {
                self.arena
                    .upload_at(self.region.offset() + self.written, source)
            })
            .map_err(|e| std::io::Error::other(format!("{e:#}")))?;
        self.written += source.len();
        Ok(source.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
