//! The device memory that an engine needs, checked before it compiles or uploads anything.
use super::{
    arena::{ArenaPlan, MAX_ROWS, SELECTION_BYTES},
    draft::{self, DRAFT_ROWS, DraftPlan},
    layout::{ATTN_WIDTH, HIDDEN, Layout, QUERY_HEADS, VOCAB},
    state::{ModelStateLayout, kv_regions},
};
use crate::kernels::silu_table;
use anyhow::{Context, Result};
use std::num::NonZeroUsize;

/// Left free for the driver's own allocations and the compiled module.
const RESERVE_BYTES: usize = 1 << 30;

/// Slots of the draft's grouped attention reader, and the bytes of its partial results.
pub(in crate::kernels) fn grouped_workspace(capacity: NonZeroUsize) -> (usize, usize) {
    let slots = capacity.get().div_ceil(64).min(85);
    (
        slots,
        DRAFT_ROWS * QUERY_HEADS * slots * (2 + ATTN_WIDTH) * size_of::<f32>(),
    )
}

/// Bytes of a verify's selections, its logits, and the hidden rows of every position.
pub(in crate::kernels) fn output_buffers(capacity: NonZeroUsize) -> [usize; 3] {
    [
        DRAFT_ROWS * SELECTION_BYTES,
        DRAFT_ROWS * VOCAB * 2,
        capacity.get() * HIDDEN * 2,
    ]
}

/// Bytes that drafting adds: the draft's `parents` tensors and planes, the verify's record
/// and the output buffers.
pub(in crate::kernels) fn mtp_bytes(
    parents: impl Iterator<Item = u64>,
    record_bytes: usize,
    capacity: NonZeroUsize,
) -> Result<usize> {
    let mut arena = Layout::default();
    for bytes in parents {
        arena.place(usize::try_from(bytes)?)?;
    }
    [
        arena.bytes(),
        DraftPlan::new()?.bytes,
        DraftPlan::wide(MAX_ROWS)?.bytes,
        grouped_workspace(capacity).1,
        draft::mlp::PACKED_BYTES,
        record_bytes,
    ]
    .into_iter()
    .chain(output_buffers(capacity))
    .try_fold(0usize, usize::checked_add)
    .context("NInfer MTP memory floor overflow")
}

/// Free bytes that an engine with one request of `capacity` rows needs. `mtp` holds the
/// bytes of [`mtp_bytes`] when it drafts.
pub(in crate::kernels) fn floor(
    weights: usize,
    capacity: NonZeroUsize,
    scratch: &ArenaPlan,
    rope: usize,
    mtp: Option<usize>,
) -> Result<u64> {
    let mut draft_kv = Layout::default();
    if mtp.is_some() {
        kv_regions(&mut draft_kv, capacity)?;
    }
    let bytes = [
        weights,
        ModelStateLayout::new(capacity)?.bytes,
        scratch.bytes,
        rope,
        mtp.unwrap_or(0),
        draft_kv.bytes(),
        silu_table::TABLE_BYTES,
        RESERVE_BYTES,
    ]
    .into_iter()
    .try_fold(0usize, usize::checked_add)
    .context("NInfer CUDA memory floor overflow")?;
    Ok(u64::try_from(bytes)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CAPACITY: NonZeroUsize = NonZeroUsize::new(8192).unwrap();

    #[test]
    fn drafting_counts_every_buffer_it_allocates() {
        let bytes = mtp_bytes([17, 8].into_iter(), 222, CAPACITY).unwrap();
        let planes = DraftPlan::new().unwrap().bytes + DraftPlan::wide(2048).unwrap().bytes;
        let grouped = 5 * 24 * 85 * 258 * 4;
        let outputs = 5 * 16 + 5 * VOCAB * 2 + 8192 * HIDDEN * 2;
        assert_eq!(
            bytes,
            256 + 8 + planes + grouped + 142_049_280 + 222 + outputs
        );
    }

    #[test]
    fn the_floor_counts_the_draft_history_only_when_drafting() {
        let plan = ArenaPlan::ordinary(2048, CAPACITY).unwrap();
        let recorded = ArenaPlan::recorded(2048, CAPACITY).unwrap();
        let fixed = 1000 + ModelStateLayout::new(CAPACITY).unwrap().bytes + 64 + 393_216;
        let at = |plan: &ArenaPlan, mtp| floor(1000, CAPACITY, plan, 64, mtp).unwrap() as usize;
        assert_eq!(at(&plan, None), fixed + plan.bytes + (1 << 30));
        let history = 2 * 8192 * 1024 * 2;
        assert_eq!(
            at(&recorded, Some(7)),
            fixed + recorded.bytes + 7 + history + (1 << 30)
        );
        assert!(floor(usize::MAX, CAPACITY, &plan, 64, None).is_err());
    }

    #[test]
    fn grouped_partials_grow_with_the_history_up_to_85_slots() {
        for (capacity, slots) in [(1, 1), (64, 1), (65, 2), (5440, 85), (40_960, 85)] {
            let (found, bytes) = grouped_workspace(NonZeroUsize::new(capacity).unwrap());
            assert_eq!((found, bytes), (slots, 5 * 24 * slots * 258 * 4));
        }
    }
}
