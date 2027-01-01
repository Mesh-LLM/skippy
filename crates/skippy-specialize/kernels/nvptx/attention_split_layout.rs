//! Layout of the per-split partial records, shared with the host tests.
pub(crate) const RECORD: usize = 258;
pub(crate) const QUERY_HEADS: usize = 24;
#[cfg(target_arch = "nvptx64")]
pub(crate) const MAX_SLOTS: usize = 512;
pub(crate) const DECODE_TILE: usize = 32;

#[inline(always)]
#[cfg(any(test, target_arch = "nvptx64"))]
pub(crate) fn offset(query: usize, slots: usize, split: usize) -> usize {
    (query * slots + split) * RECORD
}

#[inline(always)]
#[cfg(any(test, target_arch = "nvptx64"))]
pub(crate) fn active_splits(total: usize, slots: usize, keys: usize) -> usize {
    total.div_ceil(keys).min(slots)
}

#[inline(always)]
#[cfg(any(test, target_arch = "nvptx64"))]
pub(crate) fn tiles_for_split(
    tiles: usize,
    active: usize,
    split: usize,
) -> core::ops::Range<usize> {
    tiles * split / active..tiles * (split + 1) / active
}

#[inline(always)]
#[cfg(any(test, target_arch = "nvptx64"))]
pub(crate) fn neutral(item: usize) -> f32 {
    if item == 0 { f32::NEG_INFINITY } else { 0.0 }
}
