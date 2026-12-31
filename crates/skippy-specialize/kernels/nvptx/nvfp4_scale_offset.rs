/// Byte offset of NInfer's native M128x4 swizzled weight scale for `(row, group)`.
///
/// `row` is relative to the projection's 128-row-aligned scale base, `group` is the
/// K16 group index, and `k` is the matrix width (a multiple of 64). Each 512-byte
/// tile covers 128 rows by four groups; four consecutive groups (`group % 4 == 0`)
/// of one row are four contiguous, four-byte-aligned bytes.
#[inline(always)]
pub(crate) const fn swizzled_scale_offset(row: usize, group: usize, k: usize) -> usize {
    ((row / 128) * (k / 64) + group / 4) * 512
        + (row % 32) * 16
        + ((row % 128) / 32) * 4
        + group % 4
}
