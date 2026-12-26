//! SiLU of every BF16 value: a plane of FP32 results, then one of BF16 results.

#[cfg(test)]
#[path = "../../kernels/nvptx/silu.rs"]
mod silu;

#[cfg(test)]
mod tests;

pub(super) const WORDS: usize = 1 << 16;
#[cfg(all(target_os = "linux", feature = "cuda"))]
pub(super) const TABLE_GRID: [u32; 3] = [256, 1, 1];
pub(super) const T16_OFFSET: usize = WORDS * size_of::<u32>();
pub(super) const TABLE_BYTES: usize = T16_OFFSET + WORDS * size_of::<u16>();
