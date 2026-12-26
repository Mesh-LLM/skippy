//! Entries of the prompt NVFP4 MLP, whose activations are quantized to packed A4.
use super::entry::Entry;

/// Token and channel extents of one gate/up block.
pub(super) const fn gate_up_tile(entry: Entry) -> [usize; 2] {
    match entry {
        Entry::Nvfp4GateUpProductTable => [128, 128],
        _ => [256, 64],
    }
}

/// The fused gate/up entry, or `None` when the row count needs the separate projections.
///
/// `factor` scales both projections and `down_gain` quantizes the product for the down
/// projection. `Nvfp4GateUpProductTable` quantizes the product itself, so both must keep
/// it finite: K5120 * (6 * 448)^2 is below 2^36, a factor of at most 2^8 bounds each
/// projection by 2^44, and the gain is at most 2^32.
pub(super) fn gate_up(rows: usize, factor: f32, down_gain: f32) -> Option<Entry> {
    if !(256..=2048).contains(&rows) {
        return None;
    }
    let full = matches!(rows, 1024 | 2048);
    Some(
        if full && factor > 0.0 && factor <= 256.0 && admits_product_gain(down_gain) {
            Entry::Nvfp4GateUpProductTable
        } else {
            Entry::Nvfp4GateUpLut
        },
    )
}

/// Decoded E4M3 scale divided by this gain lies in [2^-41, 2^41].
fn admits_product_gain(gain: f32) -> bool {
    (f32::from_bits(95 << 23)..=f32::from_bits(159 << 23)).contains(&gain)
}

/// The entry that projects down and adds the residual, or `None` when the row count
/// needs the separate projection and addition.
pub(super) fn down(rows: usize) -> Option<Entry> {
    match rows {
        1024 | 2048 => Some(Entry::Nvfp4DownPacked),
        1025..2048 => Some(Entry::Nvfp4DownTma),
        _ => None,
    }
}

#[cfg(test)]
mod tests;
