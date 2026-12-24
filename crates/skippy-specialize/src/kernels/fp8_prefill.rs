//! Entries and grids of the prompt FP8 projections, whose activations are quantized to A8.
use super::entry::Entry;

/// `[rows, channels, width]` shapes whose 128 x 256 tile gives the same bits as the 64 x 128 one.
const LARGE_SHAPES: &[[usize; 3]] = &[
    [512, 1024, 5120],
    [1024, 1024, 5120],
    [2048, 1024, 5120],
    [512, 5120, 5120],
    [1024, 5120, 5120],
    [2048, 5120, 5120],
    [512, 5120, 6144],
    [1024, 5120, 6144],
    [2048, 5120, 6144],
    [512, 5120, 17408],
    [1024, 5120, 17408],
    [2048, 5120, 17408],
    [512, 6144, 5120],
    [1024, 6144, 5120],
    [2048, 6144, 5120],
    [512, 10240, 5120],
    [1024, 10240, 5120],
    [2048, 10240, 5120],
    [512, 12288, 5120],
    [1024, 12288, 5120],
    [2048, 12288, 5120],
];
const SMALL_TMA_BOXES: [u16; 2] = [64, 128];
const LARGE_TMA_BOXES: [u16; 2] = [128, 256];

/// Rows the A8 tiles accept; fewer rows use the exact entries.
const A8_ROWS: std::ops::RangeInclusive<usize> = 9..=2048;
/// Rows above which the fused SwiGLU takes a 128-row tile.
const SWIGLU_BULK_ABOVE: usize = 192;

/// Tiles of the segmented GDN projection that earlier blocks take over.
pub(super) const WAVE_SHARED_TILES: usize = 16;
pub(super) const WAVE_BLOCKS: usize = 1024 - WAVE_SHARED_TILES;
pub(super) const SEGMENTED_ATTENTION_BLOCKS: usize = 896;

impl Entry {
    /// Heights of the activation box and each of the two weight boxes.
    pub(super) const fn fp8_swiglu_boxes(self) -> Option<[u16; 2]> {
        match self {
            Self::Fp8SwigluBulk => Some([128, 32]),
            Self::Fp8SwigluProducer => Some([128, 128]),
            _ => None,
        }
    }

    /// Whether the weight tensor map is the one kept beside the resident weights.
    pub(super) const fn fp8_weight_in_arena(self) -> bool {
        matches!(self, Self::Fp8TmaProducer)
    }

    /// Activation-row and weight-channel heights of the K128 tensor-map boxes.
    pub(super) const fn fp8_tma_boxes(self) -> Option<[u16; 2]> {
        match self {
            Self::Fp8Tma => Some(SMALL_TMA_BOXES),
            Self::Fp8TmaProducer => Some(LARGE_TMA_BOXES),
            _ => None,
        }
    }
}

fn tma_grid([rows, channels, _]: [usize; 3], [tokens, columns]: [u16; 2]) -> [usize; 2] {
    let blocks = channels / usize::from(columns) * rows.div_ceil(usize::from(tokens));
    [blocks, 1]
}

/// Whether the A8 tile is admitted, by the total channels of the projections sharing an input.
const fn a8_admits([rows, channels, width]: [usize; 3]) -> bool {
    if rows < *A8_ROWS.start() || rows > *A8_ROWS.end() {
        return false;
    }
    match (channels, width) {
        (12288 | 1024, 5120) => rows >= 12,
        (10240 | 6144, 5120) => rows >= 11,
        (17408, 5120) => true,
        (5120, 17408 | 6144) => rows >= 25,
        _ => false,
    }
}

/// Entry and grid of one projection of `[rows, channels, width]`; `aligned` is whether
/// codes, weights and output are 16-byte aligned.
pub(super) fn projection(shape: [usize; 3], aligned: bool) -> (Entry, [usize; 2]) {
    let [rows, channels, _] = shape;
    if aligned && a8_admits(shape) {
        return if LARGE_SHAPES.contains(&shape) {
            (Entry::Fp8TmaProducer, tma_grid(shape, LARGE_TMA_BOXES))
        } else {
            (Entry::Fp8Tma, tma_grid(shape, SMALL_TMA_BOXES))
        };
    }
    let (entry, [columns, tokens]) = match (rows, channels) {
        (16.., _) => (Entry::Fp8Native, [64, 32]),
        (4.., 16_384..) => (Entry::Fp8ExactWide, [16, 8]),
        (4.., _) => (Entry::Fp8Exact4, [4, 4]),
        _ => (Entry::Fp8Exact, [4, 1]),
    };
    (entry, [channels.div_ceil(columns), rows.div_ceil(tokens)])
}

/// Entry and grid of the fused gate/up projections and their SwiGLU, or `None` when
/// too few rows need the separate projections.
pub(super) fn swiglu(rows: usize) -> Option<(Entry, [usize; 2])> {
    const CHANNELS: usize = super::resident::layout::INTERMEDIATE;
    if !A8_ROWS.contains(&rows) {
        return None;
    }
    Some(match rows {
        512 | 1024 | 2048 => (
            Entry::Fp8SwigluProducer,
            [CHANNELS / 128 * rows.div_ceil(128), 1],
        ),
        _ if rows > SWIGLU_BULK_ABOVE => (
            Entry::Fp8SwigluBulk,
            [CHANNELS / 128 * rows.div_ceil(128), 1],
        ),
        _ => (Entry::Fp8Swiglu, [CHANNELS / 64 * rows.div_ceil(64), 1]),
    })
}

#[cfg(test)]
mod tests;
