//! Launches of one decoded row's projections, which read BF16 activations.
use super::{entry::Entry, launch::Launch, resident::layout::*, verify_projections::AddWidth};
use anyhow::Result;

const _: () = assert!(HIDDEN == 5120 && INTERMEDIATE == 17_408 && VOCAB == 248_320);

/// FP8 projection to the hidden width of `[input, weight, scale, residual, output]`.
pub(super) fn project_and_add(width: AddWidth, ptrs: [u64; 5]) -> Result<Launch> {
    let entry = match width {
        AddWidth::K6144 => Entry::Fp8A16AddK6144,
        AddWidth::K17408 => Entry::Fp8A16AddK17408,
    };
    let width = width.channels();
    Launch::checked(
        (entry, HIDDEN / 16),
        ptrs,
        [
            (width * 2, 16),
            (HIDDEN * width, 8),
            (HIDDEN * 2, 2),
            (HIDDEN * 2, 2),
            (HIDDEN * 2, 2),
        ],
        &[HIDDEN as u32, u32::try_from(width)?],
    )
}

/// Vocabulary projection of `[norm, weight, scale, logits, raw]`.
pub(super) fn head(ptrs: [u64; 5]) -> Result<Launch> {
    Launch::checked(
        (Entry::Fp8A16, VOCAB.div_ceil(16)),
        ptrs,
        [
            (HIDDEN * 2, 16),
            (VOCAB * HIDDEN, 8),
            (VOCAB * 2, 2),
            (VOCAB * 2, 2),
            (VOCAB * 4, 4),
        ],
        &[VOCAB as u32, HIDDEN as u32],
    )
}

/// Fused NVFP4 gate/up projections and SwiGLU of `[input, gate, gate scales, up, up
/// scales, product]`, with the reciprocal gate and up weight divisors.
pub(super) fn nvfp4_swiglu(ptrs: [u64; 6], [gate, up]: [f32; 2]) -> Result<Launch> {
    let codes = (INTERMEDIATE * HIDDEN / 2, 8);
    let scales = (INTERMEDIATE * HIDDEN / 16, 4);
    Launch::checked(
        (Entry::Nvfp4A16SwigluLoadsFirst, INTERMEDIATE / 8),
        ptrs,
        [
            (HIDDEN * 2, 16),
            codes,
            scales,
            codes,
            scales,
            (INTERMEDIATE * 2, 2),
        ],
        &[
            INTERMEDIATE as u32,
            HIDDEN as u32,
            gate.to_bits(),
            up.to_bits(),
        ],
    )
}

/// NVFP4 down projection of `[product, weight, scales, residual, output]`, with the
/// reciprocal weight divisor.
pub(super) fn nvfp4_down(ptrs: [u64; 5], inverse: f32) -> Result<Launch> {
    Launch::checked(
        (Entry::Nvfp4DownA16, HIDDEN / 16),
        ptrs,
        [
            (INTERMEDIATE * 2, 16),
            (HIDDEN * INTERMEDIATE / 2, 8),
            (HIDDEN * INTERMEDIATE / 16, 4),
            (HIDDEN * 2, 2),
            (HIDDEN * 2, 2),
        ],
        &[HIDDEN as u32, inverse.to_bits()],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apart<const N: usize>() -> [u64; N] {
        std::array::from_fn(|i| (i as u64 + 1) << 32)
    }

    #[test]
    fn grids_cover_every_output_channel() {
        for (launch, channels, per_warp) in [
            (project_and_add(AddWidth::K6144, apart()), 5120, 2),
            (project_and_add(AddWidth::K17408, apart()), 5120, 2),
            (head(apart()), 248_320, 2),
            (nvfp4_swiglu(apart(), [1.0; 2]), 17_408, 1),
            (nvfp4_down(apart(), 1.0), 5120, 2),
        ] {
            let launch = launch.unwrap();
            let warps = launch.entry.threads() as usize / 32;
            assert_eq!(launch.grid, [channels / (warps * per_warp), 1, 1]);
            assert_eq!(
                launch.entry.parameters(),
                [launch.ptrs.len(), launch.scalars.len(), 0]
            );
        }
    }

    #[test]
    fn refuses_misaligned_and_overlapping_operands() {
        let [norm, weight, scale, logits, raw] = apart();
        head([norm, weight, scale, logits, raw]).unwrap();
        for bad in [
            [norm + 8, weight, scale, logits, raw],
            [norm, weight + 4, scale, logits, raw],
            [norm, weight, scale + 1, logits, raw],
            [norm, weight, scale, logits, raw + 2],
            [norm, weight, scale, norm + 16, raw],
            [0, weight, scale, logits, raw],
        ] {
            assert!(head(bad).is_err(), "{bad:x?}");
        }
    }
}
