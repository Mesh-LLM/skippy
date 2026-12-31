//! Tensor maps of the large FP8 weights, kept in the padding after NVFP4 scale divisors.
use super::{Tensor, WeightsLayout};
use crate::kernels::{
    entry::Entry,
    fp8_prefill,
    resident::{Region, arena::MAX_ROWS},
};
use anyhow::{Context, Result};

pub(crate) struct Fp8WeightMap {
    pub(crate) layer: usize,
    pub(crate) tensor: Tensor,
    pub(crate) shape: [usize; 2],
    pub(crate) region: Region,
}

impl WeightsLayout {
    pub(crate) fn fp8_large_map_slots(
        tensors: impl Iterator<Item = (Option<usize>, Tensor, Region)> + Clone,
    ) -> Result<Vec<Fp8WeightMap>> {
        use Tensor as T;
        // A scale is four bytes. The next tensor starts on a 256-byte boundary,
        // leaving room for one 128-byte, 64-byte-aligned descriptor after it.
        let mut padding =
            tensors
                .clone()
                .zip(tensors.clone().skip(1))
                .filter(|((_, tensor, _), _)| {
                    matches!(
                        tensor,
                        T::GateInput
                            | T::GateWeight
                            | T::UpInput
                            | T::UpWeight
                            | T::DownInput
                            | T::DownWeight
                    )
                });
        tensors
            .filter_map(|(layer, tensor, _)| {
                let layer = layer?;
                let (_, _, _, shape) = tensor.spec(Some(layer))?;
                let &[channels, width] = shape else {
                    return None;
                };
                tensor
                    .is_large_projection_weight([channels, width])
                    .then_some((layer, tensor, [channels, width]))
            })
            .map(|(layer, tensor, shape)| {
                let ((_, _, scalar), (_, _, next)) = padding
                    .next()
                    .context("insufficient FP8 tensor map padding")?;
                let region = Region::new(scalar.offset() + 64, 128, next.offset())?;
                region.disjoint(scalar)?;
                Ok(Fp8WeightMap {
                    layer,
                    tensor,
                    shape,
                    region,
                })
            })
            .collect()
    }
}

impl Tensor {
    /// Whether a full chunk projects this weight with the large tiles.
    fn is_large_projection_weight(self, [channels, width]: [usize; 2]) -> bool {
        matches!(
            self,
            Self::Qkv
                | Self::Z
                | Self::GdnOut
                | Self::QProj
                | Self::KProj
                | Self::VProj
                | Self::Out
                | Self::Fp8Down
        ) && fp8_prefill::projection([MAX_ROWS, channels, width], true).0 == Entry::Fp8TmaProducer
    }
}
