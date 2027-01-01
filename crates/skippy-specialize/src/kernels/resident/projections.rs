//! The FP8 projections of the target model.
use super::{arena::Slot, layout::*};

/// One projection's weight and scale tensors, output plane and channels.
#[derive(Clone, Copy)]
pub(in crate::kernels) struct Fp8Projection {
    pub(in crate::kernels) weights: [Tensor; 2],
    pub(in crate::kernels) output: Slot,
    pub(in crate::kernels) channels: usize,
}

const fn projection(weights: [Tensor; 2], output: Slot, channels: usize) -> Fp8Projection {
    Fp8Projection {
        weights,
        output,
        channels,
    }
}

pub(in crate::kernels) const GDN: [Fp8Projection; 2] = [
    projection([Tensor::Qkv, Tensor::QkvScale], Slot::Qkv, QKV),
    projection([Tensor::Z, Tensor::ZScale], Slot::Z, INNER),
];

pub(in crate::kernels) const ATTENTION: [Fp8Projection; 3] = [
    projection(
        [Tensor::QProj, Tensor::QScale],
        Slot::QueryProjection,
        2 * QUERY_INNER,
    ),
    projection(
        [Tensor::KProj, Tensor::KScale],
        Slot::KeyProjection,
        KV_INNER,
    ),
    projection(
        [Tensor::VProj, Tensor::VScale],
        Slot::ValueProjection,
        KV_INNER,
    ),
];

/// Gate and up of an FP8 MLP layer.
pub(in crate::kernels) const MLP: [Fp8Projection; 2] = [
    projection(
        [Tensor::Fp8Gate, Tensor::Fp8GateScale],
        Slot::MlpGate,
        INTERMEDIATE,
    ),
    projection(
        [Tensor::Fp8Up, Tensor::Fp8UpScale],
        Slot::MlpUp,
        INTERMEDIATE,
    ),
];

pub(in crate::kernels) const DOWN: Fp8Projection = projection(
    [Tensor::Fp8Down, Tensor::Fp8DownScale],
    Slot::MlpDown,
    HIDDEN,
);

pub(in crate::kernels) const HEAD: Fp8Projection =
    projection([Tensor::Head, Tensor::HeadScale], Slot::Logits, VOCAB);
