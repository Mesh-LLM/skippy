//! Scalar CPU arithmetic that the host tests compare kernel schedules and layouts with.

pub(crate) mod causal;
pub(crate) mod embedding_norm;
pub(crate) mod gate;
pub(crate) mod nvfp4_linear;
pub(crate) mod nvfp4_quantize;
pub(crate) mod prepare;
pub(crate) mod projections;
mod residual_add;
pub(crate) mod residual_norm;
