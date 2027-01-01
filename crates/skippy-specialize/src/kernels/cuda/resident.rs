//! The target model's weights and scratch planes, and the launches its layers share.
mod fp8_prefill;
mod fp8_rows;
pub(super) mod head;
pub(super) mod launch;
mod mlp;
mod norms;
mod nvfp4_prefill;
pub(super) mod scratch;
pub(super) mod weights;
