//! Kernels, model package and device admission for specialized CUDA engines.

pub mod admission;
pub mod artifact;
pub mod drafting;
#[cfg(any(test, all(target_os = "linux", feature = "cuda")))]
pub mod kernels;
pub mod packages;
#[cfg(test)]
mod reference;
pub mod trace;
