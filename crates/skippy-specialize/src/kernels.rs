//! The resident engine: which kernel runs each part of the model, over which memory.
//!
//! `cuda` launches the kernels. Every other module holds rules that need no device, so
//! their tests run on any host.
#[cfg(all(target_os = "linux", feature = "cuda"))]
mod cuda;
mod entry;
mod fp8_prefill;
mod gdn_prompt;
mod gdn_transition;
mod grouped_projections;
mod launch;
#[cfg(test)]
mod norm_reduction;
#[cfg(test)]
#[path = "../kernels/nvptx/nvfp4_a4_linear_add_tma_rounding.rs"]
mod nvfp4_down_rounding;
mod nvfp4_prefill;
mod prompt_attention;
mod proposals;
mod ptx;
mod resident;
mod round_graph;
mod silu_table;
mod split_attention;
mod step_projections;
mod verify_projections;

#[cfg(all(target_os = "linux", feature = "cuda"))]
pub use cuda::{DeviceInfo, QwenResident, ResidentLaunch, ResidentMemory, with_qwen_resident};
pub use resident::{
    request::{Finish, Outcome, Request, Termination},
    retirement::Cancelled,
};
