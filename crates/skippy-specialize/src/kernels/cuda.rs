//! The CUDA owner of the resident engine.

#![allow(unsafe_code, reason = "CUDA driver API FFI boundary")]

mod driver;
mod native_draft;
mod resident;
mod resident_attention;
mod resident_gdn;
mod resident_stream;
pub use driver::DeviceInfo;
pub use resident_stream::{QwenResident, ResidentLaunch, ResidentMemory, with_qwen_resident};
