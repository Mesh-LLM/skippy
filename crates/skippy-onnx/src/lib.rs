//! ONNX graph execution and native task adapters for Skippy.

#![allow(unsafe_code, reason = "ONNX Runtime and Core ML FFI boundary")]
#![cfg_attr(
    test,
    allow(clippy::disallowed_methods, reason = "tests inspect/restore env")
)]

pub mod adapters;
pub mod ane_scheduler;
pub mod backend;
pub mod execution;
mod inference_pool;
#[cfg(feature = "live-transcription")]
mod live_transcription;
pub mod model;
pub mod ocr;
pub mod pdf;
pub mod registry;
mod representation;
mod requests;
mod residency;
pub mod server;
