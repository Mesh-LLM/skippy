pub mod native_mtp_views;
pub mod native_source;
mod native_views;

pub use native_views::{MODEL_ID, SOURCE_BYTES, SOURCE_SHA256};

pub const VOCABULARY_SIZE: usize = 248_320;

/// The longest prompt that the engine reads, whatever its capacity.
pub const MAX_PROMPT_TOKENS: usize = 32_767;
