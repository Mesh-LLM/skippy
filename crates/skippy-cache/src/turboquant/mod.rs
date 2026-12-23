//! TurboQuant storage codec for KV pages.
//!
//! The codec packs one exported F16 or F32 KV page into the key and value
//! representation of the native runtime's Q8_0/Turbo4 cache, so an L3 entry
//! costs about the same bytes as that resident cache. It is owned by the
//! durable store's codec layer and has no native dependency.
//!
//! - [`value`]: Turbo4 value blocks and the rotation they are coded in.
//! - [`archive`]: the page archive holding every cache component.

pub mod archive;
mod value;

pub use archive::{
    ARCHIVE_MAGIC, ARCHIVE_VERSION, TurboQuantArchive, decode_page, encode_page, validate_archive,
};

/// Segment codec name stamped into L3 manifests.
pub const CODEC_NAME: &str = "turboquant-kv-archive";
pub const CODEC_VERSION: u32 = 1;
