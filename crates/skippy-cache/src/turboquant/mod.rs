//! TurboQuant storage codec for KV pages.
//!
//! The codec packs one exported F16 or F32 KV page into the key and value
//! representation of the native runtime's Q8_0/Turbo4 cache, so an L3 entry
//! costs about the same bytes as that resident cache. It is owned by the
//! durable store's codec layer and has no native dependency.
//!
//! - [`archive`]: the page archive holding every cache component.
//! - [`layers`]: one layer's streams, encoded and decoded.
//! - [`parallel`]: converting layers across the available cores.
//! - [`samples`]: reading and writing the half and single floats of a page.
//! - [`value`]: Turbo4 value blocks and the rotation they are coded in.

pub mod archive;
mod layers;
mod parallel;
mod samples;
mod value;

pub use archive::{
    ARCHIVE_MAGIC, ARCHIVE_VERSION, TurboQuantArchive, decode_page, decode_page_tokens,
    encode_page, validate_archive, validate_archive_layout,
};

/// Segment codec name stamped into L3 manifests.
pub const CODEC_NAME: &str = "turboquant-kv-archive";
pub const CODEC_VERSION: u32 = 1;
