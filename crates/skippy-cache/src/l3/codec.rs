//! Segment and payload codec identity for L3 manifests.
//!
//! Every segment names the codec that stored it, what decoding it promises
//! (exact or a calibrated approximation), and for lossy codecs the
//! calibration it decodes against. The store refuses a manifest whose
//! identities it cannot decode before reading any segment.

use serde::{Deserialize, Serialize};

/// Identity of the payload envelope: raw, uncompressed exact state. Its bytes
/// are the segments verbatim, including segments whose representation is the
/// runtime's native KV page layout.
pub const CODEC_RAW: &str = "raw";
/// Version of the raw codec's on-disk representation. Bumped only if the raw
/// byte layout itself changes; an unknown version is rejected, never migrated.
pub const CODEC_RAW_VERSION: u32 = 1;

/// Exact KV bytes exported by the active native runtime and restored directly
/// into that runtime without a storage transcode.
pub const CODEC_NATIVE_KV_PAGE: &str = "native-kv-page";
/// Version of the native KV segment contract. The concrete runtime ABI,
/// tensor types, geometry, and platform are bound by the exact-state identity
/// and the serialized runtime page descriptor carried by the manifest.
pub const CODEC_NATIVE_KV_PAGE_VERSION: u32 = 1;
/// CacheGen archive followed by an exact recurrent-state tail.
pub const CODEC_CACHEGEN_KV_ENVELOPE: &str = "cachegen-kv-envelope";
pub const CODEC_CACHEGEN_KV_ENVELOPE_VERSION: u32 = 1;
/// TurboQuant archive (Q8_0 keys, TurboQuant 4-bit rotated values) followed
/// by an exact recurrent-state tail.
pub const CODEC_TURBOQUANT_KV_ENVELOPE: &str = "turboquant-kv-envelope";
pub const CODEC_TURBOQUANT_KV_ENVELOPE_VERSION: u32 = 1;

/// A lossy KV page archive that stands in for the native KV page of a
/// kv-recurrent envelope. Each archive decodes to a calibrated approximation
/// of the page it replaced, so it can never satisfy an exact lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvArchiveCodec {
    CacheGen,
    TurboQuant,
}

impl KvArchiveCodec {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CacheGen => "cachegen",
            Self::TurboQuant => "turboquant",
        }
    }

    /// Name of the segment codec that stores this archive.
    pub fn segment_name(self) -> &'static str {
        match self {
            Self::CacheGen => crate::cachegen::lmcache::CACHEGEN_CODEC_NAME,
            Self::TurboQuant => crate::turboquant::CODEC_NAME,
        }
    }

    /// Version of the segment codec that stores this archive.
    fn segment_version(self) -> u32 {
        match self {
            Self::CacheGen => crate::cachegen::lmcache::CACHEGEN_CODEC_VERSION,
            Self::TurboQuant => crate::turboquant::CODEC_VERSION,
        }
    }

    /// The envelope payload codec a manifest carrying this archive names.
    pub fn envelope(self) -> PayloadCodec {
        PayloadCodec {
            name: match self {
                Self::CacheGen => CODEC_CACHEGEN_KV_ENVELOPE,
                Self::TurboQuant => CODEC_TURBOQUANT_KV_ENVELOPE,
            }
            .to_string(),
            version: match self {
                Self::CacheGen => CODEC_CACHEGEN_KV_ENVELOPE_VERSION,
                Self::TurboQuant => CODEC_TURBOQUANT_KV_ENVELOPE_VERSION,
            },
        }
    }

    /// The archive codec a supported envelope payload codec names, or `None`
    /// when the envelope is not a lossy KV archive.
    pub fn from_envelope(codec: &PayloadCodec) -> Option<Self> {
        [Self::CacheGen, Self::TurboQuant]
            .into_iter()
            .find(|candidate| codec == &candidate.envelope())
    }
}

/// The codec used to encode a payload's segment bytes, stamped into the
/// manifest so representations are explicit and negotiable.
///
/// Only [`CODEC_RAW`] is implemented today. The identity is recorded so future
/// lossless or compressed codecs are namespaced rather than guessed, and so an
/// older build refuses a payload it cannot decode instead of returning corrupt
/// state. Backward compatibility is handled by the manifest version, not a
/// serde default: a current-version manifest must stamp its codec explicitly
/// (so the field cannot be stripped to force a raw reinterpretation), while a
/// [`LEGACY_MANIFEST_VERSION`] manifest predates codec identity and is
/// normalized to raw on decode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PayloadCodec {
    /// Codec name, e.g. `raw`.
    pub name: String,
    /// On-disk representation version within `name`.
    pub version: u32,
}

impl PayloadCodec {
    /// The raw, uncompressed codec every current payload uses.
    pub fn raw() -> Self {
        Self {
            name: CODEC_RAW.to_string(),
            version: CODEC_RAW_VERSION,
        }
    }

    pub fn turboquant_kv_envelope() -> Self {
        KvArchiveCodec::TurboQuant.envelope()
    }

    pub fn cachegen_kv_envelope() -> Self {
        Self {
            name: CODEC_CACHEGEN_KV_ENVELOPE.to_string(),
            version: CODEC_CACHEGEN_KV_ENVELOPE_VERSION,
        }
    }

    /// Whether this build can assemble a payload encoded with this codec.
    /// Only the exact raw name and version are supported; any other name or a
    /// future raw version is unknown and must be refused before assembly.
    pub fn is_supported(&self) -> bool {
        (self.name == CODEC_RAW && self.version == CODEC_RAW_VERSION)
            || KvArchiveCodec::from_envelope(self).is_some()
    }
}

impl Default for PayloadCodec {
    fn default() -> Self {
        Self::raw()
    }
}

/// What a codec's output promises at assembly time. The class is contract,
/// not documentation: an exact entry can satisfy an exact lookup; a lossy
/// entry can only satisfy a lookup that accepts its codec family and
/// calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodecClass {
    /// Decodes to the exact segment bytes the writer held. Payload digest
    /// verification applies at assembly.
    Exact,
    /// Decodes to a calibrated approximation of the segment bytes. Never
    /// verified against a payload digest; must never satisfy an exact
    /// lookup.
    Lossy,
}

impl CodecClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Lossy => "lossy",
        }
    }
}

/// Per-segment codec identity: which codec, which representation version,
/// what it promises, and (for lossy codecs) which calibration produced it.
/// Required on every segment of a current-version manifest.
///
/// The identity is namespaced per segment rather than per payload so one
/// payload can mix raw and compressed segments (e.g. a grown prefix whose
/// leading windows are compressed and whose new tail is raw), and so a current
/// manifest with the identity stripped from a segment is detectable and
/// rejected instead of silently inheriting the payload codec or raw.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentCodecIdentity {
    /// Segment codec name, e.g. `raw`. Distinct namespace from the payload
    /// codec so entry formats version independently.
    pub name: String,
    /// On-disk representation version within `name`.
    pub version: u32,
    /// What decoding promises: [`CodecClass::Exact`] entries verify against
    /// the payload digest; [`CodecClass::Lossy`] entries never do.
    pub class: CodecClass,
    /// Byte length the codec decodes to. Must equal the assembled payload
    /// region this segment covers; a mismatch is corruption, not a hint.
    pub decoded_len: u64,
    /// Calibration namespace for lossy codecs (e.g. the CacheGen CDF
    /// calibration digest). Must be empty for exact codecs; lossy lookups
    /// only ever match a payload calibrated with the same digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_digest: Option<String>,
}

impl SegmentCodecIdentity {
    /// Identity for a segment stored verbatim: the exact raw codec at the
    /// store's raw version, decoding to `segment.bytes`.
    pub fn raw(encoded_len: u64) -> Self {
        Self {
            name: CODEC_RAW.to_string(),
            version: CODEC_RAW_VERSION,
            class: CodecClass::Exact,
            decoded_len: encoded_len,
            calibration_digest: None,
        }
    }

    /// Identity for a runtime-native KV page segment stored verbatim. The
    /// store performs no encode/decode step; restore imports these same bytes
    /// through the runtime page descriptor associated with the manifest.
    pub fn native_kv_page(encoded_len: u64) -> Self {
        Self {
            name: CODEC_NATIVE_KV_PAGE.to_string(),
            version: CODEC_NATIVE_KV_PAGE_VERSION,
            class: CodecClass::Exact,
            decoded_len: encoded_len,
            calibration_digest: None,
        }
    }

    /// Identity for a lossy KV archive segment stored by `codec`, decoding
    /// to `decoded_len` bytes of native KV page under the given calibration.
    pub fn kv_archive(codec: KvArchiveCodec, decoded_len: u64, calibration_digest: String) -> Self {
        Self {
            name: codec.segment_name().to_string(),
            version: codec.segment_version(),
            class: CodecClass::Lossy,
            decoded_len,
            calibration_digest: Some(calibration_digest),
        }
    }

    pub fn cachegen_archive(decoded_len: u64, calibration_digest: String) -> Self {
        Self::kv_archive(KvArchiveCodec::CacheGen, decoded_len, calibration_digest)
    }

    pub fn turboquant_archive(decoded_len: u64, calibration_digest: String) -> Self {
        Self::kv_archive(KvArchiveCodec::TurboQuant, decoded_len, calibration_digest)
    }

    /// Whether this identity names the supported native KV passthrough
    /// representation. This is stricter than a name check: an identity with
    /// the wrong version, class, or calibration is not native passthrough.
    pub fn is_native_kv_page(&self) -> bool {
        self.name == CODEC_NATIVE_KV_PAGE
            && self.version == CODEC_NATIVE_KV_PAGE_VERSION
            && self.class == CodecClass::Exact
            && self.calibration_digest.is_none()
    }

    /// The archive codec this identity names when it is a well-formed lossy
    /// KV archive: the supported name and version, the lossy class, and a
    /// non-empty calibration digest. `None` for every other identity.
    pub fn kv_archive_codec(&self) -> Option<KvArchiveCodec> {
        let codec = [KvArchiveCodec::CacheGen, KvArchiveCodec::TurboQuant]
            .into_iter()
            .find(|codec| self.name == codec.segment_name())?;
        (self.version == codec.segment_version()
            && self.class == CodecClass::Lossy
            && self
                .calibration_digest
                .as_deref()
                .is_some_and(|digest| !digest.is_empty()))
        .then_some(codec)
    }

    pub fn is_cachegen_archive(&self) -> bool {
        self.kv_archive_codec() == Some(KvArchiveCodec::CacheGen)
    }

    pub fn is_turboquant_archive(&self) -> bool {
        self.kv_archive_codec() == Some(KvArchiveCodec::TurboQuant)
    }

    /// Whether this build can assemble a segment encoded with this identity.
    /// Exact raw and native KV passthrough assemble verbatim; the CacheGen and
    /// TurboQuant archives decode to their calibrated page. Anything else is
    /// unknown and must be refused before assembly.
    pub fn is_supported(&self) -> bool {
        let supported_representation = (self.name == CODEC_RAW
            && self.version == CODEC_RAW_VERSION)
            || self.is_native_kv_page()
            || self.kv_archive_codec().is_some();
        supported_representation
            && (self.kv_archive_codec().is_some()
                || (self.class == CodecClass::Exact && self.calibration_digest.is_none()))
    }

    /// Internal consistency the capability negotiation relies on: an exact
    /// identity must be raw-shaped (decoded length equals the stored bytes,
    /// no calibration), and every identity must agree that decoding yields
    /// what the manifest says it yields.
    pub fn is_self_consistent(&self, encoded_len: u64) -> bool {
        match self.class {
            CodecClass::Exact => {
                self.decoded_len == encoded_len && self.calibration_digest.is_none()
            }
            // A lossy identity must declare a calibration to decode against;
            // its decoded length is checked against the payload layout at
            // negotiation, not against the stored bytes.
            CodecClass::Lossy => self.calibration_digest.is_some(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{CodecClass, KvArchiveCodec, PayloadCodec, SegmentCodecIdentity};

    const DIGEST: &str = "blake3:calibration";

    #[test]
    fn archive_identities_are_lossy_calibrated_and_supported() {
        for codec in [KvArchiveCodec::CacheGen, KvArchiveCodec::TurboQuant] {
            let identity = SegmentCodecIdentity::kv_archive(codec, 8192, DIGEST.to_string());
            assert_eq!(identity.kv_archive_codec(), Some(codec));
            assert_eq!(identity.class, CodecClass::Lossy);
            assert!(identity.is_supported());
            assert!(identity.is_self_consistent(4098));
            assert!(codec.envelope().is_supported());
        }
        let other =
            SegmentCodecIdentity::kv_archive(KvArchiveCodec::CacheGen, 8192, DIGEST.to_string());
        assert!(!other.is_turboquant_archive());
        assert!(
            SegmentCodecIdentity::turboquant_archive(8192, DIGEST.to_string())
                .is_turboquant_archive()
        );
        assert!(
            !SegmentCodecIdentity::turboquant_archive(8192, DIGEST.to_string())
                .is_cachegen_archive()
        );
    }

    #[test]
    fn archive_identity_without_a_calibration_is_not_supported() {
        let mut identity = SegmentCodecIdentity::turboquant_archive(8192, DIGEST.to_string());
        identity.calibration_digest = Some(String::new());
        assert_eq!(identity.kv_archive_codec(), None);
        assert!(!identity.is_supported());
    }

    #[test]
    fn envelope_codec_and_archive_codec_round_trip() {
        for codec in [KvArchiveCodec::CacheGen, KvArchiveCodec::TurboQuant] {
            assert_eq!(
                KvArchiveCodec::from_envelope(&codec.envelope()),
                Some(codec)
            );
        }
        assert_eq!(KvArchiveCodec::from_envelope(&PayloadCodec::raw()), None);
    }
}
