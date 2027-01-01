//! L3 exact-state segment store.
//!
//! The durable tier under the radix cache: exported continuation state is cut
//! into content-addressed segments and committed under a manifest that records
//! ordering and completeness. Disk (this module) and the network handoff
//! stream are backends of the same contract:
//!
//! - **Segment identity**: every segment is addressed by the BLAKE3 digest of
//!   its bytes; reads verify the digest, so corruption is detected, never
//!   silently imported.
//! - **Ordering**: the manifest lists segments with explicit index/offset;
//!   assembly validates both.
//! - **Completeness**: a manifest only commits after every referenced segment
//!   is present and the assembled payload digest matches. Partial state can
//!   never be loaded — there is nothing to load until commit.
//! - **Idempotency**: putting a segment that already exists is a no-op;
//!   concurrent writers of the same bytes converge on one object via
//!   temp-file + atomic rename.
//! - **Capped budget**: `enforce_budget` evicts inactive manifests in
//!   [`L3EvictionRanker`] order (defaulting to [`LruEvictionRanker`], oldest
//!   first) and garbage-collects unreferenced segments.

use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::fsinfo;

mod chain;
mod codec;
mod model_budget;
mod packed;
mod pressure;
pub use chain::{CHAIN_DIGEST_DOMAIN, HandoffChain, chained_payload_digest};
use chain::{evict_chains_from_their_tips, load_chain_parent};
pub use codec::{
    CODEC_CACHEGEN_KV_ENVELOPE, CODEC_CACHEGEN_KV_ENVELOPE_VERSION, CODEC_NATIVE_KV_PAGE,
    CODEC_NATIVE_KV_PAGE_VERSION, CODEC_RAW, CODEC_RAW_VERSION, CODEC_TURBOQUANT_KV_ENVELOPE,
    CODEC_TURBOQUANT_KV_ENVELOPE_VERSION, CodecClass, KvArchiveCodec, PayloadCodec,
    SegmentCodecIdentity,
};
use model_budget::{ModelBudgetState, ObjectRef};
pub use model_budget::{ModelCharge, ModelLimits};
use packed::{PACK_DIR, PACK_INDEX_DIR, PackedReadRequest, PackedSegmentStore};
pub use pressure::StorePressure;

const SEGMENT_DIR: &str = "segments";
const MANIFEST_DIR: &str = "manifests";
const PREFIX_INDEX_DIR: &str = "prefixes";
const QUARANTINE_DIR: &str = "quarantine";
const ROOT_LOCK_FILE: &str = ".owner.lock";

/// Evict to this percentage of the budget rather than exactly to it.
///
/// An eviction pass is O(manifests x segments): it parses every manifest to
/// learn which segments would become unreferenced. Measured at 812 ms for 20
/// manifests of ~9.5k segments, which is what a 19K-token prefix costs at a
/// 64-row window. Evicting exactly to the cap means a full cache pays that on
/// every commit; leaving headroom amortises it over the writes that fill the
/// headroom back up.
const EVICTION_LOW_WATER_PERCENT: u64 = skippy_protocol::LowWaterPercent::DEFAULT.get() as u64;
/// On-disk format version stamped into every manifest. A released change to
/// the layout bumps this and makes older entries misses, never migrations.
///
/// Version 5 requires explicit per-segment codec identity and may carry a
/// [`HandoffChain`], which lets a record inherit the segments of a durable
/// ancestor instead of rewriting bytes the store already holds. A manifest at
/// this version whose segment lacks its identity is rejected rather than
/// reinterpreted. Only chained records stamp it: a chain-less record is
/// byte-for-byte the version-4 layout, so it stamps
/// [`LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION`] and a released binary
/// that reads only through version 4 validates it on open instead of
/// quarantining it and collecting its segments — which is what lets a
/// rollback keep every record that carries its own bytes.
pub const MANIFEST_VERSION: u32 = 5;

/// The per-segment codec identity format without chained records. Read for
/// compatibility, never written: every segment it lists was written by its
/// own spill and its key is the BLAKE3 of its assembled payload.
pub const LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION: u32 = 4;

/// The pre-codec-identity manifest format. These entries predate codec
/// identity, are always raw by construction, and are decoded as raw through
/// the explicit legacy path in [`decode_manifest`]. New manifests are never
/// written at this version.
pub const LEGACY_MANIFEST_VERSION: u32 = 2;

/// The payload-level-codec manifest format: codec identity is carried once on
/// the payload and every segment is implicitly that codec. Read for
/// compatibility, never written. New manifests stamp identity per segment.
pub const LEGACY_PAYLOAD_CODEC_MANIFEST_VERSION: u32 = 3;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HandoffSegmentRef {
    pub index: u32,
    pub offset: u64,
    pub bytes: u64,
    pub digest: String,
    /// Per-segment codec identity: what the stored bytes are, what decoding
    /// them promises, and (for lossy codecs) which calibration applies.
    /// Required on a current-version manifest; the `Option` exists only so a
    /// current-version manifest with the identity stripped is *detectable* and rejected —
    /// it never falls back to the payload codec or to raw.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub codec_identity: Option<SegmentCodecIdentity>,
    /// Per-segment metadata for page-stream payloads (serialized
    /// `RuntimeKvPageDesc` plus token range), opaque to the store.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta_json: Option<String>,
}

pub const UNCHAINED_MANIFEST_DIGEST_DOMAIN: &[u8] = b"skippy.l3.manifest.unchained.v1";

/// Computes a metadata-bound manifest key for an unchained L3 manifest so
/// identical wire bytes written under different model/state identities,
/// payload kinds, token counts, KV descriptors, or codecs never clobber one
/// another in `manifests/<key>.json`.
pub fn unchained_manifest_digest(manifest: &HandoffManifest, wire_digest: &str) -> Result<String> {
    let raw_wire = blake3::Hash::from_hex(wire_digest)
        .with_context(|| format!("wire digest {wire_digest} is not BLAKE3 hex"))?;
    let mut hasher = blake3::Hasher::new();
    hasher.update(UNCHAINED_MANIFEST_DIGEST_DOMAIN);
    hasher.update(raw_wire.as_bytes());
    let update_str = |h: &mut blake3::Hasher, s: &str| {
        h.update(&(s.len() as u64).to_le_bytes());
        h.update(s.as_bytes());
    };
    update_str(&mut hasher, &manifest.model_identity);
    update_str(&mut hasher, &manifest.state_identity);
    update_str(&mut hasher, &manifest.payload_kind);
    hasher.update(&manifest.total_bytes.to_le_bytes());
    hasher.update(&manifest.kv_bytes.to_le_bytes());
    hasher.update(&manifest.kv_decoded_bytes.to_le_bytes());
    hasher.update(&manifest.recurrent_bytes.to_le_bytes());
    hasher.update(&manifest.token_count.to_le_bytes());
    hasher.update(&manifest.continuation_token.to_le_bytes());
    match &manifest.kv_desc_json {
        Some(desc) => {
            hasher.update(&[1]);
            update_str(&mut hasher, desc);
        }
        None => {
            hasher.update(&[0]);
        }
    }
    match &manifest.codec {
        Some(codec) => {
            hasher.update(&[1]);
            update_str(&mut hasher, &codec.name);
            hasher.update(&codec.version.to_le_bytes());
        }
        None => {
            hasher.update(&[0]);
        }
    }
    hasher.update(&(manifest.expected_tokens.len() as u64).to_le_bytes());
    for &tok in &manifest.expected_tokens {
        hasher.update(&tok.to_le_bytes());
    }
    Ok(hasher.finalize().to_hex().to_string())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandoffManifest {
    pub version: u32,
    /// Numerical model identity used by exact model-scoped lifecycle
    /// operations. This intentionally spans every split stage of one model.
    pub model_identity: String,
    /// `exact_state_identity` of the producing runtime — the numerical
    /// identity a loader must match before importing this state.
    pub state_identity: String,
    pub payload_kind: String,
    /// Codec identity of the segment payload bytes. Always present on a decoded
    /// manifest: a current-version manifest must carry it explicitly, and a
    /// [`LEGACY_MANIFEST_VERSION`] manifest is normalized to raw on decode. The
    /// field is optional only so a version-3 manifest with the codec stripped
    /// is detectable and rejected rather than silently defaulted to raw.
    #[serde(default)]
    pub codec: Option<PayloadCodec>,
    pub total_bytes: u64,
    /// Manifest key (metadata-bound for unchained manifests carrying
    /// `wire_digest`, chain-bound for chained v5 manifests, or raw wire
    /// BLAKE3 for legacy v4 manifests).
    pub payload_digest: String,
    /// Raw whole-payload BLAKE3 digest for metadata-keyed unchained manifests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wire_digest: Option<String>,
    pub segments: Vec<HandoffSegmentRef>,
    /// Inheritance record of a record written as a delta of a durable
    /// ancestor. `segments` always lists every segment of the assembled
    /// payload, so lookup, assembly and refcounting never consult the chain;
    /// it only names which segments this record wrote and which ancestor
    /// supplied the rest. Absent on a legacy manifest and on any record whose
    /// key is the BLAKE3 of its assembled payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain: Option<HandoffChain>,
    pub kv_bytes: u64,
    /// Decoded native KV length. Equal to `kv_bytes` for native pages; for a
    /// lossy KV archive envelope `kv_bytes` is the archive boundary.
    #[serde(default)]
    pub kv_decoded_bytes: u64,
    pub recurrent_bytes: u64,
    /// Serialized `RuntimeKvPageDesc` for kv-recurrent payloads; opaque to
    /// this crate so the store does not depend on the runtime.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_desc_json: Option<String>,
    pub token_count: u64,
    pub continuation_token: i32,
    /// Greedy continuation produced by the exporting session, when known —
    /// lets an offline restore self-verify determinism.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expected_tokens: Vec<i32>,
}

impl HandoffManifest {
    pub fn new(state_identity: String, payload_kind: String) -> Self {
        Self::new_for_model(state_identity.clone(), state_identity, payload_kind)
    }

    pub fn new_for_model(
        model_identity: String,
        state_identity: String,
        payload_kind: String,
    ) -> Self {
        Self {
            // A fresh manifest is the version-4 layout — per-segment codec
            // identity, its own segments, BLAKE3 payload key. Only a record
            // that chains to an ancestor stamps the chained format; see
            // `ChainedSpill`.
            version: LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION,
            model_identity,
            state_identity,
            payload_kind,
            codec: Some(PayloadCodec::raw()),
            total_bytes: 0,
            payload_digest: String::new(),
            wire_digest: None,
            segments: Vec::new(),
            chain: None,
            kv_bytes: 0,
            kv_decoded_bytes: 0,
            recurrent_bytes: 0,
            kv_desc_json: None,
            token_count: 0,
            continuation_token: 0,
            expected_tokens: Vec::new(),
        }
    }

    /// Whether this manifest contains runtime-native KV page segments.
    pub fn uses_native_kv_passthrough(&self) -> bool {
        self.segments.iter().any(|segment| {
            segment
                .codec_identity
                .as_ref()
                .is_some_and(SegmentCodecIdentity::is_native_kv_page)
        })
    }

    pub fn uses_cachegen_kv(&self) -> bool {
        self.kv_archive_codec() == Some(KvArchiveCodec::CacheGen)
    }

    pub fn uses_turboquant_kv(&self) -> bool {
        self.kv_archive_codec() == Some(KvArchiveCodec::TurboQuant)
    }

    /// The one archive codec this manifest's lossy KV archive segments use,
    /// or `None` when it holds none. A manifest that mixed two archive
    /// codecs would describe no decodable envelope, so that is reported as
    /// `None` and rejected by the manifest codec checks.
    pub fn kv_archive_codec(&self) -> Option<KvArchiveCodec> {
        let mut codecs = self
            .segments
            .iter()
            .filter_map(|segment| segment.codec_identity.as_ref())
            .filter_map(SegmentCodecIdentity::kv_archive_codec);
        let first = codecs.next()?;
        codecs.all(|codec| codec == first).then_some(first)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentPut {
    pub new: bool,
    pub bytes: u64,
}

/// How a payload is laid out, so segments can be cut where a growing prefix
/// keeps its bytes still.
///
/// The runtime exports exact state as a sequence of runs, each holding one
/// token-row per token in token order: every layer's K, then every layer's V,
/// then the indexer rows. Adding tokens extends every run, so a cut at a fixed
/// byte offset lands in a different place each turn and nothing dedupes — the
/// measured cost was 8x the newly committed bytes at 8 MiB segments.
///
/// Cutting each run into fixed windows of token-rows instead means turn N+1's
/// segments are byte-identical to turn N's up to the last partial window, and
/// only genuinely new state is written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PayloadGeometry {
    /// Runs in wire order.
    pub blocks: Vec<GeometryBlock>,
    /// Token-rows in every run.
    pub rows: u64,
    /// Rows per segment. Must depend only on the model's own shape, never on
    /// how many tokens this particular entry holds, or the boundaries move
    /// between turns and the dedupe is lost.
    pub window_rows: u64,
    /// Trailing bytes with no row structure (a recurrent snapshot), cut at the
    /// store's default segment size.
    pub tail_bytes: u64,
}

/// One run of token-rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeometryBlock {
    /// Bytes per token-row.
    pub stride: u64,
    /// What this run holds, for the segment metadata: `k`, `v` or `kidx`.
    pub kind: GeometryKind,
    /// Which layer, relative to the exported range.
    pub layer: u32,
    /// Sub-run within the layer. Always 0 except for transposed V, where each
    /// embedding column is its own token-contiguous run.
    pub column: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeometryKind {
    Key,
    Value,
    KeyIndex,
}

impl GeometryKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Key => "k",
            Self::Value => "v",
            Self::KeyIndex => "kidx",
        }
    }
}

impl PayloadGeometry {
    /// Bytes the geometry claims, for checking it against the payload it is
    /// meant to describe.
    pub fn total_bytes(&self) -> u64 {
        self.blocks
            .iter()
            .map(|block| block.stride.saturating_mul(self.rows))
            .fold(0u64, u64::saturating_add)
            .saturating_add(self.tail_bytes)
    }

    /// A geometry that does not describe this payload exactly is not usable:
    /// cutting to it would produce segments that reassemble to different
    /// bytes. Callers fall back to fixed-size cutting.
    pub fn matches(&self, payload_bytes: u64) -> bool {
        self.rows > 0
            && self.window_rows > 0
            && !self.blocks.is_empty()
            && self.blocks.iter().all(|block| block.stride > 0)
            && self.total_bytes() == payload_bytes
    }

    /// The cuts, as `(offset, len, label)` in wire order.
    pub fn plan(&self, tail_segment_bytes: u64) -> Vec<(u64, u64, String)> {
        let mut cuts = Vec::new();
        let mut offset = 0u64;
        for block in &self.blocks {
            let mut row = 0u64;
            while row < self.rows {
                let rows = self.window_rows.min(self.rows - row);
                let len = rows.saturating_mul(block.stride);
                cuts.push((
                    offset,
                    len,
                    format!(
                        "{}:{}:{}:{row}",
                        block.kind.as_str(),
                        block.layer,
                        block.column
                    ),
                ));
                offset = offset.saturating_add(len);
                row += rows;
            }
        }
        let tail_cut = tail_segment_bytes.max(1);
        let mut remaining = self.tail_bytes;
        while remaining > 0 {
            let len = tail_cut.min(remaining);
            cuts.push((offset, len, "tail".to_string()));
            offset = offset.saturating_add(len);
            remaining -= len;
        }
        cuts
    }

    /// Largest window, in rows, a geometry is cut to. A larger window makes
    /// one segment cover more of one column, so a delta that re-exports the
    /// closing partial window of its ancestor copies more bytes that are
    /// already durable; 64 rows keeps that below one segment per column.
    pub const MAX_WINDOW_ROWS: u64 = 64;

    /// The window height, in rows, that [`Self::plan`] cuts a page to when
    /// `segment_bytes` is the largest segment a window may become: the
    /// largest power of two of at most [`Self::MAX_WINDOW_ROWS`] rows whose
    /// widest row fits in one segment. Rows a segment cannot hold whole round
    /// down to the power of two below, so a window never becomes longer than
    /// its segment. The capture side sizes a delta with the same function, so
    /// the range it re-exports ends exactly on a window boundary of the full
    /// page.
    pub fn window_tokens(widest_row_bytes: u64, segment_bytes: u64) -> u64 {
        let rows_that_fit =
            (segment_bytes / widest_row_bytes.max(1)).clamp(1, Self::MAX_WINDOW_ROWS);
        // The largest power of two that does not exceed `rows_that_fit`, and with it a
        // window whose widest row still fits one segment.
        1 << (u64::BITS - 1 - rows_that_fit.leading_zeros())
    }

    /// Bytes one token adds across every block: the sum of the row strides.
    pub fn bytes_per_row(&self) -> u64 {
        self.blocks
            .iter()
            .map(|block| block.stride)
            .fold(0u64, u64::saturating_add)
    }
}

/// What the store is allowed to occupy. Both bounds are hard: the budget caps
/// what the cache manages, the reserve caps what it may take from everything
/// else on the filesystem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoreLimits {
    /// Whole-root cap over segments, manifests, indexes and in-flight bytes.
    /// Zero disables the cap; the public configuration surface rejects zero
    /// rather than treating it as unlimited, so only internal callers and
    /// tests can reach that state.
    pub budget_bytes: u64,
    /// Free space the store preserves for everything else on the filesystem.
    pub minimum_free_bytes: u64,
}

impl StoreLimits {
    pub fn new(budget_bytes: u64, minimum_free_bytes: u64) -> Self {
        Self {
            budget_bytes,
            minimum_free_bytes,
        }
    }

    pub fn low_water_bytes(self) -> Option<u64> {
        (self.budget_bytes > 0)
            .then(|| self.budget_bytes.saturating_mul(EVICTION_LOW_WATER_PERCENT) / 100)
    }
}

/// Why a write was not admitted. Every refusal is a miss with a stable reason,
/// never a partial or best-effort write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteRefusal {
    /// The entry alone is larger than the whole budget. Storing it could only
    /// succeed by evicting everything else and still overflowing.
    SkippedOversize,
    /// The budget is full and eviction cannot free enough (everything else is
    /// pinned or the entry needs more than the whole cap).
    InsufficientSpace,
    /// The filesystem is at the minimum-free reserve. Reads still serve; the
    /// tier stops writing until space comes back.
    ReadOnlyLowSpace,
}

impl WriteRefusal {
    /// Stable reason code for the status surface.
    pub fn reason(self) -> &'static str {
        match self {
            Self::SkippedOversize => "skipped_oversize",
            Self::InsufficientSpace => "insufficient_space",
            Self::ReadOnlyLowSpace => "read_only_low_space",
        }
    }
}

/// Capacity held for bytes that are being written but not yet committed.
/// Counted against the budget for as long as it lives, so two concurrent
/// writers cannot each pass an admission check and together overflow the cap.
/// A write that names a model is charged to that model's cap as well.
#[derive(Debug)]
pub struct Reservation<'store> {
    store: &'store HandoffSegmentStore,
    bytes: u64,
    model: Option<String>,
}

impl<'store> Reservation<'store> {
    /// Hand the per-model charge to the pack this reservation admitted, so
    /// it outlives the reservation: the bytes stay on disk unattributed until
    /// a manifest commits. The node-wide reservation is released as before.
    /// The charge is `None` for a write that names no model.
    fn into_model_charge(mut self, objects: Vec<ObjectRef>) -> ModelCharge<'store> {
        ModelCharge::new(self.store, self.model.take(), self.bytes, objects)
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        self.store
            .reserved_inflight
            .fetch_sub(self.bytes, Ordering::AcqRel);
        if let Some(model) = &self.model {
            self.store.release_model_inflight(model, self.bytes);
        }
    }
}

/// Holds one segment against collection while its manifest is being built.
///
/// A writer puts every segment before committing the manifest that binds them,
/// so for that window the bytes are unreferenced and eviction would collect
/// them out from under the commit about to name them. The hold lasts exactly
/// as long as the writer keeps the guard, so an abandoned write releases on
/// drop rather than leaking until restart.
#[derive(Debug)]
pub struct SegmentHold<'store> {
    store: &'store HandoffSegmentStore,
    digest: String,
}

impl Drop for SegmentHold<'_> {
    fn drop(&mut self) {
        let mut holds = self
            .store
            .inflight_segments
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(count) = holds.get_mut(&self.digest) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                holds.remove(&self.digest);
            }
        }
    }
}

/// A stored segment and the hold that keeps it collectable-proof until the
/// caller's manifest commits.
#[derive(Debug)]
pub struct StoredSegment<'store> {
    pub digest: String,
    pub put: SegmentPut,
    _hold: SegmentHold<'store>,
}

/// Holds one manifest against eviction while it is being read or written.
#[derive(Debug)]
pub struct ManifestPin<'store> {
    store: &'store HandoffSegmentStore,
    key: String,
}

impl Drop for ManifestPin<'_> {
    fn drop(&mut self) {
        let mut pins = self
            .store
            .pins
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(count) = pins.get_mut(&self.key) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                pins.remove(&self.key);
            }
        }
    }
}

/// What the store currently holds, for the status contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoreUsage {
    pub budget_bytes: u64,
    pub used_bytes: u64,
    pub reserved_inflight_bytes: u64,
    pub filesystem_available_bytes: u64,
    pub minimum_free_bytes: u64,
    pub manifests: u64,
    pub unique_segments: u64,
    pub evicted_manifests: u64,
    pub quarantined_objects: u64,
}

/// Repairs performed before a node starts serving a cache root.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoreReconciliation {
    pub removed_temporary_files: u64,
    pub quarantined_manifests: u64,
    pub removed_prefix_links: u64,
    pub removed_orphan_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct L3EvictionCandidate {
    pub payload_digest: String,
    pub model_identity: String,
    pub payload_bytes: u64,
    pub token_count: u64,
    /// Zero is least-recently-used; higher values were used more recently.
    pub recency_rank: u64,
    /// How many records precede this one in its chain; zero for a complete
    /// write. Eviction places a record after every descendant of it among
    /// the candidates whatever the ranker decides.
    pub chain_depth: u16,
}

/// Orders L3 manifests for eviction; index 0 is evicted first.
pub trait L3EvictionRanker: Send + Sync + std::fmt::Debug {
    fn rank_victims(&self, candidates: &mut [L3EvictionCandidate]);
}

#[derive(Debug, Default, Clone, Copy)]
pub struct LruEvictionRanker;

impl L3EvictionRanker for LruEvictionRanker {
    fn rank_victims(&self, candidates: &mut [L3EvictionCandidate]) {
        candidates.sort_by_key(|candidate| candidate.recency_rank);
    }
}

#[derive(Debug)]
pub struct HandoffSegmentStore {
    root: PathBuf,
    limits: RwLock<StoreLimits>,
    /// Exclusive process-level ownership of this cache root. The manager
    /// shares one store between all stages in the node; a second process must
    /// not build an independent reservation/pin universe over the same files.
    root_lock: Mutex<fs::File>,
    /// Makes the admission check and reservation increment one transaction.
    /// Without this, two stages can both observe the same free budget before
    /// either publishes its reservation.
    admission: Mutex<()>,
    /// Bytes reserved by in-flight writes. Part of the managed total, so the
    /// cap holds across concurrent writers rather than only at rest.
    reserved_inflight: AtomicU64,
    /// Manifests an active reader or writer is using. A pinned manifest is
    /// never evicted, pruned or cleared out from under the operation.
    pins: Mutex<std::collections::BTreeMap<String, usize>>,
    /// Manifests removed by budget enforcement or prune since open.
    evicted_manifests: AtomicU64,
    /// Objects moved to quarantine after failing verification since open.
    quarantined_objects: AtomicU64,
    /// Last computed on-disk managed total, excluding in-flight reservations.
    ///
    /// `reserve` runs per segment put, and a full scan stats every file under
    /// the root, so recomputing it each time makes one spill of a long prefix
    /// O(segments^2) syscalls under the admission lock. The hot path keeps
    /// this total incrementally; every bulk mutation invalidates it and the
    /// next read pays for one authoritative scan.
    usage_bytes: AtomicU64,
    /// Whether `usage_bytes` can be trusted without rescanning.
    usage_valid: AtomicBool,
    /// Segments written but not yet referenced by a committed manifest.
    ///
    /// A writer puts every segment before committing the manifest that binds
    /// them, so for that window the bytes are unreferenced — and eviction
    /// triggered by another writer (or by this one needing room) would
    /// collect them out from under the commit that is about to reference
    /// them. Left unprotected this fails as "manifest references missing
    /// segment" under exactly the pressure the cache is for.
    inflight_segments: Mutex<std::collections::BTreeMap<String, usize>>,
    /// Per-model caps and each model's share of the root; see
    /// [`ModelLimits`]. Kept beside `limits` rather than inside it: a second
    /// model joins this root only when the node-wide pair compares equal,
    /// and each model registers its own cap after joining.
    model_budget: ModelBudgetState,
    packed: PackedSegmentStore,
    eviction_ranker: Arc<dyn L3EvictionRanker>,
}

pub fn segment_digest(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

/// A durable read proved that a host mirror can no longer be trusted.
/// Other failures, including unavailable storage and bounded-read refusals,
/// leave an independently validated host copy usable.
#[derive(Debug)]
pub enum L3RestoreInvalidation {
    MissingManifest(anyhow::Error),
    Corrupt(anyhow::Error),
}

impl L3RestoreInvalidation {
    pub(crate) fn corrupt(error: anyhow::Error) -> anyhow::Error {
        Self::Corrupt(error).into()
    }

    fn detail(&self) -> &anyhow::Error {
        match self {
            Self::MissingManifest(error) | Self::Corrupt(error) => error,
        }
    }
}

impl std::fmt::Display for L3RestoreInvalidation {
    fn fmt(&self, output: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self.detail(), output)
    }
}

impl std::error::Error for L3RestoreInvalidation {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.detail().source()
    }
}

/// Another process has the exclusive lock for this cache directory.
#[derive(Debug)]
pub struct CacheRootInUse(PathBuf);

impl std::fmt::Display for CacheRootInUse {
    fn fmt(&self, output: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            output,
            "cache root {} is already owned by another manager",
            self.0.display()
        )
    }
}

impl std::error::Error for CacheRootInUse {}

fn acquire_root_lock(root: &Path) -> Result<fs::File> {
    let path = root.join(ROOT_LOCK_FILE);
    fsinfo::refuse_symlink(&path)?;
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&path)
        .with_context(|| format!("failed to open cache root lock {}", path.display()))?;
    if let Err(error) = fs2::FileExt::try_lock_exclusive(&file) {
        if fsinfo::is_lock_contended(&error) {
            return Err(CacheRootInUse(root.to_path_buf()).into());
        }
        return Err(error).with_context(|| format!("failed to lock cache root {}", root.display()));
    }

    fsinfo::restrict_to_owner(&path, 0o600)?;
    Ok(file)
}

impl HandoffSegmentStore {
    /// Open (creating if needed) a store rooted at `root`, capped by
    /// `budget_bytes` with no free-space reserve. Prefer
    /// [`Self::open_with_limits`]; this exists for callers that predate the
    /// reserve.
    pub fn open(root: impl Into<PathBuf>, budget_bytes: u64) -> Result<Self> {
        Self::open_with_limits(root, StoreLimits::new(budget_bytes, 0))
    }

    /// Open (creating if needed) a store rooted at `root` under `limits`.
    ///
    /// Refuses a root reached through a symlink and a root on a network
    /// filesystem: both break the atomic-rename and containment assumptions
    /// every later guarantee rests on, and neither is worth a partial mode.
    pub fn open_with_limits(root: impl Into<PathBuf>, limits: StoreLimits) -> Result<Self> {
        let store = Self::open_unreconciled_with_limits(root, limits)?;
        store.reconcile_startup()?;
        Ok(store)
    }

    pub(crate) fn open_unreconciled_with_limits(
        root: impl Into<PathBuf>,
        limits: StoreLimits,
    ) -> Result<Self> {
        Ok(Self::open_unreconciled(root, |_| Ok(Some(limits)))?
            .expect("a fixed limit always opens the cache or returns an error"))
    }

    pub(crate) fn open_unreconciled(
        root: impl Into<PathBuf>,
        select_limits: impl FnOnce(&Path) -> Result<Option<StoreLimits>>,
    ) -> Result<Option<Self>> {
        let root = root.into();
        if !root.is_absolute() {
            bail!("cache root must be absolute: {}", root.display());
        }
        fsinfo::create_dir_all_without_links(&root)?;
        // Anchor everything below to the resolved root, so a symlink crossed on
        // the way in cannot make containment checks disagree with where bytes
        // actually land.
        let root = fs::canonicalize(&root)
            .with_context(|| format!("failed to resolve cache root {}", root.display()))?;
        if fsinfo::is_network_filesystem(&root).unwrap_or(false) {
            let name = fsinfo::filesystem_type_name(&root).unwrap_or_default();
            bail!(
                "{} is on an unsupported network filesystem ({name}); the disk cache requires local storage",
                root.display()
            );
        }
        let root_lock = acquire_root_lock(&root)?;
        fsinfo::restrict_to_owner(&root, 0o700)?;
        let Some(limits) = select_limits(&root)? else {
            return Ok(None);
        };
        for directory in [
            SEGMENT_DIR,
            MANIFEST_DIR,
            PREFIX_INDEX_DIR,
            PACK_DIR,
            PACK_INDEX_DIR,
        ] {
            let path = root.join(directory);
            fsinfo::refuse_symlinked_descendant(&root, &path)?;
            fs::create_dir_all(&path).with_context(|| {
                format!("failed to create {directory} dir under {}", root.display())
            })?;
            fsinfo::restrict_to_owner(&path, 0o700)?;
        }
        let packed = PackedSegmentStore::open(&root)?;
        Ok(Some(Self {
            root,
            limits: RwLock::new(limits),
            root_lock: Mutex::new(root_lock),
            admission: Mutex::new(()),
            reserved_inflight: AtomicU64::new(0),
            // Left invalid so the first read pays for one authoritative scan
            // of whatever the previous process left behind.
            usage_bytes: AtomicU64::new(0),
            usage_valid: AtomicBool::new(false),
            pins: Mutex::new(std::collections::BTreeMap::new()),
            evicted_manifests: AtomicU64::new(0),
            quarantined_objects: AtomicU64::new(0),
            inflight_segments: Mutex::new(std::collections::BTreeMap::new()),
            model_budget: ModelBudgetState::new(),
            packed,
            eviction_ranker: Arc::new(LruEvictionRanker),
        }))
    }

    pub fn with_eviction_ranker(mut self, ranker: Arc<dyn L3EvictionRanker>) -> Self {
        self.eviction_ranker = ranker;
        self
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn ensure_root_present(&self) -> Result<()> {
        fsinfo::refuse_symlink(&self.root)?;
        let lock_path = self.root.join(ROOT_LOCK_FILE);
        if self.root.exists() && lock_path.exists() {
            return Ok(());
        }
        let mut guard = self
            .root_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !self.root.exists() {
            fsinfo::create_dir_all_without_links(&self.root)?;
            fsinfo::restrict_to_owner(&self.root, 0o700)?;
        }
        if !lock_path.exists() {
            *guard = acquire_root_lock(&self.root)?;
        }
        Ok(())
    }

    pub fn limits(&self) -> StoreLimits {
        *self
            .limits
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The admission lock. Every usage figure, budget ledger change, manifest
    /// scan and eviction pass runs under it, so a writer never reads a
    /// half-applied commit or has its own in-flight reservation counted
    /// twice by a pass beside it.
    fn lock_admission(&self) -> MutexGuard<'_, ()> {
        self.admission
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Replace the live hard cap and filesystem reserve. Admission is paused
    /// while the pair changes, so a writer can never observe half of the new
    /// policy. Shrinking evicts inactive entries immediately; pinned entries
    /// remain valid and subsequent writes stay refused until usage fits.
    pub fn update_limits(&self, limits: StoreLimits) -> Result<StoreLimits> {
        let _admission = self.lock_admission();
        let mut current = self
            .limits
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let previous = *current;
        *current = limits;
        drop(current);
        if limits.budget_bytes > 0 {
            self.enforce_budget_to_model(limits.budget_bytes, None)?;
        }
        Ok(previous)
    }

    /// Repair incomplete or invalid state left by an interrupted writer before
    /// the manager exposes this root to any stage.
    pub fn reconcile_startup(&self) -> Result<StoreReconciliation> {
        let mut report = StoreReconciliation::default();
        for directory in [
            SEGMENT_DIR,
            MANIFEST_DIR,
            PREFIX_INDEX_DIR,
            PACK_DIR,
            PACK_INDEX_DIR,
        ] {
            report.removed_temporary_files = report
                .removed_temporary_files
                .saturating_add(remove_temporary_files(&self.root.join(directory))?);
        }

        for key in self.list_manifests()? {
            if self.validate_committed_manifest(&key).is_err()
                && let Ok(path) = self.validated_manifest_path(&key)
            {
                self.quarantine(&path)?;
                report.quarantined_manifests += 1;
            }
        }
        self.rebuild_packed_index()?;
        report.removed_prefix_links = self.remove_dangling_prefix_links()?;
        report.removed_orphan_bytes = self.collect_unreferenced_segments()?;
        Ok(report)
    }

    fn validate_committed_manifest(&self, key: &str) -> Result<()> {
        let manifest = self.load_manifest(key)?;
        if manifest.payload_digest != key {
            bail!(
                "manifest key {key} disagrees with payload digest {}",
                manifest.payload_digest
            );
        }
        let mut expected_offset = 0u64;
        let locations = self
            .packed
            .load_manifest_index(key, manifest.segments.len())?;
        for (position, (segment, location)) in manifest.segments.iter().zip(locations).enumerate() {
            if segment.index as usize != position || segment.offset != expected_offset {
                bail!("manifest {key} has invalid segment ordering");
            }
            self.validate_segment_ref(segment, location.as_ref())
                .with_context(|| format!("manifest {key} references a missing segment"))?;
            expected_offset = expected_offset
                .checked_add(segment.bytes)
                .context("manifest segment offsets overflow")?;
        }
        if expected_offset != manifest.total_bytes {
            bail!("manifest {key} does not tile its payload");
        }
        Ok(())
    }

    fn remove_dangling_prefix_links(&self) -> Result<u64> {
        // Files are about to be removed or rewritten in bulk.
        self.invalidate_usage();
        let root = self.root.join(PREFIX_INDEX_DIR);
        let mut removed = 0u64;
        for path in files_recursive(&root)? {
            let digest = match fsinfo::read_to_string_nofollow(&path) {
                Ok(value) => value,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) if error.kind() == std::io::ErrorKind::InvalidData => {
                    match fs::remove_file(&path) {
                        Ok(()) => removed += 1,
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                        Err(e) => return Err(e.into()),
                    }
                    continue;
                }
                Err(error) => return Err(error.into()),
            };
            let manifest_exists = !digest.is_empty()
                && self
                    .validated_manifest_path(&digest)
                    .ok()
                    .is_some_and(|manifest_path| {
                        fs::symlink_metadata(&manifest_path).is_ok_and(|metadata| {
                            !metadata.file_type().is_symlink() && metadata.is_file()
                        })
                    });
            if !manifest_exists {
                match fs::remove_file(&path) {
                    Ok(()) => removed += 1,
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error.into()),
                }
            }
        }
        Ok(removed)
    }

    fn segment_path(&self, digest: &str) -> PathBuf {
        self.root.join(SEGMENT_DIR).join(format!("{digest}.seg"))
    }

    fn validated_segment_path(&self, digest: &str) -> Result<PathBuf> {
        validate_store_key("segment digest", digest)?;
        Ok(self.segment_path(digest))
    }

    fn validate_segment_ref(
        &self,
        segment: &HandoffSegmentRef,
        location: Option<&packed::PackedSegmentLocation>,
    ) -> Result<()> {
        validate_store_key("segment digest", &segment.digest)?;
        if let Some(location) = location {
            return self.packed.validate(location, segment.bytes);
        }
        let path = self.validated_segment_path(&segment.digest)?;
        fsinfo::refuse_symlinked_descendant(&self.root, &path)?;
        let metadata = fs::symlink_metadata(&path)?;
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            bail!("segment {} is not a regular file", segment.digest);
        }
        if metadata.len() != segment.bytes {
            bail!("segment {} is truncated", segment.digest);
        }
        Ok(())
    }

    fn rebuild_packed_index(&self) -> Result<()> {
        let mut entries = Vec::new();
        for key in self.list_manifests()? {
            let Ok(manifest) = self.load_manifest(&key) else {
                continue;
            };
            let Ok(locations) = self
                .packed
                .load_manifest_index(&key, manifest.segments.len())
            else {
                continue;
            };
            entries.extend(manifest.segments.into_iter().zip(locations).filter_map(
                |(segment, location)| location.map(|location| (segment.digest, location)),
            ));
        }
        self.packed.rebuild(entries);
        Ok(())
    }

    fn manifest_path(&self, payload_digest: &str) -> PathBuf {
        self.root
            .join(MANIFEST_DIR)
            .join(format!("{payload_digest}.json"))
    }

    fn validated_manifest_path(&self, payload_digest: &str) -> Result<PathBuf> {
        validate_store_key("manifest key", payload_digest)?;
        Ok(self.manifest_path(payload_digest))
    }

    #[cfg(test)]
    fn namespace_dir(&self, namespace_key: &str) -> PathBuf {
        let key = namespace_key
            .strip_prefix("blake3:")
            .unwrap_or(namespace_key);
        self.root.join(PREFIX_INDEX_DIR).join(key)
    }

    fn validated_namespace_dir(&self, namespace_key: &str) -> Result<PathBuf> {
        let key = namespace_key
            .strip_prefix("blake3:")
            .unwrap_or(namespace_key);
        validate_store_key("namespace key", key)?;
        Ok(self.root.join(PREFIX_INDEX_DIR).join(key))
    }

    fn validated_prefix_entry_path(
        &self,
        namespace_key: &str,
        token_len: u64,
        prefix_key: &str,
    ) -> Result<PathBuf> {
        // Zero-padded length keeps directory listings sorted and lets the
        // lookup filter by length without parsing every name.
        let key = prefix_key.strip_prefix("blake3:").unwrap_or(prefix_key);
        validate_store_key("prefix key", key)?;
        Ok(self
            .validated_namespace_dir(namespace_key)?
            .join(format!("{token_len:012}-{key}.key")))
    }

    /// Bind a (namespace, token-length, prefix-hash) coordinate to a
    /// committed manifest. Entries at many lengths coexist, which is what
    /// makes longest-recorded-prefix lookup work: each spill is a complete
    /// state for its own length, and later, longer prompts find the longest
    /// spilled length that is a prefix of theirs.
    pub fn link_prefix(
        &self,
        namespace_key: &str,
        token_len: u64,
        prefix_key: &str,
        payload_digest: &str,
    ) -> Result<()> {
        validate_store_key("payload digest", payload_digest)?;
        let path = self.validated_prefix_entry_path(namespace_key, token_len, prefix_key)?;
        self.ensure_root_present()?;
        fsinfo::refuse_symlinked_descendant(&self.root, &path)?;
        let bytes = payload_digest.as_bytes();
        let replaced_bytes = fs::symlink_metadata(&path)
            .map(|metadata| metadata.len())
            .or_else(|error| {
                if error.kind() == std::io::ErrorKind::NotFound {
                    Ok(0)
                } else {
                    Err(error)
                }
            })?;
        let growth_bytes = (bytes.len() as u64).saturating_sub(replaced_bytes);
        // A prefix link belongs to no model's records: it is counted by the
        // node-wide budget alone.
        let reservation = match self.reserve_write(bytes.len() as u64, growth_bytes, None)? {
            Ok(reservation) => reservation,
            Err(refusal) => bail!("cannot store prefix link: {}", refusal.reason()),
        };
        let parent = path.parent().context("prefix entry has no parent")?;
        fsinfo::ensure_dir_under_root(&self.root, parent)?;
        // Replacement can shrink or grow the entry, so rescan rather than
        // trying to update the cached total from a racy pre-write stat.
        self.invalidate_usage();
        write_atomically_under(&self.root, &path, bytes)?;
        fsinfo::restrict_to_owner(&path, 0o600)?;
        drop(reservation);
        self.enforce_budget()?;
        Ok(())
    }

    /// Recorded token lengths for a namespace, longest first, deduplicated.
    pub fn recorded_prefix_lengths(&self, namespace_key: &str) -> Result<Vec<u64>> {
        let dir = self.validated_namespace_dir(namespace_key)?;
        fsinfo::refuse_symlinked_descendant(&self.root, &dir)?;
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error.into()),
        };
        let mut lengths = Vec::new();
        for entry in entries {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            let Some((length, _)) = name.split_once('-') else {
                continue;
            };
            if let Ok(length) = length.parse::<u64>() {
                lengths.push(length);
            }
        }
        lengths.sort_unstable_by(|a, b| b.cmp(a));
        lengths.dedup();
        Ok(lengths)
    }

    /// The manifest recorded at exactly (namespace, token-length,
    /// prefix-hash), pruning links whose manifest was evicted. Transient
    /// I/O errors are surfaced, not treated as absence, so a briefly
    /// unreadable disk cannot delete healthy links.
    pub fn manifest_for_prefix(
        &self,
        namespace_key: &str,
        token_len: u64,
        prefix_key: &str,
    ) -> Result<Option<HandoffManifest>> {
        let path = self.validated_prefix_entry_path(namespace_key, token_len, prefix_key)?;
        fsinfo::refuse_symlinked_descendant(&self.root, &path)?;
        let bytes = match fsinfo::read_file_nofollow(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let payload_digest = String::from_utf8(bytes).context("malformed prefix link")?;
        let Ok(manifest_path) = self.validated_manifest_path(&payload_digest) else {
            // A tampered .key targeting an invalid or traversal path must be
            // pruned without touching or quarantining anything outside root.
            let _ = fs::remove_file(&path);
            self.invalidate_usage();
            return Ok(None);
        };
        fsinfo::refuse_symlinked_descendant(&self.root, &manifest_path)?;
        match fsinfo::read_file_nofollow(&manifest_path) {
            Ok(bytes) => {
                let manifest = match decode_manifest(&payload_digest, &bytes) {
                    Ok(manifest) => manifest,
                    Err(_) => {
                        self.quarantine(&manifest_path)?;
                        let _ = fs::remove_file(&path);
                        self.invalidate_usage();
                        return Ok(None);
                    }
                };
                // A hit is a use. Recording it here is what makes eviction
                // least-recently-*used* rather than least-recently-written.
                self.touch_manifest(&payload_digest);
                Ok(Some(manifest))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                // The manifest was evicted after the link was written; only
                // this definite absence prunes the link.
                let _ = fs::remove_file(&path);
                self.invalidate_usage();
                Ok(None)
            }
            Err(error) => Err(error.into()),
        }
    }

    /// Content-addressed, idempotent put. Concurrent writers of the same
    /// bytes race benignly: both write temp files, both rename onto the same
    /// final path.
    ///
    /// Stores one segment, or reports why it was refused.
    ///
    /// A segment already present is a no-op that costs nothing and is always
    /// admitted: content addressing means the bytes on disk are the bytes
    /// being written, so re-putting cannot grow the store.
    pub fn put_segment(&self, bytes: &[u8]) -> Result<StoredSegment<'_>> {
        match self.try_put_segment(bytes)? {
            Ok(stored) => Ok(stored),
            Err(refusal) => bail!("cannot store segment: {}", refusal.reason()),
        }
    }

    /// As [`Self::put_segment`], returning the refusal rather than an error so
    /// callers can record a miss with its reason and carry on.
    pub fn try_put_segment(&self, bytes: &[u8]) -> Result<Result<StoredSegment<'_>, WriteRefusal>> {
        let digest = segment_digest(bytes);
        // Establish the GC hold before observing or publishing the file. This
        // closes the rename-to-hold window where a concurrent clear could see
        // an unreferenced segment and remove it before its manifest commits.
        let hold = self.hold_segment(&digest);
        self.ensure_root_present()?;
        let path = self.validated_segment_path(&digest)?;
        fsinfo::refuse_symlinked_descendant(&self.root, &path)?;
        let existing_matches = match fs::symlink_metadata(&path) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() || !metadata.is_file() {
                    bail!("segment {} is not a regular file", digest);
                }
                metadata.len() == bytes.len() as u64
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(error) => return Err(error.into()),
        };
        if existing_matches {
            return Ok(Ok(StoredSegment {
                digest,
                put: SegmentPut {
                    new: false,
                    bytes: bytes.len() as u64,
                },
                _hold: hold,
            }));
        }
        // Reserve before any temporary bytes exist on disk, so two writers
        // cannot both pass the check and together exceed the cap.
        let reservation = match self.reserve(bytes.len() as u64)? {
            Ok(reservation) => reservation,
            Err(refusal) => return Ok(Err(refusal)),
        };
        if let Err(error) = write_atomically_under(&self.root, &path, bytes)
            .and_then(|()| fsinfo::restrict_to_owner(&path, 0o600))
        {
            // A failed cleanup or a permissions failure may leave physical
            // bytes behind. Force the next admission to reconcile with disk.
            self.invalidate_usage();
            self.invalidate_model_usage();
            return Err(error);
        }
        self.add_usage_bytes(bytes.len() as u64);
        drop(reservation);
        Ok(Ok(StoredSegment {
            digest,
            put: SegmentPut {
                new: true,
                bytes: bytes.len() as u64,
            },
            _hold: hold,
        }))
    }

    /// Store one spill's logical segments in one immutable physical pack. The
    /// bytes count against the node-wide budget only; a write made on a
    /// model's behalf goes through [`Self::try_put_segments_for_model`] so
    /// its own cap applies as well.
    pub fn try_put_segments<'store>(
        &'store self,
        segments: &[&[u8]],
    ) -> Result<Result<Vec<StoredSegment<'store>>, WriteRefusal>> {
        Ok(self
            .try_put_segments_scoped(segments, None)?
            .map(|(stored, _charge)| stored))
    }

    /// As [`Self::try_put_segments`], on behalf of the model named by
    /// `model_identity`: the pack is admitted against that model's cap as
    /// well as the node-wide budget. The returned [`ModelCharge`] holds the
    /// pack against that cap until the manifest naming it is committed
    /// through [`Self::try_commit_with_model_charge`]; dropped without a
    /// commit, it releases the bytes and the model's usage is unchanged. A
    /// model without a budget is charged but never refused.
    pub fn try_put_segments_for_model<'store>(
        &'store self,
        segments: &[&[u8]],
        model_identity: &str,
    ) -> Result<Result<(Vec<StoredSegment<'store>>, ModelCharge<'store>), WriteRefusal>> {
        self.try_put_segments_scoped(segments, Some(model_identity))
    }

    fn try_put_segments_scoped<'store>(
        &'store self,
        segments: &[&[u8]],
        model: Option<&str>,
    ) -> Result<Result<(Vec<StoredSegment<'store>>, ModelCharge<'store>), WriteRefusal>> {
        self.ensure_root_present()?;
        let digests = segments
            .iter()
            .map(|bytes| segment_digest(bytes))
            .collect::<Vec<_>>();
        let holds = digests
            .iter()
            .map(|digest| self.hold_segment(digest))
            .collect::<Vec<_>>();
        let inputs = digests
            .iter()
            .zip(segments)
            .map(|(digest, bytes)| (digest.as_str(), *bytes))
            .collect::<Vec<_>>();
        let estimated = self.packed.estimated_new_bytes(&inputs);
        let reservation = match self.reserve_write(estimated, estimated, model)? {
            Ok(reservation) => reservation,
            Err(refusal) => return Ok(Err(refusal)),
        };
        let (packed, new_bytes) = match self.packed.write_batch(&inputs) {
            Ok(result) => result,
            Err(error) => {
                self.invalidate_usage();
                self.invalidate_model_usage();
                return Err(error);
            }
        };
        self.add_usage_bytes(new_bytes);
        // No manifest attributes the pack to the model until the caller's
        // commit, so the charge outlives the reservation: the pack stays
        // in flight against the model's cap until that commit settles it or
        // the charge is dropped. Only the pack this write published is the
        // charge's object; segments the store already held are not.
        let fresh: Vec<bool> = packed.iter().map(|stored| stored.new).collect();
        let charge_objects = self.charge_objects(&digests, &fresh, new_bytes);
        let charge = reservation.into_model_charge(charge_objects);
        let stored = digests
            .into_iter()
            .zip(holds)
            .zip(packed)
            .zip(segments)
            .map(|(((digest, hold), packed), bytes)| StoredSegment {
                digest,
                put: SegmentPut {
                    new: packed.new,
                    bytes: bytes.len() as u64,
                },
                _hold: hold,
            })
            .collect();
        Ok(Ok((stored, charge)))
    }

    pub fn has_segment(&self, digest: &str) -> bool {
        let Ok(path) = self.validated_segment_path(digest) else {
            return false;
        };
        fs::symlink_metadata(&path)
            .is_ok_and(|metadata| !metadata.file_type().is_symlink() && metadata.is_file())
            || self.packed.location(digest).is_some()
    }

    /// Read one segment, verifying its content digest.
    pub fn read_segment(&self, digest: &str) -> Result<Vec<u8>> {
        let path = self.validated_segment_path(digest)?;
        if let Some(location) = self.packed.location(digest) {
            let requests = [PackedReadRequest {
                digest,
                bytes: location.bytes,
                location: &location,
                output_offset: 0,
            }];
            let len = usize::try_from(location.bytes).context("segment exceeds usize")?;
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(len).with_context(|| {
                format!("segment {digest} exceeds memory capacity ({len} bytes)")
            })?;
            return match self.packed.append_many(&requests, &mut bytes, None) {
                Ok(()) => Ok(bytes),
                Err(failure) => {
                    if failure.error.is::<L3RestoreInvalidation>() {
                        let pack_path = self.packed.pack_path(&failure.pack_digest);
                        let _ = self.quarantine(&pack_path);
                    }
                    Err(failure.error)
                }
            };
        }
        fsinfo::refuse_symlinked_descendant(&self.root, &path)?;
        let bytes = match fsinfo::read_file_nofollow(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(L3RestoreInvalidation::corrupt(anyhow::anyhow!(
                    "missing segment {digest}: {error}"
                )));
            }
            Err(error) => {
                return Err(error).with_context(|| format!("failed to read segment {digest}"));
            }
        };
        if segment_digest(&bytes) != digest {
            self.quarantine(&path)?;
            return Err(L3RestoreInvalidation::corrupt(anyhow::anyhow!(
                "segment {digest} failed digest verification on read and was quarantined"
            )));
        }
        Ok(bytes)
    }

    /// Move a corrupt or truncated object out of the managed tree.
    ///
    /// A segment that fails verification can never become valid: every
    /// manifest referencing it is already a miss, and leaving it in place
    /// means paying to read and reject it again on the next hit. Quarantine
    /// keeps the bytes under `quarantine/` for inspection while taking them
    /// out of every lookup path.
    fn quarantine(&self, path: &Path) -> Result<()> {
        fsinfo::refuse_symlinked_descendant(&self.root, path)?;
        // Files are about to be removed or rewritten in bulk.
        self.invalidate_usage();
        self.invalidate_model_usage();
        let directory = self.root.join(QUARANTINE_DIR);
        fsinfo::ensure_dir_under_root(&self.root, &directory)?;
        let name = path
            .file_name()
            .context("quarantined path has no file name")?;
        self.quarantined_objects.fetch_add(1, Ordering::Relaxed);
        match fs::rename(path, directory.join(name)) {
            Ok(()) => Ok(()),
            // Losing the evidence beats serving corrupt state, so a failed
            // move falls back to removal.
            Err(_) => match fs::remove_file(path) {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
                Err(error) => {
                    Err(error).with_context(|| format!("failed to quarantine {}", path.display()))
                }
            },
        }
    }

    /// Commit a manifest. Fails unless every referenced segment is present
    /// with the recorded size and offsets tile the payload exactly — the
    /// completeness gate that makes partial state unloadable.
    pub fn commit(&self, manifest: &HandoffManifest) -> Result<()> {
        match self.try_commit(manifest)? {
            Ok(()) => Ok(()),
            Err(refusal) => bail!(
                "cannot commit manifest {}: {}",
                manifest.payload_digest,
                refusal.reason()
            ),
        }
    }

    /// As [`Self::commit`], preserving an admission refusal as structured
    /// state for the manager's effective-state contract.
    pub fn try_commit(&self, manifest: &HandoffManifest) -> Result<Result<(), WriteRefusal>> {
        self.commit_inner(manifest, true, None)
    }

    /// Commit a manifest transferred from a peer. As [`Self::try_commit`],
    /// except a chained record may land without its parent: the record is
    /// complete — it names every segment — and its key binds the whole
    /// segment list, so it loads without the parent, and the source may have
    /// evicted that parent. A parent the destination does hold is still
    /// verified against the chain.
    pub fn try_commit_transferred(
        &self,
        manifest: &HandoffManifest,
    ) -> Result<Result<(), WriteRefusal>> {
        self.commit_inner(manifest, false, None)
    }

    /// Commit a fetched manifest, failing on an admission refusal.
    pub fn commit_transferred(&self, manifest: &HandoffManifest) -> Result<()> {
        match self.try_commit_transferred(manifest)? {
            Ok(()) => Ok(()),
            Err(refusal) => bail!(
                "cannot commit manifest {}: {}",
                manifest.payload_digest,
                refusal.reason()
            ),
        }
    }

    /// As [`Self::try_commit`] for a write that holds the [`ModelCharge`]
    /// of the pack the manifest names. Once the manifest is durable the
    /// charge becomes the model's own bytes, settled under the same
    /// admission lock as the commit, so the pack is never both in flight and
    /// recorded, nor neither. Every other outcome leaves the charge with the
    /// caller, whose drop releases it: a write that does not commit counts
    /// no bytes against its model.
    pub fn try_commit_with_model_charge(
        &self,
        manifest: &HandoffManifest,
        charge: &mut ModelCharge<'_>,
    ) -> Result<Result<(), WriteRefusal>> {
        if let Some(model) = charge
            .model_identity()
            .filter(|model| *model != manifest.model_identity)
        {
            bail!(
                "model charge belongs to {model}, not to the manifest's {}",
                manifest.model_identity
            );
        }
        self.commit_inner(manifest, true, Some(charge))
    }

    fn commit_inner(
        &self,
        manifest: &HandoffManifest,
        require_parent: bool,
        mut charge: Option<&mut ModelCharge<'_>>,
    ) -> Result<Result<(), WriteRefusal>> {
        // Admission is held from the oversize checks through the eviction the
        // commit may trigger: every usage figure these steps read describes
        // one instant, and no scan beside this commit can count its
        // reservation both as reserved and as bytes on disk.
        let _admission = self.lock_admission();
        // The manifest and its prefix index are new files on disk.
        self.invalidate_usage();
        validate_store_key("manifest payload digest", &manifest.payload_digest)?;
        self.ensure_root_present()?;
        validate_manifest_compatibility(manifest)?;
        // A chained record inherits segments from its parent. The parent is
        // pinned before it is read and stays pinned until this manifest lands,
        // so eviction cannot remove the inherited segments mid-commit; only
        // the segments this record wrote are checked for presence. The pin is
        // taken on the key the chain names, since reading the parent first
        // would leave a window in which eviction removes it before the pin.
        let chained_parent = match manifest.chain.as_ref() {
            Some(chain) => {
                let parent_path = self.validated_manifest_path(&chain.parent_payload_digest)?;
                let parent_stored = fs::symlink_metadata(&parent_path)
                    .is_ok_and(|metadata| !metadata.file_type().is_symlink() && metadata.is_file());
                if require_parent || parent_stored {
                    let pin = self.pin(&chain.parent_payload_digest);
                    Some((load_chain_parent(self, manifest)?, pin))
                } else {
                    // A transferred record may land without its parent; see
                    // [`Self::try_commit_transferred`].
                    None
                }
            }
            None => None,
        };
        let _parent_pin = chained_parent.as_ref().map(|(_, pin)| pin);
        let mut expected_offset = 0u64;
        let locations = manifest
            .segments
            .iter()
            .map(|segment| self.packed.location(&segment.digest))
            .collect::<Vec<_>>();
        for (position, (segment, location)) in manifest.segments.iter().zip(&locations).enumerate()
        {
            if segment.index as usize != position {
                bail!(
                    "manifest segment order broken: index {} at position {position}",
                    segment.index
                );
            }
            if segment.offset != expected_offset {
                bail!(
                    "manifest segment {} offset {} does not tile payload (expected {expected_offset})",
                    segment.index,
                    segment.offset
                );
            }
            // Inherited segments are checked for presence like any other;
            // their bytes are never re-hashed here, assembly verifies them.
            self.validate_segment_ref(segment, location.as_ref())
                .with_context(|| {
                    format!(
                        "manifest references missing segment {} ({})",
                        segment.index, segment.digest
                    )
                })?;
            expected_offset = expected_offset
                .checked_add(segment.bytes)
                .context("manifest offsets overflow")?;
        }
        if expected_offset != manifest.total_bytes {
            bail!(
                "manifest segments cover {expected_offset} bytes but total_bytes is {}",
                manifest.total_bytes
            );
        }
        let limits = self.limits();
        if limits.budget_bytes > 0 && manifest.total_bytes > limits.budget_bytes {
            return Ok(Err(WriteRefusal::SkippedOversize));
        }
        if let Some(refusal) =
            self.model_refuses_oversize(Some(&manifest.model_identity), manifest.total_bytes)
        {
            return Ok(Err(refusal));
        }
        // Compact, not pretty: a 64-row window turns a long prefix into
        // thousands of segment refs, and eviction parses every manifest to
        // build its reference map. Indentation is pure cost on a file nobody
        // reads by hand.
        let serialized = serde_json::to_vec(manifest).context("failed to serialize manifest")?;
        let segment_digests = manifest
            .segments
            .iter()
            .map(|segment| segment.digest.clone())
            .collect::<Vec<_>>();
        let packed_index = self
            .packed
            .encode_manifest_index(&manifest.payload_digest, &segment_digests)?;
        // The manifest is what makes the segments loadable, so it is pinned
        // while it lands: eviction triggered by its own admission check must
        // not remove the entry being committed.
        let _pin = self.pin(&manifest.payload_digest);
        let manifest_path = self.validated_manifest_path(&manifest.payload_digest)?;
        fsinfo::refuse_symlinked_descendant(&self.root, &manifest_path)?;
        let replaced_bytes = fs::symlink_metadata(&manifest_path)
            .map(|metadata| metadata.len())
            .or_else(|error| {
                if error.kind() == std::io::ErrorKind::NotFound {
                    Ok(0)
                } else {
                    Err(error)
                }
            })?;
        let growth_bytes = (serialized.len() as u64).saturating_sub(replaced_bytes);
        let packed_index_path = self.packed.index_path(&manifest.payload_digest);
        let replaced_index_bytes = fs::symlink_metadata(&packed_index_path)
            .map(|metadata| metadata.len())
            .unwrap_or(0);
        let index_bytes = packed_index.as_ref().map_or(0, |bytes| bytes.len() as u64);
        let write_bytes = (serialized.len() as u64).saturating_add(index_bytes);
        let total_growth =
            growth_bytes.saturating_add(index_bytes.saturating_sub(replaced_index_bytes));
        // A manifest rewritten in place gives up its previous references for
        // its new ones. The model ledger prices that as the old record
        // leaving and the new one landing; a previous file it cannot parse
        // drops the ledger for the next model-capped write to reseed.
        let replaced_parses =
            replaced_bytes == 0 || self.load_manifest(&manifest.payload_digest).is_ok();
        let reservation = match self.reserve_write_locked(
            write_bytes,
            total_growth,
            Some(&manifest.model_identity),
        )? {
            Ok(reservation) => reservation,
            Err(refusal) => return Ok(Err(refusal)),
        };
        if let Some(index) = &packed_index {
            self.packed
                .publish_manifest_index(&manifest.payload_digest, index)?;
        } else {
            self.packed
                .remove_manifest_index(&manifest.payload_digest)?;
        }
        write_atomically_under(&self.root, &manifest_path, &serialized)?;
        fsinfo::restrict_to_owner(&manifest_path, 0o600)?;
        drop(reservation);
        // The manifest and its index are now the model's own bytes, and the
        // pack a charge held in flight becomes the model's in the same step.
        let settled = charge.as_mut().and_then(|charge| charge.take());
        let references = self.manifest_references(manifest);
        if !replaced_parses {
            self.invalidate_model_usage();
            if let Some((model, bytes, objects)) = &settled {
                self.settle_model_charge(model, *bytes, false, objects);
            }
        } else {
            if replaced_bytes > 0 {
                self.record_eviction(&manifest.payload_digest);
            }
            self.record_model_commit(
                manifest,
                total_growth,
                &references,
                settled
                    .as_ref()
                    .map(|(_, bytes, objects)| (*bytes, objects.as_slice())),
            );
        }
        self.enforce_budget_locked()?;
        Ok(Ok(()))
    }

    /// Record that an entry was used, so eviction can order by last use.
    /// Best-effort: a store on a read-only path still serves reads, and
    /// failing a restore because recency could not be recorded would trade a
    /// working cache for a bookkeeping detail.
    pub fn touch_manifest(&self, payload_digest: &str) {
        if let Ok(path) = self.validated_manifest_path(payload_digest)
            && fsinfo::refuse_symlinked_descendant(&self.root, &path).is_ok()
        {
            let _ = fsinfo::touch(&path);
        }
    }

    pub fn load_manifest(&self, payload_digest: &str) -> Result<HandoffManifest> {
        let path = self.validated_manifest_path(payload_digest)?;
        fsinfo::refuse_symlinked_descendant(&self.root, &path)?;
        let bytes = fsinfo::read_file_nofollow(&path)
            .with_context(|| format!("failed to read manifest {payload_digest}"))?;
        decode_manifest(payload_digest, &bytes)
    }

    /// Manifest keys, newest first by modification time.
    pub fn list_manifests(&self) -> Result<Vec<String>> {
        let entries = match fs::read_dir(self.root.join(MANIFEST_DIR)) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error.into()),
        };
        let mut manifests = Vec::new();
        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            if path.extension().is_none_or(|extension| extension != "json") {
                continue;
            }
            let Some(stem) = path
                .file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
            else {
                continue;
            };
            let modified = match entry.metadata().and_then(|metadata| metadata.modified()) {
                Ok(modified) => modified,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => return Err(error.into()),
            };
            manifests.push((modified, stem));
        }
        manifests.sort_by_key(|entry| std::cmp::Reverse(entry.0));
        Ok(manifests.into_iter().map(|(_, stem)| stem).collect())
    }

    /// Assemble the full payload for a manifest, verifying every segment
    /// digest and the tiling, then the whole-payload digest — or, for a
    /// chained record, its chain digest, which is recomputed from the new
    /// segments without reading the parent.
    pub fn assemble(&self, manifest: &HandoffManifest) -> Result<Vec<u8>> {
        validate_manifest_compatibility(manifest)?;
        validate_store_key("manifest payload digest", &manifest.payload_digest)?;
        let mut expected_offset = 0u64;
        for segment in &manifest.segments {
            validate_store_key("segment digest", &segment.digest)?;
            if segment.offset != expected_offset {
                return Err(L3RestoreInvalidation::corrupt(anyhow::anyhow!(
                    "segment {} offset {} does not match assembled length {expected_offset}",
                    segment.index,
                    segment.offset,
                )));
            }
            expected_offset = expected_offset
                .checked_add(segment.bytes)
                .context("assembled payload size overflows")
                .map_err(L3RestoreInvalidation::corrupt)?;
        }
        if expected_offset != manifest.total_bytes {
            return Err(L3RestoreInvalidation::corrupt(anyhow::anyhow!(
                "assembled {expected_offset} bytes but manifest records {}",
                manifest.total_bytes
            )));
        }
        let limits = self.limits();
        if limits.budget_bytes > 0 && manifest.total_bytes > limits.budget_bytes {
            return Err(L3RestoreInvalidation::corrupt(anyhow::anyhow!(
                "manifest payload size {} exceeds store budget {}",
                manifest.total_bytes,
                limits.budget_bytes
            )));
        }
        let total = usize::try_from(manifest.total_bytes)
            .context("payload exceeds usize")
            .map_err(L3RestoreInvalidation::corrupt)?;
        // A chained record is keyed by the digest of its chain, not by the
        // BLAKE3 of the assembled bytes, so only an unchained record is
        // hashed whole.
        let mut payload_hasher = manifest.chain.is_none().then(blake3::Hasher::new);
        let locations = self
            .packed
            .load_manifest_index(&manifest.payload_digest, manifest.segments.len())?;
        // Verify every segment's backing file/pack slice exists and has enough
        // bytes BEFORE reserving `total`, so a small forged manifest claiming a
        // huge payload (especially when `budget_bytes == 0`) fails immediately
        // without attempting a massive allocation.
        let mut pack_lengths = std::collections::HashMap::<&str, u64>::new();
        for (segment, location) in manifest.segments.iter().zip(&locations) {
            if let Some(location) = location.as_ref() {
                if location.bytes != segment.bytes {
                    return Err(L3RestoreInvalidation::corrupt(anyhow::anyhow!(
                        "packed segment {} length {} disagrees with manifest {}",
                        segment.digest,
                        location.bytes,
                        segment.bytes
                    )));
                }
                let end = location
                    .offset
                    .checked_add(segment.bytes)
                    .context("packed read range overflows")
                    .map_err(L3RestoreInvalidation::corrupt)?;
                let pack_len = match pack_lengths.get(location.pack_digest.as_str()) {
                    Some(&len) => len,
                    None => {
                        validate_store_key("pack digest", &location.pack_digest)
                            .map_err(L3RestoreInvalidation::corrupt)?;
                        let pack_path = self.packed.pack_path(&location.pack_digest);
                        fsinfo::refuse_symlinked_descendant(&self.root, &pack_path)?;
                        let metadata = match fs::symlink_metadata(&pack_path) {
                            Ok(metadata) => metadata,
                            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                                self.invalidate_usage();
                                return Err(L3RestoreInvalidation::corrupt(anyhow::anyhow!(
                                    "missing pack {}: {error}",
                                    location.pack_digest
                                )));
                            }
                            Err(error) => {
                                return Err(error).with_context(|| {
                                    format!("failed to stat pack {}", location.pack_digest)
                                });
                            }
                        };
                        if metadata.file_type().is_symlink() || !metadata.is_file() {
                            self.invalidate_usage();
                            return Err(L3RestoreInvalidation::corrupt(anyhow::anyhow!(
                                "pack {} is not a regular file",
                                location.pack_digest
                            )));
                        }
                        let len = metadata.len();
                        pack_lengths.insert(location.pack_digest.as_str(), len);
                        len
                    }
                };
                if end > pack_len {
                    let pack_path = self.packed.pack_path(&location.pack_digest);
                    let _ = self.quarantine(&pack_path);
                    return Err(L3RestoreInvalidation::corrupt(anyhow::anyhow!(
                        "packed segment {} range {}..{} exceeds pack {} length {pack_len}",
                        segment.digest,
                        location.offset,
                        end,
                        location.pack_digest
                    )));
                }
            } else {
                let seg_path = self.validated_segment_path(&segment.digest)?;
                fsinfo::refuse_symlinked_descendant(&self.root, &seg_path)?;
                let metadata = match fs::symlink_metadata(&seg_path) {
                    Ok(metadata) => metadata,
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                        self.invalidate_usage();
                        return Err(L3RestoreInvalidation::corrupt(anyhow::anyhow!(
                            "missing segment {}: {error}",
                            segment.digest
                        )));
                    }
                    Err(error) => {
                        return Err(error)
                            .with_context(|| format!("failed to stat segment {}", segment.digest));
                    }
                };
                if metadata.file_type().is_symlink() || !metadata.is_file() {
                    self.invalidate_usage();
                    return Err(L3RestoreInvalidation::corrupt(anyhow::anyhow!(
                        "segment {} is not a regular file",
                        segment.digest
                    )));
                }
                if metadata.len() != segment.bytes {
                    self.invalidate_usage();
                    return Err(L3RestoreInvalidation::corrupt(anyhow::anyhow!(
                        "segment {} length {} disagrees with manifest {}",
                        segment.digest,
                        metadata.len(),
                        segment.bytes
                    )));
                }
            }
        }
        let mut payload = Vec::new();
        payload.try_reserve_exact(total).map_err(|error| {
            L3RestoreInvalidation::corrupt(anyhow::anyhow!(
                "cannot reserve {total} bytes for manifest payload: {error}"
            ))
        })?;
        let mut packed_requests = Vec::new();
        for (segment, location) in manifest.segments.iter().zip(&locations) {
            if let Some(location) = location.as_ref() {
                packed_requests.push(PackedReadRequest {
                    digest: &segment.digest,
                    bytes: segment.bytes,
                    location,
                    output_offset: segment.offset,
                });
            } else {
                self.append_packed(&packed_requests, &mut payload, payload_hasher.as_mut())?;
                packed_requests.clear();
                let bytes = self.read_segment(&segment.digest)?;
                if let Some(hasher) = payload_hasher.as_mut() {
                    hasher.update(&bytes);
                }
                payload.extend_from_slice(&bytes);
            }
        }
        self.append_packed(&packed_requests, &mut payload, payload_hasher.as_mut())?;
        if payload.len() != total {
            return Err(L3RestoreInvalidation::corrupt(anyhow::anyhow!(
                "assembled {} bytes but manifest records {total}",
                payload.len()
            )));
        }
        match payload_hasher {
            Some(hasher) => {
                let actual_wire = hasher.finalize().to_hex().to_string();
                match manifest.wire_digest.as_deref() {
                    Some(expected_wire) => {
                        if actual_wire != expected_wire {
                            return Err(L3RestoreInvalidation::corrupt(anyhow::anyhow!(
                                "assembled payload failed wire digest verification"
                            )));
                        }
                        let expected_key = unchained_manifest_digest(manifest, expected_wire)
                            .map_err(L3RestoreInvalidation::corrupt)?;
                        if expected_key != manifest.payload_digest {
                            return Err(L3RestoreInvalidation::corrupt(anyhow::anyhow!(
                                "manifest metadata failed manifest key verification"
                            )));
                        }
                    }
                    None => {
                        if actual_wire != manifest.payload_digest {
                            return Err(L3RestoreInvalidation::corrupt(anyhow::anyhow!(
                                "assembled payload failed manifest digest verification"
                            )));
                        }
                    }
                }
            }
            None => manifest
                .validate_chain()
                .map_err(L3RestoreInvalidation::corrupt)?,
        }
        Ok(payload)
    }

    fn append_packed(
        &self,
        requests: &[PackedReadRequest<'_>],
        payload: &mut Vec<u8>,
        payload_hasher: Option<&mut blake3::Hasher>,
    ) -> Result<()> {
        match self.packed.append_many(requests, payload, payload_hasher) {
            Ok(()) => Ok(()),
            Err(failure) => {
                if failure.error.is::<L3RestoreInvalidation>() {
                    let path = self.packed.pack_path(&failure.pack_digest);
                    let _ = self.quarantine(&path);
                }
                Err(failure.error)
            }
        }
    }

    pub fn segment_footprint_bytes(&self) -> Result<u64> {
        Ok(directory_bytes(&self.root.join(SEGMENT_DIR))?
            .saturating_add(self.packed.footprint_bytes()?))
    }

    /// Every byte the store manages: committed segments, the manifests that
    /// make them loadable, the prefix index that finds them, and capacity
    /// reserved by writes in flight.
    ///
    /// The budget is a physical cap on the cache root, so it has to count the
    /// bookkeeping too. Counting segments alone lets a store with many small
    /// entries sit well over its stated cap in manifests and index files.
    pub fn managed_usage_bytes(&self) -> Result<u64> {
        let on_disk = if self.usage_valid.load(Ordering::Acquire) {
            self.usage_bytes.load(Ordering::Acquire)
        } else {
            self.rescan_usage_bytes()?
        };
        Ok(on_disk.saturating_add(self.reserved_inflight.load(Ordering::Acquire)))
    }

    /// Stat every managed file and adopt the result as the running total.
    fn rescan_usage_bytes(&self) -> Result<u64> {
        let mut total = directory_bytes(&self.root.join(SEGMENT_DIR))?;
        total = total.saturating_add(self.packed.footprint_bytes()?);
        total = total.saturating_add(self.packed.index_footprint_bytes()?);
        total = total.saturating_add(directory_bytes(&self.root.join(MANIFEST_DIR))?);
        total = total.saturating_add(directory_bytes_recursive(
            &self.root.join(PREFIX_INDEX_DIR),
        )?);
        total = total.saturating_add(directory_bytes_recursive(&self.root.join(QUARANTINE_DIR))?);
        self.usage_bytes.store(total, Ordering::Release);
        self.usage_valid.store(true, Ordering::Release);
        Ok(total)
    }

    /// Drop the cached total. Every mutation that is not a plain segment put
    /// goes through here, so the next read rescans rather than trusting a
    /// figure that a bulk removal or rewrite may have invalidated.
    fn invalidate_usage(&self) {
        self.usage_valid.store(false, Ordering::Release);
    }

    /// Account for bytes a segment put just added, keeping the hot path free
    /// of a rescan. A no-op while the total is already known to be stale.
    fn add_usage_bytes(&self, bytes: u64) {
        if self.usage_valid.load(Ordering::Acquire) {
            self.usage_bytes.fetch_add(bytes, Ordering::AcqRel);
        }
    }

    /// Reserve capacity for `bytes` about to be written.
    ///
    /// Reservation happens before any temporary payload bytes exist on disk,
    /// so the cap and the free-space reserve hold even while several writers
    /// are mid-write. The returned guard releases the reservation on drop,
    /// including on the error paths.
    pub fn reserve(&self, bytes: u64) -> Result<Result<Reservation<'_>, WriteRefusal>> {
        self.reserve_write(bytes, bytes, None)
    }

    /// Reserve free space for the temporary write and budget capacity only
    /// for its projected net growth. Replacements need room for a complete
    /// temporary file, but charging their full size against the cache cap
    /// would evict healthy entries even when the final file has the same size.
    ///
    /// `model` names the model the bytes are written for, when the caller
    /// knows it: the write is then admitted against that model's cap too,
    /// evicting only that model's own records. A write that names no model is
    /// subject to the node-wide budget alone.
    fn reserve_write(
        &self,
        write_bytes: u64,
        growth_bytes: u64,
        model: Option<&str>,
    ) -> Result<Result<Reservation<'_>, WriteRefusal>> {
        let _admission = self.lock_admission();
        self.reserve_write_locked(write_bytes, growth_bytes, model)
    }

    /// As [`Self::reserve_write`], for a caller that holds `admission` across
    /// a longer sequence, such as a manifest commit that keeps its
    /// reservation until the file is durable.
    fn reserve_write_locked(
        &self,
        write_bytes: u64,
        growth_bytes: u64,
        model: Option<&str>,
    ) -> Result<Result<Reservation<'_>, WriteRefusal>> {
        let limits = self.limits();
        if limits.budget_bytes > 0 && growth_bytes > limits.budget_bytes {
            return Ok(Err(WriteRefusal::SkippedOversize));
        }
        if let Some(refusal) = self.model_refuses_oversize(model, growth_bytes) {
            return Ok(Err(refusal));
        }
        let available = fsinfo::available_bytes(&self.root)?;
        if available.saturating_sub(write_bytes) < limits.minimum_free_bytes {
            return Ok(Err(WriteRefusal::ReadOnlyLowSpace));
        }
        // Before the node-wide pass, so a model over its own cap gives up its
        // own least recently used records first and the others' only when the
        // node as a whole is over budget.
        if let Err(refusal) = self.admit_model_write(model, growth_bytes)? {
            return Ok(Err(refusal));
        }
        if limits.budget_bytes > 0 {
            let used = self.managed_usage_bytes()?;
            if used.saturating_add(growth_bytes) > limits.budget_bytes {
                // Make room from inactive entries before refusing: a full
                // cache is the normal steady state, not an error. Clear to the
                // low-water mark, or further when this write alone needs more.
                let target = self
                    .low_water_bytes()
                    .min(limits.budget_bytes.saturating_sub(growth_bytes));
                self.enforce_budget_to_model(target, None)?;
                // Never refuse on a cached figure: rescan so an incremental
                // total that has drifted low cannot turn a writable cache into
                // a reported InsufficientSpace.
                let used = self
                    .rescan_usage_bytes()?
                    .saturating_add(self.reserved_inflight.load(Ordering::Acquire));
                if used.saturating_add(growth_bytes) > limits.budget_bytes {
                    return Ok(Err(WriteRefusal::InsufficientSpace));
                }
            }
        }
        self.reserved_inflight
            .fetch_add(growth_bytes, Ordering::AcqRel);
        let model = model.map(str::to_owned);
        if let Some(model) = &model {
            self.charge_model_inflight(model, growth_bytes);
        }
        Ok(Ok(Reservation {
            store: self,
            bytes: growth_bytes,
            model,
        }))
    }

    /// Pin a manifest for the duration of a read or write. Eviction, prune
    /// and clear all skip pinned entries, so an in-progress restore never has
    /// its segments removed underneath it.
    pub fn pin(&self, payload_digest: &str) -> ManifestPin<'_> {
        let mut pins = self
            .pins
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *pins.entry(payload_digest.to_string()).or_insert(0) += 1;
        ManifestPin {
            store: self,
            key: payload_digest.to_string(),
        }
    }

    pub(crate) fn is_pinned(&self, payload_digest: &str) -> bool {
        self.pins
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(payload_digest)
            .is_some_and(|count| *count > 0)
    }

    /// Remove one manifest unless it is pinned. The pin check and the file
    /// removal share the pin map's lock, so a commit cannot pin the manifest
    /// between the check and the unlink: a chained commit pins its parent for
    /// its own write, and eviction that raced that pin would otherwise collect
    /// the inherited segments the child is about to publish against. Returns
    /// the manifest and packed-index bytes removed, or `None` for a pinned or
    /// already-absent manifest. `count_eviction` moves the removal counter
    /// that telemetry publishes as budget evictions; an operator clear passes
    /// false because nothing about pool pressure selected the record.
    pub(super) fn remove_manifest_if_unpinned(
        &self,
        key: &str,
        context: &str,
        count_eviction: bool,
    ) -> Result<Option<(u64, u64)>> {
        let pins = self
            .pins
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if pins.get(key).is_some_and(|count| *count > 0) {
            return Ok(None);
        }
        let path = self.validated_manifest_path(key)?;
        let manifest_bytes = fs::symlink_metadata(&path)
            .map(|metadata| metadata.len())
            .unwrap_or(0);
        self.invalidate_usage();
        match fs::remove_file(&path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => {
                return Err(error).with_context(|| format!("{context} {key}"));
            }
        }
        let index_bytes = self.packed.remove_manifest_index(key)?;
        if count_eviction {
            self.evicted_manifests.fetch_add(1, Ordering::Relaxed);
        }
        Ok(Some((manifest_bytes, index_bytes)))
    }

    /// Unlink a single unpinned corrupt manifest and its packed index under
    /// the admission lock without scanning the store for unreferenced
    /// segments. Dangling links and segments are reclaimed on normal GC.
    pub(crate) fn unlink_manifest_if_unpinned(&self, key: &str) -> Result<bool> {
        let _admission = self.lock_admission();
        let removed = self
            .remove_manifest_if_unpinned(key, "failed to invalidate corrupt manifest", true)?
            .is_some();
        if removed {
            self.invalidate_model_usage();
        }
        Ok(removed)
    }

    /// Remove the requested inactive manifests and collect physical objects
    /// that become unreferenced. Missing and pinned keys are skipped. This is
    /// the commit side of an external eviction policy; the store's own LRU
    /// reservation remains the hard-budget fallback.
    pub(crate) fn evict_manifest_keys(&self, keys: &[String]) -> Result<Vec<String>> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let _admission = self.lock_admission();
        self.invalidate_usage();
        self.invalidate_model_usage();
        let mut removed = Vec::new();
        for key in keys {
            if self
                .remove_manifest_if_unpinned(key, "failed to evict selected manifest", true)?
                .is_some()
            {
                removed.push(key.clone());
            }
        }
        if !removed.is_empty() {
            self.remove_dangling_prefix_links()?;
            self.collect_unreferenced_segments_locked()?;
        }
        Ok(removed)
    }

    /// What the store holds right now, for the status contract.
    pub fn usage(&self) -> Result<StoreUsage> {
        let limits = self.limits();
        let manifests = self.list_manifests()?;
        let mut segments = std::collections::HashSet::new();
        for key in &manifests {
            if let Ok(manifest) = self.load_manifest(key) {
                for segment in manifest.segments {
                    segments.insert(segment.digest);
                }
            }
        }
        Ok(StoreUsage {
            budget_bytes: limits.budget_bytes,
            used_bytes: self.managed_usage_bytes()?,
            reserved_inflight_bytes: self.reserved_inflight.load(Ordering::Acquire),
            filesystem_available_bytes: fsinfo::available_bytes(&self.root)?,
            minimum_free_bytes: limits.minimum_free_bytes,
            manifests: manifests.len() as u64,
            unique_segments: segments.len() as u64,
            evicted_manifests: self.evicted_manifests.load(Ordering::Relaxed),
            quarantined_objects: self.quarantined_objects.load(Ordering::Relaxed),
        })
    }

    /// Namespaces with at least one indexed prefix. Each namespace is one
    /// numerical identity (model, layout, layer range, load mode), so this is
    /// how many distinct configurations the root currently serves.
    pub fn namespace_count(&self) -> Result<u64> {
        let entries = match fs::read_dir(self.root.join(PREFIX_INDEX_DIR)) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(error) => return Err(error.into()),
        };
        let mut count = 0u64;
        for entry in entries {
            if entry?.file_type()?.is_dir() {
                count += 1;
            }
        }
        Ok(count)
    }

    /// Evict least-recently-used manifests and collect unreferenced segments
    /// until managed usage fits the budget. Returns bytes freed.
    ///
    /// Recency is last *use*, not last write: reads touch their manifest, so a
    /// prefix that is hit constantly but never re-recorded is the last thing
    /// evicted rather than the first.
    pub fn enforce_budget(&self) -> Result<u64> {
        let _admission = self.lock_admission();
        self.enforce_budget_locked()
    }

    /// As [`Self::enforce_budget`] for a caller that holds `admission`.
    fn enforce_budget_locked(&self) -> Result<u64> {
        let limits = self.limits();
        if limits.budget_bytes == 0 {
            return Ok(0);
        }
        // Over the cap, evict below it: the pass is expensive enough that
        // paying it once per headroom refill beats paying it per commit.
        if self.managed_usage_bytes()? <= limits.budget_bytes {
            return Ok(0);
        }
        self.enforce_budget_to_model(self.low_water_bytes(), None)
    }

    /// The level eviction drops to once it runs.
    fn low_water_bytes(&self) -> u64 {
        self.limits().low_water_bytes().unwrap_or_default()
    }

    /// Evict until managed usage is at or below `target_bytes`. Callers hold
    /// `admission` unless they prune on the operator's behalf, which no
    /// writer races.
    ///
    /// Single pass regardless of how many manifests evict: usage, the manifest
    /// list and the reference map are each scanned once, eviction runs against
    /// the in-memory model, and one final GC removes what became unreferenced.
    /// Pinned manifests are never evicted, so an in-flight read or write keeps
    /// its state loadable even under pressure. The injected ranker orders the
    /// victims, LRU follows for anything it left out, and a chain leaves from
    /// its tip: a record whose descendant is not a victim stays. Each
    /// manifest removed is priced against its model's ledger, so the
    /// per-model figures stay exact without a rescan.
    pub fn enforce_budget_to(&self, target_bytes: u64) -> Result<u64> {
        let _admission = self.lock_admission();
        self.enforce_budget_to_model(target_bytes, None)
    }

    fn enforce_budget_to_model(
        &self,
        target_bytes: u64,
        model_identity: Option<&str>,
    ) -> Result<u64> {
        let usage_before = self.managed_usage_bytes()?;
        if usage_before <= target_bytes {
            return Ok(0);
        }
        let keys = self.list_manifests()?;
        let mut manifests = Vec::with_capacity(keys.len());
        let mut reference_counts: std::collections::HashMap<String, (usize, u64)> =
            std::collections::HashMap::new();
        // Which records extend which, over every record in the root.
        let mut children: std::collections::HashMap<String, Vec<String>> =
            std::collections::HashMap::new();
        for key in &keys {
            let manifest = match self.load_manifest(key) {
                Ok(manifest) => manifest,
                Err(error) if is_not_found(&error) => continue,
                Err(error) => {
                    return Err(error).with_context(|| {
                        format!("failed to build eviction reference map from manifest {key}")
                    });
                }
            };
            if let Some(chain) = &manifest.chain {
                children
                    .entry(chain.parent_payload_digest.clone())
                    .or_default()
                    .push(manifest.payload_digest.clone());
            }
            let locations = self
                .packed
                .load_manifest_index(key, manifest.segments.len())
                .unwrap_or_else(|_| vec![None; manifest.segments.len()]);
            for (segment, location) in manifest.segments.iter().zip(&locations) {
                let (object, bytes) = location.as_ref().map_or_else(
                    || (segment.digest.clone(), segment.bytes),
                    |location| {
                        (
                            format!("pack:{}", location.pack_digest),
                            fs::metadata(self.packed.pack_path(&location.pack_digest))
                                .map(|metadata| metadata.len())
                                .unwrap_or(0),
                        )
                    },
                );
                let entry = reference_counts.entry(object).or_insert((0, bytes));
                entry.0 += 1;
            }
            manifests.push((manifest, locations));
        }
        let manifest_count = manifests.len();
        let mut candidates = Vec::new();
        let mut eligible_lru = Vec::new();
        let mut by_digest = std::collections::HashMap::with_capacity(manifest_count);
        for (idx, (manifest, locations)) in manifests.into_iter().enumerate() {
            let eligible = !self.is_pinned(&manifest.payload_digest)
                && model_identity.is_none_or(|identity| manifest.model_identity == identity);
            if eligible {
                let digest = manifest.payload_digest.clone();
                candidates.push(L3EvictionCandidate {
                    payload_digest: digest.clone(),
                    model_identity: manifest.model_identity.clone(),
                    payload_bytes: manifest.total_bytes,
                    token_count: manifest.token_count,
                    // `list_manifests` returns newest first, oldest last; rank 0 is oldest.
                    recency_rank: (manifest_count - 1 - idx) as u64,
                    chain_depth: manifest.chain_depth(),
                });
                eligible_lru.push(digest.clone());
                by_digest.insert(digest, (manifest, locations));
            }
        }
        // `manifests` is newest-first; reversing gives oldest-first LRU fallback order.
        eligible_lru.reverse();
        self.eviction_ranker.rank_victims(&mut candidates);
        // The ranked order first, then LRU for anything a faulty ranker left
        // out; a chain leaves from its tip, and a record whose descendant is
        // not a victim stays.
        let mut victim_order: Vec<String> = candidates
            .iter()
            .map(|candidate| candidate.payload_digest.clone())
            .collect();
        for digest in &eligible_lru {
            if !victim_order.contains(digest) {
                victim_order.push(digest.clone());
            }
        }
        let order: Vec<&str> = victim_order.iter().map(String::as_str).collect();
        let (order, _held) = evict_chains_from_their_tips(&order, &|digest| {
            children.get(digest).cloned().unwrap_or_default()
        });
        let mut freeable = usage_before;
        let mut evicted_any = false;
        for digest in order {
            if freeable <= target_bytes {
                break;
            }
            let Some((evicted, locations)) = by_digest.remove(digest) else {
                continue;
            };
            let Some((manifest_bytes, index_bytes)) =
                self.remove_manifest_if_unpinned(digest, "failed to evict manifest", true)?
            else {
                continue;
            };
            freeable = freeable
                .saturating_sub(manifest_bytes)
                .saturating_sub(index_bytes);
            // The record and its references left the root: the model ledger
            // carries that exactly, an object leaving a model's share only
            // when this was its last reference.
            self.record_eviction(&evicted.payload_digest);
            for (segment, location) in evicted.segments.iter().zip(locations) {
                let object = location.map_or_else(
                    || segment.digest.clone(),
                    |location| format!("pack:{}", location.pack_digest),
                );
                if let Some(entry) = reference_counts.get_mut(&object) {
                    entry.0 = entry.0.saturating_sub(1);
                    if entry.0 == 0 {
                        freeable = freeable.saturating_sub(entry.1);
                    }
                }
            }
            evicted_any = true;
        }
        if !evicted_any {
            self.remove_dangling_prefix_links()?;
            self.collect_unreferenced_segments_locked()?;
            let usage_after = self.managed_usage_bytes()?;
            return Ok(usage_before.saturating_sub(usage_after));
        }
        self.remove_dangling_prefix_links()?;
        self.collect_unreferenced_segments_locked()?;
        let usage_after = self.managed_usage_bytes()?;
        Ok(usage_before.saturating_sub(usage_after))
    }

    /// Evict least-recently-used inactive manifests until managed usage fits
    /// `target_bytes`. The user-facing prune: it never removes an active
    /// entry, and it reports what it actually freed rather than what it
    /// intended to.
    pub fn prune_to(&self, target_bytes: u64) -> Result<u64> {
        let _admission = self.lock_admission();
        self.enforce_budget_to_model(target_bytes, None)
    }

    pub(crate) fn prune_model_to(&self, model_identity: &str, target_bytes: u64) -> Result<u64> {
        let _admission = self.lock_admission();
        self.enforce_budget_to_model(target_bytes, Some(model_identity))
    }

    /// Remove every manifest that is not pinned, then collect the segments
    /// that became unreferenced. Returns bytes freed.
    ///
    /// Requests in flight keep serving: clearing removes stored state, and a
    /// miss falls back to cold prefill.
    pub fn clear(&self) -> Result<u64> {
        self.clear_model_inner(None)
    }

    pub(crate) fn clear_model(&self, model_identity: &str) -> Result<u64> {
        self.clear_model_inner(Some(model_identity))
    }

    fn clear_model_inner(&self, model_identity: Option<&str>) -> Result<u64> {
        let _admission = self.lock_admission();
        // Files are about to be removed or rewritten in bulk.
        self.invalidate_usage();
        self.invalidate_model_usage();
        let before = self.managed_usage_bytes()?;
        for key in self.list_manifests()? {
            if self.is_pinned(&key) {
                continue;
            }
            if let Some(model_identity) = model_identity {
                let manifest = match self.load_manifest(&key) {
                    Ok(manifest) => manifest,
                    Err(error) if is_not_found(&error) => continue,
                    Err(error) => {
                        return Err(error).with_context(|| {
                            format!("failed to inspect manifest {key} while clearing model state")
                        });
                    }
                };
                if manifest.model_identity != model_identity {
                    continue;
                }
            }
            self.remove_manifest_if_unpinned(&key, "failed to clear manifest", false)?;
        }
        self.remove_dangling_prefix_links()?;
        self.collect_unreferenced_segments_locked()?;
        let after = self.managed_usage_bytes()?;
        Ok(before.saturating_sub(after))
    }

    fn hold_segment(&self, digest: &str) -> SegmentHold<'_> {
        let mut holds = self
            .inflight_segments
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *holds.entry(digest.to_string()).or_insert(0) += 1;
        SegmentHold {
            store: self,
            digest: digest.to_string(),
        }
    }

    /// Remove segments referenced by no manifest. Returns bytes freed.
    pub fn collect_unreferenced_segments(&self) -> Result<u64> {
        let _admission = self.lock_admission();
        self.collect_unreferenced_segments_locked()
    }

    pub(super) fn collect_unreferenced_segments_locked(&self) -> Result<u64> {
        // Files are about to be removed or rewritten in bulk.
        self.invalidate_usage();
        let mut referenced = std::collections::HashSet::new();
        let mut live_manifests = std::collections::HashSet::new();
        let manifest_keys = self.list_manifests()?;
        for key in manifest_keys {
            let manifest = match self.load_manifest(&key) {
                Ok(manifest) => manifest,
                Err(error) if is_not_found(&error) => continue,
                Err(error) => {
                    return Err(error).with_context(|| {
                        format!("failed to build GC reference map from manifest {key}")
                    });
                }
            };
            live_manifests.insert(key);
            for segment in manifest.segments {
                referenced.insert(segment.digest);
            }
        }
        let mut freed = 0u64;
        let held = self
            .inflight_segments
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .keys()
            .cloned()
            .collect::<std::collections::HashSet<_>>();
        match fs::read_dir(self.root.join(SEGMENT_DIR)) {
            Ok(entries) => {
                for entry in entries {
                    let entry = entry?;
                    let path = entry.path();
                    if path.extension().is_none_or(|extension| extension != "seg") {
                        continue;
                    }
                    let Some(stem) = path
                        .file_stem()
                        .map(|stem| stem.to_string_lossy().into_owned())
                    else {
                        continue;
                    };
                    if !referenced.contains(&stem) && !held.contains(&stem) {
                        let len = match entry.metadata() {
                            Ok(metadata) => metadata.len(),
                            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                            Err(error) => return Err(error.into()),
                        };
                        match fs::remove_file(&path) {
                            Ok(()) => freed = freed.saturating_add(len),
                            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                            Err(error) => {
                                return Err(error)
                                    .with_context(|| format!("failed to collect segment {stem}"));
                            }
                        }
                    }
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        freed = freed.saturating_add(self.packed.remove_orphan_indexes(&live_manifests)?);
        freed = freed.saturating_add(self.packed.remove_orphan_packs(&referenced, || {
            self.inflight_segments
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .keys()
                .cloned()
                .collect()
        })?);
        Ok(freed)
    }
}

/// Refuse a manifest whose payload codec this build cannot decode, before any
/// segment is read or reassembled. Keeps unknown codecs from being committed
/// (nothing unassemblable is ever persisted) and from being assembled (an
/// unknown codec is a miss, never a silent misinterpretation of the bytes). A
/// missing identity is treated as unsupported, not defaulted to raw.
fn reject_unsupported_codec(manifest: &HandoffManifest) -> Result<()> {
    match manifest.codec.as_ref() {
        Some(codec) if codec.is_supported() => Ok(()),
        Some(codec) => bail!(
            "manifest {} uses unsupported codec {}/{}",
            manifest.payload_digest,
            codec.name,
            codec.version
        ),
        None => bail!(
            "manifest {} has no codec identity; this build requires an explicit codec",
            manifest.payload_digest
        ),
    }
}

/// Versions this build can read and write: the current chained format, the
/// per-segment format it extended, and the two legacy formats (pre-codec and
/// payload-level-codec).
fn manifest_version_is_supported(version: u32) -> bool {
    version == MANIFEST_VERSION
        || version == LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION
        || version == LEGACY_MANIFEST_VERSION
        || version == LEGACY_PAYLOAD_CODEC_MANIFEST_VERSION
}

/// Whether a format version stamps codec identity on every segment. Native KV
/// and CacheGen segments exist only at these versions.
fn per_segment_identity_version(version: u32) -> bool {
    version == MANIFEST_VERSION || version == LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION
}

/// Human name of the KV representation a lossy archive codec stores.
fn archive_kv_label(codec: KvArchiveCodec) -> &'static str {
    match codec {
        KvArchiveCodec::CacheGen => "CacheGen KV",
        KvArchiveCodec::TurboQuant => "TurboQuant KV",
    }
}

/// Reject a manifest whose segment codec identities this build cannot decode,
/// before any segment is read or reassembled. Also enforces the per-segment
/// negotiation contract: every identity must be internally consistent with
/// the stored bytes it covers, and a mixed manifest must name the payload
/// codec that describes the assembled whole. Positional errors name the
/// segment index so the offending ref is identifiable in the message.
fn reject_unsupported_segment_codecs(manifest: &HandoffManifest) -> Result<()> {
    let has_native_kv = manifest.uses_native_kv_passthrough();
    let archive = manifest.kv_archive_codec();
    let mixes_archives = archive.is_none()
        && manifest
            .segments
            .iter()
            .filter_map(|segment| segment.codec_identity.as_ref())
            .any(|identity| identity.kv_archive_codec().is_some());
    if mixes_archives {
        bail!(
            "manifest {} mixes lossy KV archive codecs",
            manifest.payload_digest
        );
    }
    let has_archive = archive.is_some();
    let archive_label = archive.map_or("", archive_kv_label);
    let kv_representation = if has_archive {
        archive_label
    } else {
        "native KV"
    };
    if has_native_kv && has_archive {
        bail!(
            "manifest {} mixes native and {archive_label} representations",
            manifest.payload_digest
        );
    }
    let envelope_archive = manifest
        .codec
        .as_ref()
        .and_then(KvArchiveCodec::from_envelope);
    if envelope_archive != archive {
        let side = match (archive, envelope_archive) {
            (Some(named), _) | (None, Some(named)) => archive_kv_label(named).to_string(),
            (None, None) => "KV".to_string(),
        };
        bail!(
            "manifest {} payload codec disagrees with its {side} segments",
            manifest.payload_digest
        );
    }
    let has_runtime_descriptor = manifest
        .kv_desc_json
        .as_deref()
        .is_some_and(|descriptor| serde_json::from_str::<serde_json::Value>(descriptor).is_ok());
    if has_native_kv
        && (!per_segment_identity_version(manifest.version)
            || manifest.payload_kind != "kv-recurrent"
            || manifest.kv_bytes == 0
            || !has_runtime_descriptor
            || manifest.kv_bytes.checked_add(manifest.recurrent_bytes)
                != Some(manifest.total_bytes))
    {
        bail!(
            "manifest {} names native KV segments without a current, complete kv-recurrent payload and runtime page descriptor",
            manifest.payload_digest
        );
    }
    if has_archive
        && (!per_segment_identity_version(manifest.version)
            || manifest.payload_kind != "kv-recurrent"
            || manifest.kv_bytes == 0
            || manifest.kv_decoded_bytes == 0
            || !has_runtime_descriptor
            || manifest.kv_bytes.checked_add(manifest.recurrent_bytes)
                != Some(manifest.total_bytes)
            || manifest.codec.as_ref() != archive.map(KvArchiveCodec::envelope).as_ref())
    {
        bail!(
            "manifest {} names {archive_label} without a current, complete kv-recurrent envelope and runtime page descriptor",
            manifest.payload_digest
        );
    }
    if let Some(archive) = archive {
        let mut archive_segments = manifest.segments.iter().filter(|segment| {
            segment
                .codec_identity
                .as_ref()
                .is_some_and(|identity| identity.kv_archive_codec().is_some())
        });
        let archive_segment = archive_segments
            .next()
            .with_context(|| format!("{archive_label} manifest has no archive segment"))?;
        let identity = archive_segment
            .codec_identity
            .as_ref()
            .with_context(|| format!("{archive_label} archive segment has no codec identity"))?;
        if archive_segments.next().is_some()
            || archive_segment.offset != 0
            || archive_segment.bytes != manifest.kv_bytes
            || identity.kv_archive_codec() != Some(archive)
            || identity.decoded_len != manifest.kv_decoded_bytes
        {
            bail!(
                "manifest {} {archive_label} archive must be one complete KV segment with matching encoded and decoded lengths",
                manifest.payload_digest
            );
        }
    }
    for segment in &manifest.segments {
        let Some(identity) = segment.codec_identity.as_ref() else {
            // Legacy formats carry no per-segment identity by construction;
            // the payload gate covers what their segments decode as.
            continue;
        };
        if !identity.is_supported() {
            bail!(
                "manifest {} segment {} uses unsupported codec {}/{}",
                manifest.payload_digest,
                segment.index,
                identity.name,
                identity.version
            );
        }
        if !identity.is_self_consistent(segment.bytes) {
            bail!(
                "manifest {} segment {} codec identity is inconsistent with its stored bytes ({}/{} class, decoded_len {}, encoded_len {})",
                manifest.payload_digest,
                segment.index,
                identity.name,
                identity.version,
                identity.decoded_len,
                segment.bytes
            );
        }
        if has_native_kv || has_archive {
            let end = segment
                .offset
                .checked_add(segment.bytes)
                .context("segment range overflows")?;
            let covers_kv = segment.offset < manifest.kv_bytes;
            if covers_kv && end > manifest.kv_bytes {
                bail!(
                    "manifest {} segment {} crosses the {kv_representation} boundary at byte {}",
                    manifest.payload_digest,
                    segment.index,
                    manifest.kv_bytes
                );
            }
            let expected_kv = if has_archive {
                identity.kv_archive_codec() == archive
            } else {
                identity.is_native_kv_page()
            };
            if covers_kv != expected_kv {
                bail!(
                    "manifest {} segment {} representation disagrees with the {kv_representation} boundary at byte {}",
                    manifest.payload_digest,
                    segment.index,
                    manifest.kv_bytes
                );
            }
        }
        // The payload codec describes the assembled envelope. Exact native KV
        // segments remain byte-for-byte members of the raw envelope; an
        // archive codec that transforms stored bytes upgrades that envelope to
        // its own rather than leave it claiming raw.
    }
    Ok(())
}

/// The per-segment formats require explicit per-segment codec identity.
/// Shared by `decode_manifest` (on-disk reads) and
/// `validate_manifest_compatibility` (commit and assembly), so neither path
/// can persist or partially read a manifest whose segment identity was
/// stripped — there is no fallback to the payload codec or to raw.
fn require_per_segment_identities(manifest: &HandoffManifest) -> Result<()> {
    for segment in &manifest.segments {
        if segment.codec_identity.is_none() {
            bail!(
                "manifest {digest} at version {} is missing per-segment codec identity on segment {index}",
                manifest.version,
                digest = manifest.payload_digest,
                index = segment.index
            );
        }
    }
    Ok(())
}

/// Validate that an in-memory manifest is one this build can both persist and
/// assemble: a supported format version *and* supported codecs at both the
/// payload and every segment. `try_commit` and `assemble` call this before
/// writing or reading any segment, so a manifest that `decode_manifest` would
/// later reject — an unknown version (e.g. a future version carrying a raw
/// codec) or an unsupported codec at either level — cannot be committed to
/// disk or partially assembled from segments.
fn validate_manifest_compatibility(manifest: &HandoffManifest) -> Result<()> {
    if !manifest_version_is_supported(manifest.version) {
        bail!(
            "manifest {} has version {} but this build reads {MANIFEST_VERSION} or legacy {LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION}/{LEGACY_PAYLOAD_CODEC_MANIFEST_VERSION}/{LEGACY_MANIFEST_VERSION}",
            manifest.payload_digest,
            manifest.version
        );
    }
    if per_segment_identity_version(manifest.version) {
        require_per_segment_identities(manifest).map_err(L3RestoreInvalidation::corrupt)?;
    }
    manifest
        .validate_chain()
        .map_err(L3RestoreInvalidation::corrupt)?;
    reject_unsupported_codec(manifest)?;
    reject_unsupported_segment_codecs(manifest)
}

fn decode_manifest(payload_digest: &str, bytes: &[u8]) -> Result<HandoffManifest> {
    let mut manifest: HandoffManifest =
        serde_json::from_slice(bytes).context("malformed manifest")?;
    match manifest.version {
        MANIFEST_VERSION => {
            // The current format must stamp both the payload codec and every
            // per-segment codec identity explicitly. A missing field means it
            // was stripped to force a reinterpretation of bytes this build
            // may not decode — reject, never default to raw or to the payload
            // codec.
            if manifest.codec.is_none() {
                return Err(L3RestoreInvalidation::corrupt(anyhow::anyhow!(
                    "manifest {payload_digest} at version {MANIFEST_VERSION} is missing its required codec identity"
                )));
            }
            require_per_segment_identities(&manifest).map_err(L3RestoreInvalidation::corrupt)?;
        }
        LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION => {
            // The per-segment format without chains is read-only. It carries
            // the same explicit codec identities as the current format, so a
            // stripped payload codec or segment identity is rejected the same
            // way rather than reinterpreted.
            if manifest.codec.is_none() {
                return Err(L3RestoreInvalidation::corrupt(anyhow::anyhow!(
                    "manifest {payload_digest} at version {LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION} is missing its required codec identity"
                )));
            }
            require_per_segment_identities(&manifest).map_err(L3RestoreInvalidation::corrupt)?;
        }
        LEGACY_PAYLOAD_CODEC_MANIFEST_VERSION => {
            // Payload-level codec format: codec identity is carried once at the payload
            // level and every segment implicitly is that codec. The payload
            // codec is required there (a stripped one is rejected, same as
            // current), and no per-segment identity exists to normalize —
            // the payload gate below covers what the segments decode as.
            if manifest.codec.is_none() {
                return Err(L3RestoreInvalidation::corrupt(anyhow::anyhow!(
                    "manifest {payload_digest} at version {LEGACY_PAYLOAD_CODEC_MANIFEST_VERSION} is missing its required codec identity"
                )));
            }
        }
        LEGACY_MANIFEST_VERSION => {
            // Pre-codec-identity manifests are raw by construction. Accept an
            // absent codec (normalize to raw) or an explicit raw codec; a
            // legacy manifest cannot legitimately name a non-raw codec.
            match manifest.codec {
                None => manifest.codec = Some(PayloadCodec::raw()),
                Some(ref codec) if *codec == PayloadCodec::raw() => {}
                Some(ref codec) => bail!(
                    "legacy manifest {payload_digest} declares non-raw codec {}/{}",
                    codec.name,
                    codec.version
                ),
            }
        }
        other => bail!(
            "manifest {payload_digest} has version {other} but this build reads {MANIFEST_VERSION} or legacy {LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION}/{LEGACY_PAYLOAD_CODEC_MANIFEST_VERSION}/{LEGACY_MANIFEST_VERSION}"
        ),
    }
    // Only the current version may carry a chain; a chain on a legacy
    // version is a record this format never wrote.
    manifest
        .validate_chain()
        .map_err(L3RestoreInvalidation::corrupt)?;
    // Central capability gate: no load entry point returns a manifest whose
    // codecs this build cannot decode. Startup reconciliation quarantines it,
    // manifest_for_prefix prunes the link and falls back to a shorter prefix,
    // and a direct load fails.
    reject_unsupported_codec(&manifest)?;
    reject_unsupported_segment_codecs(&manifest)?;
    if manifest.payload_digest != payload_digest {
        return Err(L3RestoreInvalidation::corrupt(anyhow::anyhow!(
            "manifest key {payload_digest} disagrees with payload digest {}",
            manifest.payload_digest
        )));
    }
    Ok(manifest)
}

fn is_not_found(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause
            .downcast_ref::<std::io::Error>()
            .is_some_and(|io| io.kind() == std::io::ErrorKind::NotFound)
    })
}

pub(super) fn validate_store_key<'a>(label: &str, value: &'a str) -> Result<&'a str> {
    if value.is_empty()
        || value.len() > 255
        || value == "."
        || value == ".."
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        bail!("invalid {label}: {value:?}");
    }
    Ok(value)
}

fn files_recursive(directory: &Path) -> Result<Vec<PathBuf>> {
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry?;
        let file_type = match entry.file_type() {
            Ok(file_type) => file_type,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        if file_type.is_file() {
            files.push(entry.path());
        } else if file_type.is_dir() {
            files.extend(files_recursive(&entry.path())?);
        }
    }
    Ok(files)
}

fn remove_temporary_files(directory: &Path) -> Result<u64> {
    let mut removed = 0u64;
    for path in files_recursive(directory)? {
        let is_temporary = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with(".tmp-"));
        if !is_temporary {
            continue;
        }
        match fs::remove_file(&path) {
            Ok(()) => removed += 1,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("failed to remove stale temp {}", path.display()));
            }
        }
    }
    Ok(removed)
}

/// Bytes held by the files directly inside `directory`. Missing directories
/// count as empty so a partially built root reports rather than fails.
fn directory_bytes(directory: &Path) -> Result<u64> {
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(error) => {
            return Err(error).with_context(|| format!("failed to read {}", directory.display()));
        }
    };
    let mut total = 0u64;
    for entry in entries {
        let entry = entry?;
        let file_type = match entry.file_type() {
            Ok(file_type) => file_type,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        if file_type.is_file() {
            let len = match entry.metadata() {
                Ok(metadata) => metadata.len(),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => return Err(error.into()),
            };
            total = total.saturating_add(len);
        }
    }
    Ok(total)
}

/// As [`directory_bytes`], following one level of namespace subdirectories:
/// the prefix index is stored per namespace.
fn directory_bytes_recursive(directory: &Path) -> Result<u64> {
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(error) => {
            return Err(error).with_context(|| format!("failed to read {}", directory.display()));
        }
    };
    let mut total = 0u64;
    for entry in entries {
        let entry = entry?;
        let file_type = match entry.file_type() {
            Ok(file_type) => file_type,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        if file_type.is_file() {
            let len = match entry.metadata() {
                Ok(metadata) => metadata.len(),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => return Err(error.into()),
            };
            total = total.saturating_add(len);
        } else if file_type.is_dir() {
            total = total.saturating_add(directory_bytes_recursive(&entry.path())?);
        }
    }
    Ok(total)
}

#[cfg(test)]
fn write_atomically(path: &Path, bytes: &[u8]) -> Result<()> {
    let directory = path.parent().context("path has no parent directory")?;
    write_atomically_under(directory, path, bytes)
}

fn write_atomically_under(root: &Path, path: &Path, bytes: &[u8]) -> Result<()> {
    let directory = path.parent().context("path has no parent directory")?;
    let (temp_path, mut temp_file) = tempfile_in_under(root, directory)?;
    let write_result = temp_file
        .write_all(bytes)
        .with_context(|| format!("failed to write {}", temp_path.display()))
        .and_then(|()| {
            temp_file
                .sync_all()
                .with_context(|| format!("failed to sync {}", temp_path.display()))
        });
    drop(temp_file);
    let publish_result = write_result.and_then(|()| {
        fsinfo::refuse_symlinked_descendant(root, path)?;
        fsinfo::replace_file(&temp_path, path)
    });
    if let Err(error) = publish_result {
        return match fs::remove_file(&temp_path) {
            Ok(()) => Err(error),
            Err(cleanup) if cleanup.kind() == std::io::ErrorKind::NotFound => Err(error),
            Err(cleanup) => Err(error.context(format!(
                "also failed to remove temporary file {}: {cleanup}",
                temp_path.display()
            ))),
        };
    }
    Ok(())
}

fn random_temp_nonce() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut blake = blake3::Hasher::new();
    blake.update(&std::process::id().to_le_bytes());
    blake.update(&COUNTER.fetch_add(1, Ordering::Relaxed).to_le_bytes());
    for _ in 0..2 {
        let state = RandomState::new();
        let mut hasher = state.build_hasher();
        hasher.write_u64(0x9e37_79b9_7f4a_7c15);
        blake.update(&hasher.finish().to_le_bytes());
    }
    let hex = blake.finalize().to_hex();
    hex[..32].to_string()
}

fn tempfile_in_under(root: &Path, directory: &Path) -> Result<(PathBuf, fs::File)> {
    fsinfo::ensure_dir_under_root(root, directory)?;
    for _ in 0..32 {
        let path = directory.join(format!(
            ".tmp-{}-{}",
            std::process::id(),
            random_temp_nonce()
        ));
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
        }
        match options.open(&path) {
            Ok(file) => return Ok((path, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("failed to create temp file {}", path.display()));
            }
        }
    }
    bail!(
        "failed to allocate a unique temporary file in {} after 32 attempts",
        directory.display()
    )
}

#[cfg(test)]
mod tests;
