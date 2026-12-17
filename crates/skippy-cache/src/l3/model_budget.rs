//! Per-model caps inside one L3 root.
//!
//! A node serves several models from one cache root under one node-wide
//! budget. A model that records far more than the others would otherwise hold
//! the whole budget and evict the others' prefixes, so [`ModelLimits`] caps
//! what one model's own records may occupy and, once it exceeds the cap,
//! evicts only that model's records, least recently used first. The node-wide
//! budget in [`super::StoreLimits`] stays the hard cap over every model.
//!
//! A model's usage is what removing all of its manifests would free: its
//! manifest files and indexes, plus every physical object no other model
//! references. An object two models reference belongs to neither, so a model
//! is never refused for bytes it cannot free; the node-wide budget still
//! counts them.
//!
//! A write that names no model is not subject to any cap; the node-wide
//! budget applies to it as before.

use std::{
    collections::{BTreeMap, HashMap},
    fs,
    num::{NonZeroU8, NonZeroU64},
    path::Path,
    sync::{
        Mutex, RwLock,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::{Context, Result};

use super::{
    EVICTION_LOW_WATER_PERCENT, HandoffManifest, HandoffSegmentStore, WriteRefusal,
    packed::PackedSegmentLocation,
};

/// What one model's own records may occupy in a store root, keyed by the
/// manifest's `model_identity`.
///
/// The table lives in the process that serves the model, never on disk: the
/// record format describes state, not operator policy, and a restarted server
/// registers its limits again from its settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelLimits {
    /// Byte cap on this model's own records. `None` leaves only the
    /// node-wide budget.
    pub budget_bytes: Option<NonZeroU64>,
    /// Percent of `budget_bytes` a model's records are evicted down to once
    /// it reaches its cap, so a full model does not pay the eviction pass on
    /// every write. `None` uses the store's default. Inert without a budget.
    pub low_water_percent: Option<NonZeroU8>,
}

impl ModelLimits {
    /// The level a model's records are evicted to when it reaches its cap;
    /// `None` when the model has no cap.
    pub fn low_water_bytes(self) -> Option<u64> {
        let budget = self.budget_bytes?.get();
        let percent = self
            .low_water_percent
            .map_or(EVICTION_LOW_WATER_PERCENT, |percent| {
                u64::from(percent.get())
            })
            .min(100);
        Some(budget.saturating_mul(percent) / 100)
    }
}

/// Per-model bookkeeping of a [`HandoffSegmentStore`].
#[derive(Debug)]
pub(super) struct ModelBudgetState {
    /// Registered caps by model identity.
    pub limits: RwLock<BTreeMap<String, ModelLimits>>,
    /// Each model's own bytes as of the last scan, adjusted incrementally
    /// by commits; see [`HandoffSegmentStore::admit_model_write`].
    pub usage: Mutex<BTreeMap<String, u64>>,
    /// Whether `usage` can be trusted without rescanning.
    pub usage_valid: AtomicBool,
    /// Bytes charged to a model by writes and committed manifests whose
    /// bytes a committed manifest does not attribute to it yet.
    pub inflight: Mutex<BTreeMap<String, u64>>,
}

impl ModelBudgetState {
    pub(super) fn new() -> Self {
        Self {
            limits: RwLock::new(BTreeMap::new()),
            usage: Mutex::new(BTreeMap::new()),
            // Left invalid so the first model-capped write pays for one
            // authoritative scan of whatever the previous process left behind.
            usage_valid: AtomicBool::new(false),
            inflight: Mutex::new(BTreeMap::new()),
        }
    }
}

/// Bytes a write left on disk that no committed manifest attributes to their
/// model yet.
///
/// [`HandoffSegmentStore::try_put_segments_for_model`] returns it so the
/// caller keeps the pack charged to the model between writing it and
/// committing the manifest that names it; dropped earlier, two of the model's
/// writers could each pass admission against the same free cap. A write that
/// names no model carries a charge that releases nothing.
#[derive(Debug)]
pub struct ModelCharge<'store> {
    store: &'store HandoffSegmentStore,
    model: Option<String>,
    bytes: u64,
}

impl<'store> ModelCharge<'store> {
    pub(super) fn new(
        store: &'store HandoffSegmentStore,
        model: Option<String>,
        bytes: u64,
    ) -> Self {
        Self {
            store,
            model,
            bytes,
        }
    }
}

impl Drop for ModelCharge<'_> {
    fn drop(&mut self) {
        let Some(model) = &self.model else {
            return;
        };
        // The manifest has committed by now, so the bytes are the model's;
        // an abandoned write leaves a pack no manifest references, which the
        // next scan stops counting.
        self.store.add_model_usage_bytes(model, self.bytes);
        self.store.release_model_inflight(model, self.bytes);
    }
}

/// One scanned manifest: what it occupies on its own and the physical objects
/// it references.
struct ScannedManifest {
    manifest: HandoffManifest,
    /// `pack:<digest>` for a packed segment, else the loose segment's digest,
    /// in segment order.
    objects: Vec<String>,
    /// Bytes of the manifest file and of its packed index.
    own_bytes: u64,
}

struct ObjectReference {
    /// References from every scanned manifest.
    refs: usize,
    bytes: u64,
}

/// The store's committed manifests, newest first, and the physical objects
/// they reference. One scan serves both the usage figure and the eviction
/// pass, so a pressured write parses every manifest once, not twice.
pub(super) struct StoreScan {
    manifests: Vec<ScannedManifest>,
    objects: HashMap<String, ObjectReference>,
}

impl StoreScan {
    /// Bytes only `model_identity` occupies; see the module docs.
    fn model_usage(&self, model_identity: &str) -> u64 {
        let mut references: HashMap<&str, usize> = HashMap::new();
        let own_bytes = self
            .manifests_of(model_identity)
            .inspect(|scanned| {
                for object in &scanned.objects {
                    *references.entry(object.as_str()).or_default() += 1;
                }
            })
            .fold(0u64, |total, scanned| {
                total.saturating_add(scanned.own_bytes)
            });
        references
            .into_iter()
            .filter(|(object, model_refs)| self.objects[*object].refs == *model_refs)
            .fold(own_bytes, |total, (object, _)| {
                total.saturating_add(self.objects[object].bytes)
            })
    }

    fn manifests_of<'a>(
        &'a self,
        model_identity: &'a str,
    ) -> impl DoubleEndedIterator<Item = &'a ScannedManifest> + 'a {
        self.manifests
            .iter()
            .filter(move |scanned| scanned.manifest.model_identity == model_identity)
    }
}

fn file_len(path: &Path) -> u64 {
    fs::metadata(path)
        .map(|metadata| metadata.len())
        .unwrap_or(0)
}

impl HandoffSegmentStore {
    /// The cap registered for `model_identity`, if any.
    pub fn model_limits(&self, model_identity: &str) -> Option<ModelLimits> {
        self.model_budget
            .limits
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(model_identity)
            .copied()
    }

    /// Register or replace the cap for one model. Returns the previous
    /// limits.
    ///
    /// Admission is paused while the table changes, so a writer never sees
    /// half of the new policy. A cap below the model's current usage evicts
    /// its inactive records down to its low-water mark at once, as its next
    /// write would; pinned records stay valid and the model's later writes
    /// are refused until its usage fits. A model under its cap keeps every
    /// record, low-water mark or not: a server registers its limits at every
    /// start, before its first restore, and must not give up records that fit
    /// for want of pressure.
    pub fn update_model_limits(
        &self,
        model_identity: &str,
        limits: ModelLimits,
    ) -> Result<Option<ModelLimits>> {
        let _admission = self
            .admission
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let previous = self
            .model_budget
            .limits
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(model_identity.to_owned(), limits);
        let Some(cap) = limits.budget_bytes.map(NonZeroU64::get) else {
            return Ok(previous);
        };
        let scan = self.scan()?;
        self.seed_model_usage(&scan);
        if scan.model_usage(model_identity) > cap {
            let target = limits.low_water_bytes().unwrap_or_default().min(cap);
            self.evict_model_from_scan(&scan, model_identity, target)?;
        }
        Ok(previous)
    }

    /// Bytes only `model_identity` occupies right now, from a fresh scan of
    /// the manifests. This parses every manifest, so the write path keeps a
    /// figure between scans instead; see [`Self::admit_model_write`].
    pub fn model_usage_bytes(&self, model_identity: &str) -> Result<u64> {
        Ok(self.scan()?.model_usage(model_identity))
    }

    /// `SkippedOversize` when `growth_bytes` alone exceeds the writing
    /// model's cap, before any space is made for it. A write that names no
    /// model, or a model without a budget, is never refused here.
    pub(super) fn model_refuses_oversize(
        &self,
        model: Option<&str>,
        growth_bytes: u64,
    ) -> Option<WriteRefusal> {
        let cap = self.model_limits(model?)?.budget_bytes?.get();
        (growth_bytes > cap).then_some(WriteRefusal::SkippedOversize)
    }

    /// Per-model admission for a write that names a model with a budget.
    ///
    /// Over the cap, evict the model's own least-recently-used inactive
    /// records down to its low-water mark, or further to fit this write, and
    /// refuse rather than evict another model's records when that is not
    /// enough. The node-wide budget is checked separately by the caller.
    /// Callers hold `admission`, so the figure kept between scans is never
    /// rebuilt beside a mutation.
    pub(super) fn admit_model_write(
        &self,
        model: Option<&str>,
        growth_bytes: u64,
    ) -> Result<Result<(), WriteRefusal>> {
        let Some(model) = model else {
            return Ok(Ok(()));
        };
        let Some(limits) = self.model_limits(model) else {
            return Ok(Ok(()));
        };
        let Some(cap) = limits.budget_bytes.map(NonZeroU64::get) else {
            return Ok(Ok(()));
        };
        let inflight = self.model_inflight_bytes(model);
        let exceeds_cap =
            |used: u64| used.saturating_add(inflight).saturating_add(growth_bytes) > cap;
        let target = limits
            .low_water_bytes()
            .unwrap_or_default()
            .min(cap.saturating_sub(growth_bytes).saturating_sub(inflight));
        let scan = match self.cached_model_usage(model) {
            Some(used) if !exceeds_cap(used) => return Ok(Ok(())),
            Some(_) => None,
            None => Some(self.scan()?),
        };
        if let Some(scan) = &scan {
            let used = scan.model_usage(model);
            self.seed_model_usage(scan);
            if !exceeds_cap(used) {
                return Ok(Ok(()));
            }
        }
        let after = match scan {
            Some(scan) => self.evict_model_from_scan(&scan, model, target)?,
            None => self.enforce_model_budget_to(model, target)?,
        };
        Ok(if exceeds_cap(after) {
            Err(WriteRefusal::SkippedOversize)
        } else {
            Ok(())
        })
    }

    /// Evict `model_identity`'s records down to `target_bytes` from a fresh
    /// scan. Returns the model's usage afterwards.
    fn enforce_model_budget_to(&self, model_identity: &str, target_bytes: u64) -> Result<u64> {
        let scan = self.scan()?;
        self.seed_model_usage(&scan);
        self.evict_model_from_scan(&scan, model_identity, target_bytes)
    }

    /// Evict the model's least-recently-used inactive manifests from `scan`
    /// until the bytes only it occupies are at or below `target_bytes`. Never
    /// removes another model's manifest. Returns the model's usage the scan
    /// implies afterwards: exact for the manifests removed and for the
    /// objects whose last reference went with them.
    fn evict_model_from_scan(
        &self,
        scan: &StoreScan,
        model_identity: &str,
        target_bytes: u64,
    ) -> Result<u64> {
        let before = scan.model_usage(model_identity);
        let mut freeable = before;
        if freeable <= target_bytes {
            return Ok(freeable);
        }
        // References left from every manifest, so an object counts as freed
        // only when the model held its last one.
        let mut remaining: HashMap<&str, usize> = scan
            .objects
            .iter()
            .map(|(object, reference)| (object.as_str(), reference.refs))
            .collect();
        let mut evicted = 0u64;
        for scanned in scan.manifests_of(model_identity).rev() {
            if freeable <= target_bytes {
                break;
            }
            let key = &scanned.manifest.payload_digest;
            if self.is_pinned(key) {
                continue;
            }
            // Files are about to be removed in bulk.
            self.invalidate_usage();
            let path = self.manifest_path(key);
            fs::remove_file(&path)
                .with_context(|| format!("failed to evict manifest {key} for its model budget"))?;
            self.packed.remove_manifest_index(key)?;
            self.evicted_manifests.fetch_add(1, Ordering::Relaxed);
            freeable = freeable.saturating_sub(scanned.own_bytes);
            for object in &scanned.objects {
                if let Some(refs) = remaining.get_mut(object.as_str())
                    && *refs > 0
                {
                    *refs -= 1;
                    if *refs == 0 {
                        freeable = freeable.saturating_sub(scan.objects[object].bytes);
                    }
                }
            }
            evicted += 1;
        }
        if evicted == 0 {
            return Ok(freeable);
        }
        self.remove_dangling_prefix_links()?;
        self.collect_unreferenced_segments()?;
        self.invalidate_model_usage();
        tracing::debug!(
            model_identity,
            evicted,
            freed_bytes = before.saturating_sub(freeable),
            remaining_bytes = freeable,
            target_bytes,
            "L3 per-model budget evicted the model's own records"
        );
        Ok(freeable)
    }

    /// Parse every manifest once, recording what each occupies and references.
    fn scan(&self) -> Result<StoreScan> {
        let keys = self.list_manifests()?;
        let mut manifests = Vec::with_capacity(keys.len());
        let mut objects: HashMap<String, ObjectReference> = HashMap::new();
        let mut pack_bytes: HashMap<String, u64> = HashMap::new();
        for key in &keys {
            let manifest = self
                .load_manifest(key)
                .with_context(|| format!("failed to scan manifest {key} for the model budgets"))?;
            let locations = self
                .packed
                .load_manifest_index(key, manifest.segments.len())?;
            let own_bytes = file_len(&self.manifest_path(key))
                .saturating_add(file_len(&self.packed.index_path(key)));
            let mut references = Vec::with_capacity(manifest.segments.len());
            for (segment, location) in manifest.segments.iter().zip(&locations) {
                let (object, bytes) = match location {
                    Some(location) => (
                        pack_object(location),
                        pack_object_bytes(self, location, &mut pack_bytes),
                    ),
                    None => (segment.digest.clone(), segment.bytes),
                };
                let reference = objects
                    .entry(object.clone())
                    .or_insert(ObjectReference { refs: 0, bytes });
                reference.refs += 1;
                references.push(object);
            }
            manifests.push(ScannedManifest {
                manifest,
                objects: references,
                own_bytes,
            });
        }
        Ok(StoreScan { manifests, objects })
    }

    /// The figure kept between scans; `None` once a mutation has made it due.
    fn cached_model_usage(&self, model_identity: &str) -> Option<u64> {
        if !self.model_budget.usage_valid.load(Ordering::Acquire) {
            return None;
        }
        Some(
            self.model_budget
                .usage
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(model_identity)
                .copied()
                .unwrap_or(0),
        )
    }

    /// Adopt a scan's figures for every model it found.
    fn seed_model_usage(&self, scan: &StoreScan) {
        let mut usage = BTreeMap::new();
        for scanned in &scan.manifests {
            let identity = &scanned.manifest.model_identity;
            usage
                .entry(identity.clone())
                .or_insert_with(|| scan.model_usage(identity));
        }
        *self
            .model_budget
            .usage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = usage;
        self.model_budget.usage_valid.store(true, Ordering::Release);
    }

    /// Account for bytes a write just made the model's, keeping the write
    /// path free of a rescan. A no-op while the figures are known to be
    /// stale.
    pub(super) fn add_model_usage_bytes(&self, model_identity: &str, bytes: u64) {
        if !self.model_budget.usage_valid.load(Ordering::Acquire) {
            return;
        }
        *self
            .model_budget
            .usage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(model_identity.to_owned())
            .or_default() += bytes;
    }

    /// Drop the kept figures. Called wherever a model's share of the store
    /// may have changed; the next model-capped write rescans.
    pub(super) fn invalidate_model_usage(&self) {
        self.model_budget
            .usage_valid
            .store(false, Ordering::Release);
    }

    fn model_inflight_bytes(&self, model_identity: &str) -> u64 {
        self.model_budget
            .inflight
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(model_identity)
            .copied()
            .unwrap_or(0)
    }

    /// Charge bytes to a model while they are written but not committed, so
    /// two of its writers cannot each pass admission against the same free
    /// cap. Release with [`Self::release_model_inflight`].
    pub(super) fn charge_model_inflight(&self, model_identity: &str, bytes: u64) {
        *self
            .model_budget
            .inflight
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(model_identity.to_owned())
            .or_default() += bytes;
    }

    pub(super) fn release_model_inflight(&self, model_identity: &str, bytes: u64) {
        let mut inflight = self
            .model_budget
            .inflight
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(count) = inflight.get_mut(model_identity) {
            *count = count.saturating_sub(bytes);
            if *count == 0 {
                inflight.remove(model_identity);
            }
        }
    }
}

fn pack_object(location: &PackedSegmentLocation) -> String {
    format!("pack:{}", location.pack_digest)
}

/// A pack's size is stat once per scan however many of its segments a
/// manifest lists.
fn pack_object_bytes(
    store: &HandoffSegmentStore,
    location: &PackedSegmentLocation,
    pack_bytes: &mut HashMap<String, u64>,
) -> u64 {
    let object = pack_object(location);
    if let Some(bytes) = pack_bytes.get(&object) {
        return *bytes;
    }
    let bytes = file_len(&store.packed.pack_path(&location.pack_digest));
    pack_bytes.insert(object, bytes);
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_water_follows_the_cap_and_the_requested_percentage() {
        let cap = NonZeroU64::new(20_000).unwrap();
        let default = ModelLimits {
            budget_bytes: Some(cap),
            low_water_percent: None,
        };
        assert_eq!(default.low_water_bytes(), Some(17_000));
        let half = ModelLimits {
            budget_bytes: Some(cap),
            low_water_percent: Some(NonZeroU8::new(50).unwrap()),
        };
        assert_eq!(half.low_water_bytes(), Some(10_000));
        // A percentage above the default cannot low-water above the cap.
        let whole = ModelLimits {
            budget_bytes: Some(cap),
            low_water_percent: NonZeroU8::new(100),
        };
        assert_eq!(whole.low_water_bytes(), Some(20_000));
        let without_cap = ModelLimits {
            budget_bytes: None,
            low_water_percent: Some(NonZeroU8::new(50).unwrap()),
        };
        assert_eq!(without_cap.low_water_bytes(), None);
    }
}
