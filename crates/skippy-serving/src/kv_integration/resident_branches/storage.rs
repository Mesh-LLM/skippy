//! A private branch is never resolved by the public longest-prefix lookup.
//! Its exact disk manifest is pinned even when the L2 mirror is evicted.
use super::*;
use skippy_cache::{
    ExactStatePayload, ExactStatePayloadMirror, L2Origin, L2Tier, L3Location, L3Tier, ManifestPin,
    PayloadGeometry,
};
use skippy_runtime::{KvPageComponentRole, RuntimeKvPageDesc};

/// An immutable checkpoint that can outlive the exporting lane. Clones share
/// one manifest lease. A compatible lane must use the same managed store.
#[derive(Clone)]
pub struct BranchImage(Arc<Image>);

struct Image {
    _pin: ManifestPin<'static>,
    disk: Arc<L3Tier>,
    location: L3Location,
    tokens: Arc<[i32]>,
    desc: RuntimeKvPageDesc,
    size: u64,
}

pub(super) struct Staged {
    pub payload: ExactStatePayload,
    pub desc: RuntimeKvPageDesc,
}

impl BranchImage {
    /// Exact payload size, independent of segment sharing or cache placement.
    #[must_use]
    pub fn size(&self) -> u64 {
        self.0.size
    }

    pub(super) fn key(&self) -> &str {
        &self.0.location.prefix_key
    }

    pub(super) fn tokens(&self) -> Arc<[i32]> {
        self.0.tokens.clone()
    }

    pub(super) fn compatible(&self, disk: &L3Tier) -> bool {
        let source = &self.0.disk;
        source.manager().root() == disk.manager().root()
            && source.state_identity() == disk.state_identity()
            && source.model_identity() == disk.model_identity()
    }

    pub(super) fn save(disk: Arc<L3Tier>, tokens: Arc<[i32]>, staged: &Staged) -> Result<Self> {
        let namespace = format!("branch/{}", uuid::Uuid::new_v4());
        let desc = serde_json::to_string(&staged.desc)?;
        let size = staged.payload.byte_len();
        use super::super::config::kv_page_geometry;
        let kv = staged.payload.kv_bytes()?.context("missing branch KV")?;
        let recurrent = staged.payload.recurrent_state_bytes()?;
        let digest = blake3::Hasher::new()
            .update(&kv)
            .update(&recurrent)
            .finalize()
            .to_hex()
            .to_string();
        // Pin before the commit so a concurrent prune cannot reclaim the
        // just-published record between spill and acquisition.
        let pin = disk.pin_manifest(digest.clone());
        let key = if let Some(parts) = components(&staged.desc) {
            disk.spill_composite(&namespace, &tokens, &staged.payload, desc.clone(), &parts)?
        } else {
            let geometry = kv_page_geometry(&staged.desc, size);
            disk.spill(
                &namespace,
                &tokens,
                &staged.payload,
                Some(desc.clone()),
                geometry.as_ref(),
            )?
        };
        let location = disk
            .locate_longest_at_least(&namespace, &tokens, 1, tokens.len() as u64)?
            .context("missing branch manifest")?;
        ensure!(
            key == digest
                && location.manifest_key == digest
                && location.token_count == tokens.len() as u64
                && location.kv_archive.is_none()
                && location.kv_desc_json.as_ref() == Some(&desc),
            "incompatible branch manifest"
        );
        Ok(Self(Arc::new(Image {
            _pin: pin,
            disk,
            location,
            tokens,
            desc: staged.desc.clone(),
            size,
        })))
    }

    pub(super) fn mirror(&self, host: &L2Tier, payload: &ExactStatePayload) -> Result<()> {
        let image = &self.0;
        ensure!(
            host.budget_bytes() >= image.size,
            "branch exceeds host tier budget"
        );
        let key = &image.location.manifest_key;
        let manifest = image.disk.store().load_manifest(key)?;
        let layout = ExactStatePayloadMirror::from_manifest(&manifest)
            .map_err(|e| anyhow::anyhow!("invalid branch layout: {e:?}"))?;
        let mut wire = Vec::with_capacity(usize::try_from(image.size)?);
        wire.extend_from_slice(&payload.kv_bytes()?.context("missing KV")?);
        wire.extend_from_slice(&payload.recurrent_state_bytes()?);
        host.admit(
            self.key().to_owned(),
            image.location.token_count,
            key.clone(),
            &wire,
            layout,
            L2Origin::FromL3,
        )
        .map_err(|e| anyhow::anyhow!("branch host admission failed: {e:?}"))?;
        Ok(())
    }

    pub(super) fn stage(&self, host: &L2Tier) -> Result<Staged> {
        let image = &self.0;
        let payload = if let Some(hit) = host.get(self.key()) {
            ensure!(
                hit.payload_digest == image.location.manifest_key
                    && hit.token_count == image.location.token_count,
                "wrong branch mirror"
            );
            hit.to_payload()
        } else {
            let fill = image.disk.load_bounded(&image.location, image.size)?;
            ensure!(
                fill.token_count == image.location.token_count
                    && fill.kv_desc_json == image.location.kv_desc_json
                    && fill.payload_bytes == image.size
                    && fill.kv_archive.is_none()
                    && !fill.chained,
                "wrong branch fill"
            );
            // L2 is optional. Its rejection cannot invalidate an exact L3 fill.
            let _ = self.mirror(host, &fill.payload);
            fill.payload
        };
        Ok(Staged {
            payload,
            desc: image.desc.clone(),
        })
    }
}

fn components(desc: &RuntimeKvPageDesc) -> Option<[PayloadGeometry; 2]> {
    use super::super::config::kv_page_geometry;
    let base = desc.component_page(KvPageComponentRole::Base)?;
    let swa = desc.component_page(KvPageComponentRole::Swa)?;
    let mut parts = [
        kv_page_geometry(&base, base.payload_bytes)?,
        kv_page_geometry(&swa, swa.payload_bytes)?,
    ];
    // Explicit branch spills are infrequent. Bound file count on wide
    // models while keeping each cut within the store's segment size.
    for part in &mut parts {
        let widest = part.blocks.iter().map(|block| block.stride).max()?;
        part.window_rows = (super::super::config::L3_SEGMENT_BYTES as u64 / widest).clamp(1, 512);
    }
    Some(parts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy_cache::StoreLimits;

    fn snapshot(tokens: usize) -> Staged {
        let kv = (0..tokens * 8).map(|i| (i % 251) as u8).collect::<Vec<_>>();
        Staged {
            desc: RuntimeKvPageDesc {
                version: 1,
                layer_start: 0,
                layer_end: 1,
                token_start: 0,
                token_count: tokens as u64,
                layer_count: 1,
                k_type: 1,
                v_type: 1,
                k_row_bytes: 8,
                v_row_bytes: 0,
                v_element_bytes: 2,
                k_idx_row_bytes: 0,
                payload_bytes: kv.len() as u64,
                flags: 0,
                codec: 0,
                component_count: 0,
                components: Default::default(),
            },
            payload: ExactStatePayload::kv_recurrent(kv, vec![tokens as u8; 8]),
        }
    }

    #[test]
    fn refuse_a_foreign_mirror_and_release_a_failed_spill() -> Result<()> {
        let root = tempfile::tempdir()?;
        let manager = L3CacheManager::acquire(root.path(), StoreLimits::new(128, 0))?;
        let disk = Arc::new(manager.tier("branch-state".into(), 1024));
        let input = snapshot(128);
        let tokens = Arc::<[i32]>::from([1; 128]);
        assert!(BranchImage::save(disk.clone(), tokens.clone(), &input).is_err());
        manager.update_limits(StoreLimits::new(1 << 24, 0))?;
        let image = BranchImage::save(disk, tokens, &input)?;
        let host = L2Tier::new(4096);
        let wrong = vec![9; 1024];
        let digest = skippy_cache::segment_digest(&wrong);
        host.admit_payload(
            image.key().to_owned(),
            128,
            &digest,
            &ExactStatePayload::full_state(wrong),
            None,
            L2Origin::Direct,
        )
        .expect("fixture admission");
        assert!(image.stage(&host).is_err());
        host.clear();
        assert_eq!(
            image.stage(&host)?.payload.kv_bytes()?,
            input.payload.kv_bytes()?
        );
        drop(image);
        manager.prune_to(0)?;
        assert!(manager.inventory()?.is_empty());
        Ok(())
    }

    #[test]
    fn evict_reload_and_prune_shared_windows() -> Result<()> {
        let root = tempfile::tempdir()?;
        let manager = L3CacheManager::acquire(root.path(), StoreLimits::new(1 << 24, 0))?;
        let disk = Arc::new(manager.tier("branch-state".into(), 1024));
        let host = L2Tier::new(4096);
        let first = BranchImage::save(disk.clone(), vec![1; 128].into(), &snapshot(128))?;
        let last = first.clone();
        let child = BranchImage::save(disk.clone(), vec![1; 129].into(), &snapshot(129))?;
        assert!(!child.compatible(&manager.tier("other-state".into(), 1024)));
        assert!(disk.locate_longest("public", &[1; 129], 1)?.is_none());
        first.stage(&host)?;
        child.stage(&host)?;
        assert_eq!(host.stats().shared_bytes_admitted, 1024);
        assert_eq!(host.stats().logical_bytes - host.stats().bytes, 1024);
        assert_eq!(manager.usage()?.unique_segments, 5);
        drop(first);
        host.clear();
        manager.prune_to(0)?;
        assert_eq!(manager.inventory()?.len(), 2);
        let tiny = L2Tier::new(1);
        let restored = last.stage(&tiny)?;
        assert!(tiny.is_empty());
        assert_eq!(
            restored.payload.kv_bytes()?,
            snapshot(128).payload.kv_bytes()?
        );
        drop(last);
        manager.prune_to(0)?;
        assert_eq!(manager.inventory()?.len(), 1);
        assert_eq!(
            child.stage(&host)?.payload.kv_bytes()?,
            snapshot(129).payload.kv_bytes()?
        );
        drop(child);
        manager.prune_to(0)?;
        assert_eq!(manager.usage()?.unique_segments, 0);
        Ok(())
    }
}
