//! A private branch is never resolved by the public longest-prefix lookup.
//! Its exact disk manifest is pinned even when the L2 mirror is evicted.
use super::*;
use skippy_cache::{
    ExactStatePayload, L2Tier, L3Location, L3Tier, ManifestPin, PayloadGeometry,
    tier::branch::BranchGeometry,
};
use skippy_runtime::{KvPageComponentRole, RuntimeKvPageDesc};

/// An immutable checkpoint that can outlive the exporting lane. Clones share
/// one manifest lease. A compatible lane must use the same managed store.
#[derive(Clone)]
pub struct BranchImage(Arc<Image>);

/// Verified cold bytes and their host reservation. Drop to cancel a pending import.
pub struct PreparedBranch {
    source: BranchImage,
    staged: Box<Staged>,
    reservation: super::super::exact_state::SnapshotReservation,
}

impl PreparedBranch {
    pub(super) fn checked(self, image: &BranchImage) -> Result<Restore> {
        ensure!(
            Arc::ptr_eq(&self.source.0, &image.0),
            "wrong prepared branch"
        );
        Ok(Restore::Stored(self.staged, self.reservation))
    }
}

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

    /// Read and verify a pinned image on a caller-owned I/O thread.
    /// Bypass the lane mirror so cancellation cannot repopulate an evicted entry.
    pub fn prepare(&self) -> Result<PreparedBranch> {
        let reservation = super::super::exact_state::reserve_staging(self.size())
            .context("insufficient host memory to prepare branch")?;
        Ok(PreparedBranch {
            source: self.clone(),
            staged: Box::new(self.stage(&L2Tier::new(0))?),
            reservation,
        })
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

    pub(super) fn save(
        disk: Arc<L3Tier>,
        tokens: Arc<[i32]>,
        staged: &Staged,
        host: &L2Tier,
    ) -> Result<Self> {
        let namespace = format!("branch/{}", uuid::Uuid::new_v4());
        let desc = serde_json::to_string(&staged.desc)?;
        let size = staged.payload.byte_len();
        use super::super::config::kv_page_geometry;
        let parts = components(&staged.desc);
        let page = kv_page_geometry(&staged.desc, size);
        let layout = match &parts {
            Some(parts) => BranchGeometry::Composite(parts),
            None => BranchGeometry::Page(page.as_ref()),
        };
        let (location, pin) =
            disk.spill_branch(&namespace, &tokens, &staged.payload, desc, layout, host)?;
        Ok(Self(Arc::new(Image {
            _pin: pin,
            disk,
            location,
            tokens,
            desc: staged.desc.clone(),
            size,
        })))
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
            image
                .disk
                .load_branch(&image.location, image.size, host)?
                .payload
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
    use skippy_cache::{L2Origin, StoreLimits};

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
        let host = L2Tier::new(4096);
        let tokens = Arc::<[i32]>::from([1; 128]);
        assert!(BranchImage::save(disk.clone(), tokens.clone(), &input, &host).is_err());
        manager.update_limits(StoreLimits::new(1 << 24, 0))?;
        let image = BranchImage::save(disk, tokens, &input, &host)?;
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
    fn branch_mirror_requires_the_committed_shape_and_verified_bytes() -> Result<()> {
        let root = tempfile::tempdir()?;
        let manager = L3CacheManager::acquire(root.path(), StoreLimits::new(1 << 24, 0))?;
        let disk = Arc::new(manager.tier("branch-state".into(), 1024));
        let host = L2Tier::new(4096);
        let input = snapshot(129);
        let image = BranchImage::save(disk.clone(), vec![1; 129].into(), &input, &host)?;
        let hit = host
            .get(image.key())
            .context("missing write-through mirror")?;
        let restored = hit.to_payload();
        assert_eq!(restored.kv_bytes()?, input.payload.kv_bytes()?);
        assert_eq!(
            restored.recurrent_state_bytes()?,
            input.payload.recurrent_state_bytes()?
        );
        host.clear();
        let mut wrong = image.0.location.clone();
        wrong.kv_bytes += 1;
        assert!(disk.load_branch(&wrong, image.size(), &host).is_err());
        assert!(host.is_empty());
        let disk_copy = image.stage(&host)?;
        assert_eq!(disk_copy.payload.kv_bytes()?, input.payload.kv_bytes()?);
        assert_eq!(host.stats().bytes, image.size());
        host.clear();
        let pack = std::fs::read_dir(root.path().join("packs"))?
            .next()
            .context("missing pack")??
            .path();
        let mut bytes = std::fs::read(&pack)?;
        bytes[0] ^= 1;
        std::fs::write(pack, bytes)?;
        assert!(image.stage(&host).is_err());
        assert!(host.is_empty());
        Ok(())
    }

    #[test]
    fn preparation_binds_to_one_image_and_holds_its_pin() -> Result<()> {
        let root = tempfile::tempdir()?;
        let manager = L3CacheManager::acquire(root.path(), StoreLimits::new(1 << 24, 0))?;
        let disk = Arc::new(manager.tier("branch-state".into(), 1024));
        let host = L2Tier::new(0);
        let input = snapshot(128);
        let tokens = Arc::<[i32]>::from([1; 128]);
        let image = BranchImage::save(disk.clone(), tokens.clone(), &input, &host)?;
        let other = BranchImage::save(disk, tokens, &input, &host)?;
        assert!(image.prepare()?.checked(&other).is_err());
        let alias = image.clone();
        let Restore::Stored(staged, _reservation) = image.prepare()?.checked(&alias)? else {
            unreachable!()
        };
        assert_eq!(staged.payload.kv_bytes()?, input.payload.kv_bytes()?);
        let pending = image.prepare()?;
        drop((image, alias, other));
        manager.prune_to(0)?;
        assert_eq!(manager.inventory()?.len(), 1);
        drop(pending);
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
        let first = BranchImage::save(disk.clone(), vec![1; 128].into(), &snapshot(128), &host)?;
        let last = first.clone();
        let child = BranchImage::save(disk.clone(), vec![1; 129].into(), &snapshot(129), &host)?;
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
