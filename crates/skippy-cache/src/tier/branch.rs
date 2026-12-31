//! Private branch images can populate L2 from the exact slices L3 just
//! verified. Neither an arbitrary caller nor a serialized manifest alone
//! can authorize installation of unverified bytes.
use super::*;
use crate::{L2Tier, ManifestPin};

pub enum BranchGeometry<'a> {
    Page(Option<&'a PayloadGeometry>),
    Composite(&'a [PayloadGeometry; 2]),
    /// Capture only the changed rows of a known immutable branch.
    Extension {
        parent: &'a L3Location,
        layout: ExtensionLayout<'a>,
    },
}

#[derive(Clone, Copy)]
pub enum ExtensionLayout<'a> {
    /// Only the captured suffix.
    Page(&'a PayloadGeometry),
    /// Complete child geometry. Only the base prefix is inherited.
    Composite(&'a [PayloadGeometry; 2]),
}

pub(crate) struct VerifiedMirror<'a> {
    manifest: &'a HandoffManifest,
    slices: &'a [&'a [u8]],
}

impl VerifiedMirror<'_> {
    pub(crate) fn manifest(&self) -> &HandoffManifest {
        self.manifest
    }

    pub(crate) fn slices(&self) -> &[&[u8]] {
        self.slices
    }
}

fn mirror(host: &L2Tier, key: &str, manifest: &HandoffManifest, slices: &[&[u8]]) {
    if manifest.total_bytes == 0
        || manifest.total_bytes > host.budget_bytes()
        || manifest.segments.len() != slices.len()
        || manifest.kv_bytes.checked_add(manifest.recurrent_bytes) != Some(manifest.total_bytes)
        || manifest
            .segments
            .iter()
            .zip(slices)
            .any(|(part, data)| part.bytes != data.len() as u64)
    {
        return;
    }
    // Admission is optional. Only the pinned manifest owns the branch.
    let _ = host.admit_branch(key.to_owned(), VerifiedMirror { manifest, slices });
}

pub(super) fn check_record(
    location: &L3Location,
    size: u64,
    manifest: &HandoffManifest,
) -> Result<()> {
    ensure!(
        manifest.payload_kind == "kv-recurrent"
            && manifest.token_count == location.token_count
            && manifest.kv_desc_json == location.kv_desc_json
            && manifest.kv_bytes == location.kv_bytes
            && manifest.total_bytes == size
            && manifest.kv_bytes.checked_add(manifest.recurrent_bytes) == Some(size)
            && manifest.kv_archive_codec().is_none()
            && manifest.payload_digest == location.manifest_key,
        "wrong branch fill"
    );
    Ok(())
}

// Called only on the contiguous buffer returned by a successful assembly.
// Assembly verifies the length and digest of each range and the whole wire or chain.
pub(super) fn mirror_fill(host: &L2Tier, key: &str, manifest: &HandoffManifest, wire: &[u8]) {
    if manifest.total_bytes > host.budget_bytes() {
        return;
    }
    let parts = manifest
        .segments
        .iter()
        .map(|part| {
            let start = part.offset as usize;
            &wire[start..start + part.bytes as usize]
        })
        .collect::<Vec<_>>();
    mirror(host, key, manifest, &parts);
}

// A disk-only parent must not force an L3 read during publication.
// Only reuse immutable segments already verified and owned by this mirror.
fn mirror_extension(
    host: &L2Tier,
    key: &str,
    parent: &L3Location,
    manifest: &HandoffManifest,
    delta: &[&[u8]],
) {
    if manifest.total_bytes > host.budget_bytes() {
        return;
    }
    let Some(hit) = host.get(&parent.prefix_key) else {
        return;
    };
    if hit.payload_digest != parent.manifest_key || hit.token_count != parent.token_count {
        return;
    }
    let mut new = delta.iter();
    let slices: Option<Vec<_>> = manifest
        .segments
        .iter()
        .map(|part| {
            if manifest.is_new_segment(part.index) {
                new.next().copied()
            } else {
                Some(hit.segments.get(&part.digest)?.bytes.as_slice())
            }
        })
        .collect();
    if let Some(slices) = slices
        && new.next().is_none()
    {
        mirror(host, key, manifest, &slices);
    }
}

impl L3Tier {
    /// Commit an exact image and transfer its pin while the publication
    /// guard is still live. Keep both digest computation and L2 admission
    /// on the original immutable slices, including the recurrent tail.
    pub fn spill_branch(
        &self,
        namespace: &str,
        tokens: &[i32],
        payload: &ExactStatePayload,
        descriptor: String,
        layout: BranchGeometry<'_>,
        host: &L2Tier,
    ) -> Result<(L3Location, ManifestPin<'static>)> {
        ensure!(
            payload.kind() == ExactStatePayloadKind::KvRecurrent,
            "expected a complete KV branch"
        );
        let (geometry, components, ancestor) = match layout {
            BranchGeometry::Page(page) => (page, None, None),
            BranchGeometry::Composite(parts) => (None, Some(parts), None),
            BranchGeometry::Extension { parent, layout } => match layout {
                ExtensionLayout::Page(page) => (Some(page), None, Some(parent)),
                ExtensionLayout::Composite(parts) => (None, Some(parts), Some(parent)),
            },
        };
        let chain = ancestor.map(ChainRef::for_ancestor);
        let _operation = self.manager.operation_guard();
        let result = self.spill_committed(
            namespace,
            tokens,
            payload,
            SpillOptions {
                kv_desc_json: Some(descriptor),
                geometry,
                components,
                cost: None,
                archive: None,
                chain: chain.as_ref(),
            },
            |manifest, slices| {
                let location = L3Location::from_manifest(
                    l3_namespace_key(namespace),
                    l3_prefix_key(namespace, tokens),
                    manifest,
                );
                let pin = self.pin_manifest(location.manifest_key.clone());
                if let Some(parent) = ancestor {
                    mirror_extension(host, &location.prefix_key, parent, manifest, slices);
                } else {
                    mirror(host, &location.prefix_key, manifest, slices);
                }
                (location, pin)
            },
        );
        if let Err(error) = &result {
            self.manager.activity_counters().record_error(error);
        }
        result?.context("branch spill declined")
    }

    /// Restore a complete exact branch, opportunistically warming the RAM tier.
    pub fn load_branch(&self, location: &L3Location, size: u64, host: &L2Tier) -> Result<L3Fill> {
        self.load_with_manifest(location, size, Some(host))
            .map(|(fill, _)| fill)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GeometryBlock, GeometryKind};

    fn layout(rows: u64) -> [PayloadGeometry; 2] {
        let mut base = PayloadGeometry {
            blocks: vec![GeometryBlock {
                stride: 1,
                kind: GeometryKind::Key,
                layer: 0,
                column: 0,
            }],
            rows,
            window_rows: 2,
            tail_bytes: 0,
        };
        let sliding = PayloadGeometry {
            rows: 3,
            ..base.clone()
        };
        base.blocks.push(GeometryBlock {
            stride: 2,
            kind: GeometryKind::Value,
            layer: 0,
            column: 0,
        });
        [base, sliding]
    }

    #[test]
    fn inherit_whole_base_runs_and_replace_sliding_and_recurrent_bytes() -> Result<()> {
        let dir = super::super::tests::temp_root("branch-composite");
        let manager = L3CacheManager::acquire(&dir, StoreLimits::new(1 << 24, 0))?;
        let disk = manager.tier("test".into(), 1024);
        let host = L2Tier::new(4096);
        let root = ExactStatePayload::kv_recurrent((0..18).collect(), vec![33]);
        let (parent, pin) = disk.spill_branch(
            "parent",
            &[1; 5],
            &root,
            r#"{"token_count":5,"payload_bytes":18}"#.into(),
            BranchGeometry::Composite(&layout(5)),
            &host,
        )?;
        let next = layout(6);
        let extension = || BranchGeometry::Extension {
            parent: &parent,
            layout: ExtensionLayout::Composite(&next),
        };
        let delta = vec![4, 55, 13, 14, 56, 57, 58, 59, 60];
        let wrong = ExactStatePayload::kv_recurrent_range(3, delta.clone(), vec![88]);
        assert!(
            disk.spill_branch(
                "bad",
                &[1; 6],
                &wrong,
                r#"{"token_count":6,"payload_bytes":21}"#.into(),
                extension(),
                &host
            )
            .is_err()
        );
        let suffix = ExactStatePayload::kv_recurrent_range(4, delta, vec![88]);
        let (child, child_pin) = disk.spill_branch(
            "child",
            &[1; 6],
            &suffix,
            r#"{"token_count":6,"payload_bytes":21}"#.into(),
            extension(),
            &host,
        )?;
        let expected = [
            0, 1, 2, 3, 4, 55, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 56, 57, 58, 59, 60,
        ];
        let hit = host
            .get(&child.prefix_key)
            .context("missing mirror")?
            .to_payload();
        assert_eq!(hit.kv_bytes()?.unwrap().as_ref(), expected);
        assert_eq!(hit.recurrent_state_bytes()?.as_ref(), [88]);
        assert_eq!(disk.restore_shape(&child)?.chain_depth, 1);
        drop(pin);
        host.clear();
        manager.prune_to(0)?;
        let loaded = disk.load_branch(&child, 22, &host)?;
        assert_eq!(loaded.payload.kv_bytes()?.unwrap().as_ref(), expected);
        assert_eq!(loaded.payload.recurrent_state_bytes()?.as_ref(), [88]);
        drop(child_pin);
        manager.prune_to(0)?;
        assert!(manager.inventory()?.is_empty());
        Ok(())
    }
}
