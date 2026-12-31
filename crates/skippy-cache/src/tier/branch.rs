//! Private branch images can populate L2 from the exact slices L3 just
//! verified. Neither an arbitrary caller nor a serialized manifest alone
//! can authorize installation of unverified bytes.
use super::*;
use crate::{L2Tier, ManifestPin};

pub enum BranchGeometry<'a> {
    Page(Option<&'a PayloadGeometry>),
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
            && manifest.chain.is_none(),
        "wrong branch fill"
    );
    Ok(())
}

// Called only on the contiguous buffer returned by a successful assembly.
// Assembly verifies the length and digest of each range and the whole wire.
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
        let (geometry, components) = match layout {
            BranchGeometry::Page(page) => (page, None),
            BranchGeometry::Composite(parts) => (None, Some(parts)),
        };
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
                chain: None,
            },
            |manifest, slices| {
                let location = L3Location::from_manifest(
                    l3_namespace_key(namespace),
                    l3_prefix_key(namespace, tokens),
                    manifest,
                );
                let pin = self.pin_manifest(location.manifest_key.clone());
                mirror(host, &location.prefix_key, manifest, slices);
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
