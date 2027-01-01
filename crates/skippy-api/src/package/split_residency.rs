//! Resident tensors that cross trunk block boundaries in split execution.
use super::{PACKAGE_V2_MANIFEST, SkippyPackageIdentity, package_v2_executable_layer_count};
use crate::source_registry::is_content_addressed_gguf_ref;
use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use skippy_coordinator::topology::TokenEmbedding;
use skippy_package_format::{PackageManifest as PackageManifestV2, TensorStorage};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

/// Input token table stored by the first stage. A single-token lookup reads
/// one row, even when a tied output projection reads the full table on the
/// last stage. Returns zero when the table size is unavailable. GGUF sizes
/// include the alignment padding up to the next tensor.
#[must_use]
pub fn input_lookup_bytes(identity: &SkippyPackageIdentity) -> u64 {
    if !is_direct_gguf(identity) {
        return package_residency(identity).map_or(0, |layout| layout.embedding_bytes);
    }
    identity
        .source_files
        .iter()
        .find_map(|file| {
            skippy_model_artifact::gguf::scan_gguf_input_embedding_bytes(&file.path)
                .filter(|&bytes| bytes > 0)
        })
        .unwrap_or(0)
}

/// Endpoint ownership for a planner that may place both ends on one node.
/// An unknown inventory never authorizes a reduction in resident bytes.
#[must_use]
pub fn token_embedding(identity: &SkippyPackageIdentity) -> Option<TokenEmbedding> {
    let layout = split_residency(identity).ok()?;
    let bytes = std::num::NonZeroU64::new(layout.embedding_bytes)?;
    Some(if !layout.separate_head {
        TokenEmbedding::TiedOutput(bytes)
    } else if layout.final_embedding_bytes() > 0 {
        TokenEmbedding::SharedWithNextN(bytes)
    } else {
        TokenEmbedding::InputOnly(bytes)
    })
}

/// Bytes of the target tensors a DFlash draft borrows that the final stage of
/// a split does not otherwise load. Both a tied output head and an MTP
/// block without its own input can already require the token embedding.
/// Returns `0` when the tensor layout is unavailable.
#[must_use]
pub fn split_dflash_borrowed_tensor_bytes(identity: &SkippyPackageIdentity) -> u64 {
    match split_residency(identity) {
        Ok(embedding) => embedding.draft_only_bytes(),
        Err(error) => {
            tracing::debug!(
                package = identity.package_ref,
                error = format!("{error:#}"),
                "tensor sizes unavailable; not charging the DFlash draft's borrowed tensors"
            );
            0
        }
    }
}

/// Weight bytes folded into the last trunk block but placed separately by
/// llama.cpp. Index zero corresponds to global block `identity.layer_count`.
/// Includes one entry per NextN block, then one for the output projection and
/// norm. A model without NextN has only the output entry.
///
/// Subtract this vector's sum from the last trunk weight before assigning
/// devices. The target embedding stays on the input device when borrowed
/// only by MTP. A tied projection is charged once on the output device.
/// Incomplete or inconsistent inventories return `None`.
#[must_use]
pub fn split_tail_bytes(identity: &SkippyPackageIdentity) -> Option<Vec<u64>> {
    if identity.layer_weight_bytes.len() != identity.layer_count as usize {
        return None;
    }
    let last = *identity.layer_weight_bytes.last()?;
    split_residency(identity).ok()?.device_tail(last)
}

pub(super) const TOKEN_EMBD_TENSOR: &str = "token_embd.weight";
pub(super) const OUTPUT_TENSOR: &str = "output.weight";

#[derive(Default)]
struct NextNBlock {
    weights: u128,
    dedicated_input: bool,
}

/// The final stage materializes the target embedding at most once, even
/// when several NextN blocks, a tied head and a DFlash draft all read it.
pub(crate) struct SplitResidency {
    trunk_layers: u32,
    embedding_bytes: u64,
    separate_head: bool,
    output_weights: u128,
    nextn: BTreeMap<u32, NextNBlock>,
}

impl SplitResidency {
    #[must_use]
    pub(crate) fn new(trunk_layers: u32) -> Self {
        Self {
            trunk_layers,
            embedding_bytes: 0,
            separate_head: false,
            output_weights: 0,
            nextn: BTreeMap::new(),
        }
    }

    pub(crate) fn record(&mut self, name: &str, layer: Option<u32>, bytes: u64) {
        if let Some(block) = layer {
            if block >= self.trunk_layers {
                let nextn = self.nextn.entry(block).or_default();
                nextn.weights += u128::from(bytes);
                nextn.dedicated_input |= name.ends_with(".nextn.embed_tokens.weight") && bytes > 0;
            }
            return;
        }
        match name {
            TOKEN_EMBD_TENSOR => self.embedding_bytes = bytes,
            OUTPUT_TENSOR | "output_norm.weight" | "output_norm.bias" | "output.bias" => {
                self.separate_head |= name == OUTPUT_TENSOR && bytes > 0;
                self.output_weights += u128::from(bytes);
            }
            _ => {}
        }
    }

    #[must_use]
    pub(crate) fn final_embedding_bytes(&self) -> u64 {
        if self.separate_head && self.nextn.values().all(|block| block.dedicated_input) {
            0
        } else {
            self.embedding_bytes
        }
    }

    #[must_use]
    fn draft_only_bytes(&self) -> u64 {
        self.embedding_bytes - self.final_embedding_bytes()
    }

    #[must_use]
    fn device_tail(&self, last: u64) -> Option<Vec<u64>> {
        let mut remaining = last;
        let mut tail = Vec::with_capacity(self.nextn.len() + 1);
        for (&ordinal, block) in &self.nextn {
            let expected = self
                .trunk_layers
                .checked_add(u32::try_from(tail.len()).ok()?)?;
            if ordinal != expected || block.weights == 0 {
                return None;
            }
            let bytes = u64::try_from(block.weights).ok()?;
            remaining = remaining.checked_sub(bytes)?;
            tail.push(bytes);
        }
        let mut output = u64::try_from(self.output_weights).ok()?;
        if !self.separate_head {
            output = output.checked_add(self.embedding_bytes)?;
        }
        tail.push(output);
        (output <= remaining).then_some(tail)
    }
}

fn source_manifest(identity: &SkippyPackageIdentity) -> Option<&Path> {
    identity
        .source_files
        .iter()
        .map(|file| file.path.as_path())
        .find(|path| {
            path.file_name()
                .is_some_and(|name| name == PACKAGE_V2_MANIFEST)
        })
}

// Local-only packages can also use a content-addressed reference. A full
// package lists its root, and metadata-only packages list no source files.
fn is_direct_gguf(identity: &SkippyPackageIdentity) -> bool {
    is_content_addressed_gguf_ref(&identity.package_ref)
        && !identity.source_files.is_empty()
        && source_manifest(identity).is_none()
}

/// The local directory of a package-v2 identity: the package reference for a
/// local package, else the cached snapshot holding its metadata carrier, as
/// for a Hugging Face package, whose reference is an `hf://` name.
fn package_v2_dir(identity: &SkippyPackageIdentity) -> Option<PathBuf> {
    if let Some(root) = source_manifest(identity) {
        return root.parent().map(Path::to_path_buf);
    }
    let local = Path::new(&identity.package_ref);
    if local.join(PACKAGE_V2_MANIFEST).is_file() {
        return Some(local.to_path_buf());
    }
    identity
        .source_model_path
        .ancestors()
        .skip(1)
        .find(|dir| dir.join(PACKAGE_V2_MANIFEST).is_file())
        .map(Path::to_path_buf)
}

fn split_residency(identity: &SkippyPackageIdentity) -> Result<SplitResidency> {
    if !is_direct_gguf(identity) {
        return package_residency(identity);
    }
    anyhow::ensure!(
        !identity.source_files.is_empty() && skippy_runtime::native_runtime_loaded(),
        "native GGUF tensor inventory unavailable"
    );
    let mut layout = SplitResidency::new(identity.layer_count);
    let mut seen = BTreeSet::new();
    for file in &identity.source_files {
        let info = skippy_runtime::ModelInfo::open(&file.path)
            .with_context(|| format!("open {}", file.path.display()))?;
        for tensor in info.tensors()? {
            // The trunk has already been priced by the source identity.
            // Only retain names needed to deduplicate the remaining records.
            if tensor
                .layer_index
                .is_some_and(|index| index < identity.layer_count)
                || seen.contains(&tensor.name)
            {
                continue;
            }
            layout.record(&tensor.name, tensor.layer_index, tensor.byte_size);
            seen.insert(tensor.name);
        }
    }
    Ok(layout)
}

fn package_residency(identity: &SkippyPackageIdentity) -> Result<SplitResidency> {
    let package_dir = package_v2_dir(identity).context("missing package-v2 root")?;
    let manifest_path = package_dir.join(PACKAGE_V2_MANIFEST);
    let bytes = std::fs::read(&manifest_path)
        .with_context(|| format!("read {}", manifest_path.display()))?;
    anyhow::ensure!(
        hex::encode(Sha256::digest(&bytes)) == identity.manifest_sha256,
        "package-v2 root differs from the split identity"
    );
    let manifest: PackageManifestV2 =
        serde_json::from_slice(&bytes).context("parse package-v2 manifest")?;
    // The root authenticates the carrier, which holds the actual tensor
    // directory. A matching layer count alone says nothing about its layout.
    let artifact = super::metadata::metadata_artifact(&manifest)?;
    let carrier = &identity.source_model_path;
    anyhow::ensure!(
        manifest.source_model.sha256 == identity.source_model_sha256
            && carrier.metadata()?.len() == artifact.byte_size
            && super::file_sha256(carrier)? == artifact.sha256,
        "package-v2 metadata differs from the split identity"
    );
    let manifest = skippy_model::package_carrier::resolve_package_carrier(manifest, carrier)
        .context("resolve package-v2 metadata carrier")?;
    let trunk_layers = identity.layer_count;
    anyhow::ensure!(
        package_v2_executable_layer_count(&manifest)? == trunk_layers,
        "package-v2 trunk layer count does not match the split identity"
    );
    let mut layout = SplitResidency::new(trunk_layers);
    for tensor in &manifest.tensor_catalog.entries {
        if let TensorStorage::Owned { stored_length, .. } = tensor.storage {
            layout.record(&tensor.name, tensor.layer_ordinal, stored_length);
        }
    }
    anyhow::ensure!(
        layout.nextn.len() == (manifest.layer_count - trunk_layers) as usize,
        "incomplete package-v2 NextN weights"
    );
    Ok(layout)
}

#[cfg(test)]
mod tests {
    use super::{PACKAGE_V2_MANIFEST, SkippyPackageIdentity, SplitResidency, package_v2_dir};

    fn identity(package_ref: &str, source_model_path: std::path::PathBuf) -> SkippyPackageIdentity {
        SkippyPackageIdentity {
            package_ref: package_ref.to_string(),
            manifest_sha256: String::new(),
            source_model_path,
            source_model_sha256: String::new(),
            source_model_bytes: 1,
            source_files: Vec::new(),
            layer_weight_bytes: Vec::new(),
            layer_count: 1,
            activation_width: 1,
            tensor_count: 0,
            generation: None,
            publisher_defaults: None,
        }
    }

    #[test]
    fn direct_gguf_ignores_ancestor_package_manifests() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(PACKAGE_V2_MANIFEST), b"{}").unwrap();
        let nested = dir.path().join("nested");
        std::fs::create_dir(&nested).unwrap();
        let path = nested.join("model.gguf");
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        let tensor = super::TOKEN_EMBD_TENSOR;
        bytes.extend((tensor.len() as u64).to_le_bytes());
        bytes.extend(tensor.as_bytes());
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(8u64.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(32) + 32, 0);
        std::fs::write(&path, bytes).unwrap();
        let file = crate::package::source_file(&path, None).unwrap();
        let reference =
            crate::source_registry::content_addressed_package_ref(&file.sha256).unwrap();
        let mut direct = identity(&reference, path);
        direct.source_files.push(file);
        assert_eq!(super::input_lookup_bytes(&direct), 32);
    }

    #[test]
    fn a_hugging_face_package_is_read_from_its_cached_snapshot() {
        let snapshot = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(snapshot.path().join("shared")).unwrap();
        std::fs::write(snapshot.path().join(PACKAGE_V2_MANIFEST), b"{}").unwrap();
        let carrier = snapshot.path().join("shared/metadata.gguf");
        assert_eq!(
            package_v2_dir(&identity("hf://meshllm/demo@abc123", carrier.clone())),
            Some(snapshot.path().to_path_buf())
        );
        let local = snapshot.path().to_string_lossy().into_owned();
        assert_eq!(
            package_v2_dir(&identity(&local, carrier)),
            Some(snapshot.path().to_path_buf())
        );
        // A direct GGUF load has no package directory.
        let direct = tempfile::tempdir().unwrap();
        assert_eq!(
            package_v2_dir(&identity("model.gguf", direct.path().join("model.gguf"))),
            None
        );
    }

    #[test]
    fn an_untied_target_charges_its_token_embeddings_to_the_final_stage() {
        // Qwen3.6-27B Q4_K_M: 5120 x 248320 Q4_K embeddings, a separate head.
        let untied = [
            ("token_embd.weight", 715_161_600),
            ("blk.63.attn_norm.weight", 20_480),
            ("output.weight", 1_042_944_000),
        ];
        let mut embedding = SplitResidency::new(64);
        for (name, bytes) in untied {
            embedding.record(name, None, bytes);
        }
        assert_eq!(embedding.draft_only_bytes(), 715_161_600);
    }

    #[test]
    fn a_tied_target_already_loads_its_embeddings_on_the_final_stage() {
        let mut embedding = SplitResidency::new(2);
        embedding.record("token_embd.weight", None, 100);
        embedding.record("output_norm.weight", None, 4);
        assert_eq!(embedding.draft_only_bytes(), 0);
        embedding.record("output.weight", None, 0);
        assert_eq!(embedding.draft_only_bytes(), 0);
        assert_eq!(embedding.device_tail(104), Some(vec![104]));
    }

    #[test]
    fn device_tail_requires_contiguous_blocks_and_checked_totals() {
        let mut layout = SplitResidency::new(2);
        layout.record("output.weight", None, 72);
        layout.record("output.bias", None, 8);
        layout.record("blk.3.nextn.eh_proj.weight", Some(3), 13);
        assert!(layout.device_tail(120).is_none());
        layout.record("blk.2.nextn.eh_proj.weight", Some(2), 27);
        assert_eq!(layout.device_tail(120), Some(vec![27, 13, 80]));
        layout.record("blk.2.nextn.embed_tokens.weight", Some(2), u64::MAX);
        assert!(layout.device_tail(u64::MAX).is_none());
    }
}
