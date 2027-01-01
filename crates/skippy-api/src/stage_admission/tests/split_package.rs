//! Package v2 serializes only the root. The inventory used by split
//! placement comes from the GGUF metadata carrier, not the root JSON.
use super::{PackageManifest, Path, TensorStorage, artifact};
use crate::package::{SkippyPackageIdentity, metadata::identity_from_package_v2_metadata};
use sha2::{Digest, Sha256};
use skippy_model::gguf_metadata::{GgufKv, write_kv};

pub(super) fn write_inventory(dir: &Path, manifest: &PackageManifest) -> SkippyPackageIdentity {
    let mut root = manifest.clone();
    let tensors: Vec<_> = manifest
        .tensor_catalog
        .entries
        .iter()
        .filter(|tensor| matches!(tensor.storage, TensorStorage::Owned { .. }))
        .collect();
    let count = tensors.len();
    let layers = root.layer_count;
    let part = tensors
        .iter()
        .map(|t| t.layer_ordinal.unwrap_or(layers))
        .collect();
    let fields = [
        GgufKv::string("general.architecture", "llama"),
        GgufKv::u32("llama.embedding_length", 4),
        GgufKv::u32("llama.nextn_predict_layers", layers - 2),
        GgufKv::bool("skippy.package.metadata_only", true),
        GgufKv::u32("skippy.package.part_count", layers + 1),
        GgufKv::u32("skippy.package.locator_schema", 1),
        GgufKv::array_u32("skippy.package.tensor_part", part),
        GgufKv::array_u32(
            "skippy.package.tensor_offset",
            (0..count as u32).map(|n| n * 32).collect(),
        ),
        GgufKv::array_u32("skippy.package.tensor_size", vec![32; count]),
        GgufKv::array_u32("skippy.package.tensor_alignment", vec![32; count]),
    ];
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3_u32.to_le_bytes());
    bytes.extend((count as u64).to_le_bytes());
    bytes.extend((fields.len() as u64).to_le_bytes());
    for field in fields {
        write_kv(&mut bytes, &field).unwrap();
    }
    for (index, tensor) in tensors.iter().enumerate() {
        bytes.extend((tensor.name.len() as u64).to_le_bytes());
        bytes.extend(tensor.name.as_bytes());
        bytes.extend(2_u32.to_le_bytes());
        bytes.extend(4_u64.to_le_bytes());
        bytes.extend(4_u64.to_le_bytes());
        bytes.extend(1_u32.to_le_bytes());
        bytes.extend((index as u64 * 32).to_le_bytes());
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    let size = count as u64 * 32;
    let mut parts = (0..layers)
        .map(|layer| {
            artifact(
                &format!("part-{layer:05}"),
                &format!("layers/layer-{layer:05}.gguf"),
                size,
            )
        })
        .collect::<Vec<_>>();
    parts.push(artifact("shared", "shared/weights.gguf", size));
    let mut metadata = artifact("metadata", "metadata.gguf", bytes.len() as u64);
    metadata.sha256 = hex::encode(Sha256::digest(&bytes));
    parts.push(metadata);
    root.source_model.metadata_artifact_id = "metadata".to_string();
    root.artifact_catalog.entries = parts;
    root.package_id = root.computed_package_id().unwrap();
    root.validate_root().unwrap();
    std::fs::write(dir.join("metadata.gguf"), bytes).unwrap();
    std::fs::write(
        dir.join("model-package.json"),
        serde_json::to_vec(&root).unwrap(),
    )
    .unwrap();
    let path = dir.to_str().unwrap();
    identity_from_package_v2_metadata(path, path, None).unwrap()
}

#[test]
fn cached_inventory_is_bound_to_both_manifest_and_metadata() {
    use crate::package::{
        input_lookup_bytes, split_dflash_borrowed_tensor_bytes, split_tail_bytes,
    };
    let dir = tempfile::tempdir().unwrap();
    let mut m = super::manifest();
    m.layer_count = 2;
    m.tensor_catalog.entries = vec![
        super::tensor("a", "blk.0.attn_norm.weight", "weights-a", Some(0)),
        super::tensor("b", "blk.1.attn_norm.weight", "weights-a", Some(1)),
        super::tensor("c", "token_embd.weight", "weights-a", None),
        super::tensor("d", "output.weight", "weights-b", None),
    ];
    let mut identity = write_inventory(dir.path(), &m);
    identity.package_ref = "hf://owner/model@rev".into();
    assert_eq!(input_lookup_bytes(&identity), 32);
    assert_eq!(split_tail_bytes(&identity), Some(vec![32]));
    assert_eq!(split_dflash_borrowed_tensor_bytes(&identity), 32);

    let root = dir.path().join("model-package.json");
    let mut local = identity.clone();
    local.package_ref =
        crate::source_registry::content_addressed_package_ref(&local.source_model_sha256).unwrap();
    assert_eq!(split_tail_bytes(&local), Some(vec![32]));
    local
        .source_files
        .push(crate::package::source_file(&root, None).unwrap());
    assert_eq!(input_lookup_bytes(&local), 32);
    assert_eq!(split_tail_bytes(&local), Some(vec![32]));

    let unavailable = || {
        assert_eq!(input_lookup_bytes(&identity), 0);
        assert_eq!(split_tail_bytes(&identity), None);
        assert_eq!(crate::package::token_embedding(&identity), None);
        assert_eq!(split_dflash_borrowed_tensor_bytes(&identity), 0);
    };
    let saved = std::fs::read(&root).unwrap();
    // Same trunk and byte totals, but a different valid package root.
    m.model_id = "other/model".into();
    let other = write_inventory(dir.path(), &m);
    assert_ne!(identity.manifest_sha256, other.manifest_sha256);
    unavailable();

    // Restore the original root but replace its carrier with a same-size one.
    let carrier = dir.path().join("metadata.gguf");
    let size = std::fs::metadata(&carrier).unwrap().len();
    m.tensor_catalog.entries[3].name = "unused.weight".into();
    write_inventory(dir.path(), &m);
    assert_eq!(std::fs::metadata(&carrier).unwrap().len(), size);
    std::fs::write(root, saved).unwrap();
    unavailable();
}
