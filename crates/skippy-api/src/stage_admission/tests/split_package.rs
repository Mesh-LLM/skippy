//! Package v2 serializes only the root. The inventory used by split
//! placement comes from the GGUF metadata carrier, not the root JSON.
use super::{PackageManifest, Path, TensorStorage, artifact};
use skippy_model::gguf_metadata::{GgufKv, write_kv};

pub(super) fn write_inventory(dir: &Path, manifest: &PackageManifest) {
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
    parts.push(artifact("metadata", "metadata.gguf", bytes.len() as u64));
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
    skippy_model::package_carrier::resolve_package_carrier_from_dir(root, dir).unwrap();
}
