//! MTP companions: GGUFs that hold only a model's multi-token prediction
//! blocks, published beside the model they draft for.

use std::path::{Path, PathBuf};

use skippy_model_ref::has_mtp_companion_name;

use super::{
    GgufHeader, GgufType, block_index, open_gguf_header, read_gguf_string, read_gguf_value_as_u32,
    read_u32, scan_gguf_compact_meta, scan_gguf_tensor_names_any, skip_gguf_value, split_bundle,
};

/// Whether the GGUF at `path` is an MTP companion, not a model of its own.
///
/// Its header decides, by the test the native loader makes: it declares MTP
/// blocks and holds none of the trunk. Only a file whose header cannot be read
/// goes by its name.
pub fn is_mtp_companion(path: &Path) -> bool {
    // Splitting a file leaves its metadata in the first shard.
    let shards = split_bundle::split_gguf_shard_paths(path).unwrap_or_default();
    let path = shards.first().map_or(path, PathBuf::as_path);
    holds_only_mtp_blocks(path).unwrap_or_else(|| {
        path.file_name()
            .and_then(|name| name.to_str())
            .is_some_and(has_mtp_companion_name)
    })
}

/// `None` when a header, or a shard of a split file, cannot be read.
fn holds_only_mtp_blocks(path: &Path) -> Option<bool> {
    if !declares_mtp_blocks(path)? {
        return Some(false);
    }
    let meta = scan_gguf_compact_meta(path)?;
    let trunk = meta.layer_count.saturating_sub(meta.nextn_predict_layers) as usize;
    let shards =
        split_bundle::split_gguf_shard_paths(path).unwrap_or_else(|| vec![path.to_path_buf()]);
    let mut has_block = false;
    // The first shard of a model may hold no block at all.
    for shard in &shards {
        let has_trunk = scan_gguf_tensor_names_any(shard, |name| {
            let block = block_index(name);
            has_block |= block.is_some();
            block.is_some_and(|block| block < trunk)
        })?;
        if has_trunk {
            return Some(false);
        }
    }
    (!shards.is_empty()).then_some(has_block)
}

/// Stops at the tokenizer that follows the hyperparameters: its arrays are most
/// of a header, and a listing asks this of every file.
// shortcut: a companion that names its MTP blocks after the tokenizer counts as a
// model. Read on once a converter writes that; it takes about 60 ms per file.
fn declares_mtp_blocks(path: &Path) -> Option<bool> {
    let GgufHeader {
        file: mut reader,
        n_kv,
        ..
    } = open_gguf_header(path)?;
    let mut in_hyperparameters = false;
    for _ in 0..n_kv {
        let key = read_gguf_string(&mut reader).ok()?;
        if in_hyperparameters && key.starts_with("tokenizer.") {
            break;
        }
        in_hyperparameters |= key.ends_with(".block_count");
        let value_type = GgufType::from_u32(read_u32(&mut reader).ok()?)?;
        if key.ends_with(".nextn_predict_layers") {
            let layers = read_gguf_value_as_u32(&mut reader, value_type).ok()?;
            return Some(layers.is_some_and(|layers| layers > 0));
        }
        skip_gguf_value(&mut reader, value_type).ok()?;
    }
    Some(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A header of a model with `blocks` blocks, the last `nextn` of them MTP,
    /// and tokenizer keys on both sides of its hyperparameters.
    fn gguf(blocks: u32, nextn: u32, tensors: &[&str]) -> Vec<u8> {
        fn string(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        }
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&5u64.to_le_bytes());
        for (key, value) in [
            ("general.architecture", "glm4moe"),
            ("tokenizer.ggml.model", "gpt2"),
        ] {
            string(&mut bytes, key);
            bytes.extend_from_slice(&8u32.to_le_bytes());
            string(&mut bytes, value);
        }
        for (key, value) in [
            ("glm4moe.block_count", blocks),
            ("glm4moe.nextn_predict_layers", nextn),
        ] {
            string(&mut bytes, key);
            bytes.extend_from_slice(&4u32.to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        string(&mut bytes, "tokenizer.ggml.pre");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        string(&mut bytes, "default");
        for tensor in tensors {
            string(&mut bytes, tensor);
            bytes.extend_from_slice(&1u32.to_le_bytes());
            bytes.extend_from_slice(&1u64.to_le_bytes());
            bytes.extend_from_slice(&0u32.to_le_bytes());
            bytes.extend_from_slice(&0u64.to_le_bytes());
        }
        bytes
    }

    fn classify(files: &[(&str, Vec<u8>)]) -> bool {
        let dir = std::env::temp_dir().join(format!(
            "skippy-mtp-companion-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, bytes) in files {
            std::fs::write(dir.join(name), bytes).unwrap();
        }
        let companion = is_mtp_companion(&dir.join(files[0].0));
        std::fs::remove_dir_all(&dir).unwrap();
        companion
    }

    const TRUNK: &str = "blk.0.attn_norm.weight";
    const HEAD: &str = "blk.46.nextn.eh_proj.weight";

    #[test]
    fn mtp_blocks_without_a_trunk_are_a_companion_under_any_name() {
        let heads = gguf(47, 1, &["token_embd.weight", HEAD]);
        for name in ["mtp-glm-BF16.gguf", "glm-heads-Q4_K_M.gguf"] {
            assert!(classify(&[(name, heads.clone())]), "{name}");
        }
        // A companion may number its own blocks from zero.
        assert!(classify(&[("mtp-glm.gguf", gguf(1, 1, &[TRUNK]))]));
    }

    #[test]
    fn a_model_is_no_companion_under_any_name() {
        for name in ["glm-MTP-Q4_K_M.gguf", "mtp-glm-Q4_K_M.gguf"] {
            for (nextn, tensors) in [(0, &[TRUNK][..]), (1, &[TRUNK, HEAD]), (1, &[])] {
                assert!(
                    !classify(&[(name, gguf(47, nextn, tensors))]),
                    "{name} with {tensors:?}"
                );
            }
        }
    }

    #[test]
    fn a_split_model_with_its_trunk_in_a_later_shard_is_no_companion() {
        let first = gguf(47, 1, &["token_embd.weight", HEAD]);
        let trunk = gguf(47, 1, &[TRUNK]);
        assert!(!classify(&[
            ("glm-Q4_K_M-00001-of-00002.gguf", first.clone()),
            ("glm-Q4_K_M-00002-of-00002.gguf", trunk),
        ]));
        // With a shard missing, only the name is left to go by.
        assert!(!classify(&[("glm-Q4_K_M-00001-of-00002.gguf", first)]));
    }

    #[test]
    fn every_shard_of_a_split_companion_is_a_companion() {
        let first = "mtp-glm-BF16-00001-of-00002.gguf";
        let second = "mtp-glm-BF16-00002-of-00002.gguf";
        let heads = gguf(47, 1, &["token_embd.weight"]);
        // Only the first shard says that these are MTP blocks.
        let rest = gguf(0, 0, &[HEAD]);
        assert!(classify(&[(first, heads.clone()), (second, rest.clone())]));
        assert!(classify(&[(second, rest), (first, heads)]));
    }

    #[test]
    fn an_unreadable_file_goes_by_its_name() {
        assert!(classify(&[("MTP-glm-BF16.gguf", Vec::new())]));
        assert!(!classify(&[("glm-MTP-BF16.gguf", Vec::new())]));
    }
}
