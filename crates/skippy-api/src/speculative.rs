//! Automatic draft discovery and conservative pairing shared by serving products.
use crate::serving::InferenceOptions;
use skippy_model_artifact::gguf::{
    GgufCompactMeta, is_mtp_companion, scan_gguf_compact_meta, supports_native_mtp,
};
use std::path::{Path, PathBuf};

mod acquisition;
mod catalog;
mod pairing;

pub use acquisition::{DraftAcquisition, DraftPreparationError, PreparedDraft};
pub use catalog::{
    DFLASH_PAIRING_INDEX_REPO, DFLASH_PAIRING_INDEX_SHA256, DraftCatalog, DraftIndexStatus,
};
pub use hf_hub::progress as download_progress;
pub use pairing::{
    DraftBackend, DraftOverride, DraftPlan, DraftProvenance, DraftSource, DraftTarget,
    DraftUnavailable,
};

/// Apply automatic draft selection only when the caller has no explicit plan.
/// An incompatible sibling disables speculation, matching the warn-disable policy.
pub fn apply_auto_speculation(options: &mut InferenceOptions, model_path: &Path) {
    let Some(draft) = discover_sibling_draft_model(model_path) else {
        return;
    };
    if incompatible_draft_pair_reason(model_path, &draft).is_some() {
        options.native_mtp_enabled = false;
        options.native_mtp_max_tokens = skippy_config::local_serving::NATIVE_MTP_DRAFT_TOKENS;
        options.speculative.native_mtp.enabled = false;
        options.speculative.effective_strategy = "disabled".into();
        return;
    }
    if options.native_mtp_enabled {
        options.native_mtp_draft_model_path = Some(draft);
        options.native_mtp_max_tokens = skippy_config::local_serving::DRAFT_MODEL_TOKENS;
        options.speculative.native_mtp.max_draft_tokens = options.native_mtp_max_tokens;
    } else {
        options.draft_model_path = Some(draft);
        options.speculative_window = skippy_config::local_serving::DRAFT_MODEL_TOKENS;
        options.adaptive_speculative_window = true;
        options.speculative.effective_strategy = "draft-model".into();
    }
}

/// Locate a sibling GGUF draft using the same deterministic ordering in both products.
/// An MTP companion is no such draft: see [`discover_mtp_companion`].
pub fn discover_sibling_draft_model(model_path: &Path) -> Option<PathBuf> {
    sibling_ggufs(model_path)?
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| {
                    let name = name.to_ascii_lowercase();
                    name.contains("draft") || name.contains("eagle")
                })
        })
        .filter(|path| !is_mtp_companion(path))
        .min()
}

/// Locate the MTP companion published beside a model that has no MTP blocks of
/// its own: same architecture, hidden width and trunk depth. For callers whose
/// user asked for MTP: memory planning does not count a companion, and a load
/// fails if it cannot attach.
pub fn discover_mtp_companion(model_path: &Path) -> Option<PathBuf> {
    let target = scan_gguf_compact_meta(model_path).filter(|_| !supports_native_mtp(model_path))?;
    let fits = |meta: GgufCompactMeta| {
        meta.architecture == target.architecture
            && meta.embedding_size == target.embedding_size
            && meta.executable_layer_count() == target.executable_layer_count()
    };
    sibling_ggufs(model_path)?
        .filter(|path| is_mtp_companion(path) && scan_gguf_compact_meta(path).is_some_and(fits))
        .min()
}

fn sibling_ggufs(model_path: &Path) -> Option<impl Iterator<Item = PathBuf>> {
    Some(
        std::fs::read_dir(model_path.parent()?)
            .ok()?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(move |path| path != model_path)
            .filter(|path| {
                path.extension()
                    .and_then(|extension| extension.to_str())
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
            }),
    )
}

/// Explain why automatic draft pairing cannot be enabled.
pub fn incompatible_draft_pair_reason(
    model_path: &Path,
    draft_model_path: &Path,
) -> Option<String> {
    let target_architecture = model_architecture_from_path(model_path);
    let draft_architecture = model_architecture_from_path(draft_model_path);
    match (target_architecture, draft_architecture) {
        (None, None) => {
            Some("target and draft model architecture metadata is unavailable".to_string())
        }
        (None, Some(_)) => Some("target model architecture metadata is unavailable".to_string()),
        (Some(_), None) => Some("draft model architecture metadata is unavailable".to_string()),
        (Some(target), Some(draft)) if target != draft => Some(format!(
            "target architecture {target} does not match draft architecture {draft}"
        )),
        _ => None,
    }
}

/// Whether `path` is a DFlash or DFlash2 block drafter, which reads target
/// hidden states and so cannot run as an ordinary draft model.
pub fn is_dflash_draft(path: &Path) -> bool {
    model_architecture_from_path(path).as_deref() == Some("dflash")
}

/// Read model metadata from a GGUF file or an acquired layer package.
pub fn scan_model_metadata(path: &Path) -> Option<GgufCompactMeta> {
    scan_gguf_compact_meta(path)
        .or_else(|| scan_gguf_compact_meta(&path.join("shared/metadata.gguf")))
}

fn normalize_architecture(architecture: &str) -> String {
    architecture.trim().to_ascii_lowercase().replace('-', "_")
}

fn model_architecture_from_path(path: &Path) -> Option<String> {
    scan_model_metadata(path)
        .map(|meta| normalize_architecture(&meta.architecture))
        .filter(|architecture| !architecture.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn installed_draft_selection_is_deterministic_and_filters_unrelated_files() {
        let directory = tempfile::tempdir().unwrap();
        for name in [
            "target.gguf",
            "z-draft.gguf",
            "a-eagle.GGUF",
            "draft.txt",
            "weights.gguf",
        ] {
            std::fs::write(directory.path().join(name), []).unwrap();
        }
        let target = directory.path().join("target.gguf");
        assert_eq!(
            discover_sibling_draft_model(&target),
            Some(directory.path().join("a-eagle.GGUF"))
        );
        assert!(discover_sibling_draft_model(Path::new("/missing/model.gguf")).is_none());
    }

    /// A GGUF header with a `trunk`-block model's shape and `nextn` MTP blocks.
    fn gguf(trunk: u32, nextn: u32, embedding: u32, tensors: &[&str]) -> Vec<u8> {
        fn string(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        }
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&4u64.to_le_bytes());
        string(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        string(&mut bytes, "qwen3moe");
        for (key, value) in [
            ("qwen3moe.block_count", trunk + nextn),
            ("qwen3moe.embedding_length", embedding),
            ("qwen3moe.nextn_predict_layers", nextn),
        ] {
            string(&mut bytes, key);
            bytes.extend_from_slice(&4u32.to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for tensor in tensors {
            string(&mut bytes, tensor);
            bytes.extend_from_slice(&1u32.to_le_bytes());
            bytes.extend_from_slice(&1u64.to_le_bytes());
            bytes.extend_from_slice(&0u32.to_le_bytes());
            bytes.extend_from_slice(&0u64.to_le_bytes());
        }
        bytes
    }

    const TRUNK: &str = "blk.0.attn_norm.weight";
    const HEAD: &str = "blk.2.nextn.eh_proj.weight";

    fn options(native_mtp: bool) -> InferenceOptions {
        InferenceOptions::direct_single_stage_defaults(
            "model".into(),
            skippy_config::local_serving::MAX_OUTPUT_TOKENS,
            4,
            native_mtp,
        )
    }

    #[test]
    fn a_companion_beside_the_model_changes_nothing_by_default() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("qwen3-Q4_K_M.gguf");
        for (model, name) in [
            (gguf(2, 0, 64, &[TRUNK]), "mtp-qwen3-BF16.gguf"),
            (gguf(2, 0, 64, &[TRUNK]), "mtp-draft-qwen3.gguf"),
            (gguf(2, 1, 64, &[TRUNK, HEAD]), "mtp-draft-qwen3.gguf"),
        ] {
            let companion = directory.path().join(name);
            std::fs::write(&target, model).unwrap();
            std::fs::write(&companion, gguf(2, 1, 64, &[HEAD])).unwrap();

            assert_eq!(discover_sibling_draft_model(&target), None, "{name}");
            for native_mtp in [true, false] {
                let mut automatic = options(native_mtp);
                apply_auto_speculation(&mut automatic, &target);
                assert_eq!(automatic, options(native_mtp), "{name}");
            }
            std::fs::remove_file(companion).unwrap();
        }
    }

    #[test]
    fn companion_discovery_finds_the_one_made_for_the_model() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("qwen3-Q4_K_M.gguf");
        let companion = directory.path().join("mtp-qwen3-BF16.gguf");
        let plain = gguf(2, 0, 64, &[TRUNK]);
        let integrated = gguf(2, 1, 64, &[TRUNK, HEAD]);
        for (model, heads, fits) in [
            (&plain, gguf(2, 1, 64, &[HEAD]), true),
            (&plain, gguf(2, 1, 128, &[HEAD]), false),
            (
                &plain,
                gguf(4, 1, 64, &["blk.4.nextn.eh_proj.weight"]),
                false,
            ),
            (&plain, b"unreadable".to_vec(), false),
            // The model's own heads need no companion.
            (&integrated, gguf(2, 1, 64, &[HEAD]), false),
        ] {
            std::fs::write(&target, model).unwrap();
            std::fs::write(&companion, heads).unwrap();
            assert_eq!(
                discover_mtp_companion(&target),
                fits.then(|| companion.clone())
            );
        }
    }

    #[test]
    fn automatic_pairing_preserves_native_mtp_without_a_draft_and_disables_unknown_pairings() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("target.gguf");
        let mut options = InferenceOptions::direct_single_stage_defaults(
            "model".into(),
            skippy_config::local_serving::MAX_OUTPUT_TOKENS,
            4,
            true,
        );
        let original = options.clone();
        apply_auto_speculation(&mut options, &target);
        assert_eq!(options, original);
        std::fs::write(directory.path().join("draft.gguf"), []).unwrap();
        apply_auto_speculation(&mut options, &target);
        assert!(!options.native_mtp_enabled);
        assert!(!options.speculative.native_mtp.enabled);
        assert_eq!(options.speculative.effective_strategy, "disabled");
        assert!(options.draft_model_path.is_none());
        assert!(options.native_mtp_draft_model_path.is_none());
    }
}
