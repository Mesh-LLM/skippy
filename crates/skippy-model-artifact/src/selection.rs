//! Artifact preference shared by the Mesh and standalone CLIs.

use std::cmp::Ordering;

use skippy_model_ref::{is_gguf_weights_name, is_listed_mtp_companion, split_gguf_shard_info};

use crate::ModelArtifactFile;

pub fn file_preference_score(file: &str) -> usize {
    if file.contains("-00001-of-") {
        return 0;
    }
    const PREFERRED: &[&str] = &[
        "Q4_K_M", "Q4_K_S", "Q4_1", "Q5_K_M", "Q5_K_S", "Q8_0", "BF16",
    ];
    PREFERRED
        .iter()
        .position(|needle| file.contains(needle))
        .map(|pos| pos + 1)
        .unwrap_or(PREFERRED.len() + 2)
}

pub fn gguf_variant_size_bytes(file: &str, siblings: &[ModelArtifactFile]) -> Option<u64> {
    if let Some(primary) = split_gguf_shard_info(file) {
        let mut total = 0u64;
        let mut matched = false;
        for candidate in siblings {
            let Some(shard) = split_gguf_shard_info(&candidate.path) else {
                continue;
            };
            if shard.prefix == primary.prefix && shard.total == primary.total {
                matched = true;
                total = total.checked_add(candidate.size_bytes?)?;
            }
        }
        return matched.then_some(total);
    }
    siblings
        .iter()
        .find(|candidate| candidate.path == file)
        .and_then(|candidate| candidate.size_bytes)
}

pub fn compare_gguf_candidates_by_fit(
    left_file: &str,
    left_size: Option<u64>,
    right_file: &str,
    right_size: Option<u64>,
    available_bytes: u64,
) -> Ordering {
    if available_bytes > 0 {
        match (left_size, right_size) {
            (Some(left), Some(right)) => {
                let left_bucket = fit_bucket(left, available_bytes);
                let right_bucket = fit_bucket(right, available_bytes);
                if left_bucket != right_bucket {
                    return left_bucket.cmp(&right_bucket);
                }
                let size_order = if left_bucket <= 1 {
                    right.cmp(&left)
                } else {
                    left.cmp(&right)
                };
                if size_order != Ordering::Equal {
                    return size_order;
                }
            }
            (Some(_), None) => return Ordering::Less,
            (None, Some(_)) => return Ordering::Greater,
            (None, None) => {}
        }
    }
    file_preference_score(left_file)
        .cmp(&file_preference_score(right_file))
        .then_with(|| left_file.cmp(right_file))
}

fn fit_bucket(size_bytes: u64, available_bytes: u64) -> u8 {
    if size_bytes.saturating_mul(10) <= available_bytes.saturating_mul(9) {
        0
    } else if size_bytes.saturating_mul(10) <= available_bytes.saturating_mul(11) {
        1
    } else {
        2
    }
}

/// A runnable Hub artifact starts with a GGUF model file or its first shard.
pub fn is_gguf_model_candidate(file: &str, files: &[ModelArtifactFile]) -> bool {
    is_primary_gguf_file(file, files)
        && !is_listed_mtp_companion(file, files.iter().map(|file| file.path.as_str()))
}

/// [`is_gguf_model_candidate`] without its check for MTP companions, for a
/// file at hand, whose header answers that
/// ([`is_mtp_companion`](crate::gguf::is_mtp_companion)), or one asked for by
/// name.
pub fn is_primary_gguf_file(file: &str, files: &[ModelArtifactFile]) -> bool {
    is_gguf_weights_name(file) && has_complete_gguf_parts(file, files)
}

pub(crate) fn has_complete_gguf_parts(file: &str, files: &[ModelArtifactFile]) -> bool {
    let Some(primary) = split_gguf_shard_info(file) else {
        return true;
    };
    if primary.part != "00001" {
        return false;
    }
    let total = primary
        .total
        .parse::<usize>()
        .expect("validated shard total");
    let mut parts = std::collections::HashSet::new();
    for candidate in files {
        if let Some(shard) = split_gguf_shard_info(&candidate.path)
            && shard.prefix == primary.prefix
            && shard.total == primary.total
            && shard.part > "00000"
            && shard.part <= primary.total
        {
            parts.insert(shard.part);
        }
    }
    total > 0 && parts.len() == total
}

/// Whether a file, by its name and the names around it, is a model.
pub(crate) type IsModel = fn(&str, &[ModelArtifactFile]) -> bool;

pub fn select_default_gguf_file(
    files: &[ModelArtifactFile],
    available_bytes: u64,
) -> Option<ModelArtifactFile> {
    select_default_gguf_file_by(files, available_bytes, is_gguf_model_candidate)
}

pub(crate) fn select_default_gguf_file_by(
    files: &[ModelArtifactFile],
    available_bytes: u64,
    is_model: IsModel,
) -> Option<ModelArtifactFile> {
    let mut candidates = files
        .iter()
        .filter(|file| is_model(&file.path, files))
        .map(|file| (file.clone(), gguf_variant_size_bytes(&file.path, files)))
        .collect::<Vec<_>>();
    candidates.sort_by(|left, right| {
        compare_gguf_candidates_by_fit(
            &left.0.path,
            left.1,
            &right.0.path,
            right.1,
            available_bytes,
        )
    });
    candidates.into_iter().next().map(|(file, _)| file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_largest_fitting_variant_using_mesh_buckets() {
        let files = [
            ModelArtifactFile {
                path: "model-Q4_K_M.gguf".into(),
                size_bytes: Some(4),
                sha256: None,
            },
            ModelArtifactFile {
                path: "model-Q8_0.gguf".into(),
                size_bytes: Some(8),
                sha256: None,
            },
            ModelArtifactFile {
                path: "model-BF16.gguf".into(),
                size_bytes: Some(16),
                sha256: None,
            },
            ModelArtifactFile {
                path: "mmproj.gguf".into(),
                size_bytes: Some(1),
                sha256: None,
            },
        ];
        assert_eq!(
            select_default_gguf_file(&files, 10).unwrap().path,
            "model-Q8_0.gguf"
        );
        assert_eq!(
            select_default_gguf_file(&files, 0).unwrap().path,
            "model-Q4_K_M.gguf"
        );
    }
}
