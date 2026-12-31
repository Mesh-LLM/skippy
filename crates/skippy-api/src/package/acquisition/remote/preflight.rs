//! Disk space needed for package files missing from a Hub snapshot.
use super::NeededPackageFile;
use anyhow::{Context, Result};
use hf_hub::{HFRepositorySync, RepoTypeModel};
use skippy_package_format::Artifact;
use std::{collections::HashSet, path::Path};

// The Hub names the snapshot after the immutable commit it resolved for the revision.
fn snapshot_commit(package_dir: &Path) -> Result<&str> {
    package_dir
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .context("package snapshot directory has no commit name")
}

pub(super) fn package_bytes_to_fetch(
    model: &HFRepositorySync<RepoTypeModel>,
    package_dir: &Path,
    missing: &[&NeededPackageFile],
) -> Result<u64> {
    let commit = snapshot_commit(package_dir)?;
    let mut total = 0_u64;
    let mut counted = HashSet::new();
    for (file, size, sha256) in missing {
        // Metadata, embeddings and output can share a single legacy file.
        if !counted.insert(file) {
            continue;
        }
        let bytes = match (size, sha256) {
            (Some(size), Some(sha256)) => model
                .cached_bytes_to_fetch(commit, &file.to_string_lossy(), sha256, *size)
                .with_context(|| format!("check cached file {}", file.display()))?,
            (Some(size), None) => *size,
            (None, _) => 0,
        };
        total = total
            .checked_add(bytes)
            .context("package file byte count overflow")?;
    }
    Ok(total)
}

pub(super) fn stage_bytes_to_fetch(
    model: &HFRepositorySync<RepoTypeModel>,
    package_dir: &Path,
    missing: &[(Artifact, bool)],
) -> Result<u64> {
    let commit = snapshot_commit(package_dir)?;
    let mut total = 0_u64;
    for (artifact, cached) in missing {
        // A forced replacement is written beside the corrupt blob until rename.
        let bytes = if *cached {
            artifact.byte_size
        } else {
            model
                .cached_bytes_to_fetch(commit, &artifact.path, &artifact.sha256, artifact.byte_size)
                .with_context(|| format!("check cached artifact {}", artifact.path))?
        };
        total = total
            .checked_add(bytes)
            .context("package-v2 artifact byte count overflow")?;
    }
    Ok(total)
}

/// A zero estimate needs no disk query, including when the manifest omits sizes.
pub(super) fn ensure_download_fits(
    context: &str,
    needed_bytes: u64,
    package_dir: &Path,
) -> Result<()> {
    if needed_bytes == 0 {
        return Ok(());
    }
    let free_bytes = skippy_cache::fsinfo::available_bytes(package_dir).with_context(|| {
        format!(
            "failed to read the free space for {}",
            package_dir.display()
        )
    })?;
    anyhow::ensure!(
        needed_bytes <= free_bytes,
        "not enough disk space to download {context}: it needs {} and the disk holding {} has {} free",
        gigabytes(needed_bytes),
        package_dir.display(),
        gigabytes(free_bytes)
    );
    Ok(())
}

fn gigabytes(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}
