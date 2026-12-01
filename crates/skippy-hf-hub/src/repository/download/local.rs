use std::path::{Path, PathBuf};

use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use sha2::{Digest, Sha256};

use crate::cache::storage::{CacheLock, acquire_lock};
use crate::error::HFResult;

const TRANSFER_DIR: &str = ".cache/huggingface";

pub(super) fn ensure_local_repo_path(filename: &str) -> Result<(), String> {
    let normalized = filename.replace('\\', "/");
    let mut parts = normalized
        .split('/')
        .filter(|part| !matches!(*part, "" | "."));
    if parts
        .next()
        .is_some_and(|p| p.eq_ignore_ascii_case(".cache"))
        && parts
            .next()
            .is_some_and(|p| p.eq_ignore_ascii_case("huggingface"))
    {
        return Err(format!(
            "file path {filename:?} overlaps the reserved {TRANSFER_DIR} directory"
        ));
    }
    Ok(())
}

pub(super) struct LocalDownload {
    destination: PathBuf,
    pub(super) staged: PathBuf,
    _lock: CacheLock,
}

impl LocalDownload {
    pub(super) async fn prepare(
        local_dir: &Path,
        filename: &str,
        url: &str,
        content_id: &str,
    ) -> HFResult<Self> {
        let state_dir = local_dir.join(TRANSFER_DIR);
        // Path components normalize redundant separators and dot segments before
        // selecting the lock for this destination.
        let relative: PathBuf = Path::new(filename).components().collect();
        let destination = local_dir.join(&relative);
        let path_key =
            URL_SAFE_NO_PAD.encode(Sha256::digest(relative.as_os_str().as_encoded_bytes()));
        let lock = acquire_lock(&state_dir, "download", &path_key).await?;
        let content_key = URL_SAFE_NO_PAD.encode(Sha256::digest(format!("{url}\0{content_id}")));
        let staged = state_dir.join("download").join(path_key).join(content_key);
        std::fs::create_dir_all(staged.parent().unwrap())?;
        std::fs::create_dir_all(destination.parent().unwrap())?;
        Ok(Self {
            destination,
            staged,
            _lock: lock,
        })
    }

    pub(super) fn publish(&self, staged: &Path) -> HFResult<PathBuf> {
        std::fs::rename(staged, &self.destination)?;
        Ok(self.destination.clone())
    }
}
