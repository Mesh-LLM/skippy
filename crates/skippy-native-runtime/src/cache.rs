use crate::{
    NativeRuntimeManifest,
    manifest::{NATIVE_RUNTIME_MANIFEST_FILE, validate_runtime_identity},
};
use anyhow::{Context, Result, bail};
use semver::Version;
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::ErrorKind,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

/// Relative path of the hardware benchmark executable shipped by GPU runtimes.
///
/// The manifest checksum must include this path before the executable is
/// selected or run. CPU and Vulkan runtimes intentionally do not provide it.
#[cfg(target_os = "windows")]
pub const GPU_BENCHMARK_TOOL_PATH: &str = "tools/skippy-gpu-benchmark.exe";
#[cfg(not(target_os = "windows"))]
pub const GPU_BENCHMARK_TOOL_PATH: &str = "tools/skippy-gpu-benchmark";

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct NativeRuntimeCacheRoot {
    pub path: PathBuf,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct InstalledNativeRuntime {
    pub release_version: String,
    pub native_runtime_id: String,
    pub flavor: String,
    pub path: PathBuf,
    pub manifest: NativeRuntimeManifest,
}

/// A cache entry that could not be read as a valid installed runtime during a
/// lenient scan, together with the reason it was skipped.
#[derive(Clone, Debug)]
pub struct SkippedNativeRuntime {
    pub path: PathBuf,
    pub reason: String,
}

/// Result of leniently enumerating the runtime cache: every readable runtime
/// plus every entry that had to be skipped.
#[derive(Debug, Default)]
pub struct LenientInstalledScan {
    pub runtimes: Vec<InstalledNativeRuntime>,
    pub skipped: Vec<SkippedNativeRuntime>,
}

impl InstalledNativeRuntime {
    /// Resolve the manifest-verified GPU benchmark helper inside this runtime.
    pub fn gpu_benchmark_tool(&self) -> Result<PathBuf> {
        if !self
            .manifest
            .runtime
            .tools
            .contains_key(GPU_BENCHMARK_TOOL_PATH)
        {
            anyhow::bail!(
                "native runtime {} does not provide the GPU benchmark tool",
                self.native_runtime_id
            );
        }
        let path = self.path.join(GPU_BENCHMARK_TOOL_PATH);
        if !path.is_file() {
            anyhow::bail!(
                "native runtime GPU benchmark tool is missing: {}",
                path.display()
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            if fs::metadata(&path)?.permissions().mode() & 0o111 == 0 {
                anyhow::bail!(
                    "native runtime GPU benchmark tool is not executable: {}",
                    path.display()
                );
            }
        }
        Ok(path)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeRuntimePruneMode {
    KeepActiveAndPrevious,
    ActiveOnly,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CachePrunePlan {
    #[serde(default)]
    pub remove_dirs: Vec<PathBuf>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeRuntimeCache {
    root: PathBuf,
}

impl NativeRuntimeCache {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn runtime_dir(&self, release_version: &str, native_runtime_id: &str) -> PathBuf {
        self.root.join(release_version).join(native_runtime_id)
    }

    /// Resolve a cache entry that a destructive operation is about to create or
    /// delete. Both identity fields must be a single path component, and an
    /// existing entry must still resolve below the canonical cache root.
    fn checked_runtime_dir(
        &self,
        release_version: &str,
        native_runtime_id: &str,
    ) -> Result<PathBuf> {
        validate_runtime_identity(release_version)
            .with_context(|| format!("native runtime cache release_version {release_version:?}"))?;
        validate_runtime_identity(native_runtime_id)
            .with_context(|| format!("native runtime cache identity {native_runtime_id:?}"))?;
        let target = self.root.join(release_version).join(native_runtime_id);
        let Ok(root) = self.root.canonicalize() else {
            return Ok(target);
        };
        if let Some(parent) = target.parent() {
            match parent.symlink_metadata() {
                Ok(_) => {
                    let canonical = parent.canonicalize().with_context(|| {
                        format!(
                            "canonicalize native runtime cache parent {}",
                            parent.display()
                        )
                    })?;
                    if !canonical.starts_with(&root) {
                        bail!("native runtime cache parent escapes its root: {release_version}");
                    }
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    return Err(error).with_context(|| {
                        format!("inspect native runtime cache parent {}", parent.display())
                    });
                }
            }
        }
        if target.symlink_metadata().is_ok() {
            let canonical = target.canonicalize().with_context(|| {
                format!(
                    "canonicalize native runtime cache entry {}",
                    target.display()
                )
            })?;
            if !canonical.starts_with(&root) {
                bail!(
                    "native runtime cache entry escapes its root: {release_version}/{native_runtime_id}"
                );
            }
        }
        Ok(target)
    }

    /// Create the release directory only after confirming it resolves below
    /// the canonical cache root. A symlinked release directory must not let an
    /// install create a new runtime outside the cache.
    fn ensure_runtime_parent(&self, target: &Path) -> Result<()> {
        fs::create_dir_all(&self.root)
            .with_context(|| format!("create native runtime cache {}", self.root.display()))?;
        let root = self.root.canonicalize().with_context(|| {
            format!("canonicalize native runtime cache {}", self.root.display())
        })?;
        let parent = target
            .parent()
            .context("native runtime cache entry has no parent")?;
        match fs::symlink_metadata(parent) {
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                if let Err(error) = fs::create_dir(parent)
                    && error.kind() != std::io::ErrorKind::AlreadyExists
                {
                    return Err(error).with_context(|| {
                        format!(
                            "create native runtime release directory {}",
                            parent.display()
                        )
                    });
                }
            }
            Err(error) => {
                return Err(error).with_context(|| {
                    format!(
                        "inspect native runtime release directory {}",
                        parent.display()
                    )
                });
            }
        }
        let canonical_parent = parent.canonicalize().with_context(|| {
            format!(
                "canonicalize native runtime release directory {}",
                parent.display()
            )
        })?;
        if !canonical_parent.starts_with(&root) {
            bail!(
                "native runtime release directory escapes its cache root: {}",
                parent.display()
            );
        }
        Ok(())
    }

    pub fn installed(&self) -> Result<Vec<InstalledNativeRuntime>> {
        let mut installed = Vec::new();
        if !self.root.exists() {
            return Ok(installed);
        }
        for version_entry in fs::read_dir(&self.root)
            .with_context(|| format!("read native runtime cache {}", self.root.display()))?
        {
            let version_entry = version_entry?;
            if !version_entry.file_type()?.is_dir() {
                continue;
            }
            installed.extend(installed_in_version_dir(&version_entry.path())?);
        }
        installed.sort_by(|left, right| {
            (&left.release_version, &left.native_runtime_id)
                .cmp(&(&right.release_version, &right.native_runtime_id))
        });
        Ok(installed)
    }

    /// Enumerates the whole cache leniently: entries whose manifests are
    /// missing, malformed, or fail checksum verification are collected as
    /// skipped instead of failing the scan.
    ///
    /// Startup paths must use this instead of [`Self::installed`] so a stale
    /// entry written by an older Skippy version (pre-checksum manifests) can
    /// never abort runtime resolution while a valid runtime is present or
    /// installable.
    pub fn installed_lenient(&self) -> Result<LenientInstalledScan> {
        self.scan(None, &[])
    }

    /// The entries that cannot be used, with the reason, for one release or for
    /// all. `readable` holds the runtimes already found to be valid: they are
    /// not read again, because that means hashing all their files.
    pub fn damaged(
        &self,
        release_version: Option<&str>,
        readable: &[InstalledNativeRuntime],
    ) -> Result<Vec<SkippedNativeRuntime>> {
        Ok(self.scan(release_version, readable)?.skipped)
    }

    fn scan(
        &self,
        release_version: Option<&str>,
        readable: &[InstalledNativeRuntime],
    ) -> Result<LenientInstalledScan> {
        let mut scan = LenientInstalledScan::default();
        if !self.root.exists() {
            return Ok(scan);
        }
        for version_entry in fs::read_dir(&self.root)
            .with_context(|| format!("read native runtime cache {}", self.root.display()))?
        {
            let Ok(version_entry) = version_entry else {
                continue;
            };
            if release_version.is_some_and(|wanted| version_entry.file_name() != wanted) {
                continue;
            }
            let version_path = version_entry.path();
            let version_is_dir = match version_entry.file_type() {
                Ok(file_type) => file_type.is_dir(),
                Err(error) => {
                    scan.skipped.push(SkippedNativeRuntime {
                        path: version_path,
                        reason: format!("read cache version metadata: {error}"),
                    });
                    continue;
                }
            };
            if !version_is_dir {
                continue;
            }
            let runtime_entries = match fs::read_dir(&version_path) {
                Ok(entries) => entries,
                Err(error) => {
                    scan.skipped.push(SkippedNativeRuntime {
                        path: version_path,
                        reason: format!("read native runtime cache version: {error}"),
                    });
                    continue;
                }
            };
            for runtime_entry in runtime_entries {
                let Ok(runtime_entry) = runtime_entry else {
                    continue;
                };
                let runtime_dir = runtime_entry.path();
                let runtime_is_dir = match runtime_entry.file_type() {
                    Ok(file_type) => file_type.is_dir(),
                    Err(error) => {
                        scan.skipped.push(SkippedNativeRuntime {
                            path: runtime_dir,
                            reason: format!("read native runtime entry metadata: {error}"),
                        });
                        continue;
                    }
                };
                if !runtime_is_dir || readable.iter().any(|known| known.path == runtime_dir) {
                    continue;
                }
                let manifest_path = runtime_dir.join(NATIVE_RUNTIME_MANIFEST_FILE);
                match fs::metadata(&manifest_path) {
                    Ok(metadata) if metadata.is_file() => {}
                    Ok(_) => {
                        scan.skipped.push(SkippedNativeRuntime {
                            path: runtime_dir,
                            reason: format!("{NATIVE_RUNTIME_MANIFEST_FILE} is not a regular file"),
                        });
                        continue;
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                        // An install that is running or was killed is not an entry.
                        if !is_staging_dir(&runtime_dir) {
                            scan.skipped.push(SkippedNativeRuntime {
                                path: runtime_dir,
                                reason: format!("{NATIVE_RUNTIME_MANIFEST_FILE} is missing"),
                            });
                        }
                        continue;
                    }
                    Err(error) => {
                        scan.skipped.push(SkippedNativeRuntime {
                            path: runtime_dir,
                            reason: format!(
                                "read {NATIVE_RUNTIME_MANIFEST_FILE} metadata: {error}"
                            ),
                        });
                        continue;
                    }
                }
                match installed_runtime_from_dir(&runtime_dir) {
                    Ok(Some(runtime)) => scan.runtimes.push(runtime),
                    Ok(None) => {}
                    Err(error) => scan.skipped.push(SkippedNativeRuntime {
                        path: runtime_dir,
                        reason: format!("{error:#}"),
                    }),
                }
            }
        }
        scan.runtimes.sort_by(|left, right| {
            (&left.release_version, &left.native_runtime_id)
                .cmp(&(&right.release_version, &right.native_runtime_id))
        });
        Ok(scan)
    }

    /// Returns the valid runtimes for one Skippy version. A damaged one is left
    /// out: it must not stop the others from being used or installed.
    ///
    /// TODO(Mesh-LLM/mesh-llm#1162): Remove this resolver-specific
    /// compatibility boundary once the oldest supported upgrade path no longer
    /// contains pre-checksum runtime caches, if full-cache resolver
    /// enumeration is safe again.
    pub(crate) fn installed_for_version(
        &self,
        release_version: &str,
    ) -> Result<Vec<InstalledNativeRuntime>> {
        Ok(self.scan(Some(release_version), &[])?.runtimes)
    }

    pub fn find_installed(
        &self,
        release_version: &str,
        native_runtime_id: &str,
    ) -> Result<Option<InstalledNativeRuntime>> {
        let dir = self.runtime_dir(release_version, native_runtime_id);
        if !dir.join(NATIVE_RUNTIME_MANIFEST_FILE).exists() {
            return Ok(None);
        }
        installed_runtime_from_dir(&dir)
    }

    pub fn install_from_dir(&self, source_dir: &Path) -> Result<InstalledNativeRuntime> {
        let manifest = NativeRuntimeManifest::read_from_dir(source_dir)?;
        manifest.validate()?;
        let release_version = manifest
            .runtime
            .release_version
            .as_deref()
            .unwrap_or("unknown");
        let target =
            self.checked_runtime_dir(release_version, manifest.runtime.native_runtime_id())?;
        let collision = || {
            format!(
                "refusing runtime cache collision: {} -> {}; preserve the existing entry and import into a separate destination",
                source_dir.display(),
                target.display()
            )
        };
        let existing = || {
            let existing = installed_runtime_from_dir(&target)
                .with_context(collision)?
                .with_context(collision)?;
            anyhow::ensure!(existing.manifest == manifest, "{}", collision());
            Ok(existing)
        };
        if target.try_exists()? {
            return existing();
        }
        let published = self.publish_runtime(
            release_version,
            manifest.runtime.native_runtime_id(),
            |staged| {
                copy_dir_recursive(source_dir, staged)?;
                installed_runtime_from_dir(staged)?
                    .context("installed native runtime manifest missing")?;
                Ok(())
            },
        )?;
        match published {
            PublishedRuntime::AlreadyPresent => existing(),
            PublishedRuntime::Published => installed_runtime_from_dir(&target)?
                .context("installed native runtime manifest missing"),
        }
    }

    /// Fill an empty directory next to a cache entry, then rename it into place.
    /// A writer that is killed halfway never leaves a partial entry under the
    /// final name, and an entry that is already there is left as it is.
    ///
    /// Every writer has to go through here: a rename replaces an empty directory
    /// on Unix, so none may create the entry first and fill it afterwards.
    pub fn publish_runtime(
        &self,
        release_version: &str,
        native_runtime_id: &str,
        fill: impl FnOnce(&Path) -> Result<()>,
    ) -> Result<PublishedRuntime> {
        let target = self.checked_runtime_dir(release_version, native_runtime_id)?;
        self.ensure_runtime_parent(&target)?;
        let staging = StagingDir::create(&target)?;
        // One level down: a cache scan skips a directory without a manifest of
        // its own.
        let staged = staging.path.join("runtime");
        let result = fs::create_dir(&staged)
            .with_context(|| format!("create {}", staged.display()))
            .and_then(|()| fill(&staged))
            .and_then(|()| {
                rename_into_place(&staged, &target)
                    .with_context(|| format!("move native runtime to {}", target.display()))
            });
        staging.remove();
        result
    }

    pub fn remove(&self, release_version: &str, native_runtime_id: &str) -> Result<bool> {
        let dir = self.checked_runtime_dir(release_version, native_runtime_id)?;
        if !dir.exists() {
            return Ok(false);
        }
        fs::remove_dir_all(&dir)
            .with_context(|| format!("remove native runtime {}", dir.display()))?;
        Ok(true)
    }

    pub fn prune_plan(
        &self,
        active_release_version: &str,
        mode: NativeRuntimePruneMode,
    ) -> Result<CachePrunePlan> {
        let mut versions = self.installed_versions()?;
        versions.sort_by(|left, right| {
            (Version::parse(left).ok(), left).cmp(&(Version::parse(right).ok(), right))
        });
        let previous = match mode {
            NativeRuntimePruneMode::ActiveOnly => None,
            NativeRuntimePruneMode::KeepActiveAndPrevious => versions
                .iter()
                .rev()
                .find(|version| {
                    version.as_str() != active_release_version && Version::parse(version).is_ok()
                })
                .cloned(),
        };
        let remove_dirs = versions
            .into_iter()
            .filter(|version| version != active_release_version)
            .filter(|version| Some(version) != previous.as_ref())
            .map(|version| self.root.join(version))
            .collect();
        Ok(CachePrunePlan { remove_dirs })
    }

    pub fn prune(
        &self,
        active_release_version: &str,
        mode: NativeRuntimePruneMode,
    ) -> Result<CachePrunePlan> {
        let plan = self.prune_plan(active_release_version, mode)?;
        for dir in &plan.remove_dirs {
            if dir.exists() {
                fs::remove_dir_all(dir)
                    .with_context(|| format!("remove native runtime cache {}", dir.display()))?;
            }
        }
        Ok(plan)
    }

    fn installed_versions(&self) -> Result<Vec<String>> {
        if !self.root.exists() {
            return Ok(Vec::new());
        }
        let mut versions = Vec::new();
        for entry in fs::read_dir(&self.root)
            .with_context(|| format!("read native runtime cache {}", self.root.display()))?
        {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                versions.push(entry.file_name().to_string_lossy().to_string());
            }
        }
        Ok(versions)
    }
}

pub fn native_runtime_cache_root(base_cache_dir: &Path) -> PathBuf {
    base_cache_dir.join("skippy").join("native-runtimes")
}

fn installed_runtime_from_dir(dir: &Path) -> Result<Option<InstalledNativeRuntime>> {
    if !dir.join(NATIVE_RUNTIME_MANIFEST_FILE).exists() {
        return Ok(None);
    }
    let manifest = NativeRuntimeManifest::read_from_dir(dir)?;
    let release_version = manifest
        .runtime
        .release_version
        .clone()
        .unwrap_or_else(|| "unknown".to_string());
    Ok(Some(InstalledNativeRuntime {
        release_version,
        native_runtime_id: manifest.runtime.id.clone(),
        flavor: manifest.runtime.backend.kind.to_string(),
        path: dir.to_path_buf(),
        manifest,
    }))
}

fn installed_in_version_dir(version_dir: &Path) -> Result<Vec<InstalledNativeRuntime>> {
    let mut installed = Vec::new();
    if !version_dir.is_dir() {
        return Ok(installed);
    }
    for runtime_entry in fs::read_dir(version_dir)
        .with_context(|| format!("read native runtime cache {}", version_dir.display()))?
    {
        let runtime_entry = runtime_entry?;
        if !runtime_entry.file_type()?.is_dir() {
            continue;
        }
        if let Some(runtime) = installed_runtime_from_dir(&runtime_entry.path())? {
            installed.push(runtime);
        }
    }
    installed.sort_by(|left, right| left.native_runtime_id.cmp(&right.native_runtime_id));
    Ok(installed)
}

/// How long a rename may be refused before the install fails. On Windows a
/// scanner that has a freshly copied library open blocks its directory briefly.
const RENAME_PATIENCE: Duration = Duration::from_secs(10);

/// Start of the name of the directories that
/// [`NativeRuntimeCache::publish_runtime`] fills, see [`staging_dir_name`].
const STAGING_PREFIX: &str = ".incoming-";

/// Locked by the writer of a staging directory for as long as it runs. The system
/// releases the lock when the process ends, however it ends.
const STAGING_LOCK_FILE: &str = "lock";

/// Without a lock to ask, a staging directory this old was left by an install
/// that was killed: filling one is a copy, which takes minutes at most.
const STAGING_MAX_AGE: Duration = Duration::from_secs(24 * 60 * 60);

/// What became of an entry written with [`NativeRuntimeCache::publish_runtime`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PublishedRuntime {
    Published,
    /// Another writer got there first and was not overwritten.
    AlreadyPresent,
}

/// A name that no other install has had or will have. An install removes its
/// directory by name after it released the lock, when a cleanup may already have
/// removed it: under a reused name, that would be the copy of another install.
///
/// The time tells apart processes that had the same id, one after the other or
/// in two containers that share the cache.
fn staging_dir_name() -> String {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("{STAGING_PREFIX}{}-{nanos}-{sequence}", std::process::id())
}

/// Whether the name is one that [`staging_dir_name`] gives.
fn is_staging_dir(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_prefix(STAGING_PREFIX))
        .is_some_and(|name| {
            let is_number =
                |part: &str| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit());
            name.split('-').count() == 3 && name.split('-').all(is_number)
        })
}

/// Free the disk space that killed installs left behind. What cannot be removed
/// now is left for a later install.
fn remove_abandoned_staging(parent: &Path) {
    let Ok(entries) = fs::read_dir(parent) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        // A runtime can have such a name too, but it has a manifest.
        let manifest = path.join(NATIVE_RUNTIME_MANIFEST_FILE).try_exists();
        if !is_staging_dir(&path) || !matches!(manifest, Ok(false)) {
            continue;
        }
        // Held during the removal, so a writer that just created the directory
        // and waits for its lock then finds the directory gone.
        let lock = fs::File::open(path.join(STAGING_LOCK_FILE)).and_then(|file| {
            file.try_lock()?;
            Ok(file)
        });
        let abandoned = match &lock {
            Ok(_) => true,
            Err(error) if error.kind() == ErrorKind::WouldBlock => false,
            // Killed before it had a lock, or a file system without locks.
            Err(_) => fs::symlink_metadata(&path)
                .ok()
                .filter(fs::Metadata::is_dir)
                .and_then(|metadata| metadata.modified().ok()?.elapsed().ok())
                .is_some_and(|age| age > STAGING_MAX_AGE),
        };
        if abandoned {
            let _ = fs::remove_dir_all(&path);
        }
    }
}

/// A directory that one writer fills, and that no cleanup removes meanwhile.
struct StagingDir {
    path: PathBuf,
    lock: Option<fs::File>,
}

impl StagingDir {
    fn create(target: &Path) -> Result<Self> {
        let parent = target
            .parent()
            .context("native runtime cache entry has no parent")?;
        remove_abandoned_staging(parent);
        loop {
            // Without the runtime id: one near the length limit of a file name
            // would not fit with anything added to it.
            let path = parent.join(staging_dir_name());
            fs::create_dir(&path).with_context(|| format!("create {}", path.display()))?;
            let lock_path = path.join(STAGING_LOCK_FILE);
            let lock = fs::File::create_new(&lock_path)
                .and_then(|file| file.lock().map(|()| file))
                .ok();
            if lock.is_none() {
                // A lock file that nobody holds looks abandoned. Without the
                // file, a cleanup goes by the age of the directory.
                let _ = fs::remove_file(&lock_path);
            }
            // Without it, a cleanup got the lock first and removed all.
            if lock.is_none() || lock_path.exists() {
                return Ok(Self { path, lock });
            }
        }
    }

    /// A leftover copy only costs disk space: it must not fail a write that
    /// succeeded, nor hide why one failed.
    fn remove(self) {
        drop(self.lock);
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn rename_into_place(staged: &Path, target: &Path) -> std::io::Result<PublishedRuntime> {
    let deadline = Instant::now() + RENAME_PATIENCE;
    loop {
        if target.try_exists()? {
            return Ok(PublishedRuntime::AlreadyPresent);
        }
        match fs::rename(staged, target) {
            Ok(()) => return Ok(PublishedRuntime::Published),
            Err(error) => {
                // Another writer may have got there since the check above.
                if target.try_exists()? {
                    return Ok(PublishedRuntime::AlreadyPresent);
                }
                let retry = matches!(
                    error.kind(),
                    ErrorKind::PermissionDenied
                        | ErrorKind::ResourceBusy
                        | ErrorKind::AlreadyExists
                        | ErrorKind::DirectoryNotEmpty
                ) || is_sharing_violation(&error);
                if !retry || Instant::now() >= deadline {
                    return Err(error);
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }
}

/// Windows' answer while another program has the directory itself open. Rust has
/// no `ErrorKind` for it.
fn is_sharing_violation(error: &std::io::Error) -> bool {
    const ERROR_SHARING_VIOLATION: i32 = 32;
    cfg!(windows) && error.raw_os_error() == Some(ERROR_SHARING_VIOLATION)
}

fn copy_dir_recursive(source: &Path, target: &Path) -> Result<()> {
    fs::create_dir_all(target).with_context(|| format!("create {}", target.display()))?;
    for entry in fs::read_dir(source).with_context(|| format!("read {}", source.display()))? {
        let entry = entry?;
        let source_path = entry.path();
        let target_path = target.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir_recursive(&source_path, &target_path)?;
        } else {
            fs::copy(&source_path, &target_path).with_context(|| {
                format!(
                    "copy {} to {}",
                    source_path.display(),
                    target_path.display()
                )
            })?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        NativeRuntimeArtifact, NativeRuntimeBackend, NativeRuntimeManifest, NativeRuntimePlatform,
    };

    fn write_runtime(dir: &Path, version: &str, id: &str) {
        fs::create_dir_all(dir.join("lib")).unwrap();
        fs::write(dir.join("lib/libmeshllm_ffi.so"), b"native runtime").unwrap();
        let manifest = NativeRuntimeManifest {
            runtime: NativeRuntimeArtifact {
                id: id.to_string(),
                release_version: Some(version.to_string()),
                skippy_abi: "0.1.25".to_string(),
                platform: NativeRuntimePlatform {
                    os: "linux".to_string(),
                    arch: "x86_64".to_string(),
                    target: None,
                    min_glibc: None,
                    cpu_variants: Vec::new(),
                },
                backend: NativeRuntimeBackend::cpu(),
                rank: 0,
                libraries: vec!["lib/libmeshllm_ffi.so".to_string()],
                files: Default::default(),
                tools: Default::default(),
                url: None,
                sha256: None,
                signature: None,
            },
        };
        manifest.write_to_dir(dir).unwrap();
    }

    #[test]
    fn a_damaged_runtime_is_named_and_does_not_hide_the_others() {
        let temp = tempfile::tempdir().unwrap();
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        for id in ["runtime-a", "runtime-b"] {
            write_runtime(&cache.runtime_dir("0.68.0", id), "0.68.0", id);
        }
        // What an antivirus leaves when it puts a library in quarantine.
        let damaged = cache.runtime_dir("0.68.0", "runtime-a");
        fs::remove_dir_all(damaged.join("lib")).unwrap();

        let readable = cache.installed_for_version("0.68.0").unwrap();
        assert_eq!(readable.len(), 1);
        assert_eq!(readable[0].native_runtime_id, "runtime-b");

        // A readable entry that the caller did not list is still not damaged.
        for known in [&readable[..], &[]] {
            for release in [None, Some("0.68.0")] {
                let reported = cache.damaged(release, known).unwrap();
                assert_eq!(reported.len(), 1);
                assert_eq!(reported[0].path, damaged);
                assert!(!reported[0].reason.is_empty());
            }
        }
        assert!(cache.damaged(Some("0.67.0"), &[]).unwrap().is_empty());
    }

    #[test]
    fn installation_reuses_valid_legacy_target_without_rewriting_it() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        write_runtime(&source, "1.2.3", "runtime-a");
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        let target = cache.runtime_dir("1.2.3", "runtime-a");
        write_runtime(&target, "1.2.3", "runtime-a");
        let path = target.join(NATIVE_RUNTIME_MANIFEST_FILE);
        let mut legacy: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        legacy.as_object_mut().unwrap().remove("schema_version");
        let fields = legacy["runtime"].as_object_mut().unwrap();
        let release = fields.remove("release_version").unwrap();
        fields.insert("mesh_version".into(), release);
        let metadata = serde_json::to_vec(&legacy).unwrap();
        fs::write(&path, &metadata).unwrap();
        let payload = fs::read(target.join("lib/libmeshllm_ffi.so")).unwrap();
        let found = cache.find_installed("1.2.3", "runtime-a").unwrap().unwrap();
        assert_eq!(found.release_version, "1.2.3");
        assert_eq!(cache.installed_for_version("1.2.3").unwrap().len(), 1);
        assert_eq!(cache.installed_lenient().unwrap().runtimes.len(), 1);
        let reused = cache.install_from_dir(&source).unwrap();
        assert_eq!(reused.path, target);
        assert_eq!(fs::read(&path).unwrap(), metadata);
        assert_eq!(
            fs::read(target.join("lib/libmeshllm_ffi.so")).unwrap(),
            payload
        );
    }

    #[test]
    fn installation_reuses_identical_entries_and_refuses_current_generation_collisions() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        write_runtime(&source, "1.2.3", "runtime-a");
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        let installed = cache.install_from_dir(&source).unwrap();
        let path = installed.path.join(NATIVE_RUNTIME_MANIFEST_FILE);
        let before = fs::read(&path).unwrap();
        let modified = fs::metadata(&path).unwrap().modified().unwrap();
        assert_eq!(
            cache.install_from_dir(&source).unwrap().path,
            installed.path
        );
        assert_eq!(fs::metadata(&path).unwrap().modified().unwrap(), modified);
        let mut different = NativeRuntimeManifest::read_from_dir(&source).unwrap();
        different.runtime.rank += 1;
        different.write_to_dir(&source).unwrap();
        let error = format!("{:#}", cache.install_from_dir(&source).unwrap_err());
        assert!(error.contains(&source.display().to_string()));
        assert!(error.contains(&installed.path.display().to_string()));
        assert_eq!(fs::read(path).unwrap(), before);
        assert_eq!(
            fs::read(installed.path.join("lib/libmeshllm_ffi.so")).unwrap(),
            b"native runtime"
        );
    }

    #[test]
    fn an_interrupted_install_does_not_block_the_next_one() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("bundle");
        write_runtime(&source, "0.68.0", "meshllm-native-runtime-linux-x86_64-cpu");
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        let target = cache.runtime_dir("0.68.0", "meshllm-native-runtime-linux-x86_64-cpu");
        // What a process killed during the copy leaves behind.
        fs::create_dir_all(target.parent().unwrap()).unwrap();
        let mut abandoned = StagingDir::create(&target).unwrap();
        copy_dir_recursive(&source, &abandoned.path.join("runtime")).unwrap();
        release_lock(&mut abandoned);

        assert!(cache.installed().unwrap().is_empty());
        assert!(cache.installed_for_version("0.68.0").unwrap().is_empty());
        let installed = cache.install_from_dir(&source).unwrap();

        assert_eq!(installed.path, target);
        assert_eq!(cache.installed().unwrap().len(), 1);
        // Neither the abandoned copy nor this install's own is left.
        assert_eq!(fs::read_dir(target.parent().unwrap()).unwrap().count(), 1);
    }

    /// Make a directory look unchanged for `age`.
    fn backdate(dir: &Path, age: Duration) {
        let mut options = fs::OpenOptions::new();
        #[cfg(unix)]
        options.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            // FILE_FLAG_BACKUP_SEMANTICS, without which a directory does not open.
            options.write(true).custom_flags(0x0200_0000);
        }
        options
            .open(dir)
            .unwrap()
            .set_modified(std::time::SystemTime::now() - age)
            .unwrap();
    }

    /// What the system does when the writer's process ends. Closing the file is
    /// not enough in a test: on Unix, a child that another test starts at that
    /// moment has a copy of it, and the lock lasts until both are closed.
    fn release_lock(staging: &mut StagingDir) {
        staging.lock.take().unwrap().unlock().unwrap();
    }

    #[test]
    fn staging_is_not_reported_and_is_removed_once_abandoned() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        write_runtime(&source, "0.68.0", "runtime-a");
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        // A runtime that happens to be named like a staging directory.
        let runtime = cache.runtime_dir("0.68.0", ".incoming-1-1-1");
        write_runtime(&runtime, "0.68.0", ".incoming-1-1-1");
        let target = cache.runtime_dir("0.68.0", "runtime-a");
        // A slow copy, an install that was killed, two directories whose writer
        // may or may not have had a lock, and one that no install made.
        let in_use = StagingDir::create(&target).unwrap();
        let mut killed = StagingDir::create(&target).unwrap();
        release_lock(&mut killed);
        let version_dir = target.parent().unwrap();
        let recent = version_dir.join(".incoming-1-1-2");
        let old = version_dir.join(".incoming-1-1-3");
        let unrelated = version_dir.join(".incoming-1-1-old");
        for dir in [&recent, &old, &unrelated] {
            fs::create_dir(dir).unwrap();
        }
        for dir in [&runtime, &in_use.path, &old, &unrelated] {
            backdate(dir, STAGING_MAX_AGE + Duration::from_secs(60));
        }

        let scan = cache.installed_lenient().unwrap();
        assert_eq!(scan.runtimes.len(), 1);
        let skipped: Vec<_> = scan.skipped.iter().map(|entry| &entry.path).collect();
        assert_eq!(skipped, [&unrelated]);

        cache.install_from_dir(&source).unwrap();
        assert!(!killed.path.exists());
        assert!(!old.exists());
        assert!(in_use.path.exists());
        assert!(recent.exists());
        assert!(runtime.exists());
        assert!(unrelated.exists());
    }

    #[test]
    fn a_finishing_install_does_not_remove_the_next_one() {
        let temp = tempfile::tempdir().unwrap();
        let target = temp.path().join("runtime-a");
        // Paused between the two halves of `StagingDir::remove`.
        let mut finishing = StagingDir::create(&target).unwrap();
        release_lock(&mut finishing);

        let next = StagingDir::create(&target).unwrap();
        assert!(!finishing.path.exists());
        fs::create_dir(next.path.join("runtime")).unwrap();

        finishing.remove();
        assert!(next.path.join("runtime").exists());
    }

    #[test]
    fn a_killed_install_is_cleaned_up_by_the_next_one() {
        use std::io::BufRead;

        const CHILD_ENV: &str = "SKIPPY_NATIVE_RUNTIME_KILLED_INSTALL";
        if let Some(root) = std::env::var_os(CHILD_ENV) {
            let _ = NativeRuntimeCache::new(PathBuf::from(root)).publish_runtime(
                "0.68.0",
                "runtime-a",
                |staged| {
                    fs::write(staged.join("half"), "copied")?;
                    println!("copying");
                    std::thread::sleep(Duration::from_secs(60));
                    anyhow::bail!("nobody killed this install")
                },
            );
            return;
        }

        let temp = tempfile::tempdir().unwrap();
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        let version_dir = temp.path().join("cache/0.68.0");
        let install = |id: &str| {
            let source = temp.path().join(id);
            write_runtime(&source, "0.68.0", id);
            cache.install_from_dir(&source).unwrap();
        };
        let mut writer = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "cache::tests::a_killed_install_is_cleaned_up_by_the_next_one",
                "--nocapture",
            ])
            .env(CHILD_ENV, temp.path().join("cache"))
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let mut output = std::io::BufReader::new(writer.stdout.take().unwrap()).lines();
        assert!(output.any(|line| line.unwrap().contains("copying")));

        install("runtime-b");
        assert_eq!(fs::read_dir(&version_dir).unwrap().count(), 2);

        writer.kill().unwrap();
        writer.wait().unwrap();
        install("runtime-a");
        assert_eq!(cache.installed().unwrap().len(), 2);
        assert_eq!(fs::read_dir(&version_dir).unwrap().count(), 2);
    }

    #[cfg(windows)]
    #[test]
    fn a_rename_waits_for_a_program_that_has_the_directory_open() {
        use std::os::windows::fs::OpenOptionsExt;

        let temp = tempfile::tempdir().unwrap();
        let staged = temp.path().join("staged");
        fs::create_dir(&staged).unwrap();
        // FILE_SHARE_READ | FILE_SHARE_WRITE without FILE_SHARE_DELETE, and
        // FILE_FLAG_BACKUP_SEMANTICS, without which a directory does not open.
        let held = fs::OpenOptions::new()
            .read(true)
            .share_mode(3)
            .custom_flags(0x0200_0000)
            .open(&staged)
            .unwrap();
        let release = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            drop(held);
        });

        assert_eq!(
            rename_into_place(&staged, &temp.path().join("target")).unwrap(),
            PublishedRuntime::Published
        );
        release.join().unwrap();
    }

    #[test]
    fn a_rename_never_replaces_an_entry_that_appeared_meanwhile() {
        let temp = tempfile::tempdir().unwrap();
        let staged = temp.path().join("staged");
        let target = temp.path().join("target");
        fs::create_dir(&staged).unwrap();
        fs::create_dir(&target).unwrap();
        fs::write(target.join("theirs"), "kept").unwrap();

        assert!(matches!(
            rename_into_place(&staged, &target).unwrap(),
            PublishedRuntime::AlreadyPresent
        ));
        assert_eq!(fs::read_to_string(target.join("theirs")).unwrap(), "kept");
    }

    #[test]
    fn a_failed_or_beaten_writer_leaves_the_entry_alone() {
        let temp = tempfile::tempdir().unwrap();
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        let target = cache.runtime_dir("0.68.0", "runtime-a");
        let error = cache
            .publish_runtime("0.68.0", "runtime-a", |staged| {
                fs::write(staged.join("half"), "copied")?;
                // Nothing is there before the copy is whole, not even a directory.
                assert!(!target.exists());
                anyhow::bail!("disk full")
            })
            .unwrap_err();
        assert!(error.to_string().contains("disk full"));
        let version_dir = target.parent().unwrap();
        assert_eq!(fs::read_dir(version_dir).unwrap().count(), 0);

        let published = cache
            .publish_runtime("0.68.0", "runtime-a", |staged| {
                fs::write(staged.join("payload"), "late")?;
                cache.publish_runtime("0.68.0", "runtime-a", |first| {
                    Ok(fs::write(first.join("payload"), "first")?)
                })?;
                Ok(())
            })
            .unwrap();
        assert_eq!(published, PublishedRuntime::AlreadyPresent);
        assert_eq!(fs::read_to_string(target.join("payload")).unwrap(), "first");
        assert_eq!(fs::read_dir(version_dir).unwrap().count(), 1);
    }

    #[test]
    fn a_failed_install_was_not_writing_under_the_final_name() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        write_runtime(&source, "0.68.0", "runtime-a");
        // Not in the manifest, so only the copy trips over it.
        let blocked = source.join("blocked");
        #[cfg(unix)]
        std::os::unix::fs::symlink("missing", &blocked).unwrap();
        #[cfg(windows)]
        let _held = {
            use std::os::windows::fs::OpenOptionsExt;
            fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .share_mode(0)
                .open(&blocked)
                .unwrap()
        };
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        let target = cache.runtime_dir("0.68.0", "runtime-a");
        let version_dir = target.parent().unwrap();

        let error = cache.install_from_dir(&source).unwrap_err().to_string();

        // The error names the file being written, which tells where the copy goes.
        let staged = format!(
            "copy {} to {}",
            blocked.display(),
            version_dir.join(".incoming-").display()
        );
        assert!(error.starts_with(&staged), "{error}");
        assert_eq!(fs::read_dir(version_dir).unwrap().count(), 0);
    }

    #[test]
    fn a_runtime_id_near_the_file_name_limit_can_be_installed() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        let id = "r".repeat(250);
        write_runtime(&source, "0.68.0", &id);
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        assert_eq!(
            cache.install_from_dir(&source).unwrap().native_runtime_id,
            id
        );
    }

    #[test]
    fn installs_bundle_runtime_into_versioned_cache() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        write_runtime(&source, "0.68.0", "meshllm-native-linux-x86_64-cpu");

        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        let installed = cache.install_from_dir(&source).unwrap();

        assert_eq!(installed.release_version, "0.68.0");
        assert!(installed.path.ends_with("meshllm-native-linux-x86_64-cpu"));
    }

    #[test]
    fn installed_for_version_ignores_legacy_cache_versions() {
        let temp = tempfile::tempdir().unwrap();
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        write_runtime(
            &cache.runtime_dir("0.75.0", "meshllm-native-linux-x86_64-cpu"),
            "0.75.0",
            "meshllm-native-linux-x86_64-cpu",
        );

        let legacy = cache.runtime_dir("0.74.0", "meshllm-native-linux-x86_64-cpu");
        fs::create_dir_all(legacy.join("lib")).unwrap();
        fs::write(legacy.join("lib/libmeshllm_ffi.so"), b"legacy runtime").unwrap();
        fs::write(
            legacy.join(NATIVE_RUNTIME_MANIFEST_FILE),
            r#"{
  "runtime": {
    "id": "meshllm-native-linux-x86_64-cpu",
    "mesh_version": "0.74.0",
    "skippy_abi": "0.1.25",
    "platform": {"os": "linux", "arch": "x86_64"},
    "backend": {"kind": "cpu"},
    "libraries": ["lib/libmeshllm_ffi.so"]
  }
}"#,
        )
        .unwrap();

        let installed = cache.installed_for_version("0.75.0").unwrap();

        assert_eq!(installed.len(), 1);
        assert_eq!(installed[0].release_version, "0.75.0");
        assert!(cache.installed().is_err());
    }

    #[test]
    fn installed_lenient_skips_legacy_manifest_without_checksums() {
        let temp = tempfile::tempdir().unwrap();
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        write_runtime(
            &cache.runtime_dir("0.75.0", "meshllm-native-linux-x86_64-cpu"),
            "0.75.0",
            "meshllm-native-linux-x86_64-cpu",
        );

        let legacy = cache.runtime_dir("0.74.0", "meshllm-native-linux-x86_64-cpu");
        fs::create_dir_all(legacy.join("lib")).unwrap();
        fs::write(legacy.join("lib/libmeshllm_ffi.so"), b"legacy runtime").unwrap();
        fs::write(
            legacy.join(NATIVE_RUNTIME_MANIFEST_FILE),
            r#"{
  "runtime": {
    "id": "meshllm-native-linux-x86_64-cpu",
    "mesh_version": "0.74.0",
    "skippy_abi": "0.1.25",
    "platform": {"os": "linux", "arch": "x86_64"},
    "backend": {"kind": "cpu"},
    "libraries": ["lib/libmeshllm_ffi.so"]
  }
}"#,
        )
        .unwrap();

        let scan = cache.installed_lenient().unwrap();

        assert_eq!(scan.runtimes.len(), 1);
        assert_eq!(scan.runtimes[0].release_version, "0.75.0");
        assert_eq!(scan.skipped.len(), 1);
        assert_eq!(scan.skipped[0].path, legacy);
        assert!(
            scan.skipped[0]
                .reason
                .contains("does not declare file checksums"),
            "unexpected skip reason: {}",
            scan.skipped[0].reason
        );
        // The strict scan still fails on the same cache; startup must not use it.
        assert!(cache.installed().is_err());
    }

    #[test]
    fn installed_lenient_reports_runtime_dir_without_manifest_as_skipped() {
        let temp = tempfile::tempdir().unwrap();
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        write_runtime(
            &cache.runtime_dir("0.75.0", "meshllm-native-linux-x86_64-cpu"),
            "0.75.0",
            "meshllm-native-linux-x86_64-cpu",
        );

        let orphan = cache.runtime_dir("0.75.0", "meshllm-native-linux-x86_64-vulkan");
        fs::create_dir_all(orphan.join("lib")).unwrap();
        fs::write(orphan.join("lib/libmeshllm_ffi.so"), b"orphan runtime").unwrap();

        let scan = cache.installed_lenient().unwrap();

        assert_eq!(scan.runtimes.len(), 1);
        assert_eq!(
            scan.runtimes[0].native_runtime_id,
            "meshllm-native-linux-x86_64-cpu"
        );
        assert_eq!(scan.skipped.len(), 1);
        assert_eq!(scan.skipped[0].path, orphan);
        assert!(
            scan.skipped[0].reason.contains("missing"),
            "unexpected skip reason: {}",
            scan.skipped[0].reason
        );
    }

    #[test]
    fn installed_for_version_ignores_file_at_version_path() {
        let temp = tempfile::tempdir().unwrap();
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        fs::create_dir_all(cache.root()).unwrap();
        fs::write(cache.root().join("0.75.0"), b"partial cache artifact").unwrap();

        let installed = cache.installed_for_version("0.75.0").unwrap();

        assert!(installed.is_empty());
    }

    #[test]
    fn prune_keeps_active_and_previous_by_default() {
        let temp = tempfile::tempdir().unwrap();
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        for version in ["0.67.0", "0.68.0", "0.69.0"] {
            write_runtime(
                &cache.runtime_dir(version, "meshllm-native-linux-x86_64-cpu"),
                version,
                "meshllm-native-linux-x86_64-cpu",
            );
        }

        let plan = cache
            .prune_plan("0.69.0", NativeRuntimePruneMode::KeepActiveAndPrevious)
            .unwrap();

        assert_eq!(plan.remove_dirs, vec![cache.root().join("0.67.0")]);
    }

    #[test]
    fn prune_orders_versions_semantically() {
        let temp = tempfile::tempdir().unwrap();
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        for version in ["0.80.9", "0.80.17", "0.80.18"] {
            write_runtime(
                &cache.runtime_dir(version, "meshllm-native-linux-x86_64-cpu"),
                version,
                "meshllm-native-linux-x86_64-cpu",
            );
        }

        let plan = cache
            .prune_plan("0.80.18", NativeRuntimePruneMode::KeepActiveAndPrevious)
            .unwrap();

        assert_eq!(plan.remove_dirs, vec![cache.root().join("0.80.9")]);
    }

    #[test]
    fn prune_does_not_keep_non_semver_directory_as_previous() {
        let temp = tempfile::tempdir().unwrap();
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        for version in ["0.80.9", "0.80.17", "0.80.17.5", "0.80.18"] {
            write_runtime(
                &cache.runtime_dir(version, "meshllm-native-linux-x86_64-cpu"),
                version,
                "meshllm-native-linux-x86_64-cpu",
            );
        }

        let plan = cache
            .prune_plan("0.80.18", NativeRuntimePruneMode::KeepActiveAndPrevious)
            .unwrap();

        assert_eq!(
            plan.remove_dirs,
            vec![cache.root().join("0.80.17.5"), cache.root().join("0.80.9"),]
        );
    }

    #[test]
    fn prune_removes_non_semver_directory_when_it_is_the_only_other_version() {
        let temp = tempfile::tempdir().unwrap();
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        for version in ["0.80.18", "0.80.18.5"] {
            write_runtime(
                &cache.runtime_dir(version, "meshllm-native-linux-x86_64-cpu"),
                version,
                "meshllm-native-linux-x86_64-cpu",
            );
        }

        let plan = cache
            .prune_plan("0.80.18", NativeRuntimePruneMode::KeepActiveAndPrevious)
            .unwrap();

        assert_eq!(plan.remove_dirs, vec![cache.root().join("0.80.18.5")]);
    }

    #[test]
    fn prune_keeps_valid_previous_when_active_is_non_semver() {
        let temp = tempfile::tempdir().unwrap();
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        for version in ["0.80.17", "0.80.18", "custom-build"] {
            write_runtime(
                &cache.runtime_dir(version, "meshllm-native-linux-x86_64-cpu"),
                version,
                "meshllm-native-linux-x86_64-cpu",
            );
        }

        let plan = cache
            .prune_plan(
                "custom-build",
                NativeRuntimePruneMode::KeepActiveAndPrevious,
            )
            .unwrap();

        assert_eq!(plan.remove_dirs, vec![cache.root().join("0.80.17")]);
    }

    #[test]
    fn installed_runtime_exposes_load_plan() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        write_runtime(&source, "0.68.0", "meshllm-native-linux-x86_64-cpu");

        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        let installed = cache.install_from_dir(&source).unwrap();
        let plan = installed.load_plan().unwrap();

        assert_eq!(plan.native_runtime_id, "meshllm-native-linux-x86_64-cpu");
        assert_eq!(
            plan.libraries,
            vec![
                cache
                    .runtime_dir("0.68.0", "meshllm-native-linux-x86_64-cpu")
                    .join("lib/libmeshllm_ffi.so")
            ]
        );
    }

    #[cfg(unix)]
    #[test]
    fn gpu_benchmark_tool_must_be_declared_and_executable() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        write_runtime(&source, "0.68.0", "meshllm-native-linux-x86_64-cuda12");

        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        let mut installed = cache.install_from_dir(&source).unwrap();
        let tool = installed.path.join(GPU_BENCHMARK_TOOL_PATH);
        fs::create_dir_all(tool.parent().unwrap()).unwrap();
        fs::write(&tool, b"benchmark tool").unwrap();
        installed
            .manifest
            .runtime
            .tools
            .insert(GPU_BENCHMARK_TOOL_PATH.to_string(), "0".repeat(64));

        let error = installed.gpu_benchmark_tool().unwrap_err();
        assert!(error.to_string().contains("not executable"));

        let mut permissions = fs::metadata(&tool).unwrap().permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&tool, permissions).unwrap();
        assert_eq!(installed.gpu_benchmark_tool().unwrap(), tool);
    }

    #[test]
    fn install_from_dir_refuses_an_identity_that_escapes_the_cache_root() {
        let temp = tempfile::tempdir().unwrap();
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        let good = temp.path().join("good");
        write_runtime(&good, "1.2.3", "runtime-a");
        cache.install_from_dir(&good).unwrap();

        let source = temp.path().join("source");
        write_runtime(&source, "1.2.3", "runtime-a");
        let manifest_path = source.join(NATIVE_RUNTIME_MANIFEST_FILE);
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
        metadata["runtime"]["id"] = serde_json::Value::String("../../victim".to_string());
        fs::write(&manifest_path, serde_json::to_vec(&metadata).unwrap()).unwrap();

        let escaped = temp.path().join("victim");
        let outcome = cache.install_from_dir(&source);
        assert!(
            outcome.is_err(),
            "a cache identity that escapes the root must be refused, got {outcome:?}"
        );
        assert!(
            !escaped.exists(),
            "installation created {} outside the canonical cache root",
            escaped.display()
        );
    }

    #[test]
    fn remove_refuses_an_identity_that_escapes_the_cache_root() {
        let temp = tempfile::tempdir().unwrap();
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        fs::create_dir_all(cache.root().join("1.2.3")).unwrap();
        let victim = temp.path().join("victim");
        fs::create_dir_all(&victim).unwrap();
        fs::write(victim.join("keep.txt"), b"do not delete").unwrap();

        let outcome = cache.remove("1.2.3", "../../victim");
        assert!(
            outcome.is_err(),
            "a removal that escapes the root must be refused, got {outcome:?}"
        );
        assert!(
            victim.join("keep.txt").is_file(),
            "removal recursively deleted {} outside the canonical cache root",
            victim.display()
        );
    }

    #[cfg(unix)]
    #[test]
    fn install_from_dir_refuses_a_release_directory_symlink_outside_the_cache_root() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        fs::create_dir_all(cache.root()).unwrap();
        let outside = temp.path().join("outside");
        fs::create_dir_all(&outside).unwrap();
        symlink(&outside, cache.root().join("1.2.3")).unwrap();

        assert!(
            cache.checked_runtime_dir("1.2.3", "runtime-a").is_err(),
            "an escaped release directory must be refused even when the runtime is absent"
        );

        let source = temp.path().join("source");
        write_runtime(&source, "1.2.3", "runtime-a");
        let outcome = cache.install_from_dir(&source);

        assert!(
            outcome.is_err(),
            "installation through a release-directory symlink must be refused"
        );
        assert!(
            !outside.join("runtime-a").exists(),
            "installation created {} outside the canonical cache root",
            outside.join("runtime-a").display()
        );
    }
}
