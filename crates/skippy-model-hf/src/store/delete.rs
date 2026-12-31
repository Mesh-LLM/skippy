use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use hf_hub::cache::{CachedFileInfo, CachedRevisionInfo, HFCacheInfo};
use hf_hub::{RepoType, RepoTypeModel};
use skippy_model_artifact::{
    ModelArtifactFile,
    onnx::{OnnxBundle, is_onnx_selector},
    select_primary_artifact_file, select_primary_cached_file,
};
use skippy_model_ref::{ModelRef, is_ninfer_reference, normalize_gguf_distribution_id};

use super::local::{
    find_hf_cache_model_ref_path, find_model_path, gguf_metadata_cache_path_in,
    huggingface_hub_cache_dir, huggingface_identity_for_path, is_cached_mtp_companion,
    scan_hf_cache_info, split_gguf_base_name,
};
use super::usage;

#[derive(Clone, Debug)]
enum DeleteModelRef {
    LocalStem(String),
    HuggingFace {
        repo: String,
        revision: Option<String>,
        file: String,
    },
}

pub trait DeleteModelCatalog {
    fn local_stem_for_identifier(&self, identifier: &str) -> Option<String>;
}

pub struct NoDeleteCatalog;

impl DeleteModelCatalog for NoDeleteCatalog {
    fn local_stem_for_identifier(&self, _identifier: &str) -> Option<String> {
        None
    }
}

/// The curated-name lookup used by both product CLIs for model deletion.
pub struct CuratedDeleteCatalog;

impl DeleteModelCatalog for CuratedDeleteCatalog {
    fn local_stem_for_identifier(&self, identifier: &str) -> Option<String> {
        crate::remote_catalog::find_cached_model_exact(identifier)
            .map(|model| model.file.trim_end_matches(".gguf").to_string())
    }
}

async fn parse_delete_model_ref(
    input: &str,
    catalog: &impl DeleteModelCatalog,
) -> Result<DeleteModelRef> {
    if input.starts_with("http://") || input.starts_with("https://") {
        bail!("Delete does not support direct URLs. Use a model stem or Hugging Face ref.");
    }
    // A leading `/` is rooted on Windows without being absolute there, so
    // `is_absolute()` alone lets POSIX-style paths through on that platform.
    // No model stem or Hugging Face ref starts with one on any platform.
    if Path::new(input).is_absolute()
        || input.starts_with('/')
        || input.contains('\\')
        || input.starts_with("./")
        || input.starts_with("../")
        || input.starts_with("~/")
    {
        bail!("Delete does not support filesystem paths. Use a model stem or Hugging Face ref.");
    }

    if let Some((repo, revision, Some(selector))) = parse_huggingface_repo_ref(input)
        && (is_onnx_selector(&selector) || is_ninfer_reference(&selector))
    {
        return Ok(DeleteModelRef::HuggingFace {
            repo,
            revision,
            file: selector,
        });
    }

    if let Some((repo, revision, file)) = parse_huggingface_file_ref(input) {
        return Ok(DeleteModelRef::HuggingFace {
            repo,
            revision,
            file,
        });
    }

    if let Some(stem) = catalog.local_stem_for_identifier(input)
        && find_model_path(&stem).exists()
    {
        return Ok(DeleteModelRef::LocalStem(stem));
    }

    if !input.contains('/') {
        let installed_name = input.strip_suffix(".gguf").unwrap_or(input);
        if find_model_path(installed_name).exists() {
            return Ok(DeleteModelRef::LocalStem(installed_name.to_string()));
        }
    }

    if let Some((repo, revision, selector)) = parse_huggingface_repo_ref(input) {
        return Ok(DeleteModelRef::HuggingFace {
            repo,
            revision,
            file: selector.unwrap_or_default(),
        });
    }

    bail!(
        "Expected a model stem or Hugging Face ref like org/repo, org/repo@rev:QUANT, org/repo/file.gguf, or org/repo/file-stem for split GGUFs."
    )
}

fn parse_huggingface_file_ref(input: &str) -> Option<(String, Option<String>, String)> {
    let parts: Vec<&str> = input.splitn(3, '/').collect();
    if parts.len() != 3 {
        return None;
    }
    if parts[0].is_empty() || parts[1].is_empty() || parts[0].contains(':') {
        return None;
    }
    let (repo_tail, revision) = match parts[1].split_once('@') {
        Some((repo, revision)) => (repo, Some(revision.to_string())),
        None => (parts[1], None),
    };
    if repo_tail.is_empty() {
        return None;
    }
    Some((
        format!("{}/{}", parts[0], repo_tail),
        revision,
        parts[2].to_string(),
    ))
}

fn parse_huggingface_repo_ref(input: &str) -> Option<(String, Option<String>, Option<String>)> {
    let parsed = skippy_model_ref::ModelRef::parse(input).ok()?;
    if parsed.repo.split('/').count() != 2 {
        return None;
    }
    Some((parsed.repo, parsed.revision, parsed.selector))
}

pub async fn resolve_huggingface_file_from_sibling_entries(
    repo: &str,
    revision: Option<&str>,
    file: &str,
    sibling_entries: &[(String, Option<u64>)],
) -> Result<String> {
    let select = select_primary_artifact_file;
    resolve_file_from_entries(repo, revision, file, sibling_entries, select)
}

fn resolve_file_from_entries(
    repo: &str,
    revision: Option<&str>,
    file: &str,
    sibling_entries: &[(String, Option<u64>)],
    select: fn(Option<&str>, &[ModelArtifactFile]) -> Result<ModelArtifactFile>,
) -> Result<String> {
    if file.ends_with(".gguf")
        || file.ends_with(".safetensors")
        || file.ends_with(".safetensors.index.json")
    {
        return Ok(file.to_string());
    }

    let siblings = sibling_entries
        .iter()
        .map(|(path, size_bytes)| ModelArtifactFile {
            path: path.clone(),
            size_bytes: *size_bytes,
            sha256: None,
        })
        .collect::<Vec<_>>();
    let selector = (!file.is_empty()).then_some(file);
    let selected = select(selector, &siblings).with_context(|| {
        let revision = revision.unwrap_or("main");
        if file.is_empty() {
            format!("No model files found in {repo}@{revision}")
        } else {
            format!("No model file matching stem '{file}' in {repo}@{revision}")
        }
    })?;
    Ok(selected.path)
}

#[derive(Debug)]
pub struct DeleteResult {
    pub deleted_paths: Vec<PathBuf>,
    pub reclaimed_bytes: u64,
    pub removed_metadata_files: usize,
    pub removed_usage_records: usize,
    pub removed_derived_cache_files: usize,
}

pub async fn resolve_model_identifier(identifier: &str) -> Result<Vec<PathBuf>> {
    resolve_model_identifier_with_catalog(identifier, &NoDeleteCatalog).await
}

pub async fn resolve_model_identifier_with_catalog(
    identifier: &str,
    catalog: &impl DeleteModelCatalog,
) -> Result<Vec<PathBuf>> {
    match parse_delete_model_ref(identifier, catalog).await? {
        DeleteModelRef::LocalStem(stem) => {
            let path = find_model_path(&stem);
            if !path.exists() {
                bail!("Model not found: {}", identifier);
            }
            let mut resolved = BTreeSet::from([normalize_path(&path)]);
            if let Some(cache_info) = scan_hf_cache_info(&huggingface_hub_cache_dir()) {
                resolved.extend(find_related_hf_cache_paths(&cache_info, &path));
            }
            Ok(resolved.into_iter().collect())
        }
        DeleteModelRef::HuggingFace {
            repo,
            revision,
            file,
        } => resolve_cached_hf_ref(&repo, revision.as_deref(), &file)
            .await
            .with_context(|| format!("Resolve installed model ref {identifier}")),
    }
}

fn normalized_gguf_stem(stem: &str) -> &str {
    let stem = stem.strip_suffix(".gguf").unwrap_or(stem);
    split_gguf_base_name(stem).unwrap_or(stem)
}

async fn resolve_cached_hf_ref(
    repo_id: &str,
    revision: Option<&str>,
    file: &str,
) -> Result<Vec<PathBuf>> {
    let cache_root = huggingface_hub_cache_dir();
    let Some(cache_info) = scan_hf_cache_info(&cache_root) else {
        bail!("Model not found: {repo_id}");
    };
    let mut not_found = anyhow!("Model not found: {repo_id}");
    let model = ModelRef {
        repo: repo_id.to_string(),
        revision: None,
        selector: (!file.is_empty()).then(|| file.to_string()),
    };
    let loaded = find_hf_cache_model_ref_path(&cache_root, &model, false);

    for repo in &cache_info.repos {
        if repo.repo_type != RepoTypeModel.singular() || repo.repo_id != repo_id {
            continue;
        }
        // First the one that loading takes; the file system lists them in any order.
        let mut revisions = repo.revisions.iter().collect::<Vec<_>>();
        revisions.sort_by_key(|revision| {
            let commit = revision.commit_hash.as_str();
            let is_loaded = loaded
                .as_ref()
                .is_some_and(|path| path.starts_with(&revision.snapshot_path));
            (!is_loaded, commit)
        });
        for cached_revision in revisions {
            if revision.is_some_and(|requested| {
                requested != cached_revision.commit_hash
                    && !cached_revision.refs.iter().any(|r| r == requested)
            }) {
                continue;
            }
            if file.is_empty() && repo_id.ends_with("-layers") {
                if cached_revision
                    .files
                    .iter()
                    .any(|file| is_layered_package_gguf_artifact(cached_revision, file))
                {
                    let matches = layered_package_owned_paths(cached_revision);
                    return Ok(matches);
                }
                bail!("Delete only supports GGUF models: {repo_id}");
            }
            let revision_name =
                revision.or_else(|| cached_revision.refs.first().map(String::as_str));
            let resolved = resolve_cached_file(cached_revision, repo_id, revision_name, file);
            let resolved_file = match resolved {
                Ok(resolved_file) => resolved_file,
                // Another cached revision may hold the file.
                Err(error) => {
                    not_found = error;
                    continue;
                }
            };
            if is_ninfer_reference(&resolved_file) {
                return Ok(vec![cached_revision.snapshot_path.join(&resolved_file)]);
            }
            if resolved_file.ends_with(".onnx") {
                let directory = &cached_revision.snapshot_path;
                let Some(bundle) = OnnxBundle::in_directory(directory, Some(&resolved_file)) else {
                    continue;
                };
                let mut matches = bundle.exclusively_owned_files(directory);
                matches.sort();
                return Ok(matches);
            }
            if !resolved_file.ends_with(".gguf") {
                bail!("Delete only supports GGUF, ONNX and NInfer models: {repo_id}");
            }
            let expected = normalized_gguf_stem(&resolved_file);
            let mut matches: Vec<PathBuf> = cached_revision
                .files
                .iter()
                .filter(|entry| entry.file_name.ends_with(".gguf"))
                .filter(|entry| {
                    normalized_gguf_stem(&entry.file_name).eq_ignore_ascii_case(expected)
                })
                .map(|entry| entry.file_path.clone())
                .collect();
            if !matches.is_empty() {
                matches.sort();
                return Ok(matches);
            }
        }
    }

    Err(not_found)
}

/// The file that `file` selects in a cached revision. Its headers tell the MTP
/// companions from the models: a companion is selected only by its own name, and
/// a model may be named like one.
fn resolve_cached_file(
    revision: &CachedRevisionInfo,
    repo_id: &str,
    revision_name: Option<&str>,
    file: &str,
) -> Result<String> {
    let requested = normalized_gguf_stem(file.rsplit('/').next().unwrap_or(file));
    let entries: Vec<(String, Option<u64>)> = revision
        .files
        .iter()
        .filter(|entry| {
            normalize_gguf_distribution_id(&entry.file_name)
                .is_some_and(|name| name.eq_ignore_ascii_case(requested))
                || !is_cached_mtp_companion(&entry.file_path)
        })
        .map(|entry| {
            let size = std::fs::metadata(&entry.file_path)
                .ok()
                .map(|meta| meta.len());
            let relative = entry
                .file_path
                .strip_prefix(&revision.snapshot_path)
                .map(|path| path.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| entry.file_name.clone());
            (relative, size)
        })
        .collect();
    let select = select_primary_cached_file;
    resolve_file_from_entries(repo_id, revision_name, file, &entries, select)
}

fn layered_package_owned_paths(revision: &CachedRevisionInfo) -> Vec<PathBuf> {
    let mut matches: Vec<PathBuf> = revision
        .files
        .iter()
        .map(|file| file.file_path.clone())
        .collect();
    matches.sort();
    matches
}

fn is_layered_package_gguf_artifact(revision: &CachedRevisionInfo, file: &CachedFileInfo) -> bool {
    let relative = file
        .file_path
        .strip_prefix(&revision.snapshot_path)
        .unwrap_or(file.file_path.as_path())
        .to_string_lossy()
        .replace('\\', "/");
    (relative.starts_with("shared/") || relative.starts_with("layers/"))
        && relative.ends_with(".gguf")
}

fn find_related_hf_cache_paths(cache_info: &HFCacheInfo, path: &Path) -> Vec<PathBuf> {
    let mut results = BTreeSet::new();
    let Some(identity) = huggingface_identity_for_path(path) else {
        return Vec::new();
    };
    let Some(file_name) = Path::new(&identity.file)
        .file_name()
        .and_then(|value| value.to_str())
    else {
        return Vec::new();
    };
    let expected = normalized_gguf_stem(file_name);

    for repo in &cache_info.repos {
        if repo.repo_type != RepoTypeModel.singular() || repo.repo_id != identity.repo_id {
            continue;
        }
        for revision in &repo.revisions {
            if revision.commit_hash != identity.revision {
                continue;
            }
            for file in &revision.files {
                if !file.file_name.ends_with(".gguf") {
                    continue;
                }
                if normalized_gguf_stem(&file.file_name).eq_ignore_ascii_case(expected) {
                    results.insert(file.file_path.clone());
                }
            }
        }
    }

    results.into_iter().collect()
}

pub fn collect_delete_paths(resolved_paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    collect_delete_paths_in(resolved_paths, &crate::application_cache_dir())
}

pub fn collect_delete_paths_in(
    resolved_paths: &[PathBuf],
    cache_root: &Path,
) -> Result<Vec<PathBuf>> {
    let mut to_delete: BTreeSet<PathBuf> = BTreeSet::new();
    if resolved_paths.is_empty() {
        return Ok(Vec::new());
    }

    if resolved_paths.iter().any(|path| {
        path.extension().is_some_and(|ext| ext == "onnx")
            || is_ninfer_reference(&path.to_string_lossy())
    }) {
        return collect_snapshot_delete_paths(
            resolved_paths,
            &huggingface_hub_cache_dir(),
            cache_root,
        );
    }

    for path in resolved_paths {
        ensure_delete_path_allowed(path, cache_root)?;
        to_delete.insert(normalize_path(path));
    }

    let primary_path = &resolved_paths[0];
    if let Some(record) = usage::load_model_usage_record_for_path_in(primary_path, cache_root)
        && record.mesh_managed
        && !record.managed_paths.is_empty()
    {
        for p in &record.managed_paths {
            ensure_delete_path_allowed(p, cache_root)?;
            to_delete.insert(normalize_path(p));
        }
    }

    keep_shared_blobs(&mut to_delete, resolved_paths);
    Ok(to_delete.into_iter().collect())
}

/// A file that two revisions have in common is cached once. While another link
/// to it stays, only the links in `resolved_paths` go. The usage record can also
/// name files of another revision, and those stay.
fn keep_shared_blobs(to_delete: &mut BTreeSet<PathBuf>, resolved_paths: &[PathBuf]) {
    let Some(info) = scan_hf_cache_info(&huggingface_hub_cache_dir()) else {
        return;
    };
    let links = resolved_paths
        .iter()
        .map(|path| (usage::snapshot_pointer(path), normalize_path(path)))
        .collect::<BTreeMap<_, _>>();
    let mut used_elsewhere = BTreeSet::new();
    for revision in info.repos.iter().flat_map(|repo| &repo.revisions) {
        let snapshot = normalize_path(&revision.snapshot_path);
        let is_deleted_from = links.keys().any(|link| link.starts_with(&snapshot));
        for file in &revision.files {
            let link = usage::snapshot_pointer(&file.file_path);
            let blob = normalize_path(&link);
            // Another file of the same revision goes when the usage record names it.
            let is_recorded = is_deleted_from && !links.values().any(|deleted| *deleted == blob);
            if !links.contains_key(&link) && !is_recorded {
                used_elsewhere.insert(blob);
            }
        }
    }
    to_delete.retain(|path| !used_elsewhere.contains(path));
    let shared = links
        .into_iter()
        .filter(|(link, blob)| link != blob && used_elsewhere.contains(blob));
    to_delete.extend(shared.map(|(link, _)| link));
}

/// The snapshot entries of `resolved_paths`, with each stored file that no
/// other cached revision uses.
pub(super) fn collect_snapshot_delete_paths(
    resolved_paths: &[PathBuf],
    hub_root: &Path,
    cache_root: &Path,
) -> Result<Vec<PathBuf>> {
    let pointers = resolved_paths
        .iter()
        .map(|path| usage::snapshot_pointer(path))
        .collect::<BTreeSet<_>>();
    let mut blobs = BTreeSet::new();
    for path in &pointers {
        ensure_delete_path_in_roots(path, hub_root, cache_root)?;
        let blob = normalize_path(path);
        if &blob != path && std::fs::symlink_metadata(path)?.is_symlink() {
            blobs.insert(blob);
        }
    }
    if let Some(info) = scan_hf_cache_info(hub_root) {
        for file in info
            .repos
            .iter()
            .flat_map(|repo| &repo.revisions)
            .flat_map(|rev| &rev.files)
        {
            if !pointers.contains(&usage::snapshot_pointer(&file.file_path)) {
                blobs.remove(&file.blob_path);
            }
        }
    } else {
        blobs.clear();
    }
    Ok(pointers.into_iter().chain(blobs).collect())
}

pub async fn delete_model_by_identifier(identifier: &str) -> Result<DeleteResult> {
    delete_model_by_identifier_with_catalog(identifier, &NoDeleteCatalog).await
}

pub async fn delete_model_by_identifier_with_catalog(
    identifier: &str,
    catalog: &impl DeleteModelCatalog,
) -> Result<DeleteResult> {
    delete_model_by_identifier_with_catalog_in(identifier, catalog, &crate::application_cache_dir())
        .await
}

pub async fn delete_model_by_identifier_with_catalog_in(
    identifier: &str,
    catalog: &impl DeleteModelCatalog,
    cache_root: &Path,
) -> Result<DeleteResult> {
    let resolved_paths = resolve_model_identifier_with_catalog(identifier, catalog).await?;

    if resolved_paths.is_empty() {
        bail!("Model not found: {}", identifier);
    }

    delete_model_files_in(&resolved_paths, cache_root)
}

/// Deletes what [`resolve_model_identifier`] found. A caller that has done
/// something with those paths deletes them, not what the identifier finds by then.
pub fn delete_model_files_in(
    resolved_paths: &[PathBuf],
    cache_root: &Path,
) -> Result<DeleteResult> {
    let all_paths = collect_delete_paths_in(resolved_paths, cache_root)?;

    if all_paths.is_empty() {
        bail!("No model files found at resolved paths: {resolved_paths:?}");
    }

    let mut reclaimed_bytes: u64 = 0;
    let mut removed_metadata_files: usize = 0;
    let mut removed_usage_records: usize = 0;
    let mut deleted_paths: Vec<PathBuf> = Vec::new();
    let mut removed_record_paths = BTreeSet::new();

    let records = all_paths
        .iter()
        .filter_map(|path| usage::load_model_usage_record_for_path_in(path, cache_root))
        .collect::<Vec<_>>();
    for path in &all_paths {
        if path.exists() {
            if let Ok(meta) = std::fs::symlink_metadata(path)
                && meta.is_file()
            {
                reclaimed_bytes += meta.len();
            }
            std::fs::remove_file(path).with_context(|| format!("Remove {}", path.display()))?;
            deleted_paths.push(path.clone());

            if let Some(metadata_path) = gguf_metadata_cache_path_in(path, cache_root)
                && metadata_path.exists()
            {
                std::fs::remove_file(&metadata_path).with_context(|| {
                    format!("Remove metadata cache {}", metadata_path.display())
                })?;
                removed_metadata_files += 1;
            }

            prune_empty_ancestors(path, &huggingface_hub_cache_dir());
        }
    }

    for mut record in records {
        let usage_dir = usage::model_usage_cache_dir_in(cache_root);
        let record_path = usage::usage_record_path(&usage_dir, &record.lookup_key);
        if removed_record_paths.insert(record_path.clone()) && record_path.exists() {
            // GGUF revisions can share a record through a common blob. Keep only
            // surviving files so a later download cannot rejoin this cleanup set.
            if record.mesh_managed
                && !record
                    .primary_path
                    .extension()
                    .is_some_and(|ext| ext == "onnx")
            {
                record.managed_paths.retain(|path| path.exists());
                if let Some(first) = record.managed_paths.first() {
                    if !record.primary_path.exists() {
                        record.primary_path = first.clone();
                    }
                    std::fs::write(&record_path, serde_json::to_vec_pretty(&record)?)
                        .with_context(|| {
                            format!("Update usage record {}", record_path.display())
                        })?;
                    continue;
                }
            }
            std::fs::remove_file(&record_path)
                .with_context(|| format!("Remove usage record {}", record_path.display()))?;
            removed_usage_records += 1;
        }
    }

    // Clean up stale hf_hub cache symlinks that became broken when their blob
    // targets were deleted (collect_delete_paths canonicalizes symlinks to
    // blob paths, so the original symlinks in snapshots/<hash>/ are not
    // cleaned up by the blob-deletion loop above). Without this cleanup the
    // hf_hub cache still reports the revision as "ready" on re-download but
    // the actual files are gone, causing a "No such file" error.
    let hf_cache_root = huggingface_hub_cache_dir();
    for path in resolved_paths {
        // symlink_metadata succeeds for real files AND broken symlinks;
        // exists() returns false for broken symlinks. Combined they identify
        // symlinks whose blob target no longer exists.
        if std::fs::symlink_metadata(path).is_ok() && !path.exists() {
            match std::fs::remove_file(path) {
                Ok(()) => {
                    prune_empty_ancestors(path, &hf_cache_root);
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    prune_empty_ancestors(path, &hf_cache_root);
                }
                Err(e) => {
                    bail!(
                        "Failed to remove stale cache symlink {}: {e}",
                        path.display()
                    );
                }
            }
        }
    }

    Ok(DeleteResult {
        deleted_paths,
        reclaimed_bytes,
        removed_metadata_files,
        removed_usage_records,
        removed_derived_cache_files: 0,
    })
}

fn ensure_delete_path_allowed(path: &Path, cache_root: &Path) -> Result<()> {
    ensure_delete_path_in_roots(path, &huggingface_hub_cache_dir(), cache_root)
}

fn ensure_delete_path_in_roots(path: &Path, hub_root: &Path, cache_root: &Path) -> Result<()> {
    let normalized = normalize_path(path);
    let hf_root = normalize_path(hub_root);
    let app_root = normalize_path(cache_root);
    if normalized.starts_with(&hf_root) || normalized.starts_with(&app_root) {
        Ok(())
    } else {
        bail!(
            "Deletion target outside known model roots: {}",
            normalized.display()
        );
    }
}

/// Prune empty ancestor directories up to (but not including) stop_at.
fn prune_empty_ancestors(path: &std::path::Path, stop_at: &std::path::Path) {
    let stop_at = normalize_path(stop_at);
    let mut current = path.parent().map(normalize_path);
    while let Some(dir) = current {
        if dir == stop_at {
            break;
        }
        let Ok(mut entries) = std::fs::read_dir(&dir) else {
            break;
        };
        if entries.next().is_some() {
            break;
        }
        if std::fs::remove_dir(&dir).is_err() {
            break;
        }
        current = dir.parent().map(normalize_path);
    }
}

fn normalize_path(path: &std::path::Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalized_gguf_stem_collapses_split_shards() {
        assert_eq!(
            normalized_gguf_stem("GLM-5-UD-IQ2_XXS-00001-of-00006.gguf"),
            "GLM-5-UD-IQ2_XXS"
        );
        assert_eq!(normalized_gguf_stem("Qwen3-8B-Q4_K_M"), "Qwen3-8B-Q4_K_M");
    }

    #[test]
    fn deletion_only_accepts_the_supplied_application_cache_root() {
        let temp = tempfile::tempdir().expect("temp directory");
        let skippy_root = temp.path().join("skippy");
        let mesh_root = temp.path().join("mesh");
        std::fs::create_dir_all(&skippy_root).expect("skippy root");
        std::fs::create_dir_all(&mesh_root).expect("mesh root");
        let skippy_model = skippy_root.join("model.gguf");
        let mesh_model = mesh_root.join("model.gguf");
        std::fs::write(&skippy_model, b"skippy").expect("skippy model");
        std::fs::write(&mesh_model, b"mesh").expect("mesh model");

        assert!(collect_delete_paths_in(std::slice::from_ref(&skippy_model), &skippy_root).is_ok());
        assert!(collect_delete_paths_in(std::slice::from_ref(&mesh_model), &mesh_root).is_ok());
        assert!(collect_delete_paths_in(std::slice::from_ref(&mesh_model), &skippy_root).is_err());
        assert!(collect_delete_paths_in(std::slice::from_ref(&skippy_model), &mesh_root).is_err());
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn a_ninfer_reference_resolves_to_its_file_in_the_named_revision() {
        let cache = tempfile::tempdir().unwrap();
        let snapshots = cache.path().join("models--org--repo/snapshots");
        let (first, second) = ("a1".repeat(20), "b2".repeat(20));
        for (revision, file) in [
            (&first, "README.md"),
            (&second, "text/model.ninfer"),
            (&second, "text/other.ninfer"),
            (&second, "model-Q4_K_M.gguf"),
        ] {
            let path = snapshots.join(revision).join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"weights").unwrap();
        }
        let previous = std::env::var_os("HF_HUB_CACHE");
        // SAFETY: the test is `#[serial]`, so this process environment
        // mutation cannot race another test.
        unsafe { std::env::set_var("HF_HUB_CACHE", cache.path()) };
        let pinned = format!("org/repo@{second}:text/model.ninfer");
        let missing = format!("org/repo@{first}:text/model.ninfer");
        let mut found = Vec::new();
        for reference in [pinned.as_str(), "org/repo:model.ninfer", &missing] {
            found.push(resolve_model_identifier(reference).await.ok());
        }
        match previous {
            // SAFETY: as above.
            Some(value) => unsafe { std::env::set_var("HF_HUB_CACHE", value) },
            // SAFETY: as above.
            None => unsafe { std::env::remove_var("HF_HUB_CACHE") },
        }
        let expected = Some(vec![snapshots.join(&second).join("text/model.ninfer")]);
        assert_eq!(found, [expected.clone(), expected, None]);
    }

    #[cfg(unix)]
    #[test]
    fn a_stored_file_is_kept_while_another_revision_uses_it() {
        let hub = tempfile::tempdir().unwrap();
        let root = hub.path().canonicalize().unwrap();
        let repo = root.join("models--org--repo");
        let blob = repo.join("blobs/weights");
        std::fs::create_dir_all(repo.join("blobs")).unwrap();
        std::fs::write(&blob, b"weights").unwrap();
        let entries = ["a1", "b2"].map(|revision| {
            let entry = repo
                .join("snapshots")
                .join(revision.repeat(20))
                .join("model.ninfer");
            std::fs::create_dir_all(entry.parent().unwrap()).unwrap();
            std::os::unix::fs::symlink("../../blobs/weights", &entry).unwrap();
            entry
        });
        let collect = |entry: &PathBuf| {
            collect_snapshot_delete_paths(std::slice::from_ref(entry), &root, &root).unwrap()
        };

        assert_eq!(collect(&entries[0]), [entries[0].clone()]);
        std::fs::remove_file(&entries[0]).unwrap();
        assert_eq!(collect(&entries[1]), [entries[1].clone(), blob]);
    }

    #[tokio::test]
    async fn parse_delete_model_ref_skips_catalog_for_huggingface_file_ref() {
        struct PanicCatalog;
        impl DeleteModelCatalog for PanicCatalog {
            fn local_stem_for_identifier(&self, _identifier: &str) -> Option<String> {
                panic!("full Hugging Face file ref must not consult the remote catalog");
            }
        }

        let parsed = parse_delete_model_ref("org/model/model-Q4_K_M.gguf", &PanicCatalog)
            .await
            .expect("full Hugging Face file ref should parse without catalog");
        match parsed {
            DeleteModelRef::HuggingFace {
                repo,
                revision,
                file,
            } => {
                assert_eq!(repo, "org/model");
                assert_eq!(revision, None);
                assert_eq!(file, "model-Q4_K_M.gguf");
            }
            DeleteModelRef::LocalStem(_) => panic!("expected HuggingFace ref"),
        }
    }
}
