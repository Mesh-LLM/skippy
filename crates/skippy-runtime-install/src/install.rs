//! Native runtime resolution, download, and installation.

use crate::cache::{current_skippy_abi_version, host_runtime_profile, native_runtime_cache};
use crate::manifest::{
    NativeRuntimeCatalogSources, load_release_manifest_from_explicit_sources,
    load_release_manifest_with_sources, normalize_sha256,
};
use crate::types::*;
use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use sha2::Digest;
use skippy_native_runtime::{
    CandidateEvaluation, CandidateRejection, InstalledNativeRuntime, NativeRuntimeArtifact,
    NativeRuntimeCache, NativeRuntimeManifest, NativeRuntimeResolver, NativeRuntimeSource,
    RuntimeSelection,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::AsyncWriteExt;
/// Installs the native runtime selected by `options`: loads the merged
/// runtime catalog (release manifest plus bundle directories), resolves the
/// best candidate for this host, then serves it in place from a bundle, from
/// the cache, or through a verified download.
pub async fn install_native_runtime(
    options: NativeRuntimeInstallOptions,
) -> Result<NativeRuntimeInstallOutcome> {
    install_with_source_policy(options, false).await
}

/// Install using only explicit cache, bundle roots and catalog policy. Never
/// consult process environment settings or executable-adjacent bundle discovery.
pub async fn install_native_runtime_explicit(
    options: NativeRuntimeInstallOptions,
) -> Result<NativeRuntimeInstallOutcome> {
    anyhow::ensure!(
        options.cache_dir.is_some(),
        "explicit runtime installation requires a cache directory"
    );
    install_with_source_policy(options, true).await
}

async fn install_with_source_policy(
    options: NativeRuntimeInstallOptions,
    explicit_only: bool,
) -> Result<NativeRuntimeInstallOutcome> {
    let manifest_options = NativeRuntimeManifestOptions {
        catalog: options.catalog.clone(),
        release_version: options.release_version.clone(),
        manifest_path: options.manifest_path.clone(),
        manifest_url: options.manifest_url.clone(),
        bundle_dirs: options.bundle_dirs.clone(),
        // Offline installs (`allow_download: false`) must not reach out
        // for the default catalog either; bundles and the cache are the
        // only sources then. Explicit manifest URLs are still honoured.
        allow_default_manifest_url: options.allow_download,
    };
    let (manifest, sources) = if explicit_only {
        load_release_manifest_from_explicit_sources(manifest_options).await?
    } else {
        load_release_manifest_with_sources(manifest_options).await?
    };
    if manifest.artifacts.is_empty() {
        return Err(NativeRuntimeResolutionError::empty_catalog(
            sources,
            options.selection.clone(),
        )
        .into());
    }
    let skippy_abi_version = options.skippy_abi_version.clone().unwrap_or_else(|| {
        // A release catalog can lag behind a locally built host with the
        // same Skippy version. Match the ABI that this host can load,
        // while retaining catalog defaults when staging another version.
        if options.release_version == skippy_native_runtime::runtime_release_version() {
            current_skippy_abi_version()
        } else {
            manifest.skippy_abi.clone()
        }
    });
    let cache = native_runtime_cache(options.cache_dir.as_deref())?;
    let resolver = NativeRuntimeResolver::new(
        &options.release_version,
        host_runtime_profile(),
        manifest,
        cache.clone(),
    )
    .with_skippy_abi_version(skippy_abi_version)
    .with_bundle_dirs(sources.bundle_dirs.clone())
    .with_downloads_allowed(options.allow_download)
    .with_verification_policy(options.verification_policy);
    let resolution = match resolver.resolve(&options.selection) {
        Ok(resolution) => resolution,
        Err(err) => {
            // The explanation becomes the outermost context of the resolver's
            // own error: one line on top, the resolver's verdict and the
            // deeper causes (an unreadable cache, a manifest that failed to
            // parse) preserved underneath for the chain readers.
            let explanation = match resolver.evaluate(&options.selection) {
                // A runtime fits, so none was refused: the error, such as a
                // damaged installed copy, says it all.
                Ok(evaluated) if evaluated.iter().any(|candidate| candidate.compatible) => {
                    return Err(err);
                }
                Ok(evaluated) => NativeRuntimeResolutionError::rejected(
                    sources,
                    options.selection.clone(),
                    &evaluated,
                ),
                // `evaluate` fails for the same reason `resolve` did when the
                // candidates could not be enumerated at all; that is not a
                // selection problem and must not read like one.
                Err(_) => NativeRuntimeResolutionError::enumeration_failed(
                    sources,
                    options.selection.clone(),
                ),
            };
            return Err(err.context(explanation));
        }
    };
    let mut outcome = install_resolved_runtime(&cache, resolution, &options).await?;
    outcome.sources = sources;
    Ok(outcome)
}

/// Why native runtime resolution failed, kept structured so `--json`
/// consumers can read the catalogs and the candidates instead of parsing
/// prose. It travels as the outermost context of the install error: its
/// `Display` is a single line, the resolver's own verdict and the deeper
/// causes stay underneath in the error chain, and
/// `anyhow::Error::downcast_ref` recovers the structure.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct NativeRuntimeResolutionError {
    /// One-line verdict; also what this error displays as.
    pub summary: String,
    /// What the caller asked for.
    pub selection: RuntimeSelection,
    /// Which catalogs were consulted.
    pub catalogs: NativeRuntimeCatalogSources,
    /// Candidates that were plausible for this host and selection, with why
    /// each one was rejected. Empty when the candidates could not be
    /// enumerated at all.
    pub candidates: Vec<RejectedCandidate>,
    /// Candidates set aside before explaining anything: built for another
    /// platform, or not matching an explicit selection.
    pub set_aside: usize,
    /// `true` when the candidates could not be enumerated (unreadable bundle
    /// manifest, unreadable cache). The cause is in the error chain and the
    /// catalog is not at fault.
    pub enumeration_failed: bool,
}

/// A plausible candidate and the reasons it was rejected.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct RejectedCandidate {
    pub id: String,
    pub reasons: Vec<CandidateRejection>,
}

impl RejectedCandidate {
    /// What this machine's CPU lacks, if the candidate fits apart from that.
    pub fn missing_cpu_features(&self) -> Option<String> {
        match self.reasons.as_slice() {
            [reason @ CandidateRejection::CpuFeaturesMissing { .. }] => {
                Some(format!("native runtime {}: {reason}", self.id))
            }
            _ => None,
        }
    }
}

impl NativeRuntimeResolutionError {
    /// The merged catalog listed nothing at all.
    pub(crate) fn empty_catalog(
        catalogs: NativeRuntimeCatalogSources,
        selection: RuntimeSelection,
    ) -> Self {
        Self {
            summary: "no native runtime manifest entries found".to_string(),
            selection,
            catalogs,
            candidates: Vec::new(),
            set_aside: 0,
            enumeration_failed: false,
        }
    }

    /// Every candidate was evaluated and none could be selected.
    pub(crate) fn rejected(
        catalogs: NativeRuntimeCatalogSources,
        selection: RuntimeSelection,
        evaluated: &[CandidateEvaluation],
    ) -> Self {
        let (plausible, set_aside): (Vec<_>, Vec<_>) = evaluated
            .iter()
            .partition(|candidate| candidate_is_plausible(candidate));
        let candidates = plausible
            .into_iter()
            .map(|candidate| RejectedCandidate {
                id: candidate.artifact.id.clone(),
                reasons: candidate.rejection_reasons.clone(),
            })
            .collect::<Vec<_>>();
        let summary = if candidates.is_empty() {
            format!(
                "no native runtime candidate applies to this host and selection ({} set aside)",
                set_aside.len()
            )
        } else if let Some(reason) = candidates
            .iter()
            .find_map(RejectedCandidate::missing_cpu_features)
        {
            format!("no compatible native runtime: {reason}")
        } else {
            format!(
                "no compatible native runtime: {} candidate(s) rejected, {} set aside",
                candidates.len(),
                set_aside.len()
            )
        };
        Self {
            summary,
            selection,
            catalogs,
            candidates,
            set_aside: set_aside.len(),
            enumeration_failed: false,
        }
    }

    /// The candidates could not be enumerated, so nothing was evaluated.
    pub(crate) fn enumeration_failed(
        catalogs: NativeRuntimeCatalogSources,
        selection: RuntimeSelection,
    ) -> Self {
        Self {
            summary: "native runtime candidates could not be enumerated".to_string(),
            selection,
            catalogs,
            candidates: Vec::new(),
            set_aside: 0,
            enumeration_failed: true,
        }
    }

    /// Lines for a human reader: the catalogs consulted, then the plausible
    /// candidates with their rejection reasons, then what was set aside.
    pub fn explanation_lines(&self) -> Vec<String> {
        let mut lines = self
            .catalogs
            .describe()
            .into_iter()
            .map(|line| format!("catalog: {line}"))
            .collect::<Vec<_>>();
        if self.enumeration_failed {
            lines.push(
                "the candidates could not be enumerated; the cause is reported below, the catalog is not at fault"
                    .to_string(),
            );
            return lines;
        }
        for candidate in &self.candidates {
            let reasons = if candidate.reasons.is_empty() {
                "compatible".to_string()
            } else {
                candidate
                    .reasons
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("; ")
            };
            lines.push(format!("candidate {}: {reasons}", candidate.id));
        }
        if self.candidates.is_empty() && self.set_aside > 0 {
            lines.push(
                "no catalog entry applies to this host and the requested selection".to_string(),
            );
        }
        if self.set_aside > 0 {
            lines.push(format!(
                "{} other candidates were set aside: built for another platform, or not matching the requested selection",
                self.set_aside
            ));
        }
        if let RuntimeSelection::Backend { kind, .. } = &self.selection {
            lines.push(format!(
                "the {kind} runtime was requested explicitly; it was not replaced by another backend"
            ));
        }
        lines
    }
}

impl std::fmt::Display for NativeRuntimeResolutionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.summary)
    }
}

impl std::error::Error for NativeRuntimeResolutionError {}

/// A candidate is worth explaining when it is built for this host and
/// matches the requested selection; anything else is only counted, so a
/// plain `runtime install` does not list every other platform's artifact.
fn candidate_is_plausible(candidate: &CandidateEvaluation) -> bool {
    !candidate.rejection_reasons.iter().any(|reason| {
        matches!(
            reason,
            CandidateRejection::SelectionMismatch { .. }
                | CandidateRejection::OsMismatch { .. }
                | CandidateRejection::ArchMismatch { .. }
                | CandidateRejection::TargetTripleMismatch { .. }
        )
    })
}

pub(crate) async fn install_resolved_runtime(
    cache: &NativeRuntimeCache,
    resolution: skippy_native_runtime::NativeRuntimeResolution,
    options: &NativeRuntimeInstallOptions,
) -> Result<NativeRuntimeInstallOutcome> {
    match resolution.source.clone() {
        NativeRuntimeSource::Installed { path: _ } => {
            installed_outcome(cache, resolution, &options.release_version)
        }
        NativeRuntimeSource::Bundle { path } => {
            if should_install_explicit_bundle_into_cache(&path, options)? {
                let runtime = cache.install_from_dir(&path)?;
                return verified_outcome(
                    runtime,
                    resolution,
                    NativeRuntimeInstallStatus::Installed,
                );
            }
            in_place_bundle_outcome(&path, resolution)
        }
        NativeRuntimeSource::Download { url } if options.allow_download => {
            let runtime =
                download_and_install_runtime(cache, &resolution.selected, &url, options).await?;
            verified_outcome(runtime, resolution, NativeRuntimeInstallStatus::Installed)
        }
        NativeRuntimeSource::Download { url: _ } => {
            bail!("selected native runtime is downloadable, but downloads are disabled")
        }
        NativeRuntimeSource::Missing => {
            bail!(
                "selected native runtime {} is not installed and no bundle or download URL was available",
                resolution.selected.id
            )
        }
    }
}

pub(crate) fn should_install_explicit_bundle_into_cache(
    bundle_path: &Path,
    options: &NativeRuntimeInstallOptions,
) -> Result<bool> {
    match options.bundle_install_policy {
        NativeRuntimeBundleInstallPolicy::UseInPlace => Ok(false),
        NativeRuntimeBundleInstallPolicy::InstallExplicitBundlesIntoCache => {
            bundle_path_matches_explicit_root(bundle_path, &options.bundle_dirs)
        }
    }
}

pub(crate) fn bundle_path_matches_explicit_root(
    bundle_path: &Path,
    explicit_dirs: &[PathBuf],
) -> Result<bool> {
    if explicit_dirs.is_empty() {
        return Ok(false);
    }
    let bundle_path = bundle_path.canonicalize().with_context(|| {
        format!(
            "canonicalize native runtime bundle {}",
            bundle_path.display()
        )
    })?;
    for explicit_dir in explicit_dirs {
        let Ok(explicit_dir) = explicit_dir.canonicalize() else {
            continue;
        };
        if bundle_path.starts_with(&explicit_dir) {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(crate) fn in_place_bundle_outcome(
    path: &Path,
    resolution: skippy_native_runtime::NativeRuntimeResolution,
) -> Result<NativeRuntimeInstallOutcome> {
    let manifest = NativeRuntimeManifest::read_from_dir(path)?;
    let runtime = InstalledNativeRuntime {
        release_version: manifest
            .runtime
            .release_version
            .clone()
            .unwrap_or_else(|| "unknown".to_string()),
        native_runtime_id: manifest.runtime.id.clone(),
        flavor: manifest.runtime.backend.kind.to_string(),
        path: path.to_path_buf(),
        manifest,
    };
    verified_outcome(
        runtime,
        resolution,
        NativeRuntimeInstallStatus::AlreadyInstalled,
    )
}

pub(crate) fn installed_outcome(
    cache: &NativeRuntimeCache,
    mut resolution: skippy_native_runtime::NativeRuntimeResolution,
    requested_release: &str,
) -> Result<NativeRuntimeInstallOutcome> {
    let release = resolution
        .selected
        .release_version
        .get_or_insert_with(|| requested_release.to_owned());
    let runtime = cache
        .find_installed(release, &resolution.selected.id)?
        .context("selected native runtime was not found in cache")?;
    verified_outcome(
        runtime,
        resolution,
        NativeRuntimeInstallStatus::AlreadyInstalled,
    )
}

fn verified_outcome(
    runtime: InstalledNativeRuntime,
    resolution: skippy_native_runtime::NativeRuntimeResolution,
    status: NativeRuntimeInstallStatus,
) -> Result<NativeRuntimeInstallOutcome> {
    // A bundle or cache entry can change between resolution and installation.
    anyhow::ensure!(
        runtime
            .manifest
            .runtime
            .same_runtime_contract(&resolution.selected),
        "native runtime at {} does not match the selected runtime {}",
        runtime.path.display(),
        resolution.selected.id
    );
    Ok(NativeRuntimeInstallOutcome {
        status,
        runtime,
        resolution,
        sources: crate::manifest::NativeRuntimeCatalogSources::default(),
    })
}

/// Installer-owned name for the downloaded archive inside the temporary
/// workspace. It is never derived from manifest-supplied identity.
const NATIVE_RUNTIME_ARCHIVE_FILE: &str = "runtime.tar.gz";

async fn download_and_install_runtime(
    cache: &NativeRuntimeCache,
    artifact: &NativeRuntimeArtifact,
    url: &str,
    options: &NativeRuntimeInstallOptions,
) -> Result<InstalledNativeRuntime> {
    let temp = tempfile::Builder::new()
        .prefix("mesh-native-runtime-")
        .tempdir()
        .context("create native runtime download workspace")?;
    let archive = temp.path().join(NATIVE_RUNTIME_ARCHIVE_FILE);
    download_runtime_archive(url, &archive, artifact, options).await?;
    let extracted = temp.path().join("extracted");
    fs::create_dir_all(&extracted).with_context(|| {
        format!(
            "create native runtime extraction dir {}",
            extracted.display()
        )
    })?;
    extract_runtime_archive(&archive, &extracted)?;
    let bundle_dir = find_extracted_runtime_dir(&extracted)?;
    let downloaded = NativeRuntimeManifest::read_from_dir(&bundle_dir)?;
    crate::catalog_match::ensure_downloaded_runtime_matches_catalog_entry(
        artifact,
        &downloaded.runtime,
    )?;
    cache.install_from_dir(&bundle_dir)
}

/// How long a connection may take, and how long the server may stay silent in
/// the middle of a runtime download.
const DOWNLOAD_STALL_TIMEOUT: Duration = if cfg!(test) {
    Duration::from_millis(500)
} else {
    Duration::from_secs(60)
};

/// How long it may take to start sending, connections and redirects included.
const DOWNLOAD_ANSWER_TIMEOUT: Duration = Duration::from_secs(180);

async fn download_runtime_archive(
    url: &str,
    path: &Path,
    artifact: &NativeRuntimeArtifact,
    options: &NativeRuntimeInstallOptions,
) -> Result<()> {
    verify_download_policy_before_fetch(artifact, options.verification_policy)?;
    let diagnostic_url = crate::manifest::url_without_query(url);
    let request = reqwest::Client::builder()
        .connect_timeout(DOWNLOAD_STALL_TIMEOUT)
        .build()
        .context("build native runtime download HTTP client")?
        .get(url)
        .header("User-Agent", "skippy");
    let response = tokio::time::timeout(DOWNLOAD_ANSWER_TIMEOUT, request.send())
        .await
        .with_context(|| {
            NativeRuntimeFetchError(format!("no answer for native runtime {diagnostic_url}"))
        })?
        .map_err(reqwest::Error::without_url)
        .with_context(|| {
            NativeRuntimeFetchError(format!("download native runtime {diagnostic_url}"))
        })?
        .error_for_status()
        .map_err(reqwest::Error::without_url)
        .with_context(|| {
            NativeRuntimeFetchError(format!(
                "native runtime request failed for {diagnostic_url}"
            ))
        })?;
    let total = response.content_length();
    let mut stream = response.bytes_stream();
    let mut file = tokio::fs::File::create(path)
        .await
        .with_context(|| format!("create native runtime archive {}", path.display()))?;
    let mut downloaded = 0_u64;
    let mut hasher = sha2::Sha256::new();
    // A CUDA archive takes longer than any fixed total on a slow line, so only a
    // server that stops sending ends the download.
    while let Some(chunk) = tokio::time::timeout(DOWNLOAD_STALL_TIMEOUT, stream.next())
        .await
        .with_context(|| {
            NativeRuntimeFetchError(format!("native runtime download stalled: {diagnostic_url}"))
        })?
    {
        let chunk = chunk
            .map_err(reqwest::Error::without_url)
            .with_context(|| {
                NativeRuntimeFetchError(format!("read native runtime body from {diagnostic_url}"))
            })?;
        file.write_all(&chunk)
            .await
            .with_context(|| format!("write native runtime archive {}", path.display()))?;
        downloaded += chunk.len() as u64;
        sha2::Digest::update(&mut hasher, &chunk);
        emit_download_progress(artifact, url, downloaded, total, false, options);
    }
    file.flush()
        .await
        .with_context(|| format!("flush native runtime archive {}", path.display()))?;
    emit_download_progress(artifact, url, downloaded, total, true, options);
    verify_downloaded_archive(artifact, hasher)?;
    Ok(())
}

/// Context of a runtime archive that could not be fetched (no answer, an HTTP
/// error such as a 404, or a broken body), so callers can tell that the
/// runtime was unavailable without reading the message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeRuntimeFetchError(pub String);

impl std::fmt::Display for NativeRuntimeFetchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NativeRuntimeFetchError {}

pub(crate) fn verify_download_policy_before_fetch(
    artifact: &NativeRuntimeArtifact,
    policy: NativeRuntimeVerificationPolicy,
) -> Result<()> {
    if artifact.sha256.is_none() {
        bail!(
            "native runtime {} is missing required sha256 verification metadata",
            artifact.native_runtime_id()
        );
    }
    if policy == NativeRuntimeVerificationPolicy::RequireChecksumAndSignature {
        let signature = artifact.signature.as_deref().unwrap_or_default();
        if signature.trim().is_empty() {
            bail!(
                "native runtime {} is missing required signature metadata",
                artifact.native_runtime_id()
            );
        }
        bail!("native runtime signature verification is not implemented yet");
    }
    Ok(())
}

pub(crate) fn verify_downloaded_archive(
    artifact: &NativeRuntimeArtifact,
    hasher: sha2::Sha256,
) -> Result<()> {
    let expected = artifact
        .sha256
        .as_deref()
        .context("native runtime sha256 missing after download")?;
    let expected = normalize_sha256(expected)?;
    let actual = hex::encode(sha2::Digest::finalize(hasher));
    if actual != expected {
        bail!("native runtime checksum mismatch: expected {expected}, got {actual}");
    }
    Ok(())
}

pub(crate) fn emit_download_progress(
    artifact: &NativeRuntimeArtifact,
    url: &str,
    downloaded_bytes: u64,
    total_bytes: Option<u64>,
    finished: bool,
    options: &NativeRuntimeInstallOptions,
) {
    let Some(progress) = &options.progress else {
        return;
    };
    progress(NativeRuntimeDownloadProgress {
        native_runtime_id: artifact.id.clone(),
        url: crate::manifest::url_without_query(url),
        downloaded_bytes,
        total_bytes,
        finished,
    });
}

pub(crate) fn extract_runtime_archive(archive: &Path, extracted: &Path) -> Result<()> {
    let file = fs::File::open(archive)
        .with_context(|| format!("open native runtime archive {}", archive.display()))?;
    let decoder = flate2::read::GzDecoder::new(file);
    let mut archive = tar::Archive::new(decoder);
    archive.unpack(extracted).with_context(|| {
        format!(
            "extract native runtime archive into {}",
            extracted.display()
        )
    })
}

pub(crate) fn find_extracted_runtime_dir(extracted: &Path) -> Result<PathBuf> {
    let mut matches = Vec::new();
    collect_runtime_manifest_dirs(extracted, &mut matches)?;
    match matches.len() {
        1 => Ok(matches.remove(0)),
        0 => bail!("downloaded native runtime archive did not contain a manifest.json"),
        count => bail!("downloaded native runtime archive contained {count} manifest.json files"),
    }
}

pub(crate) fn collect_runtime_manifest_dirs(dir: &Path, matches: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            if path
                .join(skippy_native_runtime::NATIVE_RUNTIME_MANIFEST_FILE)
                .is_file()
            {
                matches.push(path);
            } else {
                collect_runtime_manifest_dirs(&path, matches)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A release archive holds the CLI beside the one runtime it ships with.
    #[test]
    fn a_release_product_archive_yields_the_runtime_it_carries() {
        let extracted = tempfile::tempdir().unwrap();
        let runtime = extracted
            .path()
            .join("native-runtimes/darwin-aarch64-metal");
        fs::create_dir_all(runtime.join("lib")).unwrap();
        for file in ["skippy", "provenance.json", "host-imports.json"] {
            fs::write(extracted.path().join(file), b"product file").unwrap();
        }
        for file in ["manifest.json", "provenance.json", "lib/libllama.dylib"] {
            fs::write(runtime.join(file), b"runtime file").unwrap();
        }

        assert_eq!(
            find_extracted_runtime_dir(extracted.path()).unwrap(),
            runtime
        );
    }

    /// A runtime archive the server refuses fails with a typed fetch error, so
    /// a caller can tell an unavailable runtime from other install failures.
    #[test]
    fn a_refused_runtime_download_is_a_typed_fetch_error() {
        let fetch = failed_download(
            b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
        );
        assert!(fetch.0.contains("native runtime request failed"), "{fetch}");
    }

    /// Nothing else ends a download whose server goes silent: there is no limit
    /// on the whole transfer.
    #[test]
    fn a_stalled_runtime_download_is_a_typed_fetch_error() {
        let fetch = failed_download(b"HTTP/1.1 200 OK\r\ncontent-length: 1000\r\n\r\nstart");
        assert!(fetch.0.contains("download stalled"), "{fetch}");
    }

    /// Download from a server that sends `answer`, then keeps the connection
    /// open until the client gives up.
    fn failed_download(answer: &'static [u8]) -> NativeRuntimeFetchError {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/runtime.tar.gz", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            use std::io::{Read, Write};
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0_u8; 4096];
            let _ = stream.read(&mut request);
            stream.write_all(answer).unwrap();
            let _ = stream.read(&mut request);
        });
        let profile = host_runtime_profile();
        let artifact = NativeRuntimeArtifact {
            id: "refused-runtime".to_string(),
            release_version: Some("0.0.0".to_string()),
            skippy_abi: "0.0.0".to_string(),
            platform: skippy_native_runtime::NativeRuntimePlatform {
                os: profile.os,
                arch: profile.arch,
                target: profile.target_triple,
                min_glibc: None,
                cpu_variants: Vec::new(),
            },
            backend: skippy_native_runtime::NativeRuntimeBackend::cpu(),
            rank: 0,
            libraries: Vec::new(),
            files: Default::default(),
            tools: Default::default(),
            url: Some(url.clone()),
            sha256: Some("0".repeat(64)),
            signature: None,
        };
        let options = NativeRuntimeInstallOptions::new(
            "0.0.0",
            NativeRuntimeCatalog {
                release_tags: Default::default(),
                releases_url: "https://example.invalid/skippy/releases".to_string(),
                rolling_release: None,
            },
        );
        let archive = tempfile::tempdir().unwrap();

        let error = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(download_runtime_archive(
                &url,
                &archive.path().join(NATIVE_RUNTIME_ARCHIVE_FILE),
                &artifact,
                &options,
            ))
            .unwrap_err();
        server.join().unwrap();

        error
            .downcast_ref::<NativeRuntimeFetchError>()
            .expect("typed fetch error")
            .clone()
    }
}

#[cfg(test)]
mod source_tests;
