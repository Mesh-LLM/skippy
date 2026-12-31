use anyhow::{Context, Result, bail};
use skippy_native_runtime::{
    InstalledNativeRuntime, NATIVE_RUNTIME_MANIFEST_FILE, NativeRuntimeCache,
    NativeRuntimeManifest, SkippedNativeRuntime,
};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

pub const NATIVE_RUNTIME_BUNDLE_DIR_ENV: &str = "SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR";

/// The usable bundles, and the damaged ones that were left out.
#[derive(Debug, Default)]
pub struct DiscoveredBundles {
    pub dirs: Vec<PathBuf>,
    pub skipped: Vec<SkippedNativeRuntime>,
}

/// The runtimes found on this machine, and the cache entries that cannot be used.
#[derive(Debug, Default)]
pub struct LocalNativeRuntimes {
    pub runtimes: Vec<InstalledNativeRuntime>,
    pub skipped: Vec<SkippedNativeRuntime>,
}

/// Discovers bundles using the requested release for versioned installation paths.
pub fn discover_native_runtime_bundle_dirs(
    explicit_dirs: &[PathBuf],
    release: &str,
) -> Result<Vec<PathBuf>> {
    Ok(discover_native_runtime_bundles(explicit_dirs, release)?.dirs)
}

/// Like [`discover_native_runtime_bundle_dirs`], and names what it left out. A
/// damaged bundle that was asked for, by option or by variable, is an error.
pub fn discover_native_runtime_bundles(
    explicit_dirs: &[PathBuf],
    release: &str,
) -> Result<DiscoveredBundles> {
    let environment_dirs = environment_bundle_dirs(env::var_os(NATIVE_RUNTIME_BUNDLE_DIR_ENV));
    discover_bundles_with_policy(
        explicit_dirs,
        &environment_dirs,
        env::current_exe().ok().as_deref(),
        release,
        InvalidManifestPolicy::Reject,
    )
}

/// The directories in the bundle variable's value. Empty entries are dropped:
/// an empty value (a systemd `Environment=VAR=` that clears it, say) means no
/// directory, not the working directory.
fn environment_bundle_dirs(value: Option<std::ffi::OsString>) -> Vec<PathBuf> {
    value
        .map(|value| {
            env::split_paths(&value)
                .filter(|dir| !dir.as_os_str().is_empty())
                .collect()
        })
        .unwrap_or_default()
}

/// Discover only the supplied roots; no environment or executable policy.
pub(crate) fn discover_explicit_bundle_dirs(
    explicit_dirs: &[PathBuf],
    release: &str,
) -> Result<Vec<PathBuf>> {
    discover_native_runtime_bundle_dirs_from(explicit_dirs, &[], None, release)
}

pub fn discover_local_native_runtimes(
    explicit_dirs: &[PathBuf],
    cache: &NativeRuntimeCache,
    release: &str,
) -> Result<Vec<InstalledNativeRuntime>> {
    discover_local_native_runtimes_with_filter(explicit_dirs, cache, release, |_| true)
}

/// Discovers local runtime bundles and cache entries, applying `include`
/// before identity deduplication so an ineligible higher-precedence source
/// cannot hide an eligible fallback with the same runtime identity.
pub fn discover_local_native_runtimes_with_filter(
    explicit_dirs: &[PathBuf],
    cache: &NativeRuntimeCache,
    release: &str,
    include: impl Fn(&InstalledNativeRuntime) -> bool,
) -> Result<Vec<InstalledNativeRuntime>> {
    let bundle_dirs = discover_native_runtime_bundle_dirs_lenient(explicit_dirs, release)?;
    Ok(collect_local_native_runtimes(bundle_dirs, cache, include)?.runtimes)
}

/// Discover only caller-supplied roots and cache entries, without product environment
/// variables or executable-adjacent discovery. Roots can contain one bundle or a bundle set.
pub fn discover_local_native_runtimes_in(
    explicit_dirs: &[PathBuf],
    cache: &NativeRuntimeCache,
    release: &str,
    include: impl Fn(&InstalledNativeRuntime) -> bool,
) -> Result<Vec<InstalledNativeRuntime>> {
    Ok(scan_local_native_runtimes_in(explicit_dirs, cache, release, include)?.runtimes)
}

/// Like [`discover_local_native_runtimes_in`], and names the cache entries that
/// it left out.
pub fn scan_local_native_runtimes_in(
    explicit_dirs: &[PathBuf],
    cache: &NativeRuntimeCache,
    release: &str,
    include: impl Fn(&InstalledNativeRuntime) -> bool,
) -> Result<LocalNativeRuntimes> {
    let bundles = discover_bundles_with_policy(
        explicit_dirs,
        &[],
        None,
        release,
        InvalidManifestPolicy::WarnAndSkip,
    )?;
    collect_local_native_runtimes(bundles.dirs, cache, include)
}

fn collect_local_native_runtimes(
    bundle_dirs: Vec<PathBuf>,
    cache: &NativeRuntimeCache,
    include: impl Fn(&InstalledNativeRuntime) -> bool,
) -> Result<LocalNativeRuntimes> {
    let mut runtimes: Vec<InstalledNativeRuntime> = Vec::new();
    // A bundle and a cache entry can share an ID but require different CPUs.
    // Only collapse copies that startup can use interchangeably.
    let mut add = |runtime: InstalledNativeRuntime| {
        if include(&runtime)
            && !runtimes.iter().any(|other| {
                other
                    .manifest
                    .runtime
                    .same_runtime_contract(&runtime.manifest.runtime)
            })
        {
            runtimes.push(runtime);
        }
    };
    for path in bundle_dirs {
        if let Some(runtime) = read_installed_runtime_lenient(&path) {
            add(runtime);
        }
    }
    let cached = cache.installed_lenient()?;
    for entry in &cached.skipped {
        warn_skipped(&entry.path, &entry.reason);
    }
    cached.runtimes.into_iter().for_each(add);
    Ok(LocalNativeRuntimes {
        runtimes,
        skipped: cached.skipped,
    })
}

fn discover_native_runtime_bundle_dirs_lenient(
    explicit_dirs: &[PathBuf],
    release: &str,
) -> Result<Vec<PathBuf>> {
    let environment_dirs = environment_bundle_dirs(env::var_os(NATIVE_RUNTIME_BUNDLE_DIR_ENV));
    discover_bundles_with_policy(
        explicit_dirs,
        &environment_dirs,
        env::current_exe().ok().as_deref(),
        release,
        InvalidManifestPolicy::WarnAndSkip,
    )
    .map(|bundles| bundles.dirs)
}

fn warn_skipped(path: &Path, reason: &str) {
    tracing::warn!(
        "warning: skipping malformed native runtime {}: {reason}",
        path.display()
    );
}

fn read_installed_runtime_lenient(path: &Path) -> Option<InstalledNativeRuntime> {
    let manifest = match NativeRuntimeManifest::read_from_dir(path) {
        Ok(manifest) => manifest,
        Err(error) => {
            warn_skipped(path, &format!("{error:#}"));
            return None;
        }
    };
    let release_version = manifest
        .runtime
        .release_version
        .clone()
        .unwrap_or_else(|| "unknown".to_string());
    Some(InstalledNativeRuntime {
        release_version,
        native_runtime_id: manifest.runtime.id.clone(),
        flavor: manifest.runtime.backend.kind.to_string(),
        path: path.to_path_buf(),
        manifest,
    })
}

fn discover_native_runtime_bundle_dirs_from(
    explicit_dirs: &[PathBuf],
    environment_dirs: &[PathBuf],
    executable_path: Option<&Path>,
    release: &str,
) -> Result<Vec<PathBuf>> {
    discover_bundles_with_policy(
        explicit_dirs,
        environment_dirs,
        executable_path,
        release,
        InvalidManifestPolicy::Reject,
    )
    .map(|bundles| bundles.dirs)
}

#[derive(Clone, Copy)]
enum InvalidManifestPolicy {
    Reject,
    WarnAndSkip,
}

fn discover_bundles_with_policy(
    explicit_dirs: &[PathBuf],
    environment_dirs: &[PathBuf],
    executable_path: Option<&Path>,
    release: &str,
    invalid_manifest_policy: InvalidManifestPolicy,
) -> Result<DiscoveredBundles> {
    let mut discovered = DiscoveredBundles::default();
    for path in explicit_dirs.iter().chain(environment_dirs) {
        append_candidate(path, true, invalid_manifest_policy, &mut discovered)?;
    }
    if let Some(executable_path) = executable_path {
        for path in executable_candidates(executable_path, release) {
            // Nobody asked for these: a damaged one must not block the commands
            // that diagnose or replace it.
            let policy = InvalidManifestPolicy::WarnAndSkip;
            append_candidate(&path, false, policy, &mut discovered)?;
        }
    }
    Ok(discovered)
}

fn executable_candidates(executable_path: &Path, release: &str) -> Vec<PathBuf> {
    let executable_path = executable_path
        .canonicalize()
        .unwrap_or_else(|_| executable_path.to_path_buf());
    let Some(executable_dir) = executable_path.parent() else {
        return Vec::new();
    };
    let mut candidates = vec![executable_dir.join("native-runtimes")];
    if let Some(prefix) = executable_dir.parent() {
        candidates.push(
            prefix
                .join("lib")
                .join("skippy")
                .join(release)
                .join("native-runtimes"),
        );
        candidates.push(prefix.join("lib").join("skippy").join("native-runtimes"));
        candidates.push(prefix.join("libexec").join("native-runtimes"));
    }
    candidates
}

fn append_candidate(
    candidate: &Path,
    required: bool,
    invalid_manifest_policy: InvalidManifestPolicy,
    discovered: &mut DiscoveredBundles,
) -> Result<()> {
    if !candidate.exists() {
        if required {
            bail!(
                "native runtime bundle directory does not exist: {}",
                candidate.display()
            );
        }
        return Ok(());
    }
    let candidate = candidate
        .canonicalize()
        .with_context(|| format!("canonicalize native runtime path {}", candidate.display()))?;
    if candidate.join(NATIVE_RUNTIME_MANIFEST_FILE).is_file() {
        append_runtime_dir(&candidate, invalid_manifest_policy, discovered)?;
        return Ok(());
    }
    let root = if candidate.join("native-runtimes").is_dir() {
        candidate.join("native-runtimes")
    } else {
        candidate.clone()
    };
    let mut runtime_dirs = fs::read_dir(&root)
        .with_context(|| format!("read native runtime bundle root {}", root.display()))?
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| {
            entry
                .file_type()
                .ok()
                .filter(|file_type| file_type.is_dir())
                .map(|_| entry.path())
        })
        // Beside the program, a directory with only a `lib` is a runtime that
        // lost its manifest: it is reported, not ignored.
        .filter(|path| {
            path.join(NATIVE_RUNTIME_MANIFEST_FILE).is_file()
                || (!required && path.join("lib").is_dir())
        })
        .collect::<Vec<_>>();
    runtime_dirs.sort();
    if runtime_dirs.is_empty() && required {
        bail!(
            "native runtime bundle path contains no runtime manifests: {}",
            candidate.display()
        );
    }
    for runtime_dir in runtime_dirs {
        append_runtime_dir(&runtime_dir, invalid_manifest_policy, discovered)?;
    }
    Ok(())
}

fn append_runtime_dir(
    runtime_dir: &Path,
    invalid_manifest_policy: InvalidManifestPolicy,
    discovered: &mut DiscoveredBundles,
) -> Result<()> {
    let runtime_dir = runtime_dir
        .canonicalize()
        .with_context(|| format!("canonicalize native runtime {}", runtime_dir.display()))?;
    if let Err(error) = NativeRuntimeManifest::read_from_dir(&runtime_dir) {
        match invalid_manifest_policy {
            InvalidManifestPolicy::Reject => {
                return Err(error)
                    .with_context(|| format!("validate native runtime {}", runtime_dir.display()));
            }
            InvalidManifestPolicy::WarnAndSkip => {
                tracing::warn!(
                    "warning: skipping malformed native runtime {}: {error:#}",
                    runtime_dir.display()
                );
                discovered.skipped.push(SkippedNativeRuntime {
                    path: runtime_dir,
                    reason: format!("{error:#}"),
                });
                return Ok(());
            }
        }
    }
    if !discovered.dirs.contains(&runtime_dir) {
        discovered.dirs.push(runtime_dir);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy_native_runtime::{
        NativeRuntimeArtifact, NativeRuntimeBackend, NativeRuntimePlatform,
    };

    fn write_runtime(path: &Path, id: &str) {
        fs::create_dir_all(path.join("lib")).unwrap();
        fs::write(path.join("lib/libllama.so"), b"runtime").unwrap();
        NativeRuntimeManifest {
            runtime: NativeRuntimeArtifact {
                id: id.to_string(),
                release_version: Some("0.75.0".to_string()),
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
                libraries: vec!["lib/libllama.so".to_string()],
                files: Default::default(),
                tools: Default::default(),
                url: None,
                sha256: None,
                signature: None,
            },
        }
        .write_to_dir(path)
        .unwrap();
    }

    #[test]
    fn explicit_product_bundle_expands_runtime_children() {
        let temp = tempfile::tempdir().unwrap();
        let product = temp.path().join("mesh-bundle");
        let runtime = product.join("native-runtimes/runtime-a");
        write_runtime(&runtime, "runtime-a");

        let discovered =
            discover_native_runtime_bundle_dirs_from(&[product], &[], None, "0.75.0").unwrap();

        assert_eq!(discovered, vec![runtime.canonicalize().unwrap()]);
    }

    #[test]
    fn explicit_and_environment_dirs_precede_installed_candidates() {
        let temp = tempfile::tempdir().unwrap();
        let explicit = temp.path().join("explicit");
        let environment = temp.path().join("environment");
        let prefix = temp.path().join("prefix");
        let executable = prefix.join("bin/skippy");
        let adjacent = prefix.join("bin/native-runtimes/adjacent");
        let versioned_package = prefix.join("lib/skippy/0.75.0/native-runtimes/versioned-package");
        let other_release_package = prefix.join("lib/skippy/0.76.1/native-runtimes/wrong-release");
        write_runtime(&other_release_package, "wrong-release");
        let package = prefix.join("lib/skippy/native-runtimes/package");
        let homebrew = prefix.join("libexec/native-runtimes/homebrew");
        fs::create_dir_all(executable.parent().unwrap()).unwrap();
        fs::write(&executable, b"host").unwrap();
        for (path, id) in [
            (&explicit, "explicit"),
            (&environment, "environment"),
            (&adjacent, "adjacent"),
            (&versioned_package, "versioned-package"),
            (&package, "package"),
            (&homebrew, "homebrew"),
        ] {
            write_runtime(path, id);
        }

        let discovered = discover_native_runtime_bundle_dirs_from(
            std::slice::from_ref(&explicit),
            std::slice::from_ref(&environment),
            Some(&executable),
            "0.75.0",
        )
        .unwrap();

        assert_eq!(
            discovered,
            vec![
                explicit.canonicalize().unwrap(),
                environment.canonicalize().unwrap(),
                adjacent.canonicalize().unwrap(),
                versioned_package.canonicalize().unwrap(),
                package.canonicalize().unwrap(),
                homebrew.canonicalize().unwrap(),
            ]
        );
    }

    #[test]
    fn a_damaged_bundle_is_skipped_unless_it_was_asked_for() {
        let temp = tempfile::tempdir().unwrap();
        let executable = temp.path().join("bin/skippy");
        let bundles = temp.path().join("bin/native-runtimes");
        let (damaged, intact) = (bundles.join("damaged"), bundles.join("intact"));
        write_runtime(&damaged, "damaged");
        write_runtime(&intact, "intact");
        fs::write(&executable, b"host").unwrap();
        fs::remove_file(damaged.join("lib/libllama.so")).unwrap();

        let discovered = discover_bundles_with_policy(
            &[],
            &[],
            Some(&executable),
            "0.75.0",
            InvalidManifestPolicy::Reject,
        )
        .unwrap();
        assert_eq!(discovered.dirs, vec![intact.canonicalize().unwrap()]);
        // The caller can say which one it left out, and why.
        assert_eq!(discovered.skipped.len(), 1);
        assert_eq!(discovered.skipped[0].path, damaged.canonicalize().unwrap());
        assert!(!discovered.skipped[0].reason.is_empty());

        for (explicit, environment) in [(vec![damaged.clone()], vec![]), (vec![], vec![damaged])] {
            let error = discover_native_runtime_bundle_dirs_from(
                &explicit,
                &environment,
                Some(&executable),
                "0.75.0",
            )
            .unwrap_err();
            assert!(
                error.to_string().contains("validate native runtime"),
                "{error:?}"
            );
        }
    }

    #[test]
    fn a_bundle_beside_the_program_that_lost_its_manifest_is_named() {
        let temp = tempfile::tempdir().unwrap();
        let executable = temp.path().join("bin/skippy");
        let bundles = temp.path().join("bin/native-runtimes");
        let damaged = bundles.join("damaged");
        write_runtime(&damaged, "damaged");
        fs::write(&executable, b"host").unwrap();
        fs::remove_file(damaged.join(NATIVE_RUNTIME_MANIFEST_FILE)).unwrap();
        fs::create_dir_all(bundles.join("notes")).unwrap();

        let discovered = discover_bundles_with_policy(
            &[],
            &[],
            Some(&executable),
            "0.75.0",
            InvalidManifestPolicy::Reject,
        )
        .unwrap();
        assert!(discovered.dirs.is_empty());
        let skipped = discovered.skipped.iter().map(|entry| &entry.path);
        assert!(skipped.eq([&damaged.canonicalize().unwrap()]));
    }

    #[test]
    fn missing_explicit_bundle_is_rejected() {
        let temp = tempfile::tempdir().unwrap();
        let missing = temp.path().join("missing");

        let error =
            discover_native_runtime_bundle_dirs_from(&[missing], &[], None, "0.75.0").unwrap_err();

        assert!(error.to_string().contains("does not exist"), "{error:?}");
    }

    #[test]
    fn duplicate_runtime_paths_are_returned_once() {
        let temp = tempfile::tempdir().unwrap();
        let runtime = temp.path().join("runtime");
        write_runtime(&runtime, "runtime");

        let discovered = discover_native_runtime_bundle_dirs_from(
            std::slice::from_ref(&runtime),
            std::slice::from_ref(&runtime),
            None,
            "0.75.0",
        )
        .unwrap();

        assert_eq!(discovered, vec![runtime.canonicalize().unwrap()]);
    }

    #[test]
    fn local_runtime_listing_prefers_bundle_and_includes_distinct_cache_entries() {
        crate::rerun_without_bundle_env!(
            local_runtime_listing_prefers_bundle_and_includes_distinct_cache_entries
        );
        let temp = tempfile::tempdir().unwrap();
        let bundle = temp.path().join("bundle");
        let cached_source = temp.path().join("cached-source");
        write_runtime(&bundle, "runtime-a");
        write_runtime(&cached_source, "runtime-b");
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        cache.install_from_dir(&bundle).unwrap();
        let cached = cache.install_from_dir(&cached_source).unwrap();

        let discovered =
            discover_local_native_runtimes(std::slice::from_ref(&bundle), &cache, "0.75.0")
                .unwrap();

        assert_eq!(discovered.len(), 2);
        assert_eq!(discovered[0].native_runtime_id, "runtime-a");
        assert_eq!(discovered[0].path, bundle.canonicalize().unwrap());
        assert_eq!(discovered[1], cached);
    }

    #[test]
    fn local_runtime_listing_skips_malformed_bundle_and_cache_candidates() {
        crate::rerun_without_bundle_env!(
            local_runtime_listing_skips_malformed_bundle_and_cache_candidates
        );
        let temp = tempfile::tempdir().unwrap();
        let product = temp.path().join("mesh-bundle");
        let malformed_bundle = product.join("native-runtimes/malformed-bundle");
        let valid_bundle = product.join("native-runtimes/valid-bundle");
        fs::create_dir_all(&malformed_bundle).unwrap();
        fs::write(
            malformed_bundle.join(NATIVE_RUNTIME_MANIFEST_FILE),
            b"not json",
        )
        .unwrap();
        write_runtime(&valid_bundle, "valid-bundle");
        let cache = NativeRuntimeCache::new(temp.path().join("cache"));
        let malformed_cache = cache.root().join("0.75.0/malformed-cache");
        let valid_cache_source = temp.path().join("valid-cache-source");
        fs::create_dir_all(&malformed_cache).unwrap();
        fs::write(
            malformed_cache.join(NATIVE_RUNTIME_MANIFEST_FILE),
            b"not json",
        )
        .unwrap();
        write_runtime(&valid_cache_source, "valid-cache");
        let valid_cache = cache.install_from_dir(&valid_cache_source).unwrap();

        let discovered =
            discover_local_native_runtimes(std::slice::from_ref(&product), &cache, "0.75.0")
                .expect("valid inventory should remain available");

        assert_eq!(discovered.len(), 2);
        assert_eq!(discovered[0].native_runtime_id, "valid-bundle");
        assert_eq!(discovered[0].path, valid_bundle.canonicalize().unwrap());
        assert_eq!(discovered[1], valid_cache);
    }

    #[test]
    fn an_empty_bundle_variable_names_no_directory() {
        assert!(environment_bundle_dirs(None).is_empty());
        assert!(environment_bundle_dirs(Some("".into())).is_empty());
        let a = PathBuf::from("/opt/a");
        let b = PathBuf::from("/opt/b");
        let with_gap = env::join_paths([a.clone(), PathBuf::new(), b.clone()]).unwrap();
        assert_eq!(environment_bundle_dirs(Some(with_gap)), [a, b]);
    }
}
