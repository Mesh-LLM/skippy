use super::*;
use skippy_native_runtime::{
    HostRuntimeProfile, NativeRuntimeBackend, NativeRuntimeReleaseManifest, NativeRuntimeResolution,
};

fn runtime(feature: &str) -> NativeRuntimeArtifact {
    serde_json::from_value(serde_json::json!({
        "id": "cpu", "release_version": "1.0.0", "skippy_abi": "1",
        "platform": {
            "os": "linux", "arch": "x86_64", "min_glibc": "2.17",
            "cpu_variants": [{"features": [feature]}]
        },
        "backend": NativeRuntimeBackend::cpu(),
        "libraries": ["libcpu.so"]
    }))
    .unwrap()
}

fn write_runtime(dir: &Path, feature: &str) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("libcpu.so"), feature).unwrap();
    NativeRuntimeManifest {
        runtime: runtime(feature),
    }
    .write_to_dir(dir)
    .unwrap();
}

fn avx_host() -> HostRuntimeProfile {
    HostRuntimeProfile {
        os: "linux".into(),
        arch: "x86_64".into(),
        cpu_features: Some(["avx".to_string()].into()),
        ..HostRuntimeProfile::current_without_gpu_probe()
    }
}

fn resolve(
    cache: &NativeRuntimeCache,
    bundle: &Path,
    catalog_feature: &str,
) -> NativeRuntimeResolution {
    let mut published = runtime(catalog_feature);
    published.url = Some("https://example.invalid/cpu.tar.gz".into());
    let mut catalog = NativeRuntimeReleaseManifest {
        release_version: "1.0.0".into(),
        skippy_abi: "1".into(),
        artifacts: vec![published],
    };
    let dirs = vec![bundle.to_path_buf()];
    crate::manifest::append_bundle_artifacts(
        &mut catalog.artifacts,
        &mut catalog.release_version,
        &mut catalog.skippy_abi,
        &dirs,
        true,
    )
    .unwrap();
    NativeRuntimeResolver::new("1.0.0", avx_host(), catalog, cache.clone())
        .with_bundle_dirs(dirs)
        .resolve(&RuntimeSelection::Id("cpu".into()))
        .unwrap()
}

#[test]
fn an_eligible_download_does_not_make_a_local_copy_eligible() {
    let root = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(root.path().join("cache"));
    let bundle = root.path().join("bundle");
    write_runtime(&bundle, "avx2");
    cache.install_from_dir(&bundle).unwrap();

    let resolution = resolve(&cache, &bundle, "avx");
    assert!(matches!(
        resolution.source,
        NativeRuntimeSource::Download { .. }
    ));
    assert_eq!(resolution.selected.platform, runtime("avx").platform);
}

#[test]
fn an_eligible_bundle_wins_over_an_incompatible_cache_and_catalog() {
    let root = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(root.path().join("cache"));
    let bundle = root.path().join("bundle");
    write_runtime(&bundle, "avx2");
    cache.install_from_dir(&bundle).unwrap();
    write_runtime(&bundle, "avx");

    let resolution = resolve(&cache, &bundle, "avx2");
    assert_eq!(
        resolution.source,
        NativeRuntimeSource::Bundle {
            path: bundle.clone()
        }
    );
    let outcome = in_place_bundle_outcome(&bundle, resolution).unwrap();
    assert_eq!(
        outcome.runtime.manifest.runtime.platform,
        runtime("avx").platform
    );
}

#[test]
fn an_eligible_cache_entry_survives_an_incompatible_bundle_and_catalog() {
    let root = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(root.path().join("cache"));
    let bundle = root.path().join("bundle");
    write_runtime(&bundle, "avx");
    let installed = cache.install_from_dir(&bundle).unwrap();
    write_runtime(&bundle, "avx2");

    let resolution = resolve(&cache, &bundle, "avx2");
    assert!(matches!(
        resolution.source,
        NativeRuntimeSource::Installed { .. }
    ));
    let outcome = installed_outcome(&cache, resolution, "1.0.0").unwrap();
    assert_eq!(outcome.runtime, installed);
}

#[test]
fn a_changed_cache_entry_cannot_substitute_different_cpu_requirements() {
    let root = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(root.path().join("cache"));
    let bundle = root.path().join("bundle");
    write_runtime(&bundle, "avx");
    let installed = cache.install_from_dir(&bundle).unwrap();
    write_runtime(&bundle, "avx2");
    let resolution = resolve(&cache, &bundle, "avx");
    write_runtime(&installed.path, "avx2");
    assert!(installed_outcome(&cache, resolution, "1.0.0").is_err());
}

#[test]
fn startup_prefers_the_first_compatible_copy_of_the_requested_runtime() {
    let root = tempfile::tempdir().unwrap();
    let cache = NativeRuntimeCache::new(root.path().join("cache"));
    let bundle = root.path().join("bundle");
    write_runtime(&bundle, "avx");
    let installed = cache.install_from_dir(&bundle).unwrap();
    write_runtime(&bundle, "avx2");
    let mut host = avx_host();
    let runtimes = crate::discover_local_native_runtimes_in(
        std::slice::from_ref(&bundle),
        &cache,
        "1.0.0",
        |runtime| {
            skippy_native_runtime::has_startup_compatibility_metadata(
                &runtime.manifest.runtime,
                &host,
            )
        },
    )
    .unwrap();
    let select = |host: &HostRuntimeProfile| {
        crate::startup::select_local_native_runtime(
            &runtimes,
            host,
            "1.0.0",
            Some("1"),
            &RuntimeSelection::Id("cpu".into()),
        )
    };

    assert_eq!(select(&host), Some(&installed));
    host.cpu_features = Some(["avx".to_string(), "avx2".to_string()].into());
    assert_eq!(select(&host).unwrap().path, bundle.canonicalize().unwrap());
}

#[test]
fn a_cpu_only_startup_error_requires_the_linux_glibc_floor() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("source");
    write_runtime(&source, "avx2");
    let cache = NativeRuntimeCache::new(root.path().join("cache"));
    let mut installed = cache.install_from_dir(&source).unwrap();
    let host = avx_host();
    let reason = |runtime: &InstalledNativeRuntime| {
        crate::startup::missing_cpu_features(
            std::slice::from_ref(runtime),
            &host,
            "1.0.0",
            Some("1"),
            &RuntimeSelection::Recommended,
        )
    };
    assert!(reason(&installed).unwrap().contains("AVX2"));
    installed.manifest.runtime.platform.min_glibc = None;
    assert_eq!(reason(&installed), None);
}
