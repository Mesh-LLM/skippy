//! Local native-library startup for standalone server entry points.

use anyhow::{Context, Result};
use skippy_native_runtime::{
    HostRuntimeProfile, InstalledNativeRuntime, NativeRuntimeLoadPlan, RuntimeSelection,
    SkippedNativeRuntime, has_startup_compatibility_metadata,
};
use skippy_runtime_install::{
    NativeRuntimeCache, current_skippy_abi_version, discover_local_native_runtimes_in,
    host_runtime_profile, scan_local_native_runtimes_in, startup,
};

/// Fail closed when a path that requires an executing native runtime is entered
/// without one loaded.
///
/// Local model, metadata, split-stage, and native stage-planning loads must not
/// reach the FFI boundary when no native runtime is available. Statically
/// linked builds always report a loaded runtime here, so the guard is inert for
/// them.
pub(crate) fn ensure_native_runtime_available() -> Result<()> {
    if !skippy_runtime::native_runtime_loaded() {
        anyhow::bail!(
            "Local model and split-stage loading require a Skippy native runtime; supply --runtime-bundle or run `skippy runtime install` with a downloaded bundle"
        );
    }
    Ok(())
}

/// Explicit native runtime selection supplied by the embedding application.
#[derive(Clone, Debug, Default)]
pub struct NativeRuntimeOptions {
    pub bundle_dirs: Vec<std::path::PathBuf>,
    pub cache_dir: Option<std::path::PathBuf>,
    pub release: Option<String>,
    pub selection: Option<String>,
}

/// Resolve without entering native code, using the native runtime selection contract.
pub fn local_native_runtime_plan(args: &NativeRuntimeOptions) -> Result<NativeRuntimeLoadPlan> {
    local_native_runtime_plan_on(args, &host_runtime_profile())
}

/// [`local_native_runtime_plan`] on a host that is already probed. A probe runs
/// the vendors' tools, so a command that needs the profile twice keeps it.
pub fn local_native_runtime_plan_on(
    args: &NativeRuntimeOptions,
    profile: &HostRuntimeProfile,
) -> Result<NativeRuntimeLoadPlan> {
    install_for(args, profile)?.load_plan()
}

/// The local runtime these options select, or why none fits, and the cache
/// entries that could not be used. Those can be the reason for the choice, so
/// they matter when a runtime was found too.
pub struct LocalNativeRuntime {
    pub selected: Result<InstalledNativeRuntime>,
    pub skipped: Vec<SkippedNativeRuntime>,
}

/// Resolve a verified local runtime without loading it or downloading artifacts.
pub fn local_native_runtime_install(args: &NativeRuntimeOptions) -> Result<InstalledNativeRuntime> {
    install_for(args, &host_runtime_profile())
}

fn install_for(
    args: &NativeRuntimeOptions,
    profile: &HostRuntimeProfile,
) -> Result<InstalledNativeRuntime> {
    local_native_runtime_on(args, profile)?.selected
}

/// [`local_native_runtime_install`] on a host that is already probed, with the
/// cache entries that were left out.
pub fn local_native_runtime_on(
    args: &NativeRuntimeOptions,
    profile: &HostRuntimeProfile,
) -> Result<LocalNativeRuntime> {
    let release = args
        .release
        .as_deref()
        .unwrap_or(skippy_native_runtime::runtime_release_version());
    let abi = current_skippy_abi_version();
    let cache = NativeRuntimeCache::new(
        args.cache_dir
            .as_ref()
            .context("native runtime cache directory must be supplied by the caller")?,
    );
    let selection = RuntimeSelection::parse(args.selection.as_deref())?;
    let local = scan_local_native_runtimes_in(&args.bundle_dirs, &cache, release, |runtime| {
        has_startup_compatibility_metadata(&runtime.manifest.runtime, profile)
    })?;
    Ok(LocalNativeRuntime {
        selected: select_for(&local.runtimes, profile, release, &abi, &selection),
        skipped: local.skipped,
    })
}

fn select_for(
    runtimes: &[InstalledNativeRuntime],
    profile: &HostRuntimeProfile,
    release: &str,
    abi: &str,
    selection: &RuntimeSelection,
) -> Result<InstalledNativeRuntime> {
    if let Some(runtime) =
        startup::select_local_native_runtime(runtimes, profile, release, Some(abi), selection)
    {
        return Ok(runtime.clone());
    }
    if let Some(reason) =
        startup::missing_cpu_features(runtimes, profile, release, Some(abi), selection)
    {
        anyhow::bail!("no compatible local Skippy runtime: {reason}");
    }
    anyhow::bail!(
        "no compatible local Skippy runtime for release {release}, ABI {abi}; supply --runtime-bundle or --runtime-cache containing a verified runtime"
    )
}

/// Why the runtime these options select leaves a detected GPU unused, when it
/// does. A runtime already in the cache satisfies startup, so a CPU runtime
/// installed earlier would otherwise keep a GPU idle without a word. Any
/// failure only means no warning.
pub fn unused_gpu_warning(
    args: &NativeRuntimeOptions,
    profile: &HostRuntimeProfile,
) -> Option<String> {
    let selection = RuntimeSelection::parse(args.selection.as_deref()).ok()?;
    // An explicit choice never gets a warning.
    if selection != RuntimeSelection::Recommended {
        return None;
    }
    let selected = install_for(args, profile).ok()?;
    let release = args
        .release
        .as_deref()
        .unwrap_or(skippy_native_runtime::runtime_release_version());
    let cache = NativeRuntimeCache::new(args.cache_dir.as_ref()?);
    let artifacts =
        discover_local_native_runtimes_in(&args.bundle_dirs, &cache, release, |runtime| {
            runtime.release_version == release
        })
        .ok()?
        .into_iter()
        .map(|runtime| runtime.manifest.runtime)
        .collect::<Vec<_>>();
    skippy_native_runtime::describe_unused_gpus(
        &artifacts,
        profile,
        release,
        Some(&current_skippy_abi_version()),
        &selection,
        &selected.manifest.runtime,
    )
    .map(|reason| {
        format!(
            "{reason}; using the {} runtime instead. `skippy runtime list --available` shows which runtimes fit this machine; if a better one does, `skippy runtime install` installs it.",
            selected.manifest.runtime.backend.kind
        )
    })
}

/// Load the selected native libraries before any stage or tokenizer native call.
/// Runtime acquisition is explicit; this entry point never downloads automatically.
#[cfg(feature = "dynamic-native-runtime")]
pub fn load_local_native_runtime(args: &NativeRuntimeOptions) -> Result<()> {
    if skippy_runtime::native_runtime_loaded() {
        return Ok(());
    }
    load_local_native_runtime_on(args, &host_runtime_profile())
}

/// [`load_local_native_runtime`] on a host that is already probed.
#[cfg(feature = "dynamic-native-runtime")]
pub fn load_local_native_runtime_on(
    args: &NativeRuntimeOptions,
    profile: &HostRuntimeProfile,
) -> Result<()> {
    if skippy_runtime::native_runtime_loaded() {
        return Ok(());
    }
    let plan = local_native_runtime_plan_on(args, profile)?;
    // The normal reader verified the selected bundle's ABI metadata and payload hashes.
    // The dynamic loader additionally checks the ABI exported by the actual library.
    unsafe { skippy_runtime::load_native_runtime_libraries(&plan.libraries) }.with_context(|| {
        format!(
            "load Skippy runtime {} from {}",
            plan.native_runtime_id,
            plan.root.display()
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_error_names_the_cpu_features_the_only_local_runtime_needs() {
        let temp = tempfile::tempdir().unwrap();
        let bundle = temp.path().join("runtime");
        std::fs::create_dir_all(bundle.join("lib")).unwrap();
        std::fs::write(bundle.join("lib/runtime.bin"), b"never opened").unwrap();
        let mut profile = host_runtime_profile();
        let manifest: skippy_native_runtime::NativeRuntimeManifest =
            serde_json::from_value(serde_json::json!({"schema_version": 2, "runtime": {
                "id": "test-cpu", "release_version": "999.999.999-test",
                "skippy_abi": current_skippy_abi_version(),
                "platform": {
                    "os": profile.os, "arch": profile.arch, "min_glibc": profile.glibc_version,
                    "cpu_variants": [{"features": ["avx", "avx2"]}],
                },
                "backend": {"kind": "cpu"}, "libraries": ["lib/runtime.bin"],
            }}))
            .unwrap();
        manifest.write_to_dir(&bundle).unwrap();
        let args = NativeRuntimeOptions {
            bundle_dirs: vec![bundle],
            cache_dir: Some(temp.path().join("empty-cache")),
            release: Some("999.999.999-test".into()),
            selection: None,
        };

        profile.cpu_features = Some(["avx".to_string()].into());
        let error = install_for(&args, &profile).unwrap_err().to_string();
        assert!(error.contains("test-cpu"), "{error}");
        assert!(error.contains("compiled for AVX2, which"), "{error}");

        profile.cpu_features = Some(["avx".to_string(), "avx2".to_string()].into());
        install_for(&args, &profile).unwrap();
    }
}
