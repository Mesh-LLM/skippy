//! Local native-runtime selection shared by standalone and embedded startup.

use crate::RejectedCandidate;
use anyhow::Result;
use skippy_native_runtime::{
    HostRuntimeProfile, InstalledNativeRuntime, NativeRuntimeLoadPlan, RuntimeSelection,
    evaluate_native_runtime_artifact, has_startup_compatibility_metadata,
    select_native_runtime_from_artifacts,
};

/// Select a verified local bundle/cache entry for an explicit runtime contract.
/// Input ordering retains discovery precedence. This does not download or load code.
pub fn select_local_native_runtime_plan(
    runtimes: &[InstalledNativeRuntime],
    profile: &HostRuntimeProfile,
    release: &str,
    required_abi: Option<&str>,
    selection: &RuntimeSelection,
) -> Result<Option<NativeRuntimeLoadPlan>> {
    select_local_native_runtime(runtimes, profile, release, required_abi, selection)
        .map(InstalledNativeRuntime::load_plan)
        .transpose()
}

/// Return the verified local install selected by the same policy as startup.
pub fn select_local_native_runtime<'a>(
    runtimes: &'a [InstalledNativeRuntime],
    profile: &HostRuntimeProfile,
    release: &str,
    required_abi: Option<&str>,
    selection: &RuntimeSelection,
) -> Option<&'a InstalledNativeRuntime> {
    // The resolver takes the last equal-ranked match. Prefer the first
    // discovered copy when several compatible builds share an ID.
    let artifacts = runtimes
        .iter()
        .rev()
        .filter(|runtime| has_startup_compatibility_metadata(&runtime.manifest.runtime, profile))
        .map(|runtime| runtime.manifest.runtime.clone())
        .collect::<Vec<_>>();
    let candidate = select_native_runtime_from_artifacts(
        &artifacts,
        profile,
        release,
        required_abi,
        selection,
    )?;
    runtimes
        .iter()
        .find(|runtime| runtime.manifest.runtime == candidate.artifact)
}

/// Why [`select_local_native_runtime`] found nothing, if a runtime fits apart
/// from this machine's CPU: that runtime and the features the CPU lacks.
pub fn missing_cpu_features(
    runtimes: &[InstalledNativeRuntime],
    profile: &HostRuntimeProfile,
    release: &str,
    required_abi: Option<&str>,
    selection: &RuntimeSelection,
) -> Option<String> {
    runtimes.iter().find_map(|runtime| {
        let runtime = &runtime.manifest.runtime;
        if !has_startup_compatibility_metadata(runtime, profile) {
            return None;
        }
        RejectedCandidate {
            id: runtime.id.clone(),
            reasons: evaluate_native_runtime_artifact(
                runtime,
                profile,
                release,
                required_abi,
                selection,
            )
            .rejection_reasons,
        }
        .missing_cpu_features()
    })
}
