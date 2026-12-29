//! Which build of its CPU library a runtime uses on this machine, and whether
//! it has one that this CPU can run.

use crate::NativeRuntimePlatform;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// One build of a runtime's CPU library.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CpuVariant {
    /// CPU features it is compiled for, by their names in [`detected_cpu_features`].
    pub features: BTreeSet<String>,
    /// Files to load in place of a listed library, by the listed path. Every
    /// name of a replaced library belongs here, or both builds get loaded.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub libraries: BTreeMap<String, String>,
}

impl NativeRuntimePlatform {
    /// The variant for a CPU with the `available` features, or `None` when the
    /// manifest or the host doesn't say enough to choose. A CPU that can run
    /// none of them gets the features it lacks for the closest one.
    pub fn cpu_variant(
        &self,
        available: Option<&BTreeSet<String>>,
    ) -> Result<Option<&CpuVariant>, Vec<String>> {
        let Some(available) = available else {
            return Ok(None);
        };
        let missing = |variant: &CpuVariant| -> Vec<String> {
            variant.features.difference(available).cloned().collect()
        };
        // Of equal ones the first wins, so the preferred variant among those that fit.
        let closest = self
            .cpu_variants
            .iter()
            .min_by_key(|variant| missing(variant).len());
        match closest.map(missing) {
            Some(missing) if !missing.is_empty() => Err(missing),
            _ => Ok(closest),
        }
    }
}

/// The features of this CPU that a [`CpuVariant`] can ask for, or `None` on an
/// architecture whose released runtimes ask for none. A manifest's name that
/// isn't here counts as missing: add it before a runtime is released with it.
#[cfg(target_arch = "x86_64")]
pub fn detected_cpu_features() -> Option<BTreeSet<String>> {
    use std::arch::is_x86_feature_detected as cpu_has;
    let features = [
        ("avx", cpu_has!("avx")),
        ("avx2", cpu_has!("avx2")),
        ("bmi2", cpu_has!("bmi2")),
        ("f16c", cpu_has!("f16c")),
        ("fma", cpu_has!("fma")),
        ("sse4.2", cpu_has!("sse4.2")),
    ];
    let present = features.into_iter().filter(|(_, present)| *present);
    Some(present.map(|(name, _)| name.to_string()).collect())
}

/// See the x86-64 version.
#[cfg(not(target_arch = "x86_64"))]
pub fn detected_cpu_features() -> Option<BTreeSet<String>> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CandidateRejection, HostRuntimeProfile, InstalledNativeRuntime, NativeRuntimeArtifact,
        NativeRuntimeBackend, NativeRuntimeBackendKind, NativeRuntimeCache, NativeRuntimeManifest,
        RuntimeSelection, evaluate_native_runtime_artifact, select_native_runtime_from_artifacts,
    };
    use std::path::Path;

    const NORMAL: [&str; 6] = ["avx", "avx2", "bmi2", "f16c", "fma", "sse4.2"];
    const SANDY_BRIDGE: [&str; 2] = ["avx", "sse4.2"];
    const NO_AVX: [&str; 1] = ["sse4.2"];

    fn features(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|name| name.to_string()).collect()
    }

    fn machine(cpu_features: Option<&[&str]>) -> HostRuntimeProfile {
        HostRuntimeProfile {
            os: "linux".into(),
            arch: "x86_64".into(),
            target_triple: None,
            cpu_features: cpu_features.map(features),
            available_flavors: BTreeSet::from([
                NativeRuntimeBackendKind::Cpu,
                NativeRuntimeBackendKind::Vulkan,
            ]),
            ..HostRuntimeProfile::current_without_gpu_probe()
        }
    }

    /// `platform` as a manifest has it: a file from the build, or an older one.
    fn runtime(id: &str, rank: i64, cpu_variants: serde_json::Value) -> NativeRuntimeArtifact {
        serde_json::from_value(serde_json::json!({
            "id": id, "release_version": "1.0.0", "skippy_abi": "1", "rank": rank,
            "platform": {"os": "linux", "arch": "x86_64", "cpu_variants": cpu_variants},
            "backend": NativeRuntimeBackend::cpu(),
            "libraries": ["lib/libggml-base.so", "lib/libggml-cpu.so", "lib/libggml-cpu.so.0", "lib/libllama.so"],
        }))
        .unwrap()
    }

    fn normal_only() -> serde_json::Value {
        serde_json::json!([{"features": NORMAL}])
    }

    fn with_avx_copy() -> serde_json::Value {
        serde_json::json!([
            {"features": NORMAL},
            {"features": SANDY_BRIDGE, "libraries": {
                "lib/libggml-cpu.so": "cpu-avx/libggml-cpu.so.0",
                "lib/libggml-cpu.so.0": "cpu-avx/libggml-cpu.so.0",
            }},
        ])
    }

    fn rejections(
        runtime: &NativeRuntimeArtifact,
        cpu_features: Option<&[&str]>,
    ) -> Vec<CandidateRejection> {
        let selection = RuntimeSelection::Recommended;
        let machine = machine(cpu_features);
        evaluate_native_runtime_artifact(runtime, &machine, "1.0.0", None, &selection)
            .rejection_reasons
    }

    #[test]
    fn a_runtime_this_cpu_cannot_run_is_rejected_with_the_missing_features() {
        let refused = rejections(&runtime("a", 0, normal_only()), Some(&SANDY_BRIDGE));

        assert_eq!(refused.len(), 1, "{refused:?}");
        assert_eq!(
            refused[0].to_string(),
            "CPU features missing: the runtime is compiled for AVX2, BMI2, F16C, FMA, which this machine lacks"
        );
        // With a copy for older CPUs, what the closest copy needs counts.
        let refused = rejections(&runtime("a", 0, with_avx_copy()), Some(&NO_AVX));
        assert_eq!(
            refused,
            [CandidateRejection::CpuFeaturesMissing {
                missing: vec!["avx".into()]
            }]
        );
    }

    #[test]
    fn a_runtime_is_accepted_when_a_variant_fits_or_nothing_is_known() {
        for (cpu_variants, cpu_features) in [
            (normal_only(), Some(&NORMAL[..])),
            (with_avx_copy(), Some(&SANDY_BRIDGE[..])),
            (normal_only(), None),
            (serde_json::json!([]), Some(&NO_AVX[..])),
        ] {
            let accepted = runtime("a", 0, cpu_variants);
            assert_eq!(rejections(&accepted, cpu_features), [], "{accepted:?}");
        }
    }

    #[test]
    fn the_next_runtime_that_fits_is_used_but_a_pinned_one_is_not_replaced() {
        let runtimes = [
            runtime("preferred", 1, normal_only()),
            runtime("fits", 0, with_avx_copy()),
        ];
        let select = |cpu_features: &[&str], selection| {
            let machine = machine(Some(cpu_features));
            select_native_runtime_from_artifacts(&runtimes, &machine, "1.0.0", None, &selection)
                .map(|selected| selected.artifact.id)
        };
        let pinned = || RuntimeSelection::Id("preferred".into());

        let recommended = RuntimeSelection::Recommended;
        assert_eq!(
            select(&NORMAL, recommended.clone()).as_deref(),
            Some("preferred")
        );
        assert_eq!(select(&SANDY_BRIDGE, recommended).as_deref(), Some("fits"));
        assert_eq!(select(&NORMAL, pinned()).as_deref(), Some("preferred"));
        assert_eq!(select(&SANDY_BRIDGE, pinned()), None);
    }

    fn install(root: &Path, cpu_variants: serde_json::Value) -> InstalledNativeRuntime {
        let source = root.join("source");
        for file in [
            "lib/libggml-base.so",
            "lib/libggml-cpu.so",
            "lib/libggml-cpu.so.0",
            "lib/libllama.so",
            "cpu-avx/libggml-cpu.so.0",
        ] {
            let path = source.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, file).unwrap();
        }
        let runtime = runtime("a", 0, cpu_variants);
        NativeRuntimeManifest { runtime }
            .write_to_dir(&source)
            .unwrap();
        NativeRuntimeCache::new(root.join("cache"))
            .install_from_dir(&source)
            .unwrap()
    }

    #[test]
    fn the_load_plan_swaps_every_name_of_the_library_in_place() {
        let temp = tempfile::tempdir().unwrap();
        let installed = install(temp.path(), with_avx_copy());
        let plan = |cpu_features: Option<&[&str]>| {
            let plan = installed.load_plan_for(cpu_features.map(features).as_ref());
            plan.map(|plan| {
                let relative = |path: &std::path::PathBuf| {
                    let path = path.strip_prefix(&installed.path).unwrap();
                    path.to_str().unwrap().replace('\\', "/")
                };
                plan.libraries.iter().map(relative).collect::<Vec<_>>()
            })
        };

        let listed = &installed.manifest.runtime.libraries;
        assert_eq!(&plan(Some(&NORMAL)).unwrap(), listed);
        assert_eq!(&plan(None).unwrap(), listed);
        assert_eq!(
            plan(Some(&SANDY_BRIDGE)).unwrap(),
            [
                "lib/libggml-base.so",
                "cpu-avx/libggml-cpu.so.0",
                "cpu-avx/libggml-cpu.so.0",
                "lib/libllama.so"
            ]
        );
        let refused = plan(Some(&NO_AVX)).unwrap_err().to_string();
        assert!(refused.contains("compiled for AVX, which"), "{refused}");
    }

    #[test]
    fn a_replacement_must_belong_to_the_verified_files() {
        let temp = tempfile::tempdir().unwrap();
        let installed = install(temp.path(), with_avx_copy());

        std::fs::write(installed.path.join("cpu-avx/libggml-cpu.so.0"), "changed").unwrap();
        let changed = NativeRuntimeManifest::read_from_dir(&installed.path).unwrap_err();
        assert!(
            changed.to_string().contains("checksum mismatch"),
            "{changed}"
        );

        let mut unlisted = installed.manifest.clone();
        unlisted.runtime.files.remove("cpu-avx/libggml-cpu.so.0");
        let unlisted = unlisted.verify_payload(&installed.path).unwrap_err();
        assert!(
            unlisted.to_string().contains("missing a file checksum"),
            "{unlisted}"
        );

        for libraries in [
            serde_json::json!({"lib/other.so": "cpu-avx/libggml-cpu.so.0"}),
            serde_json::json!({"lib/libggml-cpu.so": "../libggml-cpu.so.0"}),
        ] {
            let variants = serde_json::json!([{"features": SANDY_BRIDGE, "libraries": libraries}]);
            let runtime = runtime("a", 0, variants);
            assert!(NativeRuntimeManifest { runtime }.validate().is_err());
        }
    }
}
