use crate::{CandidateRejection, InstalledNativeRuntime, detected_cpu_features};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, path::PathBuf};

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct NativeRuntimeLoadPlan {
    pub release_version: String,
    pub native_runtime_id: String,
    pub root: PathBuf,
    pub libraries: Vec<PathBuf>,
}

impl InstalledNativeRuntime {
    /// The libraries to load on this machine, in order, with those of the CPU
    /// variant it can run in place of the ones they replace.
    pub fn load_plan(&self) -> Result<NativeRuntimeLoadPlan> {
        self.load_plan_for(detected_cpu_features().as_ref())
    }

    pub(crate) fn load_plan_for(
        &self,
        cpu_features: Option<&BTreeSet<String>>,
    ) -> Result<NativeRuntimeLoadPlan> {
        let runtime = &self.manifest.runtime;
        let variant = match runtime.platform.cpu_variant(cpu_features) {
            Ok(variant) => variant,
            Err(missing) => bail!(
                "native runtime {}: {}",
                self.native_runtime_id,
                CandidateRejection::CpuFeaturesMissing { missing }
            ),
        };
        let libraries = runtime
            .libraries
            .iter()
            .map(|listed| {
                let replacement = variant.and_then(|variant| variant.libraries.get(listed));
                self.path.join(replacement.unwrap_or(listed))
            })
            .collect::<Vec<_>>();
        if libraries.is_empty() {
            bail!(
                "native runtime {} does not declare loadable libraries",
                self.native_runtime_id
            );
        }
        for library in &libraries {
            if !library.is_file() {
                bail!("native runtime library is missing: {}", library.display());
            }
        }
        Ok(NativeRuntimeLoadPlan {
            release_version: self.release_version.clone(),
            native_runtime_id: self.native_runtime_id.clone(),
            root: self.path.clone(),
            libraries,
        })
    }
}
