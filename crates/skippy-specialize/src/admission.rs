//! Whether a CUDA device meets an engine's requirements. Nothing here probes hardware, so
//! every rule is testable offline.

use serde::Deserialize;
use skippy_native_runtime::HostGpuProfile;

const DRIVER_API_VERSIONS: std::ops::RangeInclusive<u32> = 1000..=99_999;

/// Opt-in package metadata for a driver-only CUDA engine: no toolkit libraries,
/// only the driver API, a compute architecture and a device-memory floor.
#[derive(Clone, Debug, Eq, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CudaRequirements {
    /// Supported architectures in `sm_<digits>` form, for example `sm_120`.
    pub gpu_arches: Vec<String>,
    /// Minimum `cuDriverGetVersion` value, for example 13040.
    pub min_driver_api_version: u32,
    /// Required total and currently free bytes on the selected device.
    pub min_device_memory_bytes: u64,
}

impl CudaRequirements {
    fn is_valid(&self) -> bool {
        !self.gpu_arches.is_empty()
            && self
                .gpu_arches
                .iter()
                .all(|arch| arch.strip_prefix("sm_").is_some_and(is_digits))
            && DRIVER_API_VERSIONS.contains(&self.min_driver_api_version)
            && self.min_device_memory_bytes > 0
    }
}

/// Evidence for one selected device. Architecture comes from Skippy's host
/// profile; Skippy leaves `vram_bytes` unset for NVIDIA, so driver version and
/// memory come from the CUDA context that will execute the package.
#[derive(Clone, Copy, Debug)]
pub struct SelectedCudaDevice<'a> {
    pub gpu: &'a HostGpuProfile,
    /// `cuDriverGetVersion` from the selected context.
    pub driver_api_version: u32,
    /// `cuMemGetInfo` total bytes from the selected context.
    pub total_memory_bytes: u64,
    /// `cuMemGetInfo` free bytes: a snapshot, not a reservation.
    pub free_memory_bytes: u64,
}

impl SelectedCudaDevice<'_> {
    /// Digits of the selected architecture; Skippy discovery reports `120`,
    /// overrides may say `sm_120`.
    fn arch_digits(&self) -> Option<&str> {
        let arch = self.gpu.cuda_sm.as_deref()?;
        let digits = arch.strip_prefix("sm_").unwrap_or(arch);
        is_digits(digits).then_some(digits)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CudaRejection {
    InvalidRequirements,
    SelectedDeviceMissing,
    InvalidDeviceEvidence,
    DriverApiTooOld {
        required: u32,
        available: u32,
    },
    ArchitectureUnsupported {
        supported: Vec<String>,
        selected: String,
    },
    InsufficientTotalMemory {
        required: u64,
        available: u64,
    },
    InsufficientFreeMemory {
        required: u64,
        available: u64,
    },
}

/// Every reason the selected device cannot run the package; empty means admitted.
/// Fails closed: invalid requirements or absent device evidence never admit.
pub fn admit_cuda_device(
    requirements: &CudaRequirements,
    selected: Option<&SelectedCudaDevice<'_>>,
) -> Vec<CudaRejection> {
    if !requirements.is_valid() {
        return vec![CudaRejection::InvalidRequirements];
    }
    let Some(selected) = selected else {
        return vec![CudaRejection::SelectedDeviceMissing];
    };
    let Some(arch) = selected.arch_digits() else {
        return vec![CudaRejection::InvalidDeviceEvidence];
    };
    if !DRIVER_API_VERSIONS.contains(&selected.driver_api_version)
        || selected.total_memory_bytes == 0
        || selected.free_memory_bytes > selected.total_memory_bytes
    {
        return vec![CudaRejection::InvalidDeviceEvidence];
    }

    let required_memory = requirements.min_device_memory_bytes;
    let mut rejections = Vec::new();
    if selected.driver_api_version < requirements.min_driver_api_version {
        rejections.push(CudaRejection::DriverApiTooOld {
            required: requirements.min_driver_api_version,
            available: selected.driver_api_version,
        });
    }
    if !requirements
        .gpu_arches
        .iter()
        .any(|supported| supported.strip_prefix("sm_") == Some(arch))
    {
        rejections.push(CudaRejection::ArchitectureUnsupported {
            supported: requirements.gpu_arches.clone(),
            selected: format!("sm_{arch}"),
        });
    }
    if selected.total_memory_bytes < required_memory {
        rejections.push(CudaRejection::InsufficientTotalMemory {
            required: required_memory,
            available: selected.total_memory_bytes,
        });
    }
    if selected.free_memory_bytes < required_memory {
        rejections.push(CudaRejection::InsufficientFreeMemory {
            required: required_memory,
            available: selected.free_memory_bytes,
        });
    }
    rejections
}

fn is_digits(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit())
}

#[cfg(test)]
mod tests;
