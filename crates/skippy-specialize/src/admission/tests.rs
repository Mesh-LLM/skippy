use super::*;

const GIB: u64 = 1 << 30;

fn requirements() -> CudaRequirements {
    serde_json::from_str(
        r#"{"gpu_arches":["sm_120"],"min_driver_api_version":13040,"min_device_memory_bytes":30064771072}"#,
    )
    .unwrap()
}

fn gpu(cuda_sm: &str) -> HostGpuProfile {
    HostGpuProfile {
        display_name: "NVIDIA GeForce RTX 5090".to_string(),
        cuda_sm: Some(cuda_sm.to_string()),
        ..HostGpuProfile::default()
    }
}

fn device(gpu: &HostGpuProfile, total: u64, free: u64) -> SelectedCudaDevice<'_> {
    SelectedCudaDevice {
        gpu,
        driver_api_version: 13040,
        total_memory_bytes: total,
        free_memory_bytes: free,
    }
}

#[test]
fn sm120_device_with_enough_memory_is_admitted() {
    for arch in ["120", "sm_120"] {
        let gpu = gpu(arch);
        let selected = device(&gpu, 32 * GIB, 30 * GIB);
        assert!(admit_cuda_device(&requirements(), Some(&selected)).is_empty());
    }
}

#[test]
fn missing_device_fails_closed() {
    assert_eq!(
        admit_cuda_device(&requirements(), None),
        [CudaRejection::SelectedDeviceMissing]
    );
}

#[test]
fn wrong_architecture_is_rejected() {
    let gpu = gpu("86");
    let selected = device(&gpu, 32 * GIB, 30 * GIB);
    assert_eq!(
        admit_cuda_device(&requirements(), Some(&selected)),
        [CudaRejection::ArchitectureUnsupported {
            supported: vec!["sm_120".to_string()],
            selected: "sm_86".to_string(),
        }]
    );
}

#[test]
fn low_memory_is_rejected() {
    let gpu = gpu("120");
    let required = requirements().min_device_memory_bytes;
    assert_eq!(
        admit_cuda_device(&requirements(), Some(&device(&gpu, 32 * GIB, required - 1))),
        [CudaRejection::InsufficientFreeMemory {
            required,
            available: required - 1,
        }]
    );
    let rejected = admit_cuda_device(&requirements(), Some(&device(&gpu, 24 * GIB, 24 * GIB)));
    assert!(rejected.contains(&CudaRejection::InsufficientTotalMemory {
        required,
        available: 24 * GIB,
    }));
    let exact = device(&gpu, required, required);
    assert!(admit_cuda_device(&requirements(), Some(&exact)).is_empty());
}

#[test]
fn old_driver_is_rejected() {
    let gpu = gpu("120");
    let mut selected = device(&gpu, 32 * GIB, 30 * GIB);
    selected.driver_api_version = 12080;
    assert_eq!(
        admit_cuda_device(&requirements(), Some(&selected)),
        [CudaRejection::DriverApiTooOld {
            required: 13040,
            available: 12080,
        }]
    );
}

#[test]
fn missing_or_inconsistent_device_evidence_fails_closed() {
    let unknown_arch = HostGpuProfile::default();
    let bad_arch = gpu("sm_120a");
    let good = gpu("120");
    for selected in [
        device(&unknown_arch, 32 * GIB, 30 * GIB),
        device(&bad_arch, 32 * GIB, 30 * GIB),
        device(&good, 0, 0),
        device(&good, 30 * GIB, 32 * GIB),
    ] {
        assert_eq!(
            admit_cuda_device(&requirements(), Some(&selected)),
            [CudaRejection::InvalidDeviceEvidence]
        );
    }
}

#[test]
fn invalid_requirements_fail_before_device_checks() {
    let gpu = gpu("120");
    let selected = device(&gpu, 32 * GIB, 30 * GIB);
    let mut cases = Vec::new();
    for arches in [vec![], vec!["120"], vec!["sm_120a"]] {
        let mut invalid = requirements();
        invalid.gpu_arches = arches.into_iter().map(str::to_string).collect();
        cases.push(invalid);
    }
    let mut invalid = requirements();
    invalid.min_driver_api_version = 999;
    cases.push(invalid);
    let mut invalid = requirements();
    invalid.min_device_memory_bytes = 0;
    cases.push(invalid);
    for invalid in cases {
        assert_eq!(
            admit_cuda_device(&invalid, Some(&selected)),
            [CudaRejection::InvalidRequirements]
        );
    }
}

#[test]
fn requirements_reject_unknown_metadata_fields() {
    let json = r#"{"gpu_arches":["sm_120"],"min_driver_api_version":13040,"min_device_memory_bytes":1,"toolkit_major":13}"#;
    assert!(serde_json::from_str::<CudaRequirements>(json).is_err());
}
