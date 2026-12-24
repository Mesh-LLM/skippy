use anyhow::{Context, Result, ensure};
use skippy_native_runtime::HostGpuProfile;
use skippy_specialize::admission::{CudaRequirements, SelectedCudaDevice, admit_cuda_device};
use skippy_specialize::drafting::{Drafting, FirstToken, VerifyLaunch};

use super::{ENGINE_DEVICE_NAME, ENGINE_MEMORY_FLOOR_BYTES, MIN_DRIVER_API_VERSION, Profile};

/// How `profile` drafts. `None` decodes one token at a time.
pub(super) const fn drafting(profile: Profile) -> Option<Drafting> {
    let (first_token, verify) = match profile {
        Profile::Ordinary => return None,
        Profile::Mtp4 => (FirstToken::AfterDraft, VerifyLaunch::Eager),
        Profile::Mtp4Early => (FirstToken::BeforeDraft, VerifyLaunch::Eager),
        Profile::Mtp4EarlyGraph => (FirstToken::BeforeDraft, VerifyLaunch::RoundGraph),
    };
    Some(Drafting {
        first_token,
        verify,
    })
}

/// Checks the opened device against the engine selection and returns the
/// admission threshold: the higher of the engine floor and `estimate_bytes`.
pub(super) fn engine_threshold(
    selected_uuid: &str,
    name: &str,
    uuid: &str,
    estimate_bytes: u64,
) -> Result<u64> {
    ensure!(
        name == ENGINE_DEVICE_NAME,
        "NInfer engine requires {ENGINE_DEVICE_NAME}, got {name:?}"
    );
    ensure!(
        uuid == selected_uuid,
        "NInfer engine selected CUDA UUID {selected_uuid}, opened {uuid}"
    );
    Ok(estimate_bytes.max(ENGINE_MEMORY_FLOOR_BYTES))
}

pub(super) struct DeviceEvidence<'a> {
    pub ordinal: i32,
    pub uuid: &'a str,
    pub compute: (i32, i32),
    pub driver_api_version: u32,
    pub total_bytes: u64,
    pub free_bytes: u64,
}

pub(super) fn admit(
    requested_ordinal: i32,
    device: &DeviceEvidence<'_>,
    profiles: &[HostGpuProfile],
    memory_floor_bytes: u64,
) -> Result<()> {
    ensure!(
        requested_ordinal >= 0 && requested_ordinal == device.ordinal,
        "NInfer CUDA ordinal mismatch: requested {requested_ordinal}, got {}",
        device.ordinal
    );
    ensure!(
        device.compute == (12, 0),
        "NInfer requires context compute capability 12.0, got {:?}",
        device.compute
    );
    let mut matching = profiles.iter().filter(|profile| {
        profile
            .stable_id
            .as_deref()
            .and_then(|id| id.strip_prefix("uuid:"))
            .is_some_and(|uuid| uuid.eq_ignore_ascii_case(device.uuid))
    });
    let gpu = matching.next().with_context(|| {
        format!(
            "no host GPU profile for CUDA ordinal {requested_ordinal} ({})",
            device.uuid
        )
    })?;
    ensure!(matching.next().is_none(), "ambiguous host GPU UUID");
    let requirements = CudaRequirements {
        gpu_arches: vec!["sm_120".into()],
        min_driver_api_version: MIN_DRIVER_API_VERSION,
        min_device_memory_bytes: memory_floor_bytes,
    };
    let selected = SelectedCudaDevice {
        gpu,
        driver_api_version: device.driver_api_version,
        total_memory_bytes: device.total_bytes,
        free_memory_bytes: device.free_bytes,
    };
    let rejected = admit_cuda_device(&requirements, Some(&selected));
    ensure!(
        rejected.is_empty(),
        "NInfer CUDA ordinal {requested_ordinal} ({}) refused: {rejected:?}",
        device.uuid
    );
    Ok(())
}
