use super::{admission::*, worker::spawn, *};
use skippy_inference_api::{
    CompletionRequest, FinishReason, InferenceErrorKind, InferenceRequestContext,
};
use skippy_native_runtime::HostGpuProfile;
use std::ops::ControlFlow;

mod lifecycle;
mod limits;
mod router;

const UUID: &str = "GPU-01234567-89ab-cdef-0123-456789abcdef";
const FLOOR: u64 = 20 << 30;
const CAPACITY: NonZeroUsize = NonZeroUsize::new(MAX_CONTEXT as usize).unwrap();

fn config() -> Config {
    Config {
        profile: Profile::Mtp4,
        bundle: "test.ninfer".into(),
        model_id: MODEL_ID.into(),
        weights_id: WEIGHTS_ID.into(),
        cuda_ordinal: 0,
        cuda_uuid: UUID.into(),
        capacity: 128.try_into().unwrap(),
        qualification_directory: None,
    }
}

fn evidence() -> DeviceEvidence<'static> {
    DeviceEvidence {
        ordinal: 0,
        uuid: UUID,
        compute: (12, 0),
        driver_api_version: 13_050,
        total_bytes: 32 << 30,
        free_bytes: FLOOR,
    }
}

fn profile(uuid: &str, sm: &str) -> HostGpuProfile {
    HostGpuProfile {
        stable_id: Some(format!("uuid:{uuid}")),
        backend_device: Some("CUDA9".into()),
        cuda_sm: Some(sm.into()),
        ..HostGpuProfile::default()
    }
}

fn ready() -> Ready {
    let device = evidence();
    Ready {
        model_id: MODEL_ID,
        weights_id: WEIGHTS_ID,
        cuda_ordinal: device.ordinal,
        cuda_uuid: device.uuid.into(),
        driver_api_version: device.driver_api_version,
        total_bytes: device.total_bytes,
        free_bytes: device.free_bytes,
        memory_floor_bytes: FLOOR,
        ptx_sha256: "fixture",
        device_name: ENGINE_DEVICE_NAME.into(),
        architecture: "sm_120".into(),
    }
}

#[test]
fn serialized_ready_keeps_exactly_the_witness_fields() {
    let json = serde_json::to_value(ready()).unwrap();
    assert_eq!(
        json,
        serde_json::json!({
            "model_id": MODEL_ID,
            "weights_id": WEIGHTS_ID,
            "cuda_ordinal": 0,
            "cuda_uuid": UUID,
            "driver_api_version": 13_050,
            "total_bytes": 32_u64 << 30,
            "free_bytes": FLOOR,
            "memory_floor_bytes": FLOOR,
            "ptx_sha256": "fixture",
        })
    );
    assert_eq!(
        serde_json::to_string(&ready()).unwrap(),
        format!(
            "{{\"model_id\":\"{MODEL_ID}\",\"weights_id\":\"{WEIGHTS_ID}\",\
             \"cuda_ordinal\":0,\"cuda_uuid\":\"{UUID}\",\"driver_api_version\":13050,\
             \"total_bytes\":{},\"free_bytes\":{FLOOR},\"memory_floor_bytes\":{FLOOR},\
             \"ptx_sha256\":\"fixture\"}}",
            32_u64 << 30
        )
    );
}

#[test]
fn another_identity_does_not_start() {
    assert!(config().check_identity().is_ok());
    for mutate in [
        |config: &mut Config| config.model_id.push_str(":alias"),
        |config: &mut Config| config.weights_id.replace_range(7..8, "0"),
    ] {
        let mut config = config();
        mutate(&mut config);
        assert!(matches!(start(config), Err(StartupError::Identity)));
    }
}

#[cfg(not(all(target_os = "linux", feature = "ninfer-cuda")))]
#[test]
fn a_build_without_the_engine_cannot_start_one() {
    assert!(matches!(start(config()), Err(StartupError::Unavailable)));
}

#[tokio::test]
async fn the_backend_serves_only_its_model() {
    let running = spawn(move |worker, startup| {
        let profiles = [profile("other-gpu", "100"), profile(UUID, "120")];
        admit(config().cuda_ordinal, &evidence(), &profiles, FLOOR)?;
        worker.serve(startup, state(None), &mut |_, _, _, _| {
            ControlFlow::Continue(Ok(FinishReason::Length))
        })
    })
    .unwrap();
    let backend = running.backend();
    let models = backend.models().await.unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].id, MODEL_ID);
    assert_eq!(
        backend
            .completion(completion("other", 7))
            .await
            .unwrap_err()
            .kind(),
        InferenceErrorKind::NotFound
    );
    tokio::task::spawn_blocking(move || running.shutdown())
        .await
        .unwrap()
        .unwrap();
    assert!(backend.models().await.is_err());
}

#[test]
fn wrong_device_evidence_refuses_before_readiness() {
    for (ordinal, compute, uuid, sm, driver, total, free, reason) in [
        (
            1,
            (12, 0),
            UUID,
            "120",
            13050,
            FLOOR,
            FLOOR,
            "ordinal mismatch",
        ),
        (
            0,
            (10, 0),
            UUID,
            "120",
            13050,
            FLOOR,
            FLOOR,
            "compute capability",
        ),
        (
            0,
            (12, 0),
            "other",
            "120",
            13050,
            FLOOR,
            FLOOR,
            "no host GPU profile",
        ),
        (
            0,
            (12, 0),
            UUID,
            "100",
            13050,
            FLOOR,
            FLOOR,
            "ArchitectureUnsupported",
        ),
        (
            0,
            (12, 0),
            UUID,
            "120",
            13049,
            FLOOR,
            FLOOR,
            "DriverApiTooOld",
        ),
        (
            0,
            (12, 0),
            UUID,
            "120",
            13050,
            FLOOR - 1,
            FLOOR - 1,
            "InsufficientTotalMemory",
        ),
        (
            0,
            (12, 0),
            UUID,
            "120",
            13050,
            FLOOR,
            FLOOR - 1,
            "InsufficientFreeMemory",
        ),
    ] {
        let outcome = spawn(move |_, startup| {
            let device = DeviceEvidence {
                compute,
                uuid,
                driver_api_version: driver,
                total_bytes: total,
                free_bytes: free,
                ..evidence()
            };
            admit(ordinal, &device, &[profile(UUID, sm)], FLOOR)?;
            drop(startup);
            Ok(())
        });
        let error = outcome.err().expect("refused before readiness");
        assert!(error.to_string().contains(reason), "{error:#}");
    }
}

#[test]
fn engine_threshold_requires_selected_product_and_uuid_and_keeps_the_higher_bound() {
    let name = ENGINE_DEVICE_NAME;
    assert_eq!(
        engine_threshold(UUID, name, UUID, FLOOR).unwrap(),
        ENGINE_MEMORY_FLOOR_BYTES
    );
    let estimate = ENGINE_MEMORY_FLOOR_BYTES + 1;
    assert_eq!(
        engine_threshold(UUID, name, UUID, estimate).unwrap(),
        estimate
    );
    assert!(engine_threshold(UUID, "NVIDIA GeForce RTX 5080", UUID, FLOOR).is_err());
    let other = "GPU-00000000-0000-0000-0000-000000000000";
    assert!(engine_threshold(UUID, name, other, FLOOR).is_err());
}

#[test]
fn engine_threshold_is_enforced_against_live_memory() {
    let device = DeviceEvidence {
        total_bytes: 32 << 30,
        free_bytes: ENGINE_MEMORY_FLOOR_BYTES - 1,
        ..evidence()
    };
    let threshold = engine_threshold(UUID, ENGINE_DEVICE_NAME, UUID, FLOOR).unwrap();
    let error = admit(0, &device, &[profile(UUID, "120")], threshold).unwrap_err();
    assert!(
        error.to_string().contains("InsufficientFreeMemory"),
        "{error:#}"
    );
}

#[test]
fn masked_profile_without_uuid_never_matches_by_position() {
    let positional = HostGpuProfile {
        stable_id: None,
        backend_device: Some("CUDA0".into()),
        cuda_sm: Some("120".into()),
        ..HostGpuProfile::default()
    };
    let error = admit(0, &evidence(), &[positional], FLOOR).unwrap_err();
    assert!(
        error.to_string().contains("no host GPU profile"),
        "{error:#}"
    );
}

#[test]
fn only_the_ordinary_profile_does_not_draft() {
    use skippy_specialize::drafting::{FirstToken, VerifyLaunch};
    let modes = Profile::ALL
        .map(|profile| drafting(profile).map(|drafting| (drafting.first_token, drafting.verify)));
    assert_eq!(
        modes,
        [
            Some((FirstToken::AfterDraft, VerifyLaunch::Eager)),
            None,
            Some((FirstToken::BeforeDraft, VerifyLaunch::Eager)),
            Some((FirstToken::BeforeDraft, VerifyLaunch::RoundGraph)),
        ]
    );
}

fn completion(model: &str, id: u32) -> CompletionRequest {
    serde_json::from_value(serde_json::json!({
        "model": model, "prompt": [id], "max_tokens": 1,
    }))
    .unwrap()
}

fn state(qualification: Option<qualification::Sink>) -> worker::State {
    worker::State {
        ready: ready(),
        tokenizer: fixture_tokenizer(),
        window: request::ContextWindow(CAPACITY),
        qualification,
    }
}

fn fixture_tokenizer() -> Arc<tokenizer::BundleTokenizer> {
    Arc::new(
        tokenizer::BundleTokenizer::new(
            include_bytes!("tests/native-tokenizer-projection.json"),
            include_str!("tests/native-chat.jinja").into(),
            vec![248046, 248044],
        )
        .unwrap(),
    )
}
