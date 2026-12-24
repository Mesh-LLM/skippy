use super::*;
use std::path::{Path, PathBuf};

const UUID: &str = "GPU-01234567-89ab-cdef-0123-456789abcdef";
const IMAGE: &str = "0000000000000000000000000000000000000000000000000000000000000000";

fn manifest_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(name)
}

fn load_json(profile: &str, device: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "protocol_version": 1,
        "engine_id": "ninfer-qwen38-27b-nvfp4-rtx5090",
        "profile": profile,
        "model_path": manifest_path("qwen.ninfer"),
        "model_id": ninfer::MODEL_ID,
        "weights_id": ninfer::WEIGHTS_ID,
        "context": 40960,
        "device": device,
    })
}

fn load(profile: &str) -> Load {
    serde_json::from_value(load_json(
        profile,
        serde_json::json!({"ordinal": 0, "uuid": UUID}),
    ))
    .unwrap()
}

fn opened() -> ninfer::Ready {
    ninfer::Ready {
        model_id: ninfer::MODEL_ID,
        weights_id: ninfer::WEIGHTS_ID,
        cuda_ordinal: 0,
        cuda_uuid: UUID.into(),
        driver_api_version: ninfer::MIN_DRIVER_API_VERSION,
        total_bytes: 32 << 30,
        free_bytes: 30 << 30,
        memory_floor_bytes: ninfer::ENGINE_MEMORY_FLOOR_BYTES,
        ptx_sha256: IMAGE,
        device_name: ninfer::ENGINE_DEVICE_NAME.into(),
        architecture: "sm_120".into(),
    }
}

fn descriptor() -> Descriptor {
    NinferAdapter::new().unwrap().descriptor
}

#[test]
fn descriptor_is_the_exact_published_bytes_and_matches_engine_constants() {
    let descriptor = descriptor();
    assert_eq!(descriptor.to_json().unwrap(), DESCRIPTOR_JSON.trim_end());
    assert_eq!(descriptor.format().magic_hex.bytes(), b"NINFER\0\x03");
    assert_eq!(descriptor.priority(), 100);
    assert_eq!(descriptor.max_output_tokens().get(), 513);
    assert!(matches_constants(&descriptor));
    for (from, to) in [
        ("27013878752", "27013878751"),
        ("\"backend\":\"cuda\"", "\"backend\":\"rocm\""),
        ("\"max_output_tokens\":513", "\"max_output_tokens\":512"),
    ] {
        let altered = DESCRIPTOR_JSON.replace(from, to);
        assert_ne!(altered, DESCRIPTOR_JSON, "{from}");
        let altered = Descriptor::from_json(altered.trim_end().as_bytes()).unwrap();
        assert!(!matches_constants(&altered), "{to}");
    }
}

#[test]
fn the_published_model_file_is_the_one_the_loader_accepts() {
    use skippy_specialize::packages::qwen3_8_27b;

    let descriptor = descriptor();
    let model = &descriptor.models()[0];
    assert_eq!(model.model_id.as_str(), qwen3_8_27b::MODEL_ID);
    assert_eq!(model.weights_id.hex_digest(), qwen3_8_27b::SOURCE_SHA256);
    let source = model.source.as_ref().unwrap();
    assert_eq!(source.size_bytes.get(), qwen3_8_27b::SOURCE_BYTES);
}

#[test]
fn profiles_are_known_by_their_exact_names() {
    for profile in Profile::ALL {
        assert_eq!(Profile::parse(profile.id()), Some(profile));
    }
    for bad in ["default", "MTP4", "mtp4-graph", ""] {
        assert_eq!(Profile::parse(bad), None);
    }
}

#[test]
fn config_carries_selected_device_and_qualification_only_when_requested() {
    let selected = config(&load("ordinary")).unwrap();
    assert_eq!(selected.profile, Profile::Ordinary);
    assert_eq!(selected.cuda_uuid, UUID);
    assert_eq!(selected.cuda_ordinal, 0);
    assert_eq!(selected.capacity.get(), 40960);
    assert_eq!(selected.bundle, manifest_path("qwen.ninfer"));
    assert_eq!(selected.qualification_directory, None);

    let witness = manifest_path("witness");
    let mut json = load_json("mtp4", serde_json::json!({"ordinal": 1, "uuid": UUID}));
    json["qualification_directory"] = serde_json::json!(witness);
    let selected = config(&serde_json::from_value(json).unwrap()).unwrap();
    assert_eq!(selected.cuda_ordinal, 1);
    assert_eq!(selected.qualification_directory, Some(witness));
}

#[test]
fn malformed_device_settings_are_refused_before_start() {
    for device in [
        serde_json::Value::Null,
        serde_json::json!({"ordinal": 0, "uuid": "GPU-01234567-89AB-CDEF-0123-456789ABCDEF"}),
        serde_json::json!({"ordinal": 0, "uuid": "uuid:GPU-01234567"}),
        serde_json::json!({"ordinal": u32::MAX, "uuid": UUID}),
    ] {
        let load: Load = serde_json::from_value(load_json("mtp4", device)).unwrap();
        assert!(config(&load).is_err());
    }
    assert!(config(&load("mtp4-graph")).is_err());
}

#[test]
fn ready_reports_opened_device_and_threshold() {
    let ready = ready(&load("mtp4"), &opened()).unwrap();
    assert!(ready.check(&load("mtp4"), &descriptor()).is_ok());
    assert_eq!(ready.image_sha256.unwrap().as_str(), IMAGE);
    let device = ready.device.unwrap();
    assert_eq!(device.required_bytes, ninfer::ENGINE_MEMORY_FLOOR_BYTES);
    assert_eq!(device.device_name, ninfer::ENGINE_DEVICE_NAME);
    assert_eq!(device.architecture, "sm_120");
}

#[test]
fn ready_from_a_wrong_device_fails_the_handshake() {
    let descriptor = descriptor();
    for mutate in [
        |r: &mut ninfer::Ready| r.device_name = "NVIDIA RTX PRO 6000".into(),
        |r: &mut ninfer::Ready| r.cuda_ordinal = 1,
        |r: &mut ninfer::Ready| r.cuda_uuid = "GPU-00000000-0000-0000-0000-000000000000".into(),
        |r: &mut ninfer::Ready| r.architecture = "sm_121".into(),
        |r: &mut ninfer::Ready| r.driver_api_version = 13_049,
        |r: &mut ninfer::Ready| r.free_bytes = ninfer::ENGINE_MEMORY_FLOOR_BYTES - 1,
        |r: &mut ninfer::Ready| r.memory_floor_bytes = ninfer::ENGINE_MEMORY_FLOOR_BYTES - 1,
    ] {
        let mut opened = opened();
        mutate(&mut opened);
        let ready = ready(&load("mtp4"), &opened).unwrap();
        assert!(ready.check(&load("mtp4"), &descriptor).is_err());
    }
    let mut negative = opened();
    negative.cuda_ordinal = -1;
    assert!(super::ready(&load("mtp4"), &negative).is_err());
}

#[test]
fn startup_refusals_become_load_failures_without_detail() {
    let mut seen = None;
    let error = load_with(&load("mtp4-early-graph"), |config| {
        seen = Some((config.cuda_ordinal, config.profile));
        Err(StartupError::Worker(
            std::io::Error::other("private detail").into(),
        ))
    })
    .err()
    .unwrap();
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        assert_eq!(
            error,
            failure(ErrorKind::Unavailable, "NInfer startup failed")
        );
        assert_eq!(seen, Some((0, Profile::Mtp4EarlyGraph)));
    } else {
        assert_eq!(
            error,
            failure(ErrorKind::Unsupported, "NInfer runs only on Linux x86_64")
        );
        assert_eq!(seen, None);
    }
    assert_eq!(
        startup_failure(&StartupError::Identity),
        failure(
            ErrorKind::InvalidRequest,
            "model identity is not served by this engine"
        )
    );
}
