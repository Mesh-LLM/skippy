mod source;

use super::*;
use serde_json::{Value, json};

const WEIGHTS: &str = "sha256:74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82";
const OTHER_WEIGHTS: &str =
    "sha256:0000000000000000000000000000000000000000000000000000000000000001";

fn example() -> Value {
    json!({
        "schema_version": 1,
        "protocol_version": 1,
        "id": "ninfer-qwen38-27b-nvfp4-rtx5090",
        "format": {"id": "ninfer-v3", "magic_hex": "4e494e4645520003"},
        "models": [{
            "model_id": "qwen3.8-27b:text:ninfer-v3-control-v1",
            "weights_id": WEIGHTS,
            "source": {
                "repo": "neroued/Qwen3.8-27B-nvfp4-NInfer",
                "revision": "2d8d5ac9d0ef7bb94905f6dd5b2a7827be1e64de",
                "file": "qwen3_8_27b_nvfp4.ninfer",
                "size_bytes": 23_719_715_844_u64
            }
        }],
        "hardware": {
            "backend": "cuda", "device_name": "NVIDIA GeForce RTX 5090",
            "architecture": "sm_120", "min_driver_api": 13050,
            "min_memory_bytes": 27_013_878_752_u64
        },
        "profiles": ["mtp4", "ordinary", "mtp4-early", "mtp4-early-graph"],
        "default_profile": "mtp4",
        "max_context": 40960,
        "max_output_tokens": 513,
        "capabilities": ["chat", "completion", "count", "stream", "raw_tokens", "greedy"],
        "priority": 100
    })
}

fn parse(value: &Value) -> Result<Descriptor, DescriptorError> {
    Descriptor::from_json(value.to_string().as_bytes())
}

fn with(field: &str, replacement: Value) -> Value {
    let mut value = example();
    value[field] = replacement;
    value
}

fn malformed_containing(value: &Value, needle: &str) {
    match parse(value) {
        Err(DescriptorError::Malformed(message)) => {
            assert!(message.contains(needle), "{message:?} lacks {needle:?}");
        }
        other => panic!("expected malformed error with {needle:?}, got {other:?}"),
    }
}

#[test]
fn example_descriptor_parses_and_round_trips() {
    let descriptor = parse(&example()).unwrap();
    assert_eq!(descriptor.id().as_str(), "ninfer-qwen38-27b-nvfp4-rtx5090");
    assert_eq!(descriptor.default_profile().as_str(), "mtp4");
    assert_eq!(descriptor.priority(), 100);
    assert!(descriptor.supports(Capability::RawTokens));
    assert!(!descriptor.supports(Capability::Sampling));
    assert!(descriptor.profile("mtp4-early").is_some());
    assert!(descriptor.profile("absent").is_none());
    let weights = WeightsId::parse(WEIGHTS).unwrap();
    assert!(descriptor.model_for_weights(&weights).is_some());
    assert!(descriptor.format().magic_hex.matches(b"NINFER\x00\x03rest"));
    assert!(!descriptor.format().magic_hex.matches(b"NINFER"));
    let Hardware::Accelerator(gpu) = descriptor.hardware() else {
        panic!("expected accelerator hardware");
    };
    assert_eq!(gpu.backend(), Backend::Cuda);
    assert_eq!(gpu.min_driver_api().map(NonZeroU32::get), Some(13050));

    let written: Value = serde_json::from_str(&descriptor.to_json().unwrap()).unwrap();
    assert_eq!(written, example());
}

#[test]
fn cpu_hardware_round_trips_as_backend_and_zero_memory() {
    let value = with("hardware", json!({"backend": "cpu", "min_memory_bytes": 0}));
    let descriptor = parse(&value).unwrap();
    assert_eq!(descriptor.hardware(), &Hardware::Cpu);
    let written: Value = serde_json::from_str(&descriptor.to_json().unwrap()).unwrap();
    assert_eq!(
        written["hardware"],
        json!({"backend": "cpu", "min_memory_bytes": 0})
    );
}

#[test]
fn cpu_hardware_rejects_device_fields_and_memory() {
    let cases = [
        (
            json!({"backend": "cpu", "min_memory_bytes": 1}),
            HardwareError::CpuMinMemoryNotZero,
        ),
        (
            json!({"backend": "cpu", "min_memory_bytes": 0, "device_name": "x"}),
            HardwareError::CpuFieldPresent("device_name"),
        ),
        (
            json!({"backend": "cpu", "min_memory_bytes": 0, "architecture": "x"}),
            HardwareError::CpuFieldPresent("architecture"),
        ),
        (
            json!({"backend": "cpu", "min_memory_bytes": 0, "min_driver_api": 1}),
            HardwareError::CpuFieldPresent("min_driver_api"),
        ),
    ];
    for (hardware, expected) in cases {
        malformed_containing(&with("hardware", hardware), &expected.to_string());
    }
}

#[test]
fn accelerator_hardware_rules() {
    let base = example()["hardware"].clone();
    let mutate = |field: &str, replacement: Option<Value>| {
        let mut hardware = base.clone();
        match replacement {
            Some(v) => hardware[field] = v,
            None => {
                hardware.as_object_mut().unwrap().remove(field);
            }
        }
        with("hardware", hardware)
    };
    let cases = [
        (
            mutate("device_name", None),
            HardwareError::MissingField("device_name"),
        ),
        (
            mutate("architecture", None),
            HardwareError::MissingField("architecture"),
        ),
        (
            mutate("device_name", Some(json!(""))),
            HardwareError::InvalidText("device_name"),
        ),
        (
            mutate("device_name", Some(json!("   "))),
            HardwareError::InvalidText("device_name"),
        ),
        (
            mutate("architecture", Some(json!(" "))),
            HardwareError::InvalidText("architecture"),
        ),
        (
            mutate("architecture", Some(json!("x".repeat(129)))),
            HardwareError::InvalidText("architecture"),
        ),
        (
            mutate("device_name", Some(json!("tab\there"))),
            HardwareError::InvalidText("device_name"),
        ),
        (
            mutate("min_memory_bytes", Some(json!(0))),
            HardwareError::ZeroMinMemory,
        ),
        (
            mutate("min_driver_api", Some(json!(0))),
            HardwareError::ZeroDriverApi,
        ),
        (
            mutate("min_driver_api", None),
            HardwareError::CudaRequiresDriverApi,
        ),
    ];
    for (value, expected) in cases {
        malformed_containing(&value, &expected.to_string());
    }

    let mut metal = base.clone();
    metal["backend"] = json!("metal");
    metal.as_object_mut().unwrap().remove("min_driver_api");
    let descriptor = parse(&with("hardware", metal.clone())).unwrap();
    let written: Value = serde_json::from_str(&descriptor.to_json().unwrap()).unwrap();
    assert_eq!(written["hardware"], metal);
}

#[test]
fn optional_hardware_fields_reject_null() {
    let mut hardware = example()["hardware"].clone();
    hardware["min_driver_api"] = Value::Null;
    malformed_containing(&with("hardware", hardware), "null");
}

#[test]
fn unknown_backend_is_rejected() {
    let mut hardware = example()["hardware"].clone();
    hardware["backend"] = json!("tpu");
    malformed_containing(&with("hardware", hardware), "unknown variant");
}

#[test]
fn unknown_fields_are_rejected_at_every_level() {
    let mut top = example();
    top["extra"] = json!(1);
    malformed_containing(&top, "unknown field");

    let mut format = example();
    format["format"]["extra"] = json!(1);
    malformed_containing(&format, "unknown field");

    let mut model = example();
    model["models"][0]["extra"] = json!(1);
    malformed_containing(&model, "unknown field");

    let mut hardware = example();
    hardware["hardware"]["extra"] = json!(1);
    malformed_containing(&hardware, "unknown field");
}

#[test]
fn missing_fields_are_rejected() {
    for field in [
        "schema_version",
        "protocol_version",
        "id",
        "format",
        "models",
        "hardware",
        "profiles",
        "default_profile",
        "max_context",
        "max_output_tokens",
        "capabilities",
        "priority",
    ] {
        let mut value = example();
        value.as_object_mut().unwrap().remove(field);
        malformed_containing(&value, "missing field");
    }
    let mut hardware = example();
    hardware["hardware"]
        .as_object_mut()
        .unwrap()
        .remove("min_memory_bytes");
    malformed_containing(&hardware, "missing field");
}

#[test]
fn duplicate_keys_are_rejected() {
    let text = example().to_string();
    let top = text.replacen("\"priority\":100", "\"priority\":100,\"priority\":1", 1);
    assert_ne!(top, text);
    match Descriptor::from_json(top.as_bytes()) {
        Err(DescriptorError::Malformed(message)) => assert!(message.contains("duplicate")),
        other => panic!("expected duplicate field error, got {other:?}"),
    }
    let nested = text.replacen(
        "\"backend\":\"cuda\"",
        "\"backend\":\"cuda\",\"backend\":\"cuda\"",
        1,
    );
    assert_ne!(nested, text);
    match Descriptor::from_json(nested.as_bytes()) {
        Err(DescriptorError::Malformed(message)) => assert!(message.contains("duplicate")),
        other => panic!("expected duplicate field error, got {other:?}"),
    }
}

#[test]
fn oversized_input_is_rejected_before_parsing() {
    let bytes = vec![b' '; MAX_DESCRIPTOR_BYTES + 1];
    assert_eq!(
        Descriptor::from_json(&bytes),
        Err(DescriptorError::TooLarge {
            bytes: MAX_DESCRIPTOR_BYTES + 1
        })
    );
}

#[test]
fn oversized_output_is_rejected() {
    let models: Vec<Value> = (0..256)
        .map(|i| {
            json!({
                "model_id": format!("{i}:{}", "m".repeat(250)),
                "weights_id": format!("sha256:{i:064x}")
            })
        })
        .collect();
    let value = with("models", Value::Array(models));
    let descriptor: Descriptor = serde_json::from_value(value).unwrap();
    assert!(matches!(
        descriptor.to_json(),
        Err(DescriptorError::TooLarge { .. })
    ));
}

#[test]
fn versions_must_be_one() {
    malformed_containing(
        &with("schema_version", json!(2)),
        &DescriptorError::UnsupportedSchemaVersion(2).to_string(),
    );
    malformed_containing(
        &with("protocol_version", json!(0)),
        &DescriptorError::UnsupportedProtocolVersion(0).to_string(),
    );
}

#[test]
fn slug_ids_follow_word_rules() {
    for good in ["a", "mtp4", "mtp4-early-graph", "a".repeat(64).as_str()] {
        assert!(ProfileId::parse(good).is_ok(), "{good}");
    }
    for bad in [
        "",
        "-a",
        "a-",
        "a--b",
        "A",
        "a_b",
        "a.b",
        "a".repeat(65).as_str(),
    ] {
        assert!(
            matches!(
                ProfileId::parse(bad),
                Err(DescriptorError::InvalidId {
                    kind: "profile",
                    ..
                })
            ),
            "{bad}"
        );
    }
    assert!(matches!(
        FormatId::parse("Bad"),
        Err(DescriptorError::InvalidId { kind: "format", .. })
    ));
    assert!(matches!(
        EngineId::parse("bad--id"),
        Err(DescriptorError::InvalidId { kind: "engine", .. })
    ));
}

#[test]
fn engine_selector_words_are_reserved() {
    for word in RESERVED_ENGINE_SELECTORS {
        assert_eq!(
            EngineId::parse(word),
            Err(DescriptorError::ReservedEngineId(word.to_owned()))
        );
        malformed_containing(&with("id", json!(word)), "reserved");
    }
    assert!(EngineId::parse("native-cuda").is_ok());
}

#[test]
fn magic_hex_bounds_and_case() {
    assert_eq!(MagicHex::parse("00010203").unwrap().bytes(), &[0, 1, 2, 3]);
    assert!(MagicHex::parse(&"ab".repeat(64)).is_ok());
    for bad in [
        "000102",
        "0001020",
        "4E494E46",
        "zz010203",
        "ab".repeat(65).as_str(),
    ] {
        assert_eq!(
            MagicHex::parse(bad),
            Err(DescriptorError::InvalidMagic(bad.to_owned()))
        );
    }
}

#[test]
fn model_and_weights_ids() {
    assert!(ModelId::parse("Org/Model_v1.2+q:4-bit").is_ok());
    assert!(ModelId::parse("Org/Model.v1.2+q:4-bit").is_ok());
    assert!(ModelId::parse(&"m".repeat(256)).is_ok());
    for bad in [
        "",
        "has space",
        "org@model",
        "model#1",
        "é",
        "m".repeat(257).as_str(),
    ] {
        assert_eq!(
            ModelId::parse(bad),
            Err(DescriptorError::InvalidModelId(bad.to_owned()))
        );
    }
    assert_eq!(
        WeightsId::parse(WEIGHTS).unwrap().hex_digest(),
        &WEIGHTS[7..]
    );
    let upper = WEIGHTS.to_uppercase().replace("SHA256", "sha256");
    let short = &WEIGHTS[..WEIGHTS.len() - 1];
    for bad in [upper.as_str(), short, "sha512:00", &WEIGHTS[7..]] {
        assert_eq!(
            WeightsId::parse(bad),
            Err(DescriptorError::InvalidWeightsId(bad.to_owned()))
        );
    }
}

#[test]
fn model_list_rules() {
    rejects(&with("models", json!([])), DescriptorError::ModelCount(0));
    let model = |id: &str, weights: &str| json!({"model_id": id, "weights_id": weights});
    let too_many: Vec<Value> = (0..257)
        .map(|i| model(&format!("m{i}"), &format!("sha256:{i:064x}")))
        .collect();
    rejects(
        &with("models", Value::Array(too_many)),
        DescriptorError::ModelCount(257),
    );
    let revisions = parse(&with(
        "models",
        json!([model("a", WEIGHTS), model("a", OTHER_WEIGHTS)]),
    ))
    .unwrap();
    assert_eq!(revisions.models().len(), 2);
    let other = WeightsId::parse(OTHER_WEIGHTS).unwrap();
    assert_eq!(
        revisions
            .model_for_weights(&other)
            .unwrap()
            .model_id
            .as_str(),
        "a"
    );
    rejects(
        &with("models", json!([model("a", WEIGHTS), model("a", WEIGHTS)])),
        DescriptorError::DuplicateWeightsId(WEIGHTS.into()),
    );
    rejects(
        &with("models", json!([model("a", WEIGHTS), model("b", WEIGHTS)])),
        DescriptorError::DuplicateWeightsId(WEIGHTS.into()),
    );
}

#[test]
fn profile_list_rules() {
    rejects(
        &with("profiles", json!([])),
        DescriptorError::ProfileCount(0),
    );
    let too_many: Vec<Value> = (0..33).map(|i| json!(format!("p{i}"))).collect();
    rejects(
        &with("profiles", Value::Array(too_many)),
        DescriptorError::ProfileCount(33),
    );
    rejects(
        &with("profiles", json!(["mtp4", "mtp4"])),
        DescriptorError::DuplicateProfile("mtp4".into()),
    );
    rejects(
        &with("default_profile", json!("ordinary-graph")),
        DescriptorError::DefaultProfileNotListed("ordinary-graph".into()),
    );
}

#[test]
fn token_limits() {
    malformed_containing(&with("max_context", json!(0)), "invalid value");
    malformed_containing(&with("max_output_tokens", json!(0)), "invalid value");
    malformed_containing(
        &with("max_context", json!(u64::from(u32::MAX) + 1)),
        "invalid value",
    );
    rejects(
        &with("max_output_tokens", json!(40961)),
        DescriptorError::OutputExceedsContext {
            max_output_tokens: 40961,
            max_context: 40960,
        },
    );
    assert!(parse(&with("max_output_tokens", json!(40960))).is_ok());
}

#[test]
fn priority_is_u16() {
    assert!(parse(&with("priority", json!(65535))).is_ok());
    malformed_containing(&with("priority", json!(65536)), "invalid value");
    malformed_containing(&with("priority", json!(-1)), "invalid value");
}

#[test]
fn capability_rules() {
    let mut capabilities = example()["capabilities"].clone();
    capabilities.as_array_mut().unwrap().push(json!("chat"));
    rejects(
        &with("capabilities", capabilities),
        DescriptorError::DuplicateCapability(Capability::Chat),
    );
    for required in Capability::REQUIRED {
        let remaining: Vec<&str> = Capability::REQUIRED
            .iter()
            .filter(|c| **c != required)
            .map(|c| c.as_str())
            .collect();
        rejects(
            &with("capabilities", json!(remaining)),
            DescriptorError::MissingCapability(required),
        );
    }
    let all = json!([
        "chat",
        "completion",
        "count",
        "stream",
        "greedy",
        "sampling",
        "stop"
    ]);
    let parsed = parse(&with("capabilities", all.clone())).unwrap();
    assert!(parsed.supports(Capability::Sampling));
    assert!(parsed.supports(Capability::Stop));
    let roundtrip: serde_json::Value = serde_json::from_str(&parsed.to_json().unwrap()).unwrap();
    assert_eq!(roundtrip["capabilities"], all);
    assert!(!parse(&example()).unwrap().supports(Capability::Stop));
    malformed_containing(
        &with("capabilities", json!(["chat", "embed"])),
        "unknown variant",
    );
}

/// Validation errors reach `from_json` through serde, which appends the
/// input position, so the message is compared by prefix.
fn rejects(value: &Value, expected: DescriptorError) {
    match parse(value) {
        Err(DescriptorError::Malformed(message)) => assert!(
            message.starts_with(&expected.to_string()),
            "{message:?} does not start with {expected}"
        ),
        other => panic!("expected {expected}, got {other:?}"),
    }
}
