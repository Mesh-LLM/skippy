use serde_json::{Value, json};

use super::*;
use crate::Descriptor;

const WEIGHTS: &str = "sha256:74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82";
const CUDA_UUID: &str = "GPU-0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0";
const REQUEST_ID: &str = "5f0c6a52-3b1e-4d7a-9c2f-0e8d4b6a1c3f";

fn descriptor(hardware: Value) -> Descriptor {
    let value = json!({
        "schema_version": 1,
        "protocol_version": 1,
        "id": "ninfer-test",
        "format": {"id": "ninfer-v3", "magic_hex": "4e494e4645520003"},
        "models": [{"model_id": "qwen:text", "weights_id": WEIGHTS}],
        "hardware": hardware,
        "profiles": ["mtp4", "ordinary"],
        "default_profile": "mtp4",
        "max_context": 40960,
        "max_output_tokens": 513,
        "capabilities": ["chat", "completion", "count", "stream", "greedy"],
        "priority": 1
    });
    Descriptor::from_json(value.to_string().as_bytes()).unwrap()
}

fn cuda() -> Descriptor {
    descriptor(json!({
        "backend": "cuda", "device_name": "NVIDIA GeForce RTX 5090",
        "architecture": "sm_120", "min_driver_api": 13050, "min_memory_bytes": 1000
    }))
}

fn cpu() -> Descriptor {
    descriptor(json!({"backend": "cpu", "min_memory_bytes": 0}))
}

/// An absolute path on every platform, inside this crate.
fn absolute(name: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(name);
    path.to_str().unwrap().to_owned()
}

fn load_json(device: Value) -> Value {
    json!({
        "type": "load",
        "protocol_version": 1,
        "engine_id": "ninfer-test",
        "profile": "mtp4",
        "model_path": absolute("qwen.ninfer"),
        "model_id": "qwen:text",
        "weights_id": WEIGHTS,
        "context": 8192,
        "device": device
    })
}

fn gpu_selector() -> Value {
    json!({"ordinal": 1, "uuid": CUDA_UUID})
}

fn ready_device() -> Value {
    json!({
        "ordinal": 1, "uuid": CUDA_UUID, "device_name": "NVIDIA GeForce RTX 5090",
        "architecture": "sm_120", "driver_api": 13060,
        "total_bytes": 32000, "free_bytes": 30000, "required_bytes": 2000
    })
}

fn ready_json(device: Value) -> Value {
    json!({
        "type": "ready",
        "protocol_version": 1,
        "engine_id": "ninfer-test",
        "profile": "mtp4",
        "model_id": "qwen:text",
        "weights_id": WEIGHTS,
        "context": 8192,
        "device": device,
        "image_sha256": null
    })
}

fn load(value: &Value) -> Load {
    match Request::decode(value.to_string().as_bytes()).unwrap() {
        Request::Load(load) => load,
        other => panic!("expected load, got {other:?}"),
    }
}

fn ready(value: &Value) -> Ready {
    match Reply::decode(value.to_string().as_bytes()).unwrap() {
        Reply::Ready(ready) => ready,
        other => panic!("expected ready, got {other:?}"),
    }
}

fn malformed(bytes: &[u8], needle: &str) {
    for result in [Request::decode(bytes).err(), Reply::decode(bytes).err()] {
        match result {
            Some(ProtocolError::Malformed(message)) => {
                assert!(message.contains(needle), "{message:?} lacks {needle:?}");
            }
            other => panic!("expected malformed with {needle:?}, got {other:?}"),
        }
    }
}

fn malformed_request(value: &Value, needle: &str) {
    match Request::decode(value.to_string().as_bytes()) {
        Err(ProtocolError::Malformed(message)) => {
            assert!(message.contains(needle), "{message:?} lacks {needle:?}");
        }
        other => panic!("expected malformed with {needle:?}, got {other:?}"),
    }
}

fn malformed_reply(value: &Value, needle: &str) {
    match Reply::decode(value.to_string().as_bytes()) {
        Err(ProtocolError::Malformed(message)) => {
            assert!(message.contains(needle), "{message:?} lacks {needle:?}");
        }
        other => panic!("expected malformed with {needle:?}, got {other:?}"),
    }
}

fn round_trips_request(value: &Value) {
    let request = Request::decode(value.to_string().as_bytes()).unwrap();
    let line = request.encode().unwrap();
    assert_eq!(line.last(), Some(&b'\n'));
    let written: Value = serde_json::from_slice(&line[..line.len() - 1]).unwrap();
    assert_eq!(&written, value);
}

fn round_trips_reply(value: &Value) {
    let reply = Reply::decode(value.to_string().as_bytes()).unwrap();
    let line = reply.encode().unwrap();
    let written: Value = serde_json::from_slice(&line[..line.len() - 1]).unwrap();
    assert_eq!(&written, value);
}

#[test]
fn gpu_handshake_is_accepted_and_round_trips() {
    let descriptor = cuda();
    let load_value = load_json(gpu_selector());
    let load = load(&load_value);
    load.check(&descriptor).unwrap();
    let ready_value = ready_json(ready_device());
    ready(&ready_value).check(&load, &descriptor).unwrap();
    round_trips_request(&load_value);
    round_trips_reply(&ready_value);
}

#[test]
fn cpu_handshake_is_accepted_and_round_trips() {
    let descriptor = cpu();
    let mut load_value = load_json(Value::Null);
    load_value["qualification_directory"] = json!(absolute("qualification"));
    let load = load(&load_value);
    load.check(&descriptor).unwrap();
    let mut ready_value = ready_json(Value::Null);
    ready_value["image_sha256"] = json!("ab".repeat(32));
    ready(&ready_value).check(&load, &descriptor).unwrap();
    round_trips_request(&load_value);
    round_trips_reply(&ready_value);
}

#[test]
fn required_nullable_fields_must_be_present() {
    let mut load_value = load_json(Value::Null);
    load_value.as_object_mut().unwrap().remove("device");
    malformed_request(&load_value, "missing field `device`");

    for field in ["device", "image_sha256"] {
        let mut ready_value = ready_json(Value::Null);
        ready_value.as_object_mut().unwrap().remove(field);
        malformed_reply(&ready_value, &format!("missing field `{field}`"));
    }

    let mut device = ready_device();
    device.as_object_mut().unwrap().remove("driver_api");
    malformed_reply(&ready_json(device), "missing field `driver_api`");
}

#[test]
fn optional_fields_reject_null() {
    let mut load_value = load_json(Value::Null);
    load_value["qualification_directory"] = Value::Null;
    malformed_request(&load_value, "null");
}

#[test]
fn unknown_fields_and_types_are_rejected() {
    let mut load_value = load_json(Value::Null);
    load_value["extra"] = json!(1);
    malformed_request(&load_value, "unknown field");

    let mut selector = gpu_selector();
    selector["extra"] = json!(1);
    malformed_request(&load_json(selector), "unknown field");

    let mut device = ready_device();
    device["extra"] = json!(1);
    malformed_reply(&ready_json(device), "unknown field");

    malformed(br#"{"type":"bogus"}"#, "unknown variant");
    malformed(br#"{"id":1}"#, "missing field `type`");
    malformed_request(&json!({"type": "shutdown", "extra": 1}), "unknown field");
}

#[test]
fn load_field_values_are_validated() {
    let cases = [
        ("model_path", json!("models/relative.ninfer")),
        ("engine_id", json!("auto")),
        ("context", json!(0)),
        ("weights_id", json!("sha256:short")),
        ("model_id", json!("bad id")),
    ];
    for (field, value) in cases {
        let mut load_value = load_json(Value::Null);
        load_value[field] = value;
        assert!(
            Request::decode(load_value.to_string().as_bytes()).is_err(),
            "{field}"
        );
    }
}

#[test]
fn load_is_checked_against_descriptor() {
    let descriptor = cuda();
    let check = |field: &str, value: Value| {
        let mut load_value = load_json(gpu_selector());
        load_value[field] = value;
        load(&load_value).check(&descriptor)
    };
    assert_eq!(
        check("protocol_version", json!(2)),
        Err(HandshakeError::UnsupportedProtocolVersion(2))
    );
    assert_eq!(
        check("engine_id", json!("other")),
        Err(HandshakeError::Mismatch("engine_id"))
    );
    assert_eq!(
        check("profile", json!("absent")),
        Err(HandshakeError::UnknownProfile)
    );
    let other = format!("sha256:{}", "0".repeat(64));
    assert_eq!(
        check("weights_id", json!(other)),
        Err(HandshakeError::UnknownWeights)
    );
    assert_eq!(
        check("model_id", json!("qwen:other")),
        Err(HandshakeError::ModelIdMismatch)
    );
    assert_eq!(
        check("context", json!(40961)),
        Err(HandshakeError::ContextExceedsMaximum {
            context: 40961,
            max_context: 40960
        })
    );
    assert!(check("context", json!(40960)).is_ok());
}

#[test]
fn load_device_must_match_hardware_kind() {
    assert_eq!(
        load(&load_json(gpu_selector())).check(&cpu()),
        Err(HandshakeError::DeviceForCpu)
    );
    assert_eq!(
        load(&load_json(Value::Null)).check(&cuda()),
        Err(HandshakeError::MissingDevice)
    );
}

#[test]
fn cuda_device_uuid_must_be_stable() {
    for uuid in [
        "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0",
        "GPU-0F1E2D3C-4B5A-6978-8796-A5B4C3D2E1F0",
        "GPU-0f1e2d3c-4b5a-6978-8796",
        "MIG-0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0",
    ] {
        let load = load(&load_json(json!({"ordinal": 0, "uuid": uuid})));
        assert_eq!(
            load.check(&cuda()),
            Err(HandshakeError::CudaUuidNotStable),
            "{uuid}"
        );
    }
    let metal = descriptor(json!({
        "backend": "metal", "device_name": "Apple M4", "architecture": "apple9",
        "min_memory_bytes": 1000
    }));
    let load = load(&load_json(json!({"ordinal": 0, "uuid": "registry-0x1000"})));
    assert!(load.check(&metal).is_ok());
    malformed_request(
        &load_json(json!({"ordinal": 0, "uuid": "has space"})),
        "device uuid",
    );
    malformed_request(&load_json(json!({"ordinal": 0, "uuid": ""})), "device uuid");
}

#[test]
fn ready_must_echo_every_load_field() {
    let descriptor = cuda();
    let load = load(&load_json(gpu_selector()));
    let cases = [
        ("protocol_version", json!(2), "protocol_version"),
        ("engine_id", json!("other"), "engine_id"),
        ("profile", json!("ordinary"), "profile"),
        ("model_id", json!("qwen:other"), "model_id"),
        (
            "weights_id",
            json!(format!("sha256:{}", "0".repeat(64))),
            "weights_id",
        ),
        ("context", json!(4096), "context"),
    ];
    for (field, value, name) in cases {
        let mut ready_value = ready_json(ready_device());
        ready_value[field] = value;
        assert_eq!(
            ready(&ready_value).check(&load, &descriptor),
            Err(HandshakeError::Mismatch(name))
        );
    }
}

#[test]
fn ready_device_must_match_selection_and_descriptor() {
    let descriptor = cuda();
    let load = load(&load_json(gpu_selector()));
    let check = |field: &str, value: Value| {
        let mut device = ready_device();
        device[field] = value;
        ready(&ready_json(device)).check(&load, &descriptor)
    };
    assert_eq!(
        check("ordinal", json!(0)),
        Err(HandshakeError::Mismatch("device.ordinal"))
    );
    let other_uuid = "GPU-00000000-0000-0000-0000-000000000000";
    assert_eq!(
        check("uuid", json!(other_uuid)),
        Err(HandshakeError::Mismatch("device.uuid"))
    );
    assert_eq!(
        check("device_name", json!("NVIDIA GeForce RTX 4090")),
        Err(HandshakeError::Mismatch("device.device_name"))
    );
    assert_eq!(
        check("architecture", json!("sm_89")),
        Err(HandshakeError::Mismatch("device.architecture"))
    );
    assert_eq!(
        check("driver_api", Value::Null),
        Err(HandshakeError::DriverApiMissing)
    );
    assert_eq!(
        check("driver_api", json!(13000)),
        Err(HandshakeError::DriverApiTooOld {
            required: 13050,
            actual: 13000
        })
    );
    assert_eq!(
        check("required_bytes", json!(999)),
        Err(HandshakeError::RequiredBelowMinimum {
            required_bytes: 999,
            min_memory_bytes: 1000
        })
    );
    assert_eq!(
        check("free_bytes", json!(1999)),
        Err(HandshakeError::InsufficientMemory {
            required_bytes: 2000,
            total_bytes: 32000,
            free_bytes: 1999
        })
    );
    assert_eq!(
        check("total_bytes", json!(1999)),
        Err(HandshakeError::FreeExceedsTotal {
            free_bytes: 30000,
            total_bytes: 1999
        })
    );
    assert_eq!(
        check("free_bytes", json!(32001)),
        Err(HandshakeError::FreeExceedsTotal {
            free_bytes: 32001,
            total_bytes: 32000
        })
    );
    let mut small = ready_device();
    small["total_bytes"] = json!(1999);
    small["free_bytes"] = json!(1500);
    assert_eq!(
        ready(&ready_json(small)).check(&load, &descriptor),
        Err(HandshakeError::InsufficientMemory {
            required_bytes: 2000,
            total_bytes: 1999,
            free_bytes: 1500
        })
    );
}

#[test]
fn ready_check_rechecks_the_load() {
    let descriptor = cuda();
    let mut load_value = load_json(gpu_selector());
    load_value["protocol_version"] = json!(2);
    let load = load(&load_value);
    let mut ready_value = ready_json(ready_device());
    ready_value["protocol_version"] = json!(2);
    assert_eq!(
        ready(&ready_value).check(&load, &descriptor),
        Err(HandshakeError::UnsupportedProtocolVersion(2))
    );
}

#[test]
fn ready_driver_api_may_be_null_without_descriptor_minimum() {
    let rocm = descriptor(json!({
        "backend": "rocm", "device_name": "AMD Radeon", "architecture": "gfx1100",
        "min_memory_bytes": 1000
    }));
    let load = load(&load_json(json!({"ordinal": 1, "uuid": "rocm-stable-1"})));
    load.check(&rocm).unwrap();
    let mut device = ready_device();
    device["uuid"] = json!("rocm-stable-1");
    device["device_name"] = json!("AMD Radeon");
    device["architecture"] = json!("gfx1100");
    device["driver_api"] = Value::Null;
    ready(&ready_json(device)).check(&load, &rocm).unwrap();
}

#[test]
fn ready_device_presence_must_match() {
    let gpu_load = load(&load_json(gpu_selector()));
    assert_eq!(
        ready(&ready_json(Value::Null)).check(&gpu_load, &cuda()),
        Err(HandshakeError::Mismatch("device"))
    );
    let cpu_load = load(&load_json(Value::Null));
    assert_eq!(
        ready(&ready_json(ready_device())).check(&cpu_load, &cpu()),
        Err(HandshakeError::Mismatch("device"))
    );
}

#[test]
fn ready_image_digest_is_validated() {
    let mut ready_value = ready_json(Value::Null);
    ready_value["image_sha256"] = json!("AB".repeat(32));
    malformed_reply(&ready_value, "sha256");
}

#[test]
fn job_messages_round_trip_and_validate_ids() {
    let chat = json!({
        "type": "chat", "id": 1, "request_id": REQUEST_ID,
        "request": {"model": "qwen:text", "messages": []}
    });
    round_trips_request(&chat);
    let Request::Chat(job) = Request::decode(chat.to_string().as_bytes()).unwrap() else {
        panic!("expected chat");
    };
    job.check_body(&crate::ModelId::parse("qwen:text").unwrap())
        .unwrap();
    assert_eq!(
        job.check_body(&crate::ModelId::parse("qwen:other").unwrap()),
        Err(ProtocolError::InvalidRequestBody(
            "model is not the canonical ID"
        ))
    );

    let mut zero = chat.clone();
    zero["id"] = json!(0);
    assert!(Request::decode(zero.to_string().as_bytes()).is_err());

    for bad in [
        "not-a-uuid",
        "5F0C6A52-3B1E-4D7A-9C2F-0E8D4B6A1C3F",
        "5f0c6a523b1e4d7a9c2f0e8d4b6a1c3f",
    ] {
        let mut value = chat.clone();
        value["request_id"] = json!(bad);
        malformed_request(&value, "request_id");
    }

    for body in [json!([]), json!({"messages": []})] {
        let mut value = chat.clone();
        value["request"] = body;
        let Request::Chat(job) = Request::decode(value.to_string().as_bytes()).unwrap() else {
            panic!("expected chat");
        };
        assert!(
            job.check_body(&crate::ModelId::parse("qwen:text").unwrap())
                .is_err()
        );
    }

    round_trips_request(&json!({"type": "cancel", "id": 3}));
    round_trips_request(&json!({"type": "shutdown"}));
}

#[test]
fn job_sequence_requires_increasing_ids() {
    let mut sequence = JobSequence::default();
    let id = |n| JobId::new(n).unwrap();
    sequence.admit(id(1)).unwrap();
    sequence.admit(id(5)).unwrap();
    assert_eq!(
        sequence.admit(id(5)),
        Err(ProtocolError::NonMonotonicId {
            last: id(5),
            received: id(5)
        })
    );
    assert_eq!(
        sequence.admit(id(2)),
        Err(ProtocolError::NonMonotonicId {
            last: id(5),
            received: id(2)
        })
    );
    assert_eq!(sequence.last(), Some(id(5)));
    assert!(JobId::new(0).is_none());
}

#[test]
fn replies_round_trip() {
    for value in [
        json!({"type": "counted", "id": 1, "tokens": 12}),
        json!({"type": "started", "id": 1}),
        json!({"type": "delta", "id": 1, "text": "hi"}),
        json!({
            "type": "finished", "id": 1, "finish_reason": "length",
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}
        }),
        json!({"type": "error", "id": 0, "kind": "unavailable", "message": "no device"}),
        json!({"type": "error", "id": 2, "kind": "context_length", "message": "too long"}),
        json!({"type": "stopped"}),
    ] {
        round_trips_reply(&value);
    }
    let error = br#"{"type":"error","id":0,"kind":"internal","message":"x"}"#;
    let Reply::Error(error) = Reply::decode(error).unwrap() else {
        panic!("expected error");
    };
    assert_eq!(error.id, ReplyId::Load);
    malformed_reply(
        &json!({"type": "error", "id": 1, "kind": "oops", "message": "x"}),
        "unknown variant",
    );
    malformed_reply(&json!({"type": "started", "id": 0}), "invalid value");
}

#[test]
fn usage_and_finish_reason_are_validated() {
    let usage = |p, c, t| Usage {
        prompt_tokens: p,
        completion_tokens: c,
        total_tokens: t,
    };
    assert!(usage(3, 4, 7).check().is_ok());
    assert_eq!(
        usage(3, 4, 8).check(),
        Err(ProtocolError::InvalidUsage(usage(3, 4, 8)))
    );
    assert!(usage(u32::MAX, 1, 0).check().is_err());
    malformed_reply(
        &json!({
            "type": "finished", "id": 1, "finish_reason": "truncated",
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        }),
        "unknown variant",
    );
}

#[test]
fn framing_limits_are_enforced() {
    let oversized = vec![b' '; MAX_MESSAGE_BYTES + 1];
    assert_eq!(
        Request::decode(&oversized),
        Err(ProtocolError::TooLarge {
            bytes: MAX_MESSAGE_BYTES + 1
        })
    );
    assert!(matches!(
        Reply::decode(b"{\"type\":\"stopped\"}\n"),
        Err(ProtocolError::Malformed(_))
    ));
    malformed(b"[]", "");
    let big = Reply::Delta {
        id: JobId::new(1).unwrap(),
        text: "x".repeat(MAX_MESSAGE_BYTES),
    };
    assert!(matches!(big.encode(), Err(ProtocolError::TooLarge { .. })));
}

/// Inserts `"key":value,` right after the opening brace of `object`.
fn with_leading_duplicate(object: &Value, key: &str, value: &Value) -> Vec<u8> {
    let text = object.to_string();
    format!("{{\"{key}\":{value},{}", &text[1..]).into_bytes()
}

#[test]
fn duplicate_envelope_and_handshake_fields_are_rejected() {
    let load_value = load_json(gpu_selector());
    for (key, value) in [
        ("type", json!("load")),
        ("type", json!("shutdown")),
        ("engine_id", json!("ninfer-test")),
        ("weights_id", json!(WEIGHTS)),
        ("device", Value::Null),
    ] {
        let line = with_leading_duplicate(&load_value, key, &value);
        assert!(
            matches!(Request::decode(&line), Err(ProtocolError::Malformed(_))),
            "{key}"
        );
    }

    let ready_value = ready_json(ready_device());
    for (key, value) in [
        ("type", json!("ready")),
        ("device", Value::Null),
        ("image_sha256", Value::Null),
        ("context", json!(8192)),
    ] {
        let line = with_leading_duplicate(&ready_value, key, &value);
        assert!(
            matches!(Reply::decode(&line), Err(ProtocolError::Malformed(_))),
            "{key}"
        );
    }

    let device = with_leading_duplicate(&ready_device(), "uuid", &json!(CUDA_UUID));
    let mut line = ready_json(Value::Null).to_string().into_bytes();
    let null_device = b"\"device\":null";
    let at = line
        .windows(null_device.len())
        .position(|window| window == null_device)
        .unwrap();
    line.splice(at + b"\"device\":".len()..at + null_device.len(), device);
    assert!(matches!(
        Reply::decode(&line),
        Err(ProtocolError::Malformed(_))
    ));

    let chat = json!({
        "type": "chat", "id": 1, "request_id": REQUEST_ID,
        "request": {"model": "qwen:text"}
    });
    for (key, value) in [
        ("id", json!(2)),
        ("request_id", json!(REQUEST_ID)),
        ("type", json!("count")),
    ] {
        let line = with_leading_duplicate(&chat, key, &value);
        assert!(
            matches!(Request::decode(&line), Err(ProtocolError::Malformed(_))),
            "{key}"
        );
    }
    let started = with_leading_duplicate(&json!({"type": "started", "id": 1}), "id", &json!(1));
    assert!(matches!(
        Reply::decode(&started),
        Err(ProtocolError::Malformed(_))
    ));
}

#[test]
fn malformed_uuids_are_rejected() {
    let valid = REQUEST_ID;
    let mut misplaced = valid.as_bytes().to_vec();
    misplaced.swap(8, 9);
    let misplaced = String::from_utf8(misplaced).unwrap();
    let long = format!("{valid}0");
    let non_ascii = format!("{}é", &valid[..34]);
    for bad in [
        "",
        &valid[..35],
        long.as_str(),
        misplaced.as_str(),
        "5f0c6a52-3b1e-4d7a-9c2f-0e8d4b6a1c3g",
        "5f0c6a52_3b1e_4d7a_9c2f_0e8d4b6a1c3f",
        "{5f0c6a52-3b1e-4d7a-9c2f-0e8d4b6a1c}",
        non_ascii.as_str(),
    ] {
        assert!(RequestId::parse(bad).is_err(), "{bad:?}");
    }
    assert!(RequestId::parse(valid).is_ok());

    let cuda_uuid = |value: &str| DeviceUuid::parse(value).unwrap().is_cuda_stable();
    assert!(cuda_uuid(CUDA_UUID));
    assert!(!cuda_uuid(&format!("GPU-{long}")));
    assert!(!cuda_uuid(&format!("GPU-{misplaced}")));
    assert!(!cuda_uuid("GPU-"));
}

#[test]
fn missing_nullable_and_extra_payload_fields_are_rejected() {
    let mut selector = gpu_selector();
    selector.as_object_mut().unwrap().remove("uuid");
    malformed_request(&load_json(selector), "missing field `uuid`");

    for value in [
        json!({"type": "cancel", "id": 1, "reason": "x"}),
        json!({"type": "chat", "id": 1, "request_id": REQUEST_ID, "request": {}, "stream": true}),
    ] {
        malformed_request(&value, "unknown field");
    }
    for value in [
        json!({"type": "stopped", "code": 0}),
        json!({"type": "started", "id": 1, "at": 0}),
        json!({"type": "delta", "id": 1, "text": "x", "logprobs": []}),
        json!({"type": "counted", "id": 1, "tokens": 1, "extra": 1}),
        json!({"type": "error", "id": 0, "kind": "internal", "message": "x", "detail": {}}),
        json!({
            "type": "finished", "id": 1, "finish_reason": "stop",
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cached": 0}
        }),
    ] {
        malformed_reply(&value, "unknown field");
    }
    malformed_request(
        &json!({"type": "chat", "id": 1, "request_id": REQUEST_ID}),
        "missing field `request`",
    );
    malformed_reply(
        &json!({"type": "counted", "id": 1}),
        "missing field `tokens`",
    );
}
