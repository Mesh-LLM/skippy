use super::*;
use crate::{Descriptor, DescriptorError, ProtocolError, Reply, Request};

const WEIGHTS: &str = "sha256:74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82";
const CUDA_UUID: &str = "GPU-0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0";
const REQUEST_ID: &str = "5f0c6a52-3b1e-4d7a-9c2f-0e8d4b6a1c3f";

fn descriptor_json(format: &str, models: &str, hardware: &str, capabilities: &str) -> String {
    format!(
        r#"{{"schema_version":1,"protocol_version":1,"id":"ninfer-test","format":{format},"models":{models},"hardware":{hardware},"profiles":["mtp4"],"default_profile":"mtp4","max_context":40960,"max_output_tokens":513,"capabilities":{capabilities},"priority":1}}"#
    )
}

const FORMAT: &str = r#"{"id":"ninfer-v3","magic_hex":"4e494e4645520003"}"#;
const HARDWARE: &str = r#"{"backend":"cpu","min_memory_bytes":0}"#;
const CAPABILITIES: &str = r#"["chat","completion","count","stream","greedy"]"#;

fn models() -> String {
    format!(r#"[{{"model_id":"qwen:text","weights_id":"{WEIGHTS}"}}]"#)
}

fn descriptor_malformed(json: &str) {
    match Descriptor::from_json(json.as_bytes()) {
        Err(DescriptorError::Malformed(_)) => {}
        other => panic!("expected malformed descriptor for {json}, got {other:?}"),
    }
}

fn request_malformed(json: &str) {
    match Request::decode(json.as_bytes()) {
        Err(ProtocolError::Malformed(_)) => {}
        other => panic!("expected malformed request for {json}, got {other:?}"),
    }
}

fn reply_malformed(json: &str) {
    match Reply::decode(json.as_bytes()) {
        Err(ProtocolError::Malformed(_)) => {}
        other => panic!("expected malformed reply for {json}, got {other:?}"),
    }
}

fn load_json(device: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("qwen.ninfer");
    let path = serde_json::to_string(path.to_str().unwrap()).unwrap();
    format!(
        r#"{{"type":"load","protocol_version":1,"engine_id":"ninfer-test","profile":"mtp4","model_path":{path},"model_id":"qwen:text","weights_id":"{WEIGHTS}","context":8192,"device":{device}}}"#
    )
}

fn chat_json(request: &str) -> String {
    format!(r#"{{"type":"chat","id":1,"request_id":"{REQUEST_ID}","request":{request}}}"#)
}

fn ready_json(device: &str) -> String {
    format!(
        r#"{{"type":"ready","protocol_version":1,"engine_id":"ninfer-test","profile":"mtp4","model_id":"qwen:text","weights_id":"{WEIGHTS}","context":8192,"device":{device},"image_sha256":null}}"#
    )
}

#[test]
fn descriptor_with_object_maps_and_string_enums_parses() {
    let json = descriptor_json(FORMAT, &models(), HARDWARE, CAPABILITIES);
    Descriptor::from_json(json.as_bytes()).unwrap();
}

#[test]
fn descriptor_rejects_positional_arrays_for_objects() {
    let weights = format!(r#"[["qwen:text","{WEIGHTS}"]]"#);
    descriptor_malformed(&descriptor_json(
        r#"["ninfer-v3","4e494e4645520003"]"#,
        &models(),
        HARDWARE,
        CAPABILITIES,
    ));
    descriptor_malformed(&descriptor_json(FORMAT, &weights, HARDWARE, CAPABILITIES));
    descriptor_malformed(&descriptor_json(
        FORMAT,
        &models(),
        r#"["cpu",null,null,null,0]"#,
        CAPABILITIES,
    ));
    descriptor_malformed(&format!(
        "[{}]",
        descriptor_json(FORMAT, &models(), HARDWARE, CAPABILITIES)
    ));
}

#[test]
fn descriptor_rejects_tagged_object_enums() {
    descriptor_malformed(&descriptor_json(
        FORMAT,
        &models(),
        r#"{"backend":{"cpu":null},"min_memory_bytes":0}"#,
        CAPABILITIES,
    ));
    descriptor_malformed(&descriptor_json(
        FORMAT,
        &models(),
        HARDWARE,
        r#"[{"chat":null},"completion","count","stream","greedy"]"#,
    ));
}

#[test]
fn descriptor_rejects_duplicate_keys_and_trailing_data() {
    let valid = descriptor_json(FORMAT, &models(), HARDWARE, CAPABILITIES);
    descriptor_malformed(&valid.replacen(r#""priority":1"#, r#""priority":1,"priority":2"#, 1));
    descriptor_malformed(&valid.replacen(
        r#""priority":1"#,
        r#""priority":1,"pr\u0069ority":2"#,
        1,
    ));
    descriptor_malformed(&descriptor_json(
        r#"{"id":"ninfer-v3","id":"ninfer-v3","magic_hex":"4e494e4645520003"}"#,
        &models(),
        HARDWARE,
        CAPABILITIES,
    ));
    descriptor_malformed(&format!("{valid} {{}}"));
}

#[test]
fn request_accepts_nested_bodies_with_arrays_and_numbers() {
    let body = r#"{"model":"qwen:text","messages":[{"role":"user","content":"hi"}],"seed":18446744073709551615,"temperature":-0.0,"stop":null}"#;
    assert!(matches!(
        Request::decode(chat_json(body).as_bytes()).unwrap(),
        Request::Chat(_)
    ));
    let device = format!(r#"{{"ordinal":1,"uuid":"{CUDA_UUID}"}}"#);
    Request::decode(load_json(&device).as_bytes()).unwrap();
    Request::decode(load_json("null").as_bytes()).unwrap();
}

#[test]
fn request_rejects_non_contract_shapes() {
    request_malformed(r#"[]"#);
    request_malformed(r#"{"type":{"shutdown":null}}"#);
    request_malformed(r#"{"type":["shutdown"]}"#);
    request_malformed(&load_json(&format!(r#"[1,"{CUDA_UUID}"]"#)));
    request_malformed(r#"{"type":"shutdown"} x"#);
}

#[test]
fn request_rejects_duplicate_keys_at_any_depth() {
    request_malformed(r#"{"type":"shutdown","type":"shutdown"}"#);
    request_malformed(r#"{"type":"shutdown","t\u0079pe":"shutdown"}"#);
    request_malformed(&chat_json(r#"{"model":"qwen:text","model":"qwen:text"}"#));
    request_malformed(&chat_json(
        r#"{"model":"qwen:text","messages":[{"role":"user","role":"system"}]}"#,
    ));
}

#[test]
fn reply_rejects_non_contract_shapes() {
    reply_malformed(
        r#"{"type":"finished","id":1,"finish_reason":{"stop":null},"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#,
    );
    reply_malformed(r#"{"type":"finished","id":1,"finish_reason":"stop","usage":[1,1,2]}"#);
    reply_malformed(r#"{"type":"error","id":1,"kind":{"internal":null},"message":"x"}"#);
    reply_malformed(&ready_json(&format!(
        r#"[1,"{CUDA_UUID}","NVIDIA","sm_120",null,1,1,1]"#
    )));
    reply_malformed(r#"{"type":"stopped","type":"stopped"}"#);
    reply_malformed(r#"{"type":"stopped"}{}"#);
}

#[test]
fn reply_accepts_contract_shapes() {
    Reply::decode(
        br#"{"type":"finished","id":1,"finish_reason":"stop","usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#,
    )
    .unwrap();
    Reply::decode(ready_json("null").as_bytes()).unwrap();
}

#[test]
fn nesting_beyond_the_limit_is_rejected() {
    let deep = format!("{}{}", "[".repeat(MAX_DEPTH + 1), "]".repeat(MAX_DEPTH + 1));
    assert!(check(deep.as_bytes(), &Shape::Any).is_err());
    let shallow = format!("{}{}", "[".repeat(MAX_DEPTH), "]".repeat(MAX_DEPTH));
    check(shallow.as_bytes(), &Shape::Any).unwrap();
}
