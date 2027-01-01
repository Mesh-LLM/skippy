//! `--describe` runs as a process without a device, model or network.
#![cfg(feature = "ninfer-cuda")]

use std::process::{Command, Stdio};

/// The file holds only a truncated preamble, so the load ends before any CUDA work.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn stdio_refuses_a_file_that_is_not_the_model() {
    use std::io::Write;

    let directory = tempfile::tempdir().unwrap();
    let model = directory.path().join("model.ninfer");
    std::fs::write(&model, b"NINFER\0\x03not-a-directory").unwrap();
    let load = serde_json::json!({
        "type": "load",
        "protocol_version": 1,
        "engine_id": "ninfer-qwen38-27b-nvfp4-rtx5090",
        "profile": "mtp4",
        "model_path": model.to_str().unwrap(),
        "model_id": skippy_engine_ninfer::ninfer::MODEL_ID,
        "weights_id": skippy_engine_ninfer::ninfer::WEIGHTS_ID,
        "context": 4096,
        "device": {"ordinal": 0, "uuid": "GPU-01234567-89ab-cdef-0123-456789abcdef"},
    });
    let mut child = Command::new(env!("CARGO_BIN_EXE_skippy-engine-ninfer"))
        .arg("--stdio")
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    writeln!(stdin, "{load}").unwrap();
    drop(stdin);
    let output = child.wait_with_output().unwrap();
    assert!(!output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    let reply: serde_json::Value = serde_json::from_str(stdout.trim_end()).unwrap();
    assert_eq!(reply["type"], "error");
    assert_eq!(reply["id"], 0);
    assert_eq!(reply["kind"], "unavailable");
    assert!(!stdout.contains("model.ninfer"), "{stdout}");
}

#[test]
fn describe_prints_the_descriptor_offline() {
    let output = Command::new(env!("CARGO_BIN_EXE_skippy-engine-ninfer"))
        .arg("--describe")
        .env_clear()
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(output.status.success());
    let expected = format!(
        "{}\n",
        skippy_engine_ninfer::engine::DESCRIPTOR_JSON.trim_end()
    );
    assert_eq!(String::from_utf8(output.stdout).unwrap(), expected);
}

#[test]
fn unknown_mode_is_a_usage_error() {
    let status = Command::new(env!("CARGO_BIN_EXE_skippy-engine-ninfer"))
        .arg("--serve")
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(2));
}
