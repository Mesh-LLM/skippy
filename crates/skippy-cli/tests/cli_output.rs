//! Exercise the standalone command's output streams without loading a model.
#[test]
fn invalid_serving_settings_preserve_the_explanation() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
        .args(["serve", "--model", "missing.gguf", "--threads", "many"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains("threads"), "{error}");
    assert!(error.contains("expected an unsigned integer"), "{error}");
}

#[test]
fn serve_rejects_an_explicit_checkpoint_before_resolving_it() {
    let temp = tempfile::tempdir().unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
        .env("HF_HOME", temp.path())
        .env("HF_ENDPOINT", "http://127.0.0.1:1")
        .args([
            "--output",
            "human",
            "serve",
            "--model",
            "owner/repo/model.safetensors.index.json",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(
        error.contains("Convert the SafeTensors checkpoint to GGUF"),
        "{error}"
    );
    assert!(!error.contains("Checking local model cache"), "{error}");
}

#[test]
fn serve_refuses_a_ninfer_file_before_resolving_it() {
    let temp = tempfile::tempdir().unwrap();
    for selection in [
        ["--model", "owner/repo@main:model.ninfer"],
        ["--model-path", "/models/model.ninfer"],
    ] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
            .env("HF_HOME", temp.path())
            .env("HF_ENDPOINT", "http://127.0.0.1:1")
            .args(["--output", "human", "serve"])
            .args(selection)
            .output()
            .unwrap();

        assert!(!output.status.success());
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(
            error.contains("separately installed Skippy engine"),
            "{error}"
        );
        assert!(!error.contains("Checking local model cache"), "{error}");
    }
}

#[test]
fn receipt_rejects_residency_before_model_resolution() {
    for residency in [
        &["--on-demand"][..],
        &["--residency-budget-bytes", "1073741824"][..],
        &["--idle-evict-secs", "60"][..],
    ] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
            .env("HF_ENDPOINT", "http://127.0.0.1:1")
            .args([
                "--output",
                "jsonl",
                "serve",
                "--model",
                "owner/repo",
                "--native-startup-receipt",
            ])
            .args(residency)
            .output()
            .unwrap();
        let event = terminal_jsonl_error(&output);
        let error = event["data"]["message"].as_str().unwrap();
        assert!(error.contains("one eagerly loaded local model"), "{error}");
    }
}

#[test]
fn receipt_rejects_non_llama_backends_before_loading() {
    let temp = tempfile::tempdir().unwrap();
    let onnx = temp.path().join("mobilenetv2-12.onnx");
    std::fs::write(&onnx, b"fixture").unwrap();
    let whisper = temp.path().join("whisper.bin");
    let header: [u32; 11] = [0x6767_6d6c, 51_864, 1500, 512, 8, 6, 448, 512, 8, 6, 80];
    let bytes: Vec<_> = header.into_iter().flat_map(u32::to_le_bytes).collect();
    std::fs::write(&whisper, bytes).unwrap();

    for (path, backend) in [(onnx, "ONNX"), (whisper, "Whisper")] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
            .args([
                "--output",
                "jsonl",
                "serve",
                "--native-startup-receipt",
                "--model-path",
            ])
            .arg(path)
            .output()
            .unwrap();
        let event = terminal_jsonl_error(&output);
        let error = event["data"]["message"].as_str().unwrap();
        assert!(
            error.contains(&format!("unavailable for {backend} serving")),
            "{error}"
        );
    }
}

#[test]
fn effective_serving_config_is_json_without_loading_a_runtime_or_model() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("stage.json");
    std::fs::write(
        &config,
        serde_json::to_vec(&skippy_config::example_config()).unwrap(),
    )
    .unwrap();
    let settings = temp.path().join("serve.toml");
    std::fs::write(
        &settings,
        "[distributed]\nconfig = 'stage.json'\n[execution]\nthreads = 3\n[sampling]\ntemperature = 0.4\n[model]\nmlock = true\n",
    )
    .unwrap();
    for transport in [None, Some("binary")] {
        let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"));
        command
            .env_remove("SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR")
            .env_remove("SKIPPY_SERVE_THREADS")
            .env_remove("SKIPPY_SERVE_TEMPERATURE")
            .args(["--runtime-release", "999.999.999-test", "--runtime-cache"])
            .arg(temp.path().join("empty-runtime-cache"))
            .args(["serve", "--settings"])
            .arg(&settings)
            .args(["--mlock=false", "--print-effective-config"]);
        if let Some(transport) = transport {
            command.args(["--stage-transport", transport]);
        }
        let output = command.output().unwrap();
        assert!(output.status.success(), "{:?}", output);
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(report["resolution_phase"], "before-model-load");
        assert_eq!(report["stage"]["mlock"], false);
        assert_eq!(report["execution"]["threads"], 3);
        let temperature = report["frontend"]["request_defaults"]["temperature"]
            .as_f64()
            .unwrap();
        assert!((temperature - 0.4).abs() < 1e-6);
        assert_eq!(report["sources"]["mlock"], "cli");
        assert_eq!(report["options"]["telemetry-level"], "summary");
        assert_eq!(report["sources"]["telemetry-level"], "automatic/default");
        assert!(report["overrides"].get("telemetry-level").is_none());
    }
}

#[test]
fn example_config_is_one_json_document_on_stdout() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
        .arg("example-config")
        .output()
        .expect("start standalone command");
    assert!(output.status.success(), "{:?}", output);
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .lines()
            .all(|line| line.starts_with("⚠ ")),
        "{:?}",
        output.stderr
    );
    let config: skippy_protocol::StageConfig =
        serde_json::from_slice(&output.stdout).expect("stdout contains only stage config JSON");
    assert!(!config.stage_id.is_empty());
}

#[cfg(feature = "dynamic-native-runtime")]
#[test]
fn standalone_rejects_missing_runtime_before_reading_stage_config() {
    let temp = tempfile::tempdir().unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
        .env_remove("SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR")
        .args([
            "--output",
            "human",
            "--runtime-release",
            "999.999.999-test",
            "--runtime-cache",
        ])
        .arg(temp.path())
        .args(["serve", "--config", "/nonexistent/skippy-stage.json"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(
        error.contains("no compatible local Skippy runtime"),
        "{error}"
    );
    assert!(!error.contains("load stage config"), "{error}");
    assert!(std::fs::read_dir(temp.path()).unwrap().next().is_none());
}

/// A verified CPU runtime for this machine, of release `999.999.999-test`.
fn write_cpu_runtime(dir: &std::path::Path) -> skippy_native_runtime::NativeRuntimeManifest {
    std::fs::create_dir_all(dir.join("lib")).unwrap();
    std::fs::write(dir.join("lib/runtime.bin"), b"fixture, never executed").unwrap();
    let profile = skippy_runtime_install::host_runtime_profile();
    let manifest: skippy_native_runtime::NativeRuntimeManifest = serde_json::from_value(
        serde_json::json!({"schema_version": 2, "runtime": {
            "id": "standalone-test-runtime", "release_version": "999.999.999-test",
            "skippy_abi": skippy_runtime_install::current_skippy_abi_version(),
            "platform": {"os": profile.os, "arch": profile.arch, "min_glibc": profile.glibc_version},
            "backend": {"kind": "cpu"}, "libraries": ["lib/runtime.bin"]
        }})
    ).unwrap();
    manifest.write_to_dir(dir).unwrap();
    manifest
}

#[test]
fn standalone_selection_uses_verified_bundle_and_rejects_abi_mismatch() {
    use skippy_api::native_runtime::{NativeRuntimeOptions, local_native_runtime_plan};
    let temp = tempfile::tempdir().unwrap();
    let bundle = temp.path().join("runtime");
    let mut manifest = write_cpu_runtime(&bundle);
    let args = NativeRuntimeOptions {
        bundle_dirs: vec![bundle.clone()],
        cache_dir: Some(temp.path().join("empty-cache")),
        release: Some("999.999.999-test".into()),
        selection: Some("cpu".into()),
    };
    let plan = local_native_runtime_plan(&args).unwrap();
    assert_eq!(
        plan.root.canonicalize().unwrap(),
        bundle.canonicalize().unwrap()
    );
    assert_eq!(plan.native_runtime_id, "standalone-test-runtime");
    assert_eq!(plan.libraries.len(), 1);
    #[cfg(feature = "dynamic-native-runtime")]
    {
        // A digest-valid non-library reaches the loader, then fails before model access.
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
            .arg("--runtime-bundle")
            .arg(&bundle)
            .env_remove("SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR")
            .args([
                "--output",
                "human",
                "--runtime-release",
                "999.999.999-test",
                "--runtime-cache",
            ])
            .arg(temp.path().join("empty-cache"))
            .args(["serve", "--config", "/nonexistent/skippy-stage.json"])
            .output()
            .unwrap();
        assert!(!output.status.success());
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(
            error.contains("load Skippy runtime standalone-test-runtime"),
            "{error}"
        );
        assert!(!error.contains("load stage config"), "{error}");
    }
    manifest.runtime.skippy_abi = "0.0.0".into();
    manifest.write_to_dir(&bundle).unwrap();
    assert!(
        local_native_runtime_plan(&args)
            .unwrap_err()
            .to_string()
            .contains("no compatible local Skippy runtime")
    );
}

#[test]
fn legacy_import_is_not_a_subcommand() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
        .args(["runtime", "import-legacy"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("unrecognized subcommand"));
}

#[test]
fn old_serve_commands_are_not_subcommands() {
    for command in ["serve-openai", "serve-binary"] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
            .arg(command)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("unrecognized subcommand"));
    }
}

#[test]
fn jsonl_error_is_terminal_versioned_event() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
        .args(["--output", "jsonl", "serve"])
        .output()
        .unwrap();
    let event = terminal_jsonl_error(&output);
    assert!(
        event["data"]["message"]
            .as_str()
            .unwrap()
            .contains("provide --model")
    );
}

fn terminal_jsonl_error(output: &std::process::Output) -> serde_json::Value {
    assert!(!output.status.success());
    assert!(output.stderr.is_empty());
    let lines = output
        .stdout
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>();
    assert!(!lines.is_empty());
    let event: serde_json::Value = serde_json::from_slice(lines.last().unwrap()).unwrap();
    assert_eq!(event["schema_version"], 1);
    assert_eq!(event["sequence"], lines.len());
    assert_eq!(event["type"], "error");
    event
}

#[test]
fn jsonl_syntax_error_is_structured_too() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
        .args(["--output=jsonl", "serve", "--not-a-switch"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(output.stderr.is_empty());
    let event: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(event["type"], "error");
    assert!(
        event["data"]["message"]
            .as_str()
            .unwrap()
            .contains("unexpected argument")
    );
}

#[test]
fn recommended_models_have_human_and_json_presentations() {
    let root = tempfile::tempdir().unwrap();
    let entries = root
        .path()
        .join("skippy-catalog/meshllm/catalog/entries/test");
    std::fs::create_dir_all(&entries).unwrap();
    std::fs::write(entries.join("tiny.json"), serde_json::to_vec(&serde_json::json!({
        "schema_version": 1,
        "source_repo": "test/tiny-GGUF",
        "variants": {"tiny-Q4_K_M": {
            "source": {"repo": "test/tiny-GGUF", "revision": "main", "file": "tiny-Q4_K_M.gguf"},
            "curated": {"name": "Tiny Test", "size": "1GB", "description": "Offline fixture"}
        }}
    })).unwrap()).unwrap();
    std::fs::write(
        root.path()
            .join("skippy-catalog/meshllm/catalog/entries/.last_refresh"),
        b"",
    )
    .unwrap();
    let human = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
        .env("HF_HOME", root.path())
        .env_remove("SKIPPY_MODEL_CATALOG")
        .args(["--output", "human", "models", "recommended"])
        .output()
        .unwrap();
    assert!(human.status.success());
    assert!(String::from_utf8_lossy(&human.stdout).contains("• Tiny Test  1GB"));
    let default = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
        .env("HF_HOME", root.path())
        .env_remove("SKIPPY_MODEL_CATALOG")
        .args(["models", "recommended"])
        .output()
        .unwrap();
    assert!(default.status.success());
    assert_eq!(default.stdout, human.stdout);

    let json = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
        .env("HF_HOME", root.path())
        .env_remove("SKIPPY_MODEL_CATALOG")
        .args(["--output", "json", "models", "recommended"])
        .output()
        .unwrap();
    assert!(json.status.success());
    let models: serde_json::Value = serde_json::from_slice(&json.stdout).unwrap();
    assert_eq!(models["source"], "catalog");
    assert_eq!(models["results"][0]["name"], "Tiny Test");
    assert_eq!(models["results"][0]["type"], "gguf");
    assert!(models["results"][0]["capabilities"].is_object());
    assert!(
        models["results"][0]["show"]
            .as_str()
            .unwrap()
            .starts_with("skippy models show ")
    );
    let flag_json = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
        .env("HF_HOME", root.path())
        .env_remove("SKIPPY_MODEL_CATALOG")
        .args(["models", "recommended", "--json"])
        .output()
        .unwrap();
    assert!(flag_json.status.success());
    assert_eq!(
        models,
        serde_json::from_slice::<serde_json::Value>(&flag_json.stdout).unwrap()
    );
}

#[test]
fn runtime_uses_shared_mesh_cache_override_without_loading_native_code() {
    let dir = tempfile::tempdir().unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
        .env("SKIPPY_NATIVE_RUNTIME_CACHE_DIR", dir.path().join("empty"))
        .args(["doctor"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{:?}", output);
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        report["runtime_cache"],
        dir.path().join("empty").to_string_lossy().as_ref()
    );
    assert!(std::fs::read_dir(dir.path()).unwrap().next().is_none());
}

#[test]
fn doctor_names_a_gpu_that_the_selected_runtime_leaves_unused() {
    let temp = tempfile::tempdir().unwrap();
    let release = "999.999.999-test";
    write_cpu_runtime(&temp.path().join(release).join("standalone-test-runtime"));
    let doctor = |options: &[&str]| {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
            .env_remove("SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR")
            // Declares an AMD GPU, so the test does not depend on the machine.
            .env("SKIPPY_ROCM_GPU_ARCHES", "gfx1100")
            .args(["--runtime-release", release, "--runtime-cache"])
            .arg(temp.path())
            .args(options)
            .output()
            .unwrap();
        assert!(output.status.success(), "{:?}", output);
        String::from_utf8(output.stdout).unwrap()
    };
    let report = |options: &[&str]| -> serde_json::Value {
        let report: serde_json::Value = serde_json::from_str(&doctor(options)).unwrap();
        assert_eq!(report["native_runtime"]["id"], "standalone-test-runtime");
        report
    };

    let warned = report(&["doctor"]);
    let warning = warned["unused_gpu"].as_str().unwrap();
    assert!(warning.contains("rocm"), "{warning}");
    let human = doctor(&["--output", "human", "doctor"]);
    assert!(human.contains("using the cpu runtime instead"), "{human}");

    // Choosing the CPU runtime is not a mistake to point out.
    let chosen = report(&["--runtime-selection", "cpu", "doctor"]);
    assert!(chosen["unused_gpu"].is_null(), "{chosen}");
}

#[test]
fn models_list_uses_hugging_face_cache_without_native_runtime_or_network() {
    let root = tempfile::tempdir().unwrap();
    let cache = root.path().join("models");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
        .env("HF_ENDPOINT", "http://127.0.0.1:1")
        .env("HF_HUB_CACHE", &cache)
        .args(["models", "installed", "--json"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(value["cache_dir"], cache.to_string_lossy().as_ref());
    assert_eq!(value["results"], serde_json::json!([]));
    assert!(cache.is_dir());
    let jsonl = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
        .env("HF_ENDPOINT", "http://127.0.0.1:1")
        .env("HF_HUB_CACHE", &cache)
        .args(["--output", "jsonl", "models", "installed"])
        .output()
        .unwrap();
    assert!(jsonl.status.success());
    assert!(jsonl.stderr.is_empty());
    let events = String::from_utf8(jsonl.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .collect::<Vec<_>>();
    let result = events.last().unwrap();
    assert_eq!(result["schema_version"], 1);
    assert_eq!(result["type"], "result");
    assert_eq!(result["data"], value);
}

#[test]
fn model_download_has_no_skippy_only_pin_flags() {
    let root = tempfile::tempdir().unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
        .env("HF_ENDPOINT", "http://127.0.0.1:1")
        .env("HF_HUB_CACHE", root.path())
        .args(["models", "download", "org/repo", "--sha256", "bad"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("unexpected argument"));
    assert!(!root.path().join("models--org--repo").exists());
}

/// Unix only: the usage records follow `HOME` and `XDG_CACHE_HOME` there,
/// while Windows always keeps them in the profile of the current user.
#[cfg(unix)]
#[test]
fn serving_a_cached_model_renews_its_cleanup_age() {
    let root = tempfile::tempdir().unwrap();
    let snapshot = root
        .path()
        .join("hub/models--org--model/snapshots/abcdef1234567890");
    std::fs::create_dir_all(&snapshot).unwrap();
    // The server finds the projector beside the weights by itself.
    for file in ["model-Q4_K_M.gguf", "mmproj-model-F16.gguf"] {
        std::fs::write(snapshot.join(file), b"GGUF fixture, never loaded").unwrap();
    }
    let skippy = |args: &[&str]| {
        std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
            .env("HF_ENDPOINT", "http://127.0.0.1:1")
            .env("HF_HUB_CACHE", root.path().join("hub"))
            .env("HOME", root.path())
            .env("XDG_CACHE_HOME", root.path().join("cache"))
            .env("SKIPPY_ANALYTICS", "0")
            .args(args)
            .output()
            .unwrap()
    };
    // The Whisper option stops the server once it has resolved the model and
    // before it needs a native runtime.
    let serve = || {
        let output = skippy(&["serve", "--model", "org/model:Q4_K_M", "--speech-lanes=1"]);
        let text = [output.stdout, output.stderr].concat();
        let text = String::from_utf8_lossy(&text);
        assert!(text.contains("apply only to Whisper"), "{text}");
    };
    let cleanup = || -> serde_json::Value {
        let output = skippy(&["models", "cleanup", "--unused-since", "30d", "--json"]);
        serde_json::from_slice(&output.stdout).unwrap()
    };

    serve();
    let records = cleanup()["mesh_cache_dir"].as_str().unwrap().to_owned();
    for record in std::fs::read_dir(records).unwrap() {
        let record = record.unwrap().path();
        // The same record as a download made long ago.
        let mut usage: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&record).unwrap()).unwrap();
        usage["mesh_managed"] = true.into();
        usage["managed_paths"] = serde_json::json!([usage["primary_path"]]);
        usage["last_used_at"] = "2020-01-01T00:00:00Z".into();
        std::fs::write(&record, usage.to_string()).unwrap();
    }
    let old = cleanup();
    assert_eq!(old["plan"]["candidates"].as_array().unwrap().len(), 2);

    serve();
    let renewed = cleanup();
    assert_eq!(renewed["plan"]["candidates"], serde_json::json!([]));
    assert_eq!(renewed["plan"]["skipped_recent"], 2);
}

#[test]
fn model_delete_uses_mesh_preview_first_policy() {
    let root = tempfile::tempdir().unwrap();
    let repo = root.path().join("models--org--model");
    // One component per join: the CLI reports native separators, so a "/"
    // inside a component would never compare equal on Windows.
    let snapshot = repo.join("snapshots").join("abcdef1234567890");
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs/main"), b"abcdef1234567890").unwrap();
    let model = snapshot.join("model-Q4_K_M.gguf");
    std::fs::write(&model, b"GGUF fixture, never loaded").unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
        .env("HF_ENDPOINT", "http://127.0.0.1:1")
        .env("HF_HUB_CACHE", root.path())
        .args(["models", "delete", "org/model/model-Q4_K_M.gguf", "--json"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let preview: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(preview["dry_run"], true);
    assert_eq!(preview["paths"], serde_json::json!([model]));
    assert!(model.is_file());
}

#[test]
fn runtime_install_accepts_recommended_or_explicit_selection() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
        .args(["runtime", "install", "--help"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let help = String::from_utf8_lossy(&output.stdout);
    assert!(help.contains("[RUNTIME]"), "{help}");
}

#[test]
fn a_runtime_install_without_network_reports_the_download() {
    let temp = tempfile::tempdir().unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
        .env_remove("SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR")
        .env(
            "SKIPPY_NATIVE_RUNTIME_MANIFEST_URL",
            "http://127.0.0.1:1/manifest.json",
        )
        .args(["--output", "human", "--runtime-release", "999.999.999-test"])
        .arg("--runtime-cache")
        .arg(temp.path())
        .args(["runtime", "install"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(
        error.contains("could not install a native runtime"),
        "{error}"
    );
    assert!(error.contains("127.0.0.1:1/manifest.json"), "{error}");
    // Releases are public, so a GitHub login is not the way out.
    assert!(!error.contains("gh release download"), "{error}");
}

#[test]
fn a_damaged_cache_entry_is_named_on_stderr() {
    let dir = tempfile::tempdir().unwrap();
    let cache = dir.path().join("my cache");
    let release = "999.999.999-test";
    for id in ["damaged-runtime", "damaged one", "damaged$(id)", "-damaged"] {
        let entry = cache.join(release).join(id);
        std::fs::create_dir_all(&entry).unwrap();
        std::fs::write(entry.join("manifest.json"), "{").unwrap();
    }
    for (command, succeeds) in [
        (&["runtime", "list"][..], true),
        // The catalog is out of reach here, and the damage is named even so.
        (&["runtime", "list", "--available"], false),
        (&["doctor"], true),
        (&["runtime", "install"], false),
    ] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
            .env_remove("SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR")
            .env(
                "SKIPPY_NATIVE_RUNTIME_MANIFEST_URL",
                "http://127.0.0.1:1/manifest.json",
            )
            .args(["--runtime-release", release, "--runtime-cache"])
            .arg(&cache)
            .args(command)
            .output()
            .unwrap();
        assert_eq!(output.status.success(), succeeds, "{output:?}");
        let warnings = String::from_utf8_lossy(&output.stderr);
        for id in ["damaged-runtime", "\"damaged one\""] {
            let delete = format!(
                "skippy --runtime-cache \"{}\" runtime remove {id} --release {release}\n",
                cache.display()
            );
            assert!(warnings.contains(&delete), "{warnings}");
        }
        // No command is given for a name that a shell would not leave as it is.
        for id in ["damaged$(id)", "-damaged"] {
            let entry = cache.join(release).join(id);
            let named = format!("{} is damaged", entry.display());
            assert_eq!(warnings.matches(&named).count(), 1, "{warnings}");
            assert!(
                !warnings.contains(&format!("runtime remove {id}")),
                "{warnings}"
            );
        }
        assert_eq!(warnings.matches("remove that directory").count(), 2);
        // Programs that read stdout get the same JSON as before.
        if succeeds {
            let report = String::from_utf8(output.stdout).unwrap();
            serde_json::from_str::<serde_json::Value>(&report).unwrap();
            assert!(!report.contains("damaged-runtime"), "{report}");
        }
    }
}

/// Another runtime takes the place of the damaged one, so nothing fails: only
/// this message says that the choice was not the usual one.
#[test]
fn a_damaged_cache_entry_is_named_when_another_runtime_is_used() {
    let dir = tempfile::tempdir().unwrap();
    let release = "999.999.999-test";
    write_cpu_runtime(&dir.path().join(release).join("standalone-test-runtime"));
    for release in [release, "999.999.998-test"] {
        let damaged = dir.path().join(release).join("damaged-runtime");
        write_cpu_runtime(&damaged);
        std::fs::remove_dir_all(damaged.join("lib")).unwrap();
    }
    let commands: &[&[&str]] = &[
        &["doctor"],
        &["gpu-benchmark"],
        #[cfg(feature = "dynamic-native-runtime")]
        &["serve", "--config", "/nonexistent/skippy-stage.json"],
    ];
    for command in commands {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_skippy"))
            .env_remove("SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR")
            .args(["--output", "human", "--runtime-release", release])
            .arg("--runtime-cache")
            .arg(dir.path())
            .args(*command)
            .output()
            .unwrap();
        let warnings = String::from_utf8_lossy(&output.stderr);
        // Once, and without the entries of a release that is not in use.
        assert_eq!(warnings.matches("is damaged").count(), 1, "{warnings}");
        assert!(
            warnings.contains("runtime remove damaged-runtime --release 999.999.999-test"),
            "{warnings}"
        );
        // The healthy one was selected.
        let selected = [&output.stdout[..], &output.stderr].concat();
        let selected = String::from_utf8_lossy(&selected);
        assert!(
            selected.contains("standalone-test-runtime") || selected.contains("GPU benchmark"),
            "{selected}"
        );
    }
}

#[test]
fn a_damaged_bundle_next_to_the_program_is_named_and_left_out() {
    let dir = tempfile::tempdir().unwrap();
    let skippy = dir
        .path()
        .join(format!("skippy{}", std::env::consts::EXE_SUFFIX));
    std::fs::copy(env!("CARGO_BIN_EXE_skippy"), &skippy).unwrap();
    let bundle = dir.path().join("native-runtimes/damaged-bundle");
    std::fs::create_dir_all(&bundle).unwrap();
    std::fs::write(bundle.join("manifest.json"), "{").unwrap();
    let mut command = std::process::Command::new(&skippy);
    command
        .env_remove("SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR")
        .arg("--runtime-cache")
        .arg(dir.path().join("empty"))
        .args(["runtime", "list"]);
    // A process that another test forks during the copy holds the program open
    // for writing until it execs, and Linux refuses to start it meanwhile.
    let mut attempts = 0;
    let output = loop {
        match command.output() {
            Err(error)
                if error.kind() == std::io::ErrorKind::ExecutableFileBusy && attempts < 100 =>
            {
                attempts += 1;
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            output => break output.unwrap(),
        }
    };
    assert!(output.status.success(), "{output:?}");
    let listed: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(listed, serde_json::json!([]));
    let warnings = String::from_utf8_lossy(&output.stderr);
    assert!(warnings.contains("damaged-bundle"), "{warnings}");
    assert!(warnings.contains("left out"), "{warnings}");
}
