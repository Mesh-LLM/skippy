//! Runs the built `skippy-engine-table` binary over its stdio protocol.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

const WEIGHTS_ID: &str = "sha256:438ea11227c50861c49eab247de5f1c95c98f2ab0f34b0faaf3022fd38f31377";

/// Far below the 45 second limit after which a worker that is still retiring
/// is ended with a failure.
const PROMPT_EXIT: Duration = Duration::from_secs(10);

fn program() -> &'static str {
    env!("CARGO_BIN_EXE_skippy-engine-table")
}

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/english.sktbl")
}

struct Worker {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
}

impl Worker {
    fn spawn() -> Self {
        let mut child = Command::new(program())
            .arg("--stdio")
            .env_clear()
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let stdin = child.stdin.take();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            stdin,
            stdout,
        }
    }

    fn send(&mut self, message: &Value) {
        let stdin = self.stdin.as_mut().unwrap();
        writeln!(stdin, "{message}").unwrap();
        stdin.flush().unwrap();
    }

    fn receive(&mut self) -> Value {
        let mut line = String::new();
        self.stdout.read_line(&mut line).unwrap();
        assert!(line.ends_with('\n'), "unterminated reply {line:?}");
        serde_json::from_str(&line).unwrap()
    }

    fn receive_type(&mut self, kind: &str) -> Value {
        let reply = self.receive();
        assert_eq!(reply["type"], kind, "{reply}");
        reply
    }

    fn job(&mut self, kind: &str, id: u64, request: Value) {
        self.send(&json!({
            "type": kind,
            "id": id,
            "request_id": "6f1c2a1e-3f4b-4c8d-9a0e-1b2c3d4e5f60",
            "request": request,
        }));
    }

    /// Closes the input and returns whether the worker exited successfully.
    fn wait(mut self) -> bool {
        drop(self.stdin.take());
        self.exit()
    }

    /// Waits for the exit without closing the input.
    fn exit(&mut self) -> bool {
        let start = Instant::now();
        while start.elapsed() < PROMPT_EXIT {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status.success();
            }
            thread::sleep(Duration::from_millis(5));
        }
        self.child.kill().unwrap();
        self.child.wait().unwrap();
        panic!("the worker did not exit promptly");
    }
}

fn load_message(path: &Path, weights_id: &str) -> Value {
    json!({
        "type": "load",
        "protocol_version": 1,
        "engine_id": "table-example-cpu",
        "profile": "greedy",
        "model_path": path.to_str().unwrap(),
        "model_id": "table-example",
        "weights_id": weights_id,
        "context": 4096,
        "device": null,
    })
}

fn loaded() -> Worker {
    let mut worker = Worker::spawn();
    worker.send(&load_message(&fixture(), WEIGHTS_ID));
    let ready = worker.receive_type("ready");
    assert_eq!(ready["weights_id"], WEIGHTS_ID);
    assert_eq!(ready["model_id"], "table-example");
    assert_eq!(ready["context"], 4096);
    assert_eq!(ready["device"], Value::Null);
    assert_eq!(ready["image_sha256"], Value::Null);
    worker
}

/// Reads one generation to its end and returns the deltas and the finish.
fn generation(worker: &mut Worker, id: u64) -> (Vec<String>, Value) {
    assert_eq!(worker.receive_type("started")["id"], id);
    let mut deltas = Vec::new();
    loop {
        let reply = worker.receive();
        assert_eq!(reply["id"], id, "{reply}");
        match reply["type"].as_str() {
            Some("delta") => deltas.push(reply["text"].as_str().unwrap().to_owned()),
            Some("finished") => return (deltas, reply),
            _ => panic!("unexpected reply {reply}"),
        }
    }
}

fn usage(finished: &Value) -> (u64, u64, u64) {
    let usage = &finished["usage"];
    (
        usage["prompt_tokens"].as_u64().unwrap(),
        usage["completion_tokens"].as_u64().unwrap(),
        usage["total_tokens"].as_u64().unwrap(),
    )
}

#[test]
fn describe_prints_the_exact_descriptor() {
    let output = Command::new(program())
        .arg("--describe")
        .env_clear()
        .output()
        .unwrap();
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    assert_eq!(text.lines().count(), 1);
    assert!(text.ends_with('\n'));
    let actual: Value = serde_json::from_str(&text).unwrap();
    let expected: Value = serde_json::from_str(skippy_engine_table::DESCRIPTOR_JSON).unwrap();
    assert_eq!(actual, expected);
    assert_eq!(actual["priority"], 0);
}

#[test]
fn unknown_arguments_are_a_usage_error() {
    let status = Command::new(program())
        .arg("--serve")
        .env_clear()
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(2));
}

#[test]
fn chat_completion_and_count_answer_hello_with_world() {
    let mut worker = loaded();
    let messages = json!([{"role": "user", "content": "hello"}]);
    worker.job(
        "count",
        1,
        json!({"model": "table-example", "messages": messages}),
    );
    let counted = worker.receive_type("counted");
    assert_eq!(
        (counted["id"].as_u64(), counted["tokens"].as_u64()),
        (Some(1), Some(5))
    );

    worker.job(
        "completion",
        2,
        json!({"model": "table-example", "prompt": "hello"}),
    );
    let (deltas, finished) = generation(&mut worker, 2);
    assert_eq!(deltas, ["w", "o", "r", "l", "d"]);
    assert_eq!(finished["finish_reason"], "stop");
    assert_eq!(usage(&finished), (5, 5, 10));

    worker.job(
        "chat",
        3,
        json!({"model": "table-example", "messages": messages, "max_tokens": 8, "temperature": 0.0}),
    );
    let (deltas, finished) = generation(&mut worker, 3);
    assert_eq!(deltas.concat(), "world");
    assert_eq!(finished["finish_reason"], "stop");
    assert_eq!(usage(&finished), (5, 5, 10));

    worker.send(&json!({"type": "shutdown"}));
    worker.receive_type("stopped");
    assert!(worker.wait());
}

#[test]
fn output_limit_reports_length() {
    let mut worker = loaded();
    worker.job(
        "completion",
        1,
        json!({"model": "table-example", "prompt": "test", "max_tokens": 3}),
    );
    let (deltas, finished) = generation(&mut worker, 1);
    assert_eq!(deltas.concat(), "sma");
    assert_eq!(finished["finish_reason"], "length");
    assert_eq!(usage(&finished), (4, 3, 7));
    assert!(worker.wait());
}

#[test]
fn refused_jobs_report_errors_and_the_worker_keeps_serving() {
    let mut worker = loaded();
    let cases = [
        (
            "completion",
            json!({"model": "table-example", "prompt": "hello", "temperature": 0.7}),
        ),
        (
            "completion",
            json!({"model": "table-example", "prompt": ["hello", "bye"]}),
        ),
        (
            "completion",
            json!({"model": "table-example", "prompt": [1, 2, 3]}),
        ),
        (
            "completion",
            json!({"model": "table-example", "prompt": "unknown"}),
        ),
        (
            "completion",
            json!({"model": "table-example", "prompt": "hello", "max_tokens": 513}),
        ),
        (
            "completion",
            json!({"model": "table-example", "prompt": "hello", "frobnicate": 1}),
        ),
        (
            "chat",
            json!({"model": "table-example", "messages": [{"role": "user", "content": "hello"}], "tools": []}),
        ),
        (
            "chat",
            json!({"model": "table-example", "messages": [{"role": "system", "content": "hello"}]}),
        ),
        (
            "count",
            json!({"model": "table-example", "messages": [
            {"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]}),
        ),
    ];
    for (id, (kind, request)) in (1..).zip(cases) {
        worker.job(kind, id, request.clone());
        let reply = worker.receive_type("error");
        assert_eq!(reply["id"], id, "{request}");
    }
    worker.job(
        "completion",
        100,
        json!({"model": "table-example", "prompt": "bye"}),
    );
    let (deltas, _) = generation(&mut worker, 100);
    assert_eq!(deltas.concat(), "goodbye");
    assert!(worker.wait());
}

#[test]
fn shutdown_exits_while_the_input_stays_open() {
    let mut worker = loaded();
    worker.send(&json!({"type": "shutdown"}));
    worker.receive_type("stopped");
    assert!(worker.exit());
}

#[test]
fn errors_cancellation_and_idle_time_do_not_retire_the_worker() {
    let mut worker = loaded();
    let unknown = json!({"model": "table-example", "prompt": "unknown"});
    worker.job("completion", 1, unknown);
    worker.receive_type("error");

    let known = json!({"model": "table-example", "prompt": "hello"});
    worker.job("completion", 2, known.clone());
    worker.send(&json!({"type": "cancel", "id": 2}));
    loop {
        let reply = worker.receive();
        assert_eq!(reply["id"], 2, "{reply}");
        match reply["type"].as_str() {
            Some("started" | "delta") => {}
            // The response may complete before the cancel arrives.
            Some("finished") => break,
            Some("error") => {
                assert_eq!(reply["kind"], "cancelled");
                break;
            }
            _ => panic!("unexpected reply {reply}"),
        }
    }

    // Longer than the interval at which an idle worker checks its backend.
    thread::sleep(Duration::from_millis(1500));
    worker.job("completion", 3, known);
    let (deltas, _) = generation(&mut worker, 3);
    assert_eq!(deltas.concat(), "world");
    assert!(worker.wait());
}

#[test]
fn eof_after_load_exits_cleanly() {
    assert!(loaded().wait());
}

fn refused_load(path: &Path, weights_id: &str) {
    let mut worker = Worker::spawn();
    worker.send(&load_message(path, weights_id));
    let reply = worker.receive_type("error");
    assert_eq!(reply["id"], 0);
    assert!(!worker.wait());
}

#[test]
fn qualification_load_is_refused_without_writing_witnesses() {
    let dir = tempfile::tempdir().unwrap();
    let mut load = load_message(&fixture(), WEIGHTS_ID);
    load["qualification_directory"] = json!(dir.path().to_str().unwrap());
    let mut worker = Worker::spawn();
    worker.send(&load);
    let reply = worker.receive_type("error");
    assert_eq!(reply["id"], 0);
    assert_eq!(reply["kind"], "unsupported");
    assert!(!worker.wait());
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
}

#[test]
fn altered_table_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("renamed.gguf");
    let mut bytes = std::fs::read(fixture()).unwrap();
    *bytes.last_mut().unwrap() = b'!';
    std::fs::write(&path, bytes).unwrap();
    refused_load(&path, WEIGHTS_ID);
}

#[test]
fn missing_table_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    refused_load(&dir.path().join("missing.sktbl"), WEIGHTS_ID);
}

#[test]
fn directory_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    refused_load(dir.path(), WEIGHTS_ID);
}

#[test]
fn unknown_weights_are_refused() {
    refused_load(
        &fixture(),
        "sha256:0000000000000000000000000000000000000000000000000000000000000000",
    );
}
