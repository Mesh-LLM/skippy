use std::io::{Cursor, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};
use skippy_inference_api::generation::{
    GenerationEventStream, GenerationRequest, GenerationResponse,
};
use skippy_inference_api::{
    InferenceBackend, InferenceError, InferenceRequestContext, InferenceResult, ModelObject,
};
use tokio::sync::mpsc;

use super::job::{JobFailure, JobFuture, JobInput, Outcome, Serve};
use super::reader::{Frame, ReadEnd, read_frame};
use super::session::{self, Exit};
use super::watchdog::{SHUTDOWN_LIMIT, Watchdog};
use super::*;
use crate::{FinishReason, MAX_MESSAGE_BYTES, Ready, Reply, ReplyId, Request, Usage};

#[cfg(unix)]
mod process;

const WEIGHTS: &str = "sha256:74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82";
const REQUEST_ID: &str = "5f0c6a52-3b1e-4d7a-9c2f-0e8d4b6a1c3f";

struct FakeBackend;

#[async_trait]
impl InferenceBackend for FakeBackend {
    async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
        Ok(Vec::new())
    }

    async fn chat_completion(
        &self,
        _request: GenerationRequest,
    ) -> InferenceResult<GenerationResponse> {
        Err(InferenceError::unsupported("fake"))
    }

    async fn chat_completion_stream(
        &self,
        _request: GenerationRequest,
        _context: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        Err(InferenceError::unsupported("fake"))
    }
}

fn descriptor() -> Descriptor {
    let value = json!({
        "schema_version": 1,
        "protocol_version": 1,
        "id": "fake-cpu",
        "format": {"id": "fake", "magic_hex": "46414b45"},
        "models": [{"model_id": "fake:text", "weights_id": WEIGHTS}],
        "hardware": {"backend": "cpu", "min_memory_bytes": 0},
        "profiles": ["ordinary"],
        "default_profile": "ordinary",
        "max_context": 4096,
        "max_output_tokens": 256,
        "capabilities": ["chat", "completion", "count", "stream", "greedy"],
        "priority": 1
    });
    Descriptor::from_json(value.to_string().as_bytes()).unwrap()
}

fn ready_for(model_id: &str) -> Ready {
    let value = json!({
        "type": "ready", "protocol_version": 1, "engine_id": "fake-cpu",
        "profile": "ordinary", "model_id": model_id, "weights_id": WEIGHTS,
        "context": 1024, "device": null, "image_sha256": null
    });
    match Reply::decode(value.to_string().as_bytes()).unwrap() {
        Reply::Ready(ready) => ready,
        other => panic!("expected ready, got {other:?}"),
    }
}

struct FakeAdapter {
    descriptor: Descriptor,
    ready_model: &'static str,
    closed: Arc<AtomicBool>,
    closes: Arc<AtomicUsize>,
    close_fails: bool,
    failed: Arc<AtomicBool>,
    loads: Arc<Mutex<u32>>,
}

struct FakeOwner {
    closed: Arc<AtomicBool>,
    closes: Arc<AtomicUsize>,
    close_fails: bool,
    failed: Arc<AtomicBool>,
}

impl BackendOwner for FakeOwner {
    fn state(&self) -> BackendState {
        if self.failed.load(Ordering::SeqCst) {
            BackendState::Failed
        } else {
            BackendState::Serving
        }
    }

    fn close(self: Box<Self>) -> Result<(), ShutdownFailure> {
        self.closes.fetch_add(1, Ordering::SeqCst);
        self.closed.store(true, Ordering::SeqCst);
        if self.close_fails {
            Err(ShutdownFailure)
        } else {
            Ok(())
        }
    }
}

impl FakeAdapter {
    fn new() -> Self {
        Self {
            descriptor: descriptor(),
            ready_model: "fake:text",
            closed: Arc::new(AtomicBool::new(false)),
            closes: Arc::new(AtomicUsize::new(0)),
            close_fails: false,
            failed: Arc::new(AtomicBool::new(false)),
            loads: Arc::new(Mutex::new(0)),
        }
    }

    fn failing_close() -> Self {
        Self {
            close_fails: true,
            ..Self::new()
        }
    }
}

impl Adapter for FakeAdapter {
    fn descriptor(&self) -> &Descriptor {
        &self.descriptor
    }

    fn load(&mut self, _load: &Load) -> Result<Loaded, LoadFailure> {
        *self.loads.lock().unwrap() += 1;
        let owner = FakeOwner {
            closed: Arc::clone(&self.closed),
            closes: Arc::clone(&self.closes),
            close_fails: self.close_fails,
            failed: Arc::clone(&self.failed),
        };
        Ok(Loaded::new(
            ready_for(self.ready_model),
            Arc::new(FakeBackend),
            owner,
        ))
    }
}

/// Runs the session with a watchdog that cannot end the test process.
async fn run(
    adapter: FakeAdapter,
    frames: mpsc::Receiver<Frame>,
    out: SharedOut,
    serve: Serve,
) -> Exit {
    let watchdog = Watchdog::start(SHUTDOWN_LIMIT, || {}).unwrap();
    session::run(adapter, frames, out, serve, watchdog).await
}

#[derive(Clone, Default)]
struct SharedOut(Arc<Mutex<Vec<u8>>>);

impl Write for SharedOut {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl SharedOut {
    fn replies(&self) -> Vec<Value> {
        let bytes = self.0.lock().unwrap().clone();
        bytes
            .split(|&b| b == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| {
                Reply::decode(line).expect("every output line is a reply");
                serde_json::from_slice(line).unwrap()
            })
            .collect()
    }
}

/// An absolute model path on every platform, inside this crate.
fn model_path() -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fake.bin");
    path.to_str().unwrap().to_owned()
}

fn load_frame() -> Frame {
    let value = json!({
        "type": "load", "protocol_version": 1, "engine_id": "fake-cpu",
        "profile": "ordinary", "model_path": model_path(), "model_id": "fake:text",
        "weights_id": WEIGHTS, "context": 1024, "device": null
    });
    Ok(value.to_string().into_bytes())
}

fn job_frame(kind: &str, id: u64) -> Frame {
    let value = json!({
        "type": kind, "id": id, "request_id": REQUEST_ID,
        "request": {"model": "fake:text", "messages": [], "prompt": "secret prompt"}
    });
    Ok(value.to_string().into_bytes())
}

fn frame(value: Value) -> Frame {
    Ok(value.to_string().into_bytes())
}

fn streaming() -> Serve {
    Arc::new(|input: JobInput| -> JobFuture {
        Box::pin(async move {
            if input.kind == super::job::JobKind::Count {
                return Ok(Outcome::Counted(7));
            }
            input.emitter.started().await.unwrap();
            input.emitter.delta("hi".to_owned()).await.unwrap();
            Ok(Outcome::Finished {
                finish_reason: FinishReason::Stop,
                usage: Usage {
                    prompt_tokens: 3,
                    completion_tokens: 1,
                    total_tokens: 4,
                },
            })
        })
    })
}

fn until_cancelled() -> Serve {
    Arc::new(|input: JobInput| -> JobFuture {
        Box::pin(async move {
            let _ = input.emitter.started().await;
            input.context.cancellation_token().cancelled().await;
            Err(JobFailure::new(ErrorKind::Cancelled, "cancelled"))
        })
    })
}

fn bad_usage() -> Serve {
    Arc::new(|input: JobInput| -> JobFuture {
        Box::pin(async move {
            input.emitter.started().await.unwrap();
            Ok(Outcome::Finished {
                finish_reason: FinishReason::Stop,
                usage: Usage {
                    prompt_tokens: 3,
                    completion_tokens: 1,
                    total_tokens: 9,
                },
            })
        })
    })
}

fn ignores_cancel() -> Serve {
    Arc::new(|input: JobInput| -> JobFuture {
        Box::pin(async move {
            let _ = input.emitter.started().await;
            std::future::pending().await
        })
    })
}

fn panics_after_start() -> Serve {
    Arc::new(|input: JobInput| -> JobFuture {
        Box::pin(async move {
            let _ = input.emitter.started().await;
            panic!("fake job failure");
        })
    })
}

/// Fails the backend for good during the job, then ends the job with `result`.
fn fails_backend(failed: &Arc<AtomicBool>, result: Result<Outcome, JobFailure>) -> Serve {
    let failed = Arc::clone(failed);
    Arc::new(move |input: JobInput| -> JobFuture {
        let (failed, result) = (Arc::clone(&failed), result.clone());
        Box::pin(async move {
            input.emitter.started().await.unwrap();
            failed.store(true, Ordering::SeqCst);
            // The worker must not retire while the job is still active.
            tokio::time::sleep(Duration::from_millis(50)).await;
            result
        })
    })
}

/// Fails the first job without affecting the backend, then waits for the
/// second to be cancelled and completes the rest.
fn fails_then_cancels_then_completes() -> Serve {
    let complete = streaming();
    let cancelled = until_cancelled();
    Arc::new(move |input: JobInput| -> JobFuture {
        match input.job.id.get() {
            1 => Box::pin(async { Err(JobFailure::new(ErrorKind::Unavailable, "job failed")) }),
            2 => cancelled(input),
            _ => complete(input),
        }
    })
}

fn count_starts() -> Serve {
    Arc::new(|input: JobInput| -> JobFuture {
        Box::pin(async move {
            let _ = input.emitter.started().await;
            Ok(Outcome::Counted(7))
        })
    })
}

async fn drive(adapter: FakeAdapter, serve: Serve, frames: Vec<Frame>) -> (Exit, Vec<Value>) {
    let (sender, receiver) = mpsc::channel(frames.len().max(1));
    for frame in frames {
        sender.send(frame).await.unwrap();
    }
    drop(sender);
    let out = SharedOut::default();
    let exit = bounded(run(adapter, receiver, out.clone(), serve)).await;
    (exit, out.replies())
}

/// Sends each frame once the worker has written at least the paired number of
/// replies, then closes the input.
async fn drive_steps(
    adapter: FakeAdapter,
    serve: Serve,
    steps: Vec<(usize, Frame)>,
) -> (Exit, Vec<Value>) {
    let (sender, receiver) = mpsc::channel(1);
    let out = SharedOut::default();
    let worker = tokio::spawn(run(adapter, receiver, out.clone(), serve));
    for (after, frame) in steps {
        wait_for(&out, after).await;
        if sender.send(frame).await.is_err() {
            break;
        }
    }
    drop(sender);
    let exit = bounded(worker).await.unwrap();
    (exit, out.replies())
}

/// Sends a load and one job, then keeps the input open until the worker
/// exits on its own.
async fn drive_open(adapter: FakeAdapter, serve: Serve, job: Frame) -> (Exit, Vec<Value>) {
    let (sender, receiver) = mpsc::channel(4);
    let out = SharedOut::default();
    let worker = tokio::spawn(run(adapter, receiver, out.clone(), serve));
    sender.send(load_frame()).await.unwrap();
    sender.send(job).await.unwrap();
    let exit = bounded(worker).await.unwrap();
    drop(sender);
    (exit, out.replies())
}

const TEST_WAIT: Duration = Duration::from_secs(5);

async fn bounded<F: std::future::Future>(future: F) -> F::Output {
    tokio::time::timeout(TEST_WAIT, future)
        .await
        .expect("worker did not progress in time")
}

/// Waits until the worker has written at least `count` replies.
async fn wait_for(out: &SharedOut, count: usize) {
    bounded(async {
        while out.replies().len() < count {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await;
}

fn types(replies: &[Value]) -> Vec<&str> {
    replies
        .iter()
        .map(|reply| reply["type"].as_str().unwrap())
        .collect()
}

#[test]
fn reader_splits_frames_and_reports_eof() {
    let mut input = Cursor::new(b"{\"a\":1}\n{}\n".to_vec());
    assert_eq!(read_frame(&mut input), Ok(b"{\"a\":1}".to_vec()));
    assert_eq!(read_frame(&mut input), Ok(b"{}".to_vec()));
    assert_eq!(read_frame(&mut input), Err(ReadEnd::Eof));
}

#[test]
fn reader_reports_truncated_frame() {
    let mut input = Cursor::new(b"{\"a\"".to_vec());
    assert_eq!(read_frame(&mut input), Err(ReadEnd::Truncated));
}

#[test]
fn reader_accepts_frame_at_limit_and_rejects_one_byte_more() {
    let mut exact = vec![b' '; MAX_MESSAGE_BYTES];
    exact.push(b'\n');
    let mut input = Cursor::new(exact);
    assert_eq!(
        read_frame(&mut input).map(|f| f.len()),
        Ok(MAX_MESSAGE_BYTES)
    );

    let mut input = Cursor::new(vec![b' '; MAX_MESSAGE_BYTES + 1]);
    assert_eq!(read_frame(&mut input), Err(ReadEnd::TooLarge));
}

#[test]
fn mode_accepts_only_one_known_flag() {
    let args = |list: &[&str]| {
        list.iter()
            .map(OsString::from)
            .collect::<Vec<_>>()
            .into_iter()
    };
    assert_eq!(parse_mode(args(&["--describe"])), Some(Mode::Describe));
    assert_eq!(parse_mode(args(&["--stdio"])), Some(Mode::Stdio));
    assert_eq!(parse_mode(args(&[])), None);
    assert_eq!(parse_mode(args(&["--stdio", "--describe"])), None);
    assert_eq!(parse_mode(args(&["--serve"])), None);
}

#[tokio::test]
async fn job_streams_then_shutdown_closes_owner_before_stopped() {
    let adapter = FakeAdapter::new();
    let closed = Arc::clone(&adapter.closed);
    let steps = vec![
        (0, load_frame()),
        (1, job_frame("chat", 1)),
        (4, frame(json!({"type": "shutdown"}))),
    ];
    let (exit, replies) = drive_steps(adapter, streaming(), steps).await;
    assert_eq!(exit, Exit::Clean);
    assert!(closed.load(Ordering::SeqCst));
    assert_eq!(types(&replies)[0], "ready");
    assert_eq!(*types(&replies).last().unwrap(), "stopped");
}

#[tokio::test]
async fn completed_job_replies_in_order() {
    let (sender, receiver) = mpsc::channel(4);
    let out = SharedOut::default();
    let adapter = FakeAdapter::new();
    let worker = tokio::spawn(run(adapter, receiver, out.clone(), streaming()));
    sender.send(load_frame()).await.unwrap();
    sender.send(job_frame("chat", 1)).await.unwrap();
    wait_for(&out, 4).await;
    sender.send(job_frame("count", 2)).await.unwrap();
    wait_for(&out, 5).await;
    drop(sender);
    assert_eq!(bounded(worker).await.unwrap(), Exit::Clean);
    let replies = out.replies();
    let kinds = types(&replies);
    assert_eq!(kinds, ["ready", "started", "delta", "finished", "counted"]);
    assert_eq!(replies[3]["usage"]["total_tokens"], 4);
}

#[tokio::test]
async fn count_replies_counted() {
    let frames = vec![load_frame(), job_frame("count", 1)];
    let (sender, receiver) = mpsc::channel(4);
    for frame in frames {
        sender.send(frame).await.unwrap();
    }
    let out = SharedOut::default();
    let worker = tokio::spawn(run(FakeAdapter::new(), receiver, out.clone(), streaming()));
    wait_for(&out, 2).await;
    drop(sender);
    assert_eq!(bounded(worker).await.unwrap(), Exit::Clean);
    let replies = out.replies();
    assert_eq!(replies[1], json!({"type": "counted", "id": 1, "tokens": 7}));
}

#[tokio::test]
async fn cancel_drains_to_terminal_and_late_cancel_is_ignored() {
    let (sender, receiver) = mpsc::channel(4);
    let out = SharedOut::default();
    let worker = tokio::spawn(run(
        FakeAdapter::new(),
        receiver,
        out.clone(),
        until_cancelled(),
    ));
    sender.send(load_frame()).await.unwrap();
    sender.send(job_frame("chat", 1)).await.unwrap();
    wait_for(&out, 2).await;
    sender
        .send(frame(json!({"type": "cancel", "id": 1})))
        .await
        .unwrap();
    wait_for(&out, 3).await;
    sender
        .send(frame(json!({"type": "cancel", "id": 1})))
        .await
        .unwrap();
    sender
        .send(frame(json!({"type": "shutdown"})))
        .await
        .unwrap();
    assert_eq!(bounded(worker).await.unwrap(), Exit::Clean);
    let replies = out.replies();
    assert_eq!(types(&replies), ["ready", "started", "error", "stopped"]);
    assert_eq!(replies[2]["kind"], "cancelled");
}

#[tokio::test]
async fn eof_cancels_active_job_and_closes_owner() {
    let adapter = FakeAdapter::new();
    let closed = Arc::clone(&adapter.closed);
    let frames = vec![load_frame(), job_frame("chat", 1)];
    let (exit, replies) = drive(adapter, until_cancelled(), frames).await;
    assert_eq!(exit, Exit::Clean);
    assert!(closed.load(Ordering::SeqCst));
    assert_eq!(types(&replies)[0], "ready");
    assert!(!types(&replies).contains(&"finished"));
}

#[tokio::test]
async fn second_job_while_active_is_busy() {
    let (sender, receiver) = mpsc::channel(4);
    let out = SharedOut::default();
    let worker = tokio::spawn(run(
        FakeAdapter::new(),
        receiver,
        out.clone(),
        until_cancelled(),
    ));
    sender.send(load_frame()).await.unwrap();
    sender.send(job_frame("chat", 1)).await.unwrap();
    wait_for(&out, 2).await;
    sender.send(job_frame("chat", 2)).await.unwrap();
    wait_for(&out, 3).await;
    drop(sender);
    assert_eq!(bounded(worker).await.unwrap(), Exit::Clean);
    let replies = out.replies();
    assert_eq!(replies[2]["id"], 2);
    assert_eq!(replies[2]["kind"], "busy");
}

#[tokio::test]
async fn non_increasing_id_retires_worker() {
    let adapter = FakeAdapter::new();
    let closed = Arc::clone(&adapter.closed);
    let frames = vec![load_frame(), job_frame("count", 2), job_frame("count", 2)];
    let (exit, _) = drive(adapter, streaming(), frames).await;
    assert_eq!(exit, Exit::Failed);
    assert!(closed.load(Ordering::SeqCst));
}

#[tokio::test]
async fn unknown_cancel_and_malformed_input_retire_worker() {
    for bad in [
        frame(json!({"type": "cancel", "id": 5})),
        Ok(b"not json".to_vec()),
        Err(ReadEnd::Truncated),
        Err(ReadEnd::TooLarge),
        load_frame(),
    ] {
        let (exit, replies) = drive(FakeAdapter::new(), streaming(), vec![load_frame(), bad]).await;
        assert_eq!(exit, Exit::Failed);
        assert_eq!(types(&replies), ["ready"]);
    }
}

#[tokio::test]
async fn wrong_model_is_refused_without_echoing_the_body() {
    let bad = json!({
        "type": "chat", "id": 1, "request_id": REQUEST_ID,
        "request": {"model": "other", "messages": [{"content": "secret prompt"}]}
    });
    let frames = vec![load_frame(), frame(bad), frame(json!({"type": "shutdown"}))];
    let (exit, replies) = drive(FakeAdapter::new(), streaming(), frames).await;
    assert_eq!(exit, Exit::Clean);
    assert_eq!(replies[1]["kind"], "invalid_request");
    assert!(!replies[1]["message"].as_str().unwrap().contains("secret"));
}

#[tokio::test]
async fn inconsistent_usage_is_internal_error_and_retires() {
    let adapter = FakeAdapter::new();
    let closes = Arc::clone(&adapter.closes);
    let (exit, replies) = drive_open(adapter, bad_usage(), job_frame("chat", 1)).await;
    assert_eq!(exit, Exit::Failed);
    assert_eq!(closes.load(Ordering::SeqCst), 1);
    assert_eq!(types(&replies), ["ready", "started", "error"]);
    assert_eq!(replies[2]["kind"], "internal");
}

#[tokio::test]
async fn translation_refuses_sampling_before_start_without_echo() {
    let body = json!({
        "type": "chat", "id": 1, "request_id": REQUEST_ID,
        "request": {
            "model": "fake:text", "temperature": 0.7,
            "messages": [{"role": "user", "content": "secret prompt"}]
        }
    });
    let steps = vec![
        (0, load_frame()),
        (1, frame(body)),
        (2, frame(json!({"type": "shutdown"}))),
    ];
    let serve: Serve = Arc::new(super::generate::translate);
    let (exit, replies) = drive_steps(FakeAdapter::new(), serve, steps).await;
    assert_eq!(exit, Exit::Clean);
    assert_eq!(types(&replies), ["ready", "error", "stopped"]);
    assert_eq!(replies[1]["kind"], "unsupported");
    assert!(!replies[1]["message"].as_str().unwrap().contains("secret"));
}

#[tokio::test]
async fn load_failures_reply_id_zero_and_fail() {
    let mismatched = json!({
        "type": "load", "protocol_version": 1, "engine_id": "other-engine",
        "profile": "ordinary", "model_path": model_path(), "model_id": "fake:text",
        "weights_id": WEIGHTS, "context": 1024, "device": null
    });
    for first in [
        frame(mismatched),
        job_frame("chat", 1),
        Err(ReadEnd::Eof),
        Err(ReadEnd::TooLarge),
    ] {
        let adapter = FakeAdapter::new();
        let loads = Arc::clone(&adapter.loads);
        let (exit, replies) = drive(adapter, streaming(), vec![first]).await;
        assert_eq!(exit, Exit::Failed);
        assert_eq!(types(&replies), ["error"]);
        assert_eq!(replies[0]["id"], 0);
        assert_eq!(*loads.lock().unwrap(), 0);
    }
}

#[test]
fn describe_output_ends_with_line_feed() {
    let line = describe_line(&descriptor()).unwrap();
    assert!(line.ends_with('\n'));
    assert!(line.len() <= MAX_DESCRIPTOR_BYTES);
    Descriptor::from_json(line.trim_end().as_bytes()).unwrap();
}

#[test]
fn dropped_loaded_runs_failing_close_once_without_panicking() {
    let mut adapter = FakeAdapter::failing_close();
    let closes = Arc::clone(&adapter.closes);
    let loaded = adapter.load(&match Request::decode(&load_frame().unwrap()).unwrap() {
        Request::Load(load) => load,
        other => panic!("expected load, got {other:?}"),
    });
    drop(loaded);
    assert_eq!(closes.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn failed_owner_shutdown_suppresses_stopped() {
    let adapter = FakeAdapter::failing_close();
    let closes = Arc::clone(&adapter.closes);
    let steps = vec![
        (0, load_frame()),
        (1, job_frame("chat", 1)),
        (4, frame(json!({"type": "shutdown"}))),
    ];
    let (exit, replies) = drive_steps(adapter, streaming(), steps).await;
    assert_eq!(exit, Exit::Failed);
    assert_eq!(closes.load(Ordering::SeqCst), 1);
    assert_eq!(types(&replies), ["ready", "started", "delta", "finished"]);
}

#[tokio::test]
async fn failed_owner_shutdown_on_eof_fails() {
    let adapter = FakeAdapter::failing_close();
    let closes = Arc::clone(&adapter.closes);
    let (exit, replies) = drive(adapter, streaming(), vec![load_frame()]).await;
    assert_eq!(exit, Exit::Failed);
    assert_eq!(closes.load(Ordering::SeqCst), 1);
    assert_eq!(types(&replies), ["ready"]);
}

#[tokio::test]
async fn count_that_emits_started_is_internal_error_and_retires() {
    let adapter = FakeAdapter::new();
    let closes = Arc::clone(&adapter.closes);
    let (exit, replies) = drive_open(adapter, count_starts(), job_frame("count", 1)).await;
    assert_eq!(exit, Exit::Failed);
    assert_eq!(closes.load(Ordering::SeqCst), 1);
    assert_eq!(types(&replies), ["ready", "error"]);
    assert_eq!(replies[1]["kind"], "internal");
}

#[tokio::test]
async fn panicking_job_retires_worker_without_more_input() {
    let adapter = FakeAdapter::new();
    let closes = Arc::clone(&adapter.closes);
    let (exit, replies) = drive_open(adapter, panics_after_start(), job_frame("chat", 1)).await;
    assert_eq!(exit, Exit::Failed);
    assert_eq!(types(&replies), ["ready", "started", "error"]);
    assert_eq!(replies[2]["kind"], "internal");
    assert_eq!(closes.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn job_ignoring_cancel_is_abandoned_while_input_stays_open() {
    let adapter = FakeAdapter::new();
    let closes = Arc::clone(&adapter.closes);
    let (sender, receiver) = mpsc::channel(4);
    let out = SharedOut::default();
    let worker = tokio::spawn(run(adapter, receiver, out.clone(), ignores_cancel()));
    sender.send(load_frame()).await.unwrap();
    sender.send(job_frame("chat", 1)).await.unwrap();
    wait_for(&out, 2).await;
    sender
        .send(frame(json!({"type": "cancel", "id": 1})))
        .await
        .unwrap();
    assert_eq!(bounded(worker).await.unwrap(), Exit::Failed);
    drop(sender);
    let replies = out.replies();
    assert_eq!(types(&replies), ["ready", "started", "error"]);
    assert_eq!(replies[2]["kind"], "cancelled");
    assert_eq!(closes.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn eof_with_job_ignoring_cancel_aborts_before_closing_owner() {
    let adapter = FakeAdapter::new();
    let closes = Arc::clone(&adapter.closes);
    let (exit, _) = drive(
        adapter,
        ignores_cancel(),
        vec![load_frame(), job_frame("chat", 1)],
    )
    .await;
    assert_eq!(exit, Exit::Failed);
    assert_eq!(closes.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn ready_that_does_not_confirm_load_closes_owner_and_fails() {
    let mut adapter = FakeAdapter::new();
    adapter.ready_model = "other:text";
    let closed = Arc::clone(&adapter.closed);
    let (exit, replies) = drive(adapter, streaming(), vec![load_frame()]).await;
    assert_eq!(exit, Exit::Failed);
    assert!(closed.load(Ordering::SeqCst));
    assert_eq!(types(&replies), ["error"]);
    assert_eq!(
        serde_json::from_value::<ReplyId>(replies[0]["id"].clone()).unwrap(),
        ReplyId::Load
    );
}

#[tokio::test]
async fn permanent_failure_retires_after_the_terminal_reply() {
    let usage = Usage {
        prompt_tokens: 3,
        completion_tokens: 0,
        total_tokens: 3,
    };
    let finished = Ok(Outcome::Finished {
        finish_reason: FinishReason::Stop,
        usage,
    });
    let error = Err(JobFailure::new(ErrorKind::Unavailable, "device lost"));
    for (result, terminal) in [(finished, "finished"), (error, "error")] {
        let adapter = FakeAdapter::new();
        let closes = Arc::clone(&adapter.closes);
        let serve = fails_backend(&adapter.failed, result);
        let (exit, replies) = drive_open(adapter, serve, job_frame("chat", 1)).await;
        assert_eq!(exit, Exit::Failed);
        assert_eq!(types(&replies), ["ready", "started", terminal]);
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test]
async fn permanent_failure_while_idle_retires_without_input() {
    let adapter = FakeAdapter::new();
    let closes = Arc::clone(&adapter.closes);
    let failed = Arc::clone(&adapter.failed);
    let (sender, receiver) = mpsc::channel(1);
    let out = SharedOut::default();
    let worker = tokio::spawn(run(adapter, receiver, out.clone(), streaming()));
    sender.send(load_frame()).await.unwrap();
    wait_for(&out, 1).await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!worker.is_finished());
    failed.store(true, Ordering::SeqCst);
    assert_eq!(bounded(worker).await.unwrap(), Exit::Failed);
    drop(sender);
    assert_eq!(types(&out.replies()), ["ready"]);
    assert_eq!(closes.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn failed_and_cancelled_jobs_do_not_retire_a_serving_backend() {
    let steps = vec![
        (0, load_frame()),
        (1, job_frame("chat", 1)),
        (2, job_frame("chat", 2)),
        (3, frame(json!({"type": "cancel", "id": 2}))),
        (4, job_frame("chat", 3)),
        (7, frame(json!({"type": "shutdown"}))),
    ];
    let serve = fails_then_cancels_then_completes();
    let (exit, replies) = drive_steps(FakeAdapter::new(), serve, steps).await;
    assert_eq!(exit, Exit::Clean);
    assert_eq!(
        types(&replies),
        [
            "ready", "error", "started", "error", "started", "delta", "finished", "stopped"
        ]
    );
    assert_eq!(replies[1]["kind"], "unavailable");
    assert_eq!(replies[3]["kind"], "cancelled");
}

#[test]
fn watchdog_expires_once_and_only_when_armed() {
    let (expired, expiry) = std::sync::mpsc::channel();
    let watchdog = Watchdog::start(Duration::from_millis(20), move || {
        expired.send(()).unwrap();
    })
    .unwrap();
    assert!(expiry.recv_timeout(Duration::from_millis(60)).is_err());
    let armed = std::time::Instant::now();
    watchdog.clone().arm();
    watchdog.arm();
    drop(watchdog);
    expiry.recv_timeout(TEST_WAIT).unwrap();
    assert!(armed.elapsed() >= Duration::from_millis(20));
    // The closure was consumed, so its sender is gone.
    assert!(expiry.recv().is_err());

    let (expired, expiry) = std::sync::mpsc::channel::<()>();
    let unarmed = Watchdog::start(Duration::ZERO, move || expired.send(()).unwrap()).unwrap();
    drop(unarmed);
    assert!(expiry.recv_timeout(TEST_WAIT).is_err());
}
