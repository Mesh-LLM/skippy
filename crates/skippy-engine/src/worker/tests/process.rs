//! Runs the `--stdio` worker as a child process with faults that a process
//! cannot inject into itself. The child is this test binary running
//! [`worker_process`]; only the time limits differ from a shipped engine.

use std::io::{BufRead, BufReader};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::time::Instant;

use super::*;
use crate::worker::{diagnostics::report_panics_by_place, watchdog::OVERDUE_EXIT};

const WORKER_TEST: &str = "worker::tests::process::worker_process";
const FAULT_VARIABLE: &str = "SKIPPY_ENGINE_TEST_FAULT";
/// Why the first job fails, with a line break as in a driver's message.
const CAUSE: &str = "CUDA error 719\nduring drain";
const PROMPT: &str = "a private prompt";
/// Bounds every wait on the child, far above [`SHUTDOWN_LIMIT`] in tests.
const CHILD_WAIT: Duration = Duration::from_secs(20);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fault {
    None,
    /// `load` never returns, which also blocks the async runtime.
    LoadBlocks,
    /// A job never yields, which also blocks the async runtime.
    JobBlocks,
    /// A job panics with a message that quotes its prompt.
    JobPanics,
    CloseBlocks,
    /// The backend fails for good during the first job.
    BackendFails,
    BackendFailsAndCloseBlocks,
    LoadRefused,
    CloseFails,
}

impl Fault {
    const ALL: [Self; 9] = [
        Self::None,
        Self::LoadBlocks,
        Self::JobBlocks,
        Self::JobPanics,
        Self::CloseBlocks,
        Self::BackendFails,
        Self::BackendFailsAndCloseBlocks,
        Self::LoadRefused,
        Self::CloseFails,
    ];

    fn name(self) -> String {
        format!("{self:?}")
    }
}

fn block_forever() -> ! {
    loop {
        std::thread::park();
    }
}

struct FaultyOwner {
    fault: Fault,
    failed: Arc<AtomicBool>,
}

impl BackendOwner for FaultyOwner {
    fn state(&self) -> BackendState {
        if self.failed.load(Ordering::SeqCst) {
            BackendState::Failed
        } else {
            BackendState::Serving
        }
    }

    fn close(self: Box<Self>) -> Result<(), ShutdownFailure> {
        match self.fault {
            Fault::CloseBlocks | Fault::BackendFailsAndCloseBlocks => block_forever(),
            Fault::CloseFails => Err(ShutdownFailure),
            _ => Ok(()),
        }
    }
}

struct FaultyAdapter {
    descriptor: Descriptor,
    fault: Fault,
    failed: Arc<AtomicBool>,
}

impl Adapter for FaultyAdapter {
    fn descriptor(&self) -> &Descriptor {
        &self.descriptor
    }

    fn load(&mut self, _load: &Load) -> Result<Loaded, LoadFailure> {
        match self.fault {
            Fault::LoadBlocks => block_forever(),
            Fault::LoadRefused => {
                return Err(LoadFailure::new(ErrorKind::Unavailable, "no device"));
            }
            _ => {}
        }
        let owner = FaultyOwner {
            fault: self.fault,
            failed: Arc::clone(&self.failed),
        };
        Ok(Loaded::new(
            ready_for("fake:text"),
            Arc::new(FakeBackend),
            owner,
        ))
    }
}

fn faulty_serve(fault: Fault, failed: &Arc<AtomicBool>) -> Serve {
    match fault {
        Fault::JobBlocks => Arc::new(|_| Box::pin(async { block_forever() })),
        Fault::JobPanics => Arc::new(|_| Box::pin(async { panic!("{PROMPT}") })),
        Fault::BackendFails | Fault::BackendFailsAndCloseBlocks => fails_backend(
            failed,
            Err(JobFailure::new(ErrorKind::Unavailable, "device lost").with_cause(CAUSE)),
        ),
        Fault::None
        | Fault::LoadBlocks
        | Fault::CloseBlocks
        | Fault::LoadRefused
        | Fault::CloseFails => streaming(),
    }
}

#[test]
#[ignore = "started as a child process by the tests below"]
#[allow(
    clippy::disallowed_methods,
    reason = "test child selects its injected fault through its own env variable"
)]
fn worker_process() {
    let Ok(name) = std::env::var(FAULT_VARIABLE) else {
        return;
    };
    let fault = Fault::ALL
        .into_iter()
        .find(|fault| fault.name() == name)
        .expect("a known fault");
    report_panics_by_place();
    let failed = Arc::new(AtomicBool::new(false));
    let serve = faulty_serve(fault, &failed);
    let adapter = FaultyAdapter {
        descriptor: descriptor(),
        fault,
        failed,
    };
    // The test harness writes to stdout, so frames go to stderr.
    let exit = session::serve(adapter, io::stdin(), io::stderr(), serve);
    std::process::exit(i32::from(exit == Exit::Failed));
}

/// The child, killed if a test fails before it exits.
struct Worker {
    child: Child,
    stdin: Option<ChildStdin>,
    /// Empty until something reads the output.
    replies: Receiver<Value>,
    diagnostics: Receiver<String>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Worker {
    /// A child whose output nobody reads yet.
    fn spawn(fault: Fault) -> Self {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", WORKER_TEST, "--nocapture"])
            .env(FAULT_VARIABLE, fault.name())
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let stdin = child.stdin.take();
        Self {
            child,
            stdin,
            replies: channel().1,
            diagnostics: channel().1,
        }
    }

    fn start(fault: Fault) -> Self {
        let mut worker = Self::spawn(fault);
        let output = BufReader::new(worker.child.stderr.take().unwrap());
        let (sender, replies) = channel();
        let (diagnose, diagnostics) = channel();
        std::thread::spawn(move || {
            for line in output.lines().map_while(Result::ok) {
                if line.starts_with('{') {
                    let _ = sender.send(serde_json::from_str(&line).unwrap());
                } else {
                    let _ = diagnose.send(line);
                }
            }
        });
        worker.replies = replies;
        worker.diagnostics = diagnostics;
        worker
    }

    fn loaded(fault: Fault) -> Self {
        let mut worker = Self::start(fault);
        worker.send(load_frame());
        assert_eq!(worker.receive()["type"], "ready");
        worker
    }

    fn send(&mut self, frame: Frame) {
        let stdin = self.stdin.as_mut().unwrap();
        stdin.write_all(&frame.unwrap()).unwrap();
        stdin.write_all(b"\n").unwrap();
    }

    fn receive(&self) -> Value {
        self.replies
            .recv_timeout(CHILD_WAIT)
            .expect("the worker replies in time")
    }

    /// Closes the input, as when the host has crashed.
    fn close_input(&mut self) {
        self.stdin = None;
    }

    /// The exit status, and the time from `since` until it was seen.
    fn exit_code(&mut self, since: Instant) -> (Option<i32>, Duration) {
        while since.elapsed() < CHILD_WAIT {
            if let Some(status) = self.child.try_wait().unwrap() {
                return (status.code(), since.elapsed());
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("the worker outlived its shutdown limit");
    }
}

#[test]
fn blocked_close_ends_the_process_after_input_closes() {
    let mut worker = Worker::loaded(Fault::CloseBlocks);
    let closed = Instant::now();
    worker.close_input();
    let (code, elapsed) = worker.exit_code(closed);
    assert_eq!(code, Some(i32::from(OVERDUE_EXIT)));
    assert!(elapsed >= SHUTDOWN_LIMIT, "{elapsed:?}");
}

#[test]
fn blocked_runtime_ends_the_process_after_input_closes() {
    let mut loading = Worker::start(Fault::LoadBlocks);
    loading.send(load_frame());
    let mut serving = Worker::loaded(Fault::JobBlocks);
    serving.send(job_frame("chat", 1));
    for worker in [&mut loading, &mut serving] {
        let closed = Instant::now();
        worker.close_input();
        let (code, _) = worker.exit_code(closed);
        assert_eq!(code, Some(i32::from(OVERDUE_EXIT)));
    }
}

#[test]
fn permanent_failure_ends_the_process_after_the_terminal_reply() {
    for (fault, code) in [
        (Fault::BackendFails, 1),
        (Fault::BackendFailsAndCloseBlocks, i32::from(OVERDUE_EXIT)),
    ] {
        let mut worker = Worker::loaded(fault);
        worker.send(job_frame("chat", 1));
        assert_eq!(worker.receive()["type"], "started");
        let terminal = worker.receive();
        assert_eq!(terminal["type"], "error");
        assert_eq!(terminal["kind"], "unavailable");
        assert_eq!(terminal["message"], "device lost");
        // The input is still open: the worker exits on its own.
        let (exited, _) = worker.exit_code(Instant::now());
        assert_eq!(exited, Some(code), "{fault:?}");
        assert!(worker.replies.recv_timeout(CHILD_WAIT).is_err());
        // Only the operator learns the cause, on one line.
        let reported = worker
            .diagnostics
            .iter()
            .filter(|line| line.ends_with("job 1 failed: CUDA error 719 during drain"));
        assert_eq!(reported.count(), 1, "{fault:?}");
    }
}

#[test]
fn a_panic_is_reported_by_its_place_without_its_message() {
    let mut worker = Worker::loaded(Fault::JobPanics);
    worker.send(job_frame("chat", 1));
    let terminal = worker.receive();
    assert_eq!(terminal["type"], "error");
    assert_eq!(terminal["kind"], "internal");
    worker.close_input();
    worker.exit_code(Instant::now());
    let diagnostics: Vec<String> = worker.diagnostics.iter().collect();
    let reported = |text: &str| {
        diagnostics
            .iter()
            .filter(|line| line.contains(text))
            .count()
    };
    assert_eq!(reported("panicked at "), 1, "{diagnostics:?}");
    assert_eq!(reported("process.rs:"), 1, "{diagnostics:?}");
    assert_eq!(reported(PROMPT), 0, "{diagnostics:?}");
}

/// Neither the replies nor the diagnostics can be written, and both workers
/// have one to report.
#[test]
fn worker_whose_host_is_gone_keeps_its_exit_status() {
    for fault in [Fault::LoadRefused, Fault::CloseFails] {
        let mut worker = Worker::spawn(fault);
        drop(worker.child.stderr.take());
        worker.send(load_frame());
        worker.close_input();
        let (code, _) = worker.exit_code(Instant::now());
        assert_eq!(code, Some(1), "{fault:?}");
    }
}

/// The watchdog would replace the status of a worker that waited for it.
#[test]
fn healthy_worker_exits_cleanly_before_the_limit() {
    let mut worker = Worker::loaded(Fault::None);
    worker.send(frame(json!({"type": "shutdown"})));
    assert_eq!(worker.receive()["type"], "stopped");
    assert_eq!(worker.exit_code(Instant::now()).0, Some(0));

    let mut worker = Worker::loaded(Fault::None);
    worker.close_input();
    assert_eq!(worker.exit_code(Instant::now()).0, Some(0));
}
