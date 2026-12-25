//! The `--stdio` state machine: one load, then at most one active job, then
//! shutdown or retirement.

use std::io::{Read, Write};
use std::panic::AssertUnwindSafe;
use std::time::Duration;

use futures_util::FutureExt;
use skippy_inference_api::{InferenceRequestContext, parse_request_id};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio::time::Instant;

use super::diagnostics::{log_diagnostic, one_line};
use super::job::{
    Emitter, EventKind, JobEvent, JobFailure, JobFuture, JobInput, JobKind, JobPolicy, Outcome,
    Serve,
};
use super::reader::{self, Frame, ReadEnd};
use super::watchdog::{SHUTDOWN_LIMIT, Watchdog, end_process};
use super::{Adapter, BackendState, LoadFailure, Loaded};
use crate::{
    Descriptor, ErrorKind, ErrorReply, Finished, HandshakeError, Job, JobId, JobSequence, Load,
    ModelId, Reply, ReplyId, Request,
};

/// Replies a job may queue before it waits for the worker to write them.
const EVENT_QUEUE: usize = 16;
/// How long a cancelled job may take to stop before it is abandoned.
const RETIRE_GRACE: Duration = if cfg!(test) {
    Duration::from_millis(50)
} else {
    Duration::from_secs(10)
};
/// How often an idle worker asks whether its backend can still serve.
const IDLE_CHECK_INTERVAL: Duration = if cfg!(test) {
    Duration::from_millis(10)
} else {
    Duration::from_secs(1)
};
/// Upper bound on an error message sent to the host.
const MAX_ERROR_MESSAGE_BYTES: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Exit {
    Clean,
    Failed,
}

/// Why the job loop ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stop {
    Shutdown,
    Eof,
    Protocol(&'static str),
    Output,
    /// A job panicked or did not stop after cancel, so the backend may be in
    /// an unknown state and is not used again.
    Abandoned,
    /// The backend reported that it cannot serve another job.
    BackendFailed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WriteError {
    /// The reply could not be framed, such as a delta over the size limit.
    Encode,
    Io,
}

/// Serves `--stdio` until shutdown, end of input or a protocol failure.
pub(crate) fn serve<A: Adapter>(
    adapter: A,
    input: impl Read + Send + 'static,
    output: impl Write,
    serve: Serve,
) -> Exit {
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
    {
        Ok(runtime) => runtime,
        Err(_) => {
            log_diagnostic("engine worker: cannot start the async runtime");
            return Exit::Failed;
        }
    };
    let Ok(watchdog) = Watchdog::start(SHUTDOWN_LIMIT, end_process) else {
        log_diagnostic("engine worker: cannot start the shutdown watchdog");
        return Exit::Failed;
    };
    let frames = reader::spawn(input, watchdog.clone());
    let exit = runtime.block_on(run(adapter, frames, output, serve, watchdog.clone()));
    // A refused load ends here without a retirement; its exit is bounded too.
    watchdog.arm();
    // The input thread may still be blocked in a read; it is not awaited.
    runtime.shutdown_background();
    exit
}

pub(super) async fn run<A: Adapter>(
    mut adapter: A,
    mut frames: mpsc::Receiver<Frame>,
    mut out: impl Write,
    serve: Serve,
    watchdog: Watchdog,
) -> Exit {
    let started = start(&mut adapter, &mut frames, &mut out, &watchdog).await;
    let Some((model_id, policy, loaded)) = started else {
        return Exit::Failed;
    };
    let (events_tx, mut events) = mpsc::channel(EVENT_QUEUE);
    let mut session = Session {
        out,
        loaded,
        model_id,
        policy,
        serve,
        events: events_tx,
        sequence: JobSequence::default(),
        active: None,
        last_terminated: None,
        watchdog,
    };
    let stop = loop {
        if let Err(stop) = session.check_backend() {
            break stop;
        }
        let deadline = session.cancel_deadline();
        let recheck = session.idle_check();
        let flow = tokio::select! {
            frame = frames.recv() => session.on_frame(frame),
            Some(event) = events.recv() => session.on_event(event),
            () = sleep_until(deadline) => session.cancel_expired(),
            // The next pass checks the backend.
            () = sleep_until(recheck) => Ok(()),
        };
        if let Err(stop) = flow {
            break stop;
        }
    };
    if stop == Stop::Eof {
        // Write replies the job queued before the input ended, such as the
        // terminal reply of a job that already completed.
        while session.active.is_some() {
            let Ok(event) = events.try_recv() else { break };
            if let Err(stop) = session.on_event(event) {
                return session.finish(stop, &mut events).await;
            }
        }
        if let Err(stop) = session.check_backend() {
            return session.finish(stop, &mut events).await;
        }
    }
    session.finish(stop, &mut events).await
}

fn write_reply(out: &mut impl Write, reply: &Reply) -> Result<(), WriteError> {
    let line = reply.encode().map_err(|_| WriteError::Encode)?;
    out.write_all(&line)
        .and_then(|()| out.flush())
        .map_err(|_| WriteError::Io)
}

fn bounded_message(message: &str) -> String {
    let mut end = message.len().min(MAX_ERROR_MESSAGE_BYTES);
    while !message.is_char_boundary(end) {
        end -= 1;
    }
    message[..end].to_owned()
}

fn error_reply(id: ReplyId, kind: ErrorKind, message: &str) -> Reply {
    Reply::Error(ErrorReply {
        id,
        kind,
        message: bounded_message(message),
    })
}

fn handshake_kind(error: &HandshakeError) -> ErrorKind {
    match error {
        HandshakeError::UnsupportedProtocolVersion(_) => ErrorKind::Unsupported,
        HandshakeError::UnknownProfile | HandshakeError::UnknownWeights => ErrorKind::NotFound,
        HandshakeError::ContextExceedsMaximum { .. } => ErrorKind::ContextLength,
        HandshakeError::InsufficientMemory { .. } => ErrorKind::Unavailable,
        _ => ErrorKind::InvalidRequest,
    }
}

/// Reports a load failure as an `error` with id 0. The caller then exits
/// unsuccessfully.
fn refuse_load(out: &mut impl Write, failure: &LoadFailure) {
    log_diagnostic(format_args!(
        "engine worker: load refused: {}",
        failure.message
    ));
    let reply = error_reply(ReplyId::Load, failure.kind, &failure.message);
    // The exit status reports the failure even when the host is gone.
    let _ = write_reply(out, &reply);
}

fn first_load(frame: Option<Frame>) -> Result<Load, LoadFailure> {
    let invalid = |message: &str| LoadFailure::new(ErrorKind::InvalidRequest, message);
    let bytes = match frame {
        Some(Ok(bytes)) => bytes,
        None | Some(Err(ReadEnd::Eof)) => return Err(invalid("input ended before load")),
        Some(Err(ReadEnd::TooLarge)) => {
            return Err(LoadFailure::new(
                ErrorKind::TooLarge,
                "load message is too large",
            ));
        }
        Some(Err(ReadEnd::Truncated | ReadEnd::Io)) => {
            return Err(invalid("load message was not terminated"));
        }
    };
    match Request::decode(&bytes) {
        Ok(Request::Load(load)) => Ok(load),
        Ok(_) => Err(invalid("expected a load message")),
        Err(_) => Err(invalid("malformed load message")),
    }
}

/// Loads the backend and announces it only after its evidence confirms the
/// request.
fn load_checked<A: Adapter>(
    adapter: &mut A,
    load: &Load,
    watchdog: &Watchdog,
) -> Result<Loaded, LoadFailure> {
    let descriptor: &Descriptor = adapter.descriptor();
    load.check(descriptor)
        .map_err(|error| LoadFailure::new(handshake_kind(&error), error.to_string()))?;
    let loaded = adapter.load(load)?;
    if let Err(error) = loaded.ready.check(load, adapter.descriptor()) {
        close_logged(loaded, watchdog);
        return Err(LoadFailure::new(
            ErrorKind::Internal,
            format!("loaded backend does not confirm the load: {error}"),
        ));
    }
    Ok(loaded)
}

async fn start<A: Adapter>(
    adapter: &mut A,
    frames: &mut mpsc::Receiver<Frame>,
    out: &mut impl Write,
    watchdog: &Watchdog,
) -> Option<(ModelId, JobPolicy, Loaded)> {
    let loaded = first_load(frames.recv().await).and_then(|load| {
        let loaded = load_checked(adapter, &load, watchdog)?;
        let policy = JobPolicy::new(adapter.descriptor(), loaded.ready.context);
        Ok((load.model_id, policy, loaded))
    });
    match loaded {
        Ok((model_id, policy, loaded)) => {
            if write_reply(out, &Reply::Ready(loaded.ready.clone())).is_err() {
                close_logged(loaded, watchdog);
                return None;
            }
            Some((model_id, policy, loaded))
        }
        Err(failure) => {
            refuse_load(out, &failure);
            None
        }
    }
}

/// Retires an owner whose failure is already reported another way.
fn close_logged(loaded: Loaded, watchdog: &Watchdog) {
    watchdog.arm();
    if loaded.close().is_err() {
        log_diagnostic("engine worker: engine owner shutdown failed");
    }
}

async fn sleep_until(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => std::future::pending().await,
    }
}

/// Runs one job and reports how it ended. The job future is dropped before
/// the final event is sent.
async fn supervise(work: JobFuture, id: JobId, events: mpsc::Sender<JobEvent>) {
    let kind = match AssertUnwindSafe(work).catch_unwind().await {
        Ok(result) => EventKind::Done(result),
        Err(_) => EventKind::Panicked,
    };
    // A closed queue means the worker is retiring and no longer reports.
    let _ = events.send(JobEvent { id, kind }).await;
}

/// Cancels a job and joins its task, so the job future and its backend
/// handle are dropped before the owner closes. With `grace`, the job may
/// stop on its own within it; otherwise, or once it expires, the task is
/// aborted. Returns whether the job stopped on its own.
async fn retire(mut active: Active, grace: Option<Duration>) -> bool {
    active.context.cancel();
    if let Some(grace) = grace {
        if tokio::time::timeout(grace, &mut active.task).await.is_ok() {
            return true;
        }
        log_diagnostic(format_args!(
            "engine worker: job {} did not stop after cancel",
            active.id
        ));
    }
    active.task.abort();
    // An aborted task on this runtime ends at its next yield point.
    let _ = (&mut active.task).await;
    false
}

/// The job in flight. Dropping it cancels the job and stops its task.
struct Active {
    id: JobId,
    kind: JobKind,
    started: bool,
    context: InferenceRequestContext,
    task: JoinHandle<()>,
    /// When a cancelled job must have ended.
    cancel_deadline: Option<Instant>,
}

impl Drop for Active {
    fn drop(&mut self) {
        self.context.cancel();
        self.task.abort();
    }
}

struct Session<W> {
    out: W,
    loaded: Loaded,
    model_id: ModelId,
    policy: JobPolicy,
    serve: Serve,
    events: mpsc::Sender<JobEvent>,
    sequence: JobSequence,
    active: Option<Active>,
    /// The most recent job that received a terminal reply. A late cancel
    /// for it is ignored.
    last_terminated: Option<JobId>,
    watchdog: Watchdog,
}

impl<W: Write> Session<W> {
    fn write(&mut self, reply: &Reply) -> Result<(), Stop> {
        write_reply(&mut self.out, reply).map_err(|_| Stop::Output)
    }

    /// Writes a terminal reply for `id` without starting it.
    fn refuse(&mut self, id: JobId, kind: ErrorKind, message: &str) -> Result<(), Stop> {
        self.last_terminated = Some(id);
        self.write(&error_reply(ReplyId::Job(id), kind, message))
    }

    fn on_frame(&mut self, frame: Option<Frame>) -> Result<(), Stop> {
        let bytes = match frame {
            Some(Ok(bytes)) => bytes,
            None | Some(Err(ReadEnd::Eof)) => return Err(Stop::Eof),
            Some(Err(ReadEnd::Truncated)) => return Err(Stop::Protocol("truncated message")),
            Some(Err(ReadEnd::TooLarge)) => return Err(Stop::Protocol("message is too large")),
            Some(Err(ReadEnd::Io)) => return Err(Stop::Protocol("input read failed")),
        };
        match Request::decode(&bytes) {
            Ok(Request::Chat(job)) => self.submit(JobKind::Chat, job),
            Ok(Request::Completion(job)) => self.submit(JobKind::Completion, job),
            Ok(Request::Count(job)) => self.submit(JobKind::Count, job),
            Ok(Request::Cancel { id }) => self.cancel(id),
            Ok(Request::Shutdown {}) if self.active.is_some() => {
                Err(Stop::Protocol("shutdown while a job is active"))
            }
            Ok(Request::Shutdown {}) => Err(Stop::Shutdown),
            Ok(Request::Load(_)) => Err(Stop::Protocol("unexpected load")),
            Err(_) => Err(Stop::Protocol("malformed message")),
        }
    }

    fn submit(&mut self, kind: JobKind, job: Job) -> Result<(), Stop> {
        if self.sequence.admit(job.id).is_err() {
            return Err(Stop::Protocol("job id does not increase"));
        }
        if self.active.is_some() {
            return self.refuse(job.id, ErrorKind::Busy, "another job is active");
        }
        if let Err(error) = job.check_body(&self.model_id) {
            return self.refuse(job.id, ErrorKind::InvalidRequest, &error.to_string());
        }
        let Some(backend) = self.loaded.backend.clone() else {
            return Err(Stop::Protocol("backend is closed"));
        };
        let Some(request_id) = parse_request_id(job.request_id.as_str()) else {
            return self.refuse(job.id, ErrorKind::InvalidRequest, "request_id is invalid");
        };
        let id = job.id;
        // The job and the session hold the same context, so a cancel reaches
        // the backend through its token.
        let context =
            InferenceRequestContext::with_request_id(request_id).with_stream_usage_observation();
        let input = JobInput {
            kind,
            job,
            backend,
            context: context.clone(),
            emitter: Emitter::new(id, self.events.clone()),
            policy: self.policy,
        };
        let serve = std::sync::Arc::clone(&self.serve);
        // Building the job future inside the task lets a panic there be
        // caught like one while it runs.
        let work: JobFuture = Box::pin(async move { serve(input).await });
        let task = tokio::spawn(supervise(work, id, self.events.clone()));
        self.active = Some(Active {
            id,
            kind,
            started: false,
            context,
            task,
            cancel_deadline: None,
        });
        Ok(())
    }

    /// Retires the worker once its backend has failed for good. A job in
    /// flight receives its terminal reply first.
    fn check_backend(&self) -> Result<(), Stop> {
        if self.active.is_some() {
            return Ok(());
        }
        match self.loaded.state() {
            BackendState::Serving => Ok(()),
            BackendState::Failed => Err(Stop::BackendFailed),
        }
    }

    /// When an idle worker checks its backend again. The end of a job
    /// triggers that check by itself.
    fn idle_check(&self) -> Option<Instant> {
        self.active
            .is_none()
            .then(|| Instant::now() + IDLE_CHECK_INTERVAL)
    }

    fn cancel_deadline(&self) -> Option<Instant> {
        self.active
            .as_ref()
            .and_then(|active| active.cancel_deadline)
    }

    /// A cancelled job did not reach a terminal reply in time.
    fn cancel_expired(&mut self) -> Result<(), Stop> {
        // The job stays active so that retirement aborts and joins its task
        // before the owner closes.
        let Some(id) = self.active.as_ref().map(|active| active.id) else {
            return Ok(());
        };
        log_diagnostic(format_args!(
            "engine worker: job {id} did not stop after cancel"
        ));
        self.refuse(id, ErrorKind::Cancelled, "job did not stop after cancel")?;
        Err(Stop::Abandoned)
    }

    fn cancel(&mut self, id: JobId) -> Result<(), Stop> {
        match &mut self.active {
            Some(active) if active.id == id => {
                active.context.cancel();
                if active.cancel_deadline.is_none() {
                    active.cancel_deadline = Some(Instant::now() + RETIRE_GRACE);
                }
                Ok(())
            }
            _ if self.last_terminated == Some(id) => Ok(()),
            _ => Err(Stop::Protocol("cancel for an unknown job")),
        }
    }

    fn on_event(&mut self, event: JobEvent) -> Result<(), Stop> {
        let Some(active) = self.active.as_mut().filter(|active| active.id == event.id) else {
            return Ok(());
        };
        let id = active.id;
        let reply = match event.kind {
            EventKind::Started if !active.started && active.kind != JobKind::Count => {
                active.started = true;
                Ok(Reply::Started { id })
            }
            EventKind::Delta(text) if active.started && active.kind != JobKind::Count => {
                Ok(Reply::Delta { id, text })
            }
            EventKind::Done(result) => return self.terminate(result),
            EventKind::Panicked => return self.panicked(),
            EventKind::Started | EventKind::Delta(_) => Err(()),
        };
        match reply.map(|reply| write_reply(&mut self.out, &reply)) {
            Ok(Ok(())) => Ok(()),
            Ok(Err(WriteError::Io)) => Err(Stop::Output),
            Ok(Err(WriteError::Encode)) | Err(()) => self.violation(),
        }
    }

    fn terminate(&mut self, result: Result<Outcome, JobFailure>) -> Result<(), Stop> {
        let Some(active) = self.active.take() else {
            return Ok(());
        };
        let id = active.id;
        let reply = match result {
            Ok(Outcome::Counted(tokens)) if active.kind == JobKind::Count => {
                Reply::Counted { id, tokens }
            }
            Ok(Outcome::Finished {
                finish_reason,
                usage,
            }) if active.kind != JobKind::Count && active.started && usage.check().is_ok() => {
                Reply::Finished(Finished {
                    id,
                    finish_reason,
                    usage,
                })
            }
            Ok(_) => {
                self.active = Some(active);
                return self.violation();
            }
            Err(failure) => {
                if let Some(cause) = &failure.cause {
                    log_diagnostic(format_args!(
                        "engine worker: job {id} failed: {}",
                        one_line(&bounded_message(cause))
                    ));
                }
                error_reply(ReplyId::Job(id), failure.kind, &failure.message)
            }
        };
        drop(active);
        self.last_terminated = Some(id);
        self.write(&reply)
    }

    /// Fails the active job with an internal error and retires the worker.
    /// The job stays active so that retirement joins its task before the
    /// owner closes.
    fn abandon(&mut self, message: &str) -> Result<(), Stop> {
        let Some(id) = self.active.as_ref().map(|active| active.id) else {
            return Ok(());
        };
        log_diagnostic(format_args!("engine worker: job {id}: {message}"));
        self.refuse(id, ErrorKind::Internal, message)?;
        Err(Stop::Abandoned)
    }

    /// Ends the worker after the backend produced a reply sequence the
    /// protocol does not allow.
    fn violation(&mut self) -> Result<(), Stop> {
        self.abandon("engine produced an invalid reply")
    }

    /// Ends the worker after a job panicked, since the backend may be left
    /// in an unknown state.
    fn panicked(&mut self) -> Result<(), Stop> {
        self.abandon("engine job failed")
    }

    /// Joins the active job, closes the backend owner, and reports `stopped`
    /// after a requested shutdown whose cleanup succeeded.
    async fn finish(mut self, stop: Stop, events: &mut mpsc::Receiver<JobEvent>) -> Exit {
        self.watchdog.arm();
        events.close();
        if stop == Stop::BackendFailed {
            log_diagnostic("engine worker: engine backend failed permanently");
        }
        // An abandoned job gets no further grace.
        let grace = (stop != Stop::Abandoned).then_some(RETIRE_GRACE);
        let joined_cleanly = match self.active.take() {
            Some(active) => retire(active, grace).await,
            None => true,
        };
        let Session {
            mut out, loaded, ..
        } = self;
        let closed = loaded.close();
        if closed.is_err() {
            log_diagnostic("engine worker: engine owner shutdown failed");
        }
        if closed.is_err() || !joined_cleanly {
            return Exit::Failed;
        }
        match stop {
            Stop::Shutdown => match write_reply(&mut out, &Reply::Stopped {}) {
                Ok(()) => Exit::Clean,
                Err(_) => Exit::Failed,
            },
            Stop::Eof => Exit::Clean,
            Stop::Output | Stop::Abandoned | Stop::BackendFailed => Exit::Failed,
            Stop::Protocol(reason) => {
                log_diagnostic(format_args!("engine worker: protocol failure: {reason}"));
                Exit::Failed
            }
        }
    }
}
