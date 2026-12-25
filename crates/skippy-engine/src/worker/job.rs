//! One `chat`, `completion` or `count` job as the request translation sees it.

use std::future::Future;
use std::num::NonZeroU32;
use std::pin::Pin;
use std::sync::Arc;

use skippy_inference_api::{InferenceBackend, InferenceRequestContext};
use tokio::sync::mpsc;

use crate::{Capability, Descriptor, ErrorKind, FinishReason, Job, JobId, Usage};

/// Serves one admitted job against the loaded backend.
pub(crate) type Serve = Arc<dyn Fn(JobInput) -> JobFuture + Send + Sync>;

pub(crate) type JobFuture = Pin<Box<dyn Future<Output = Result<Outcome, JobFailure>> + Send>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JobKind {
    Chat,
    Completion,
    /// Counts the prompt tokens of a chat body.
    Count,
}

/// What the loaded engine admits, fixed at load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct JobPolicy {
    /// The loaded context, in tokens.
    pub(crate) context: NonZeroU32,
    /// The most output tokens one job may generate.
    pub(crate) max_output_tokens: NonZeroU32,
    pub(crate) raw_tokens: bool,
    pub(crate) sampling: bool,
    pub(crate) stop: bool,
}

impl JobPolicy {
    pub(crate) fn new(descriptor: &Descriptor, context: NonZeroU32) -> Self {
        Self {
            context,
            max_output_tokens: descriptor.max_output_tokens().min(context),
            raw_tokens: descriptor.supports(Capability::RawTokens),
            sampling: descriptor.supports(Capability::Sampling),
            stop: descriptor.supports(Capability::Stop),
        }
    }
}

/// An admitted job whose body already names the loaded model.
pub(crate) struct JobInput {
    pub(crate) kind: JobKind,
    pub(crate) job: Job,
    pub(crate) backend: Arc<dyn InferenceBackend>,
    /// Carries the job's request ID and is cancelled when the host cancels
    /// the job or the worker retires.
    pub(crate) context: InferenceRequestContext,
    pub(crate) emitter: Emitter,
    pub(crate) policy: JobPolicy,
}

/// The successful end of a job. The worker checks that it fits the job kind
/// and that usage is consistent before reporting it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Outcome {
    Counted(u32),
    Finished {
        finish_reason: FinishReason,
        usage: Usage,
    },
}

/// A job failure reported to the host. The message must not contain prompts,
/// completions or credentials.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct JobFailure {
    pub(crate) kind: ErrorKind,
    pub(crate) message: String,
    /// Why the engine failed, for its operator. The worker writes it to
    /// stderr and never sends it to the host.
    pub(crate) cause: Option<String>,
}

impl JobFailure {
    pub(crate) fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            cause: None,
        }
    }

    pub(crate) fn with_cause(mut self, cause: impl Into<String>) -> Self {
        self.cause = Some(cause.into());
        self
    }
}

#[derive(Debug)]
pub(super) enum EventKind {
    Started,
    Delta(String),
    Done(Result<Outcome, JobFailure>),
    /// The job panicked; its future has been dropped.
    Panicked,
}

#[derive(Debug)]
pub(super) struct JobEvent {
    pub(super) id: JobId,
    pub(super) kind: EventKind,
}

/// The worker stopped listening to this job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Disconnected;

/// Sends `started` and `delta` replies for one job.
pub(crate) struct Emitter {
    id: JobId,
    events: mpsc::Sender<JobEvent>,
}

impl Emitter {
    pub(super) fn new(id: JobId, events: mpsc::Sender<JobEvent>) -> Self {
        Self { id, events }
    }

    /// Reports backend admission. Send once, before any delta. A count job
    /// never sends it; doing so fails the job.
    pub(crate) async fn started(&self) -> Result<(), Disconnected> {
        self.send(EventKind::Started).await
    }

    pub(crate) async fn delta(&self, text: String) -> Result<(), Disconnected> {
        self.send(EventKind::Delta(text)).await
    }

    async fn send(&self, kind: EventKind) -> Result<(), Disconnected> {
        self.events
            .send(JobEvent { id: self.id, kind })
            .await
            .map_err(|_| Disconnected)
    }
}
