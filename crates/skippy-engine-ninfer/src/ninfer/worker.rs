use super::{
    Ready, Running,
    backend::Backend,
    job::{Job, Run, run_job},
    qualification::Sink,
    request::{ContextWindow, Plan},
    tokenizer::BundleTokenizer,
    transport::{self, Event, cancelled, closed},
};
use anyhow::{Context, Result};
use futures_util::Stream;
use skippy_engine::BackendState;
use skippy_inference_api::{InferenceError, InferenceRequestContext, InferenceResult};
use std::{
    sync::{
        Arc, Mutex, MutexGuard,
        mpsc::{Receiver, SyncSender, TrySendError, sync_channel},
    },
    thread::{self, JoinHandle},
    time::Instant,
};

/// At most one job runs and one waits. Shutdown and terminal decisions
/// are serialized with request admission.
#[derive(Clone)]
pub(super) struct Mailbox(Arc<Mutex<Option<SyncSender<Job>>>>);

impl Mailbox {
    fn sender(&self) -> MutexGuard<'_, Option<SyncSender<Job>>> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(super) fn closed(&self) -> bool {
        self.sender().is_none()
    }

    fn close(&self) {
        drop(self.sender().take());
    }

    pub(super) fn submit(
        &self,
        plan: Plan,
        context: InferenceRequestContext,
    ) -> InferenceResult<impl Stream<Item = InferenceResult<Event>> + Send + use<>> {
        if context.is_cancelled() {
            return Err(cancelled());
        }
        let (reply, result) = transport::channel();
        self.sender()
            .as_ref()
            .ok_or_else(closed)?
            .try_send(Job {
                plan,
                context,
                reply,
                queued: Instant::now(),
            })
            .map_err(|error| match error {
                TrySendError::Full(_) => InferenceError::backend("NInfer worker is busy"),
                TrySendError::Disconnected(_) => closed(),
            })?;
        Ok(result)
    }
}

pub(super) struct Worker {
    mailbox: Mailbox,
    jobs: Receiver<Job>,
}

pub(super) struct State {
    pub ready: Ready,
    pub tokenizer: Arc<BundleTokenizer>,
    pub window: ContextWindow,
    pub qualification: Option<Sink>,
}

pub(super) struct Startup {
    ready: Ready,
    tokenizer: Arc<BundleTokenizer>,
    window: ContextWindow,
    qualification: bool,
}

impl Worker {
    pub(super) fn serve(
        &self,
        publish: SyncSender<Startup>,
        state: State,
        run: &mut Run<'_>,
    ) -> Result<()> {
        publish
            .send(Startup {
                ready: state.ready.clone(),
                tokenizer: state.tokenizer.clone(),
                window: state.window,
                qualification: state.qualification.is_some(),
            })
            .context("NInfer startup receiver closed")?;
        let _closing = CloseOnDrop(&self.mailbox);
        while let Ok(job) = self.jobs.recv() {
            let cancelled_now = || {
                self.mailbox.closed()
                    || job.context.is_cancelled()
                    || job.reply.deltas.is_closed()
                    || job.reply.terminal.is_closed()
            };
            let (stop, result) = run_job(&job, &state, &cancelled_now, run);
            let mut sender = self.mailbox.sender();
            let receiver_gone = job.context.is_cancelled()
                || job.reply.deltas.is_closed()
                || job.reply.terminal.is_closed();
            let result = if result.is_ok() && (sender.is_none() || receiver_gone) {
                Err(cancelled())
            } else {
                result
            };
            if stop {
                drop(sender.take());
            }
            // The delta sender closes first; terminal delivery never blocks retirement.
            drop(job.reply.deltas);
            drop(job.reply.terminal.send(result));
            drop(sender);
        }
        Ok(())
    }
}

/// Closes admission as soon as the job loop ends, also by a panic, so the
/// failure is visible while the device teardown that follows still runs.
struct CloseOnDrop<'a>(&'a Mailbox);

impl Drop for CloseOnDrop<'_> {
    fn drop(&mut self) {
        self.0.close();
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.mailbox.close();
    }
}

pub(super) struct Owner {
    mailbox: Mailbox,
    thread: Option<JoinHandle<Result<()>>>,
}

impl Owner {
    /// Only the owner's end or its shutdown closes admission.
    pub(super) fn state(&self) -> BackendState {
        if self.mailbox.closed() {
            BackendState::Failed
        } else {
            BackendState::Serving
        }
    }

    pub(super) fn shutdown(mut self) -> Result<()> {
        self.join()
    }

    fn join(&mut self) -> Result<()> {
        self.mailbox.close();
        self.thread.take().map_or(Ok(()), |thread| {
            thread
                .join()
                .map_err(|_| anyhow::anyhow!("NInfer worker panicked"))?
        })
    }
}

impl Drop for Owner {
    fn drop(&mut self) {
        if let Err(error) = self.join() {
            skippy_engine::log_diagnostic(format_args!(
                "skippy-engine-ninfer: worker shutdown failed: {error:#}"
            ));
        }
    }
}

pub(super) fn spawn(
    run: impl FnOnce(&Worker, SyncSender<Startup>) -> Result<()> + Send + 'static,
) -> Result<Running> {
    let (sender, jobs) = sync_channel(1);
    let mailbox = Mailbox(Arc::new(Mutex::new(Some(sender))));
    let worker = Worker {
        mailbox: mailbox.clone(),
        jobs,
    };
    let (publish, ready) = sync_channel(0);
    let thread = thread::Builder::new()
        .name("skippy-ninfer".into())
        .spawn(move || run(&worker, publish))
        .context("spawn NInfer owner")?;
    let owner = Owner {
        mailbox: mailbox.clone(),
        thread: Some(thread),
    };
    let Ok(startup) = ready.recv() else {
        owner.shutdown()?;
        anyhow::bail!("NInfer worker exited before readiness");
    };
    Ok(Running {
        ready: startup.ready,
        backend: Arc::new(Backend {
            mailbox,
            tokenizer: startup.tokenizer,
            window: startup.window,
            qualification: startup.qualification,
        }),
        owner,
    })
}
