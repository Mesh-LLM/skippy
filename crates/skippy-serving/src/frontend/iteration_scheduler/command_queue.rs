//! How a caller hands a command to the scheduler worker when its bounded
//! command queue has no room: new work is refused so the client can retry,
//! while work a request is already part way through waits for room.

use super::*;

/// What a command does when the scheduler's command queue is full.
#[derive(Clone, Copy)]
pub(super) enum WhenQueueFull<'a> {
    /// Refuse with "generation queue is full". For new work, which the client
    /// can retry, and for best-effort work that may be queued from the worker
    /// thread itself, where waiting for the worker would never end.
    Refuse,
    /// Wait for room until the deadline passes or the request is cancelled.
    /// For work of a request that holds a lane and may already have streamed
    /// tokens. Its caller then waits for the result on another thread than
    /// the worker, so the worker keeps draining the queue. Queued from the
    /// worker itself, which is the only thread that makes room, it is refused
    /// instead.
    Wait {
        deadline: Option<Instant>,
        cancellation: Option<&'a skippy_inference_api::CancellationToken>,
    },
}

impl IterationScheduler {
    pub(super) fn enqueue_command(
        &self,
        mut command: SchedulerCommand,
        when_full: WhenQueueFull<'_>,
    ) -> InferenceResult<()> {
        loop {
            if let SchedulerCommand::ExecuteCacheAwareRuntime(operation, ..) = &command
                && let Some(control) = &operation.control
            {
                control.ensure_active()?;
            }
            let observed_pops = self.shared.direct_sessions.command_room_generation();
            match self.shared.commands.try_send(command) {
                Ok(()) => return Ok(()),
                Err(std_mpsc::TrySendError::Disconnected(_)) => {
                    return Err(InferenceError::backend("iteration scheduler stopped"));
                }
                Err(std_mpsc::TrySendError::Full(returned)) => match when_full {
                    WhenQueueFull::Refuse => return Err(generation_queue_full_error()),
                    WhenQueueFull::Wait { .. } if self.on_worker_thread() => {
                        return Err(generation_queue_full_error());
                    }
                    WhenQueueFull::Wait {
                        deadline,
                        cancellation,
                    } => {
                        self.shared.direct_sessions.wait_for_command_room(
                            observed_pops,
                            deadline,
                            cancellation,
                        )?;
                        command = returned;
                    }
                },
            }
        }
    }

    /// Whether the calling thread is this scheduler's worker.
    fn on_worker_thread(&self) -> bool {
        self.shared
            .worker_thread_id
            .get()
            .is_some_and(|&id| id == thread::current().id())
    }
}
