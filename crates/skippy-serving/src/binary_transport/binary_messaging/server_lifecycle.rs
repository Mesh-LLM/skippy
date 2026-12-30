//! Own async binary-stage startup, shutdown, and embedded frontend tasks.
use std::{future::Future, pin::Pin, sync::Arc};

use anyhow::{Context, Result};
use skippy_runtime::ActivationBoundaryDesc;
use tokio::sync::watch;

use super::{BinaryStageOptions, run_binary_stage};

pub async fn serve_binary_stage(options: BinaryStageOptions) -> Result<()> {
    serve_binary_stage_with_shutdown(options, std::future::pending::<()>()).await
}

pub async fn serve_binary_stage_with_shutdown(
    options: BinaryStageOptions,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<()> {
    serve_binary_stage_with_shutdown_and_boundary_observer(
        options,
        None,
        shutdown,
        |_, _, _, _, _| {},
    )
    .await
}

pub(crate) async fn serve_binary_stage_with_shutdown_and_boundary_observer(
    options: BinaryStageOptions,
    sessions: Option<Arc<dyn crate::stage_session::StageSessions>>,
    shutdown: impl Future<Output = ()> + Send + 'static,
    boundary_observer: impl FnOnce(
        Option<ActivationBoundaryDesc>,
        Option<ActivationBoundaryDesc>,
        Option<crate::split_dflash::SplitDFlashAttached>,
        Option<String>,
        crate::local_execution::LocalExecutionClock,
    ) + Send
    + 'static,
) -> Result<()> {
    run_binary_stage(options, sessions, shutdown, boundary_observer).await
}

/// Sticky one-way cancellation latch backed by a `watch` channel. Uses
/// `send_replace(true)` so triggering with zero subscribers is still observed
/// by any subscriber attached later.
pub(crate) struct StickyCancel(watch::Sender<bool>);

impl StickyCancel {
    #[must_use]
    pub(crate) fn new() -> Self {
        let (tx, _) = watch::channel(false);
        Self(tx)
    }

    pub(crate) fn cancel(&self) {
        let _ = self.0.send_replace(true);
    }

    #[must_use]
    pub(crate) fn is_cancelled(&self) -> bool {
        *self.0.borrow()
    }

    #[must_use]
    pub(crate) fn subscribe(&self) -> ShutdownWatch {
        ShutdownWatch(self.0.subscribe())
    }
}

impl Default for StickyCancel {
    fn default() -> Self {
        Self::new()
    }
}

/// Read-only view of a [`StickyCancel`] latch.
#[derive(Clone)]
pub(crate) struct ShutdownWatch(watch::Receiver<bool>);

impl ShutdownWatch {
    #[must_use]
    pub(crate) fn is_requested(&self) -> bool {
        *self.0.borrow() || self.0.has_changed().is_err()
    }

    pub(crate) async fn wait(&mut self) {
        let _ = self.0.wait_for(|&stopped| stopped).await;
    }
}

/// Poll a blocking stage-init task while still driving the caller's shutdown
/// future. If shutdown fires during init, signal `shutdown_cancel` immediately
/// and still join the blocking task so its resources drop cleanly.
pub(super) async fn await_blocking_with_shutdown<T, F>(
    mut handle: tokio::task::JoinHandle<T>,
    mut shutdown: Pin<&mut F>,
    shutdown_cancel: &StickyCancel,
) -> std::result::Result<(T, bool), tokio::task::JoinError>
where
    F: Future<Output = ()>,
{
    tokio::select! {
        biased;
        () = shutdown.as_mut() => {
            shutdown_cancel.cancel();
            handle.await.map(|value| (value, true))
        }
        result = &mut handle => result.map(|value| (value, false)),
    }
}

/// Own the frontend task so startup failures, panics and early worker errors
/// cannot leave a detached listener behind.
pub(super) struct EmbeddedFrontendTask(pub(super) Option<tokio::task::JoinHandle<Result<()>>>);

impl EmbeddedFrontendTask {
    #[cfg(test)]
    pub(super) fn is_finished(&self) -> bool {
        self.0.as_ref().is_none_or(|task| task.is_finished())
    }

    pub(super) async fn wait(&mut self) -> Result<()> {
        let Some(task) = self.0.as_mut() else {
            return std::future::pending().await;
        };
        let result = task.await.context("embedded OpenAI task failed");
        self.0 = None;
        result?
    }

    pub(super) async fn finish(mut self) -> Result<()> {
        if let Some(task) = self.0.as_mut() {
            let result = task.await.context("embedded OpenAI task failed");
            self.0 = None;
            result??;
        }
        Ok(())
    }
}

impl Drop for EmbeddedFrontendTask {
    fn drop(&mut self) {
        if let Some(task) = self.0.take() {
            task.abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::anyhow;
    use std::time::Duration;

    #[tokio::test]
    async fn embedded_frontend_failure_and_panic_are_returned_to_the_owner() {
        let failed = super::EmbeddedFrontendTask(Some(tokio::spawn(async {
            Err(anyhow!("frontend bind failed"))
        })));
        assert!(
            failed
                .finish()
                .await
                .unwrap_err()
                .to_string()
                .contains("bind failed")
        );
        let panicked = super::EmbeddedFrontendTask(Some(tokio::spawn(async {
            panic!("frontend panic");
            #[allow(
                unreachable_code,
                reason = "explicit return type annotation after intentional panic in test"
            )]
            Ok(())
        })));
        assert!(
            panicked
                .finish()
                .await
                .unwrap_err()
                .to_string()
                .contains("task failed")
        );
    }

    #[tokio::test]
    async fn early_worker_exit_cancels_the_owned_frontend() {
        let (dropped, observed) = tokio::sync::oneshot::channel::<()>();
        let task = super::EmbeddedFrontendTask(Some(tokio::spawn(async move {
            let _dropped = dropped;
            std::future::pending::<()>().await;
            Ok(())
        })));
        drop(task);
        assert!(
            tokio::time::timeout(Duration::from_secs(1), observed)
                .await
                .unwrap()
                .is_err()
        );
    }

    #[tokio::test]
    async fn cancelling_the_join_also_cancels_the_frontend() {
        let (dropped, observed) = tokio::sync::oneshot::channel::<()>();
        let task = super::EmbeddedFrontendTask(Some(tokio::spawn(async move {
            let _dropped = dropped;
            std::future::pending::<()>().await;
            Ok(())
        })));
        let owner = tokio::spawn(task.finish());
        tokio::task::yield_now().await;
        owner.abort();
        let _ = owner.await;
        assert!(
            tokio::time::timeout(Duration::from_secs(1), observed)
                .await
                .unwrap()
                .is_err()
        );
    }

    #[tokio::test]
    async fn frontend_remains_owned_until_inflight_work_finishes_after_stop() {
        let shutdown = StickyCancel::new();
        let mut requested = shutdown.subscribe();
        let (draining, started) = tokio::sync::oneshot::channel();
        let (release, finished) = tokio::sync::oneshot::channel();
        let task = super::EmbeddedFrontendTask(Some(tokio::spawn(async move {
            requested.wait().await;
            let _ = draining.send(());
            finished.await.context("drain interrupted")?;
            Ok(())
        })));
        shutdown.cancel();
        tokio::time::timeout(Duration::from_secs(1), started)
            .await
            .unwrap()
            .unwrap();
        assert!(
            !task.is_finished(),
            "stop request must not detach an active frontend"
        );
        release.send(()).unwrap();
        task.finish().await.unwrap();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn frontend_and_shutdown_progress_while_stage_init_blocks() {
        let (stop, stopped) = tokio::sync::oneshot::channel();
        let (ready, observed_ready) = tokio::sync::oneshot::channel();
        let owner = tokio::spawn(async move {
            let shutdown_cancel = StickyCancel::new();
            let init_stop = shutdown_cancel.subscribe();
            let mut frontend_stop = init_stop.clone();
            let frontend = EmbeddedFrontendTask(Some(tokio::spawn(async move {
                let _ = ready.send(());
                frontend_stop.wait().await;
                Ok(())
            })));
            let shutdown = async move {
                let _ = stopped.await;
            };
            tokio::pin!(shutdown);
            let handle = tokio::task::spawn_blocking(move || {
                while !init_stop.is_requested() {
                    std::thread::sleep(Duration::from_millis(1));
                }
            });
            let ((), fired) =
                await_blocking_with_shutdown(handle, shutdown.as_mut(), &shutdown_cancel)
                    .await
                    .context("blocking init failed")?;
            assert!(fired);
            frontend.finish().await
        });
        tokio::time::timeout(Duration::from_secs(1), observed_ready)
            .await
            .unwrap()
            .unwrap();
        stop.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(1), owner)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn aborting_owner_stops_the_blocking_stage_loop() {
        let (entered, observed_entered) = tokio::sync::oneshot::channel();
        let (exited, observed_exited) = tokio::sync::oneshot::channel();
        let owner = tokio::spawn(async move {
            let shutdown_cancel = StickyCancel::new();
            let stop_watch = shutdown_cancel.subscribe();
            let shutdown = std::future::pending::<()>();
            tokio::pin!(shutdown);
            let handle = tokio::task::spawn_blocking(move || {
                let _ = entered.send(());
                while !stop_watch.is_requested() {
                    std::thread::sleep(Duration::from_millis(1));
                }
                let _ = exited.send(());
            });
            await_blocking_with_shutdown(handle, shutdown.as_mut(), &shutdown_cancel)
                .await
                .context("blocking worker failed")?;
            Ok::<(), anyhow::Error>(())
        });
        tokio::time::timeout(Duration::from_secs(1), observed_entered)
            .await
            .unwrap()
            .unwrap();
        owner.abort();
        assert!(owner.await.unwrap_err().is_cancelled());
        tokio::time::timeout(Duration::from_secs(1), observed_exited)
            .await
            .unwrap()
            .unwrap();
    }
}
