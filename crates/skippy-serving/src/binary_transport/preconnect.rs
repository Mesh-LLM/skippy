use std::{
    io,
    net::TcpStream,
    sync::{Arc, Mutex},
    thread,
    time::Duration,
};

use skippy_protocol::StageConfig;

use super::{ShutdownWatch, StickyCancel, stage_execution::connect_binary_downstream_cancellable};

const WARM_DOWNSTREAM_RETRY_SLEEP: Duration = Duration::from_millis(500);
const WARM_DOWNSTREAM_SLOT_POLL: Duration = Duration::from_millis(50);
const WARM_DOWNSTREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(2);

pub(super) struct DownstreamPreconnector {
    stop: StickyCancel,
    task: Option<thread::JoinHandle<()>>,
}

impl DownstreamPreconnector {
    pub(super) fn spawn(
        config: StageConfig,
        warm_downstream: Arc<Mutex<Option<TcpStream>>>,
        stage_shutdown: ShutdownWatch,
    ) -> io::Result<Self> {
        let stop = StickyCancel::new();
        if config.downstream.is_none() {
            return Ok(Self { stop, task: None });
        }
        let local_stop = stop.subscribe();
        let thread_name = format!("skippy-warm-downstream-{}", config.stage_index);
        let task = thread::Builder::new().name(thread_name).spawn(move || {
            run_downstream_preconnector(config, warm_downstream, stage_shutdown, local_stop)
        })?;
        Ok(Self {
            stop,
            task: Some(task),
        })
    }

    pub(super) async fn shutdown(mut self) {
        self.stop.cancel();
        if let Some(task) = self.task.take() {
            let _ = tokio::task::spawn_blocking(move || task.join()).await;
        }
    }
}

impl Drop for DownstreamPreconnector {
    fn drop(&mut self) {
        self.stop.cancel();
        if let Some(task) = self.task.take() {
            // Cancellation can drop the serve future on a Tokio worker.
            // Normal shutdown awaits the join explicitly.
            if let Ok(runtime) = tokio::runtime::Handle::try_current() {
                drop(runtime.spawn_blocking(move || task.join()));
            } else {
                let _ = task.join();
            }
        }
    }
}

fn is_stopped(stage_shutdown: &ShutdownWatch, local_stop: &ShutdownWatch) -> bool {
    stage_shutdown.is_requested() || local_stop.is_requested()
}

fn run_downstream_preconnector(
    config: StageConfig,
    warm_downstream: Arc<Mutex<Option<TcpStream>>>,
    stage_shutdown: ShutdownWatch,
    local_stop: ShutdownWatch,
) {
    while !is_stopped(&stage_shutdown, &local_stop) {
        if warm_slot_is_full(&warm_downstream) {
            thread::sleep(WARM_DOWNSTREAM_SLOT_POLL);
            continue;
        }
        match connect_binary_downstream_cancellable(
            &config,
            WARM_DOWNSTREAM_CONNECT_TIMEOUT,
            &local_stop,
        ) {
            Ok(Some(stream)) => {
                if is_stopped(&stage_shutdown, &local_stop) {
                    return;
                }
                tracing::info!(
                    "downstream warm preconnect ready: stage_id={} local={:?} remote={:?}",
                    config.stage_id,
                    stream.local_addr().ok(),
                    stream.peer_addr().ok(),
                );
                store_warm_stream(&warm_downstream, stream);
            }
            Ok(None) => return,
            Err(error) => {
                if is_stopped(&stage_shutdown, &local_stop) {
                    return;
                }
                tracing::warn!(
                    "downstream warm preconnect failed: stage_id={} error={error:#}",
                    config.stage_id,
                );
                sleep_until_retry_or_shutdown(&stage_shutdown, &local_stop);
            }
        }
    }
}

fn sleep_until_retry_or_shutdown(stage_shutdown: &ShutdownWatch, local_stop: &ShutdownWatch) {
    let deadline = std::time::Instant::now() + WARM_DOWNSTREAM_RETRY_SLEEP;
    while !is_stopped(stage_shutdown, local_stop) {
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            break;
        }
        thread::sleep(remaining.min(WARM_DOWNSTREAM_SLOT_POLL));
    }
}

fn warm_slot_is_full(warm_downstream: &Arc<Mutex<Option<TcpStream>>>) -> bool {
    warm_downstream
        .lock()
        .map(|guard| guard.is_some())
        .unwrap_or(true)
}

fn store_warm_stream(warm_downstream: &Arc<Mutex<Option<TcpStream>>>, stream: TcpStream) {
    let Ok(mut guard) = warm_downstream.lock() else {
        return;
    };
    if guard.is_none() {
        *guard = Some(stream);
    }
}

#[cfg(test)]
mod tests {
    use super::DownstreamPreconnector;
    use crate::binary_transport::{StickyCancel, stage_execution::prefix_cache_test_config};
    use std::{
        net::TcpListener,
        sync::{Arc, Mutex, mpsc},
        thread,
        time::Duration,
    };

    #[test]
    fn dropping_preconnector_signals_and_joins_its_task() {
        let stop = StickyCancel::new();
        let task_shutdown = stop.subscribe();
        let observed_shutdown = task_shutdown.clone();
        let (finished_tx, finished_rx) = mpsc::sync_channel(1);
        let task = thread::spawn(move || {
            while !task_shutdown.is_requested() {
                thread::yield_now();
            }
            finished_tx.send(()).unwrap();
        });
        let preconnector = DownstreamPreconnector {
            stop,
            task: Some(task),
        };

        drop(preconnector);

        assert!(observed_shutdown.is_requested());
        finished_rx
            .try_recv()
            .expect("preconnector task must be joined before the guard is dropped");
    }

    #[tokio::test]
    async fn dropping_preconnector_on_runtime_allows_progress_while_thread_exits() {
        let stop = StickyCancel::new();
        let observed = stop.subscribe();
        let (release, wait) = mpsc::channel();
        let task = thread::spawn(move || wait.recv_timeout(Duration::from_secs(3)).unwrap());
        drop(DownstreamPreconnector {
            stop,
            task: Some(task),
        });
        assert!(observed.is_requested());
        release
            .send(())
            .expect("runtime must progress before the join completes");
    }

    #[test]
    fn spawned_preconnector_stops_and_joins_after_shutdown() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = listener.local_addr().unwrap().to_string();
        drop(listener);
        let mut config = prefix_cache_test_config();
        config.downstream.as_mut().unwrap().endpoint = endpoint;
        let shutdown = StickyCancel::new();
        let preconnector =
            DownstreamPreconnector::spawn(config, Arc::new(Mutex::new(None)), shutdown.subscribe())
                .unwrap();
        thread::sleep(Duration::from_millis(20));

        shutdown.cancel();
        let (finished_tx, finished_rx) = mpsc::sync_channel(1);
        thread::spawn(move || {
            drop(preconnector);
            finished_tx.send(()).unwrap();
        });

        finished_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("spawned preconnector must stop and join within its connect bound");
    }
}
