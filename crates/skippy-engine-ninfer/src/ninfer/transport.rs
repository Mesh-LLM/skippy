use futures_util::{Stream, StreamExt, stream};
use skippy_inference_api::{FinishReason, InferenceError, InferenceResult, Usage};
use std::{
    thread,
    time::{Duration, Instant},
};
use tokio::sync::{mpsc, oneshot};

const STREAM_CAPACITY: usize = 8;
const MAX_BACKPRESSURE: Duration = Duration::from_millis(250);

pub(super) struct Terminal {
    pub finish: FinishReason,
    pub usage: Usage,
}

pub(super) enum Event {
    Delta(String),
    Terminal(Terminal),
}

pub(super) struct Sender {
    pub deltas: mpsc::Sender<String>,
    pub terminal: oneshot::Sender<InferenceResult<Terminal>>,
}

pub(super) fn channel() -> (
    Sender,
    impl Stream<Item = InferenceResult<Event>> + Send + 'static,
) {
    let (deltas, rx) = mpsc::channel(STREAM_CAPACITY);
    let (terminal, done) = oneshot::channel::<InferenceResult<Terminal>>();
    let deltas_stream = stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|text| (Ok(Event::Delta(text)), rx))
    });
    let terminal_stream =
        stream::once(async { done.await.map_err(|_| closed())?.map(Event::Terminal) });
    (
        Sender { deltas, terminal },
        deltas_stream.chain(terminal_stream),
    )
}

pub(super) fn publish(
    sender: &mpsc::Sender<String>,
    mut text: String,
    cancel: &dyn Fn() -> bool,
) -> InferenceResult<()> {
    if text.is_empty() {
        return Ok(());
    }
    let started = Instant::now();
    loop {
        if cancel() {
            return Err(cancelled());
        }
        match sender.try_send(text) {
            Ok(()) => return Ok(()),
            Err(mpsc::error::TrySendError::Closed(_)) => return Err(cancelled()),
            Err(mpsc::error::TrySendError::Full(pending)) => text = pending,
        }
        if started.elapsed() >= MAX_BACKPRESSURE {
            return Err(InferenceError::backend(
                "NInfer stream receiver is too slow",
            ));
        }
        // The CUDA owner is not a Tokio worker. Wait in short intervals so
        // cancellation and shutdown do not depend on the client reading again.
        thread::park_timeout(Duration::from_millis(2));
    }
}

pub(super) fn closed() -> InferenceError {
    InferenceError::backend("NInfer worker is closed")
}

pub(super) fn cancelled() -> InferenceError {
    InferenceError::cancelled("NInfer request cancelled")
}

/// Keep only the suffix that could still become a stop string.
pub(super) struct PendingText<'a> {
    stops: &'a [String],
    pending: String,
}

impl<'a> PendingText<'a> {
    pub fn new(stops: &'a [String]) -> Self {
        Self {
            stops,
            pending: String::new(),
        }
    }

    pub fn push(&mut self, text: &str) -> (String, bool) {
        self.pending.push_str(text);
        if let Some(index) = self
            .stops
            .iter()
            .filter_map(|stop| self.pending.find(stop))
            .min()
        {
            self.pending.truncate(index);
            return (self.finish(), true);
        }
        let max_suffix = self.stops.iter().map(String::len).max().unwrap_or_default();
        let keep_from = (self.pending.len().saturating_sub(max_suffix)..self.pending.len())
            .filter(|&index| self.pending.is_char_boundary(index))
            .find(|&index| {
                self.stops
                    .iter()
                    .any(|stop| stop.starts_with(&self.pending[index..]))
            })
            .unwrap_or(self.pending.len());
        let suffix = self.pending.split_off(keep_from);
        (std::mem::replace(&mut self.pending, suffix), false)
    }

    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}
