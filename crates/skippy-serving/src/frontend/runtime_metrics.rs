//! Local observations owned by one loaded stage and its generation frontend.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use skippy_runtime::ModelWorkload;

use crate::runtime_state::{RuntimeState, panic_recovery::lock_runtime};
use crate::telemetry::now_unix_nanos;

use super::generation::{GenerationConcurrencyController, StageOpenAiBackend};

const SAMPLE_INTERVAL: Duration = Duration::from_millis(200);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SharedKvPoolSnapshot {
    pub used_cells: u64,
    pub total_cells: u64,
    /// When both cell counts were read under the native runtime lock.
    pub captured_at_unix_nanos: i64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RuntimeMetricsSnapshot {
    pub captured_at_unix_nanos: i64,
    pub shared_kv_pool: Option<SharedKvPoolSnapshot>,
    pub active_requests: usize,
    pub waiting_requests: usize,
    /// Aggregate text generation output tokens per wall-clock second in the
    /// last measured interval, including tokens accepted by speculative decoding.
    /// Absent until a sampling interval has completed.
    pub decode_tokens_per_second: Option<f64>,
}

/// Bounded in-process capture for a serving backend. Reading it does not start
/// a request, turn on debug tracing, or create an exporter.
pub struct RuntimeMetricsSource {
    runtime: Arc<Mutex<RuntimeState>>,
    kv: Arc<Mutex<KvPoolMonitor>>,
    generation: Arc<GenerationConcurrencyController>,
    waiting_requests: Arc<AtomicUsize>,
    decode: Option<Mutex<DecodeRate>>,
}

impl RuntimeMetricsSource {
    pub(super) fn new(backend: &StageOpenAiBackend) -> Self {
        let runtime = backend.runtime.clone();
        let kv = Arc::new(Mutex::new(KvPoolMonitor::default()));
        {
            let mut stage = lock_runtime(&runtime);
            stage.shared_kv_monitor = Some(kv.clone());
            stage.refresh_shared_kv_usage();
        }
        let decode = matches!(
            backend.model_workload(),
            Ok(ModelWorkload::CausalGeneration | ModelWorkload::EncoderDecoder)
        )
        .then(|| {
            Mutex::new(DecodeRate {
                at: Instant::now(),
                tokens: 0,
                rate: None,
            })
        });
        Self {
            runtime,
            kv,
            generation: backend.generation_limit.clone(),
            waiting_requests: backend.generation_queue_depth.clone(),
            decode,
        }
    }

    /// Returns current admission counts and the latest measurements. Never waits
    /// for the inference lock. A cached pool reading keeps its capture time.
    pub fn snapshot(&self) -> RuntimeMetricsSnapshot {
        if let Ok(runtime) = self.runtime.try_lock() {
            runtime.refresh_shared_kv_usage();
        }
        let shared_kv_pool = self
            .kv
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .sample;
        let decode_tokens_per_second = self.decode.as_ref().and_then(|decode| {
            let mut rate = decode.lock().unwrap_or_else(PoisonError::into_inner);
            rate.observe(Instant::now(), self.generation.output_tokens())
        });
        RuntimeMetricsSnapshot {
            captured_at_unix_nanos: now_unix_nanos(),
            shared_kv_pool,
            active_requests: self.generation.active_requests(),
            waiting_requests: self.waiting_requests.load(Ordering::Acquire),
            decode_tokens_per_second,
        }
    }
}

#[derive(Default)]
pub(crate) struct KvPoolMonitor {
    last_attempt: Option<Instant>,
    sample: Option<SharedKvPoolSnapshot>,
}

impl RuntimeState {
    pub(crate) fn refresh_shared_kv_usage(&self) {
        let Some(monitor) = &self.shared_kv_monitor else {
            return;
        };
        let now = Instant::now();
        let mut monitor = monitor.lock().unwrap_or_else(PoisonError::into_inner);
        if monitor
            .last_attempt
            .is_some_and(|last| now.duration_since(last) < SAMPLE_INTERVAL)
        {
            return;
        }
        monitor.last_attempt = Some(now);
        // SAFETY: The owning runtime serializes all access to the shared context.
        monitor.sample =
            unsafe { self.model.shared_kv_usage() }.map(|usage| SharedKvPoolSnapshot {
                used_cells: usage.used_cells,
                total_cells: usage.total_cells,
                captured_at_unix_nanos: now_unix_nanos(),
            });
    }
}

struct DecodeRate {
    at: Instant,
    tokens: u64,
    rate: Option<f64>,
}

impl DecodeRate {
    fn observe(&mut self, now: Instant, tokens: u64) -> Option<f64> {
        let elapsed = now.duration_since(self.at);
        if elapsed >= SAMPLE_INTERVAL {
            self.rate = Some(tokens.wrapping_sub(self.tokens) as f64 / elapsed.as_secs_f64());
            self.at = now;
            self.tokens = tokens;
        }
        self.rate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_rate_reports_a_measured_idle_interval_as_zero() {
        let start = Instant::now();
        let mut rate = DecodeRate {
            at: start,
            tokens: 0,
            rate: None,
        };
        assert_eq!(rate.observe(start, 0), None);
        assert_eq!(
            rate.observe(start + Duration::from_millis(500), 30),
            Some(60.0)
        );
        assert_eq!(rate.observe(start + Duration::from_secs(1), 30), Some(0.0));
    }
}
