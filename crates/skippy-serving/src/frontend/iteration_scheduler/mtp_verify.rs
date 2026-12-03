//! Native MTP verification, queued so every lane's span verifies in one
//! worker turn under one runtime lease rather than as a runtime operation
//! of its own between other lanes' work.

use super::*;
use crate::runtime_state::{RuntimeMtpVerifyOutput, RuntimeMtpVerifyRequest};

#[cfg(test)]
mod tests;

/// The rows one verify decodes: the committed boundary token, then a
/// non-empty draft.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NativeMtpVerifyRows(Vec<i32>);

impl NativeMtpVerifyRows {
    pub(crate) fn new(boundary: i32, draft: &[i32]) -> InferenceResult<Self> {
        if draft.is_empty() {
            return Err(InferenceError::backend(
                "native MTP verification needs at least one drafted token",
            ));
        }
        Ok(Self(
            std::iter::once(boundary)
                .chain(draft.iter().copied())
                .collect(),
        ))
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn tokens(&self) -> &[i32] {
        &self.0
    }

    pub(crate) fn draft(&self) -> &[i32] {
        &self.0[1..]
    }
}

type MtpVerifyReply = std_mpsc::SyncSender<InferenceResult<NativeMtpVerifyOutcome>>;

pub(super) struct NativeMtpVerify {
    session_id: String,
    rows: NativeMtpVerifyRows,
    sampling: Option<SamplingConfig>,
    max_draft_tokens: usize,
    enqueued_at: Instant,
    reply: MtpVerifyReply,
}

#[derive(Debug)]
pub(crate) struct NativeMtpVerifyOutcome {
    pub(crate) verified: RuntimeMtpVerifyOutput,
    /// How many lanes verified in the same worker turn.
    pub(crate) batch_size: usize,
    pub(crate) queue_wait_ms: f64,
}

impl IterationScheduler {
    /// Verify one lane's drafted span alongside whatever other lanes queued
    /// for the same worker turn.
    pub(crate) fn verify_native_mtp(
        &self,
        session_id: &str,
        rows: &NativeMtpVerifyRows,
        sampling: Option<&SamplingConfig>,
        max_draft_tokens: usize,
    ) -> InferenceResult<NativeMtpVerifyOutcome> {
        let (reply, result) = std_mpsc::sync_channel(1);
        self.enqueue_admitted(SchedulerCommand::VerifyNativeMtp(Box::new(
            NativeMtpVerify {
                session_id: session_id.to_string(),
                rows: rows.clone(),
                sampling: sampling.cloned(),
                max_draft_tokens,
                enqueued_at: Instant::now(),
                reply,
            },
        )))?;
        result.recv().map_err(|error| {
            InferenceError::backend(format!("iteration scheduler stopped: {error}"))
        })?
    }
}

impl SchedulerWorker {
    /// Verify every queued lane's span under one runtime lease, then answer
    /// each lane with its own result.
    pub(super) fn run_native_mtp_verify_batch(&mut self) {
        if self.native_mtp_verifies.is_empty() {
            return;
        }
        let batch = take_native_mtp_verify_batch(&mut self.native_mtp_verifies);
        let mut span = ActiveSpan::start(
            self.telemetry.as_ref(),
            "stage.scheduler_native_mtp_verify",
            SpanLevel::Debug,
        );
        let entered = span.enter();
        let wait = batch
            .iter()
            .map(|verify| verify.enqueued_at.elapsed().as_secs_f64() * 1_000.0)
            .collect::<Vec<_>>();
        let requests = batch
            .iter()
            .map(|verify| RuntimeMtpVerifyRequest {
                session_id: &verify.session_id,
                token_ids: verify.rows.tokens(),
                sampling: verify.sampling.as_ref(),
                max_draft_tokens: verify.max_draft_tokens,
            })
            .collect::<Vec<_>>();
        let mut runtime = self.lock_runtime_traced();
        let hold_started = Instant::now();
        let results = runtime.verify_tokens_sampled_mtp_batch(&requests);
        let hold = hold_started.elapsed();
        let sessions = (
            runtime.active_session_count(),
            runtime.nonempty_active_session_count(),
        );
        drop(runtime);
        (self.active_runtime_sessions, self.cache_wave_sessions) = sessions;
        drop(entered);
        self.record_compute(hold);
        let batch_size = batch.len();
        span.extend_attributes(BTreeMap::from([
            ("skippy.scheduler.batch_size".to_string(), json!(batch_size)),
            (
                "skippy.scheduler.runtime_lock_hold_ms".to_string(),
                json!(hold.as_secs_f64() * 1_000.0),
            ),
        ]));
        span.end();
        for ((verify, result), queue_wait_ms) in batch.into_iter().zip(results).zip(wait) {
            let _ = verify
                .reply
                .send(result.map_err(openai_backend_error).map(|verified| {
                    NativeMtpVerifyOutcome {
                        verified,
                        batch_size,
                        queue_wait_ms,
                    }
                }));
        }
    }
}

/// One span per session: a lane waits for its verify before it sends the
/// next, so a second span from the same session is a caller bug and is
/// answered with an error instead of being verified out of order.
fn take_native_mtp_verify_batch(queue: &mut Vec<NativeMtpVerify>) -> Vec<NativeMtpVerify> {
    let mut seen = BTreeSet::new();
    let (batch, duplicates): (Vec<_>, Vec<_>) = queue
        .drain(..)
        .partition(|verify| seen.insert(verify.session_id.clone()));
    duplicates.into_iter().for_each(|verify| {
        let _ = verify.reply.send(Err(InferenceError::backend(format!(
            "session {} queued a second native MTP verify before the first answered",
            verify.session_id
        ))));
    });
    batch
}
