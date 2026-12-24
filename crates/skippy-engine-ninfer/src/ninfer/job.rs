use super::{
    qualification::{Record, nanos},
    request::{Plan, Termination},
    tokenizer::BundleTokenizer,
    transport::{self, PendingText, Sender, Terminal, cancelled},
    worker::State,
};
use skippy_inference_api::{
    FinishReason, InferenceError, InferenceRequestContext, InferenceResult, Usage,
};
use skippy_specialize::trace::GenerationTrace;
use std::{ops::ControlFlow, time::Instant};

type Finish = InferenceResult<FinishReason>;
type EngineResult = ControlFlow<Finish, Finish>;
type SelectToken<'a> = dyn FnMut(u32) -> InferenceResult<bool> + 'a;
pub(super) type Run<'a> = dyn FnMut(&Plan, &dyn Fn() -> bool, &mut SelectToken<'_>, &mut GenerationTrace) -> EngineResult
    + 'a;

pub(super) struct Job {
    pub plan: Plan,
    pub context: InferenceRequestContext,
    pub reply: Sender,
    pub queued: Instant,
}

pub(super) fn run_job(
    job: &Job,
    state: &State,
    cancel: &dyn Fn() -> bool,
    run: &mut Run<'_>,
) -> (bool, InferenceResult<Terminal>) {
    let witness = match (&job.plan.termination, &state.qualification) {
        (Termination::Normal(_), _) => None,
        (Termination::FixedCount(id), Some(sink)) => match sink.begin(*id) {
            Ok(witness) => Some(witness),
            Err(error) => return (false, Err(InferenceError::backend(format!("{error:#}")))),
        },
        (Termination::FixedCount(_), None) => {
            return (
                false,
                Err(InferenceError::internal("NInfer qualification is disabled")),
            );
        }
    };
    let queue_wait_ns = nanos(job.queued.elapsed());
    let mut observation = GenerationTrace::default();
    let mut ids = Vec::with_capacity(job.plan.limit.get());
    let mut first_selection_ns = None;
    let mut second_selection_ns = None;
    let execution = if cancel() {
        ControlFlow::Continue(Err(cancelled()))
    } else {
        let mut on_token = |id| {
            ids.push(id);
            if let Some(witness) = &witness {
                match ids.len() {
                    1 => first_selection_ns = Some(witness.now_ns()),
                    2 => second_selection_ns = Some(witness.now_ns()),
                    _ => {}
                }
            }
        };
        decode_job(
            job,
            &state.tokenizer,
            cancel,
            run,
            &mut observation,
            &mut on_token,
        )
    };
    let (stop, finish) = match execution {
        ControlFlow::Break(finish) => (true, finish),
        ControlFlow::Continue(finish) => (false, finish),
    };
    let mut result = finish.and_then(|finish| {
        if cancel() {
            return Err(cancelled());
        }
        let prompt = u32::try_from(job.plan.ids.len())
            .map_err(|_| InferenceError::internal("NInfer prompt count overflow"))?;
        let output = u32::try_from(ids.len())
            .map_err(|_| InferenceError::internal("NInfer output count overflow"))?;
        Ok(Terminal {
            finish,
            usage: Usage::new(prompt, output),
        })
    });
    if let Some(witness) = witness {
        let record = Record {
            input_ids: &job.plan.ids,
            output_ids: &ids,
            queue_wait_ns,
            admitted_ns: witness.admitted_ns(),
            first_selection_ns,
            second_selection_ns,
            owner_released_ns: observation.drained.then(|| witness.now_ns()),
            owner_available: !stop,
            observation,
        };
        if let Err(error) = witness.finish(&state.ready, &state.tokenizer, &result, record) {
            tracing::error!(%error, "NInfer qualification witness write failed");
            result = Err(InferenceError::backend(format!(
                "write NInfer qualification witness: {error:#}"
            )));
        }
    }
    (stop, result)
}

fn decode_job(
    job: &Job,
    tokenizer: &BundleTokenizer,
    cancel: &dyn Fn() -> bool,
    run: &mut Run<'_>,
    observation: &mut GenerationTrace,
    on_token: &mut dyn FnMut(u32),
) -> EngineResult {
    let (stops, eos) = match &job.plan.termination {
        Termination::Normal(stops) => (stops.as_slice(), tokenizer.eos.as_slice()),
        Termination::FixedCount(_) => (&[][..], &[][..]),
    };
    let send = |text| transport::publish(&job.reply.deltas, text, cancel);
    let mut pending = PendingText::new(stops);
    let mut decoder = tokenizer.hf.decode_stream(true);
    let mut decode_ids = Vec::with_capacity(job.plan.limit.get());
    let mut decoded_bytes = 0;
    let mut delayed = false;
    let execution = run(
        &job.plan,
        cancel,
        &mut |id| {
            on_token(id);
            if eos.contains(&id) {
                return Ok(false);
            }
            decode_ids.push(id);
            let Some(text) = decoder.step(id).map_err(decode_error)? else {
                delayed = true;
                return Ok(false);
            };
            delayed = false;
            decoded_bytes += text.len();
            let (safe, stopped) = pending.push(&text);
            send(safe)?;
            Ok(stopped)
        },
        observation,
    );
    match execution {
        ControlFlow::Break(result) => ControlFlow::Break(result),
        ControlFlow::Continue(finish) => ControlFlow::Continue(finish.and_then(|mut finish| {
            if delayed {
                let text = tokenizer
                    .hf
                    .decode(&decode_ids, true)
                    .map_err(decode_error)?;
                let tail = text.get(decoded_bytes..).ok_or_else(|| {
                    InferenceError::internal("NInfer incremental decode changed its prefix")
                })?;
                let (safe, stopped) = pending.push(tail);
                send(safe)?;
                if stopped {
                    finish = FinishReason::Stop;
                }
            }
            send(pending.finish())?;
            Ok(finish)
        })),
    }
}

fn decode_error(error: impl std::fmt::Display) -> InferenceError {
    InferenceError::backend(format!("NInfer token decode failed: {error}"))
}
