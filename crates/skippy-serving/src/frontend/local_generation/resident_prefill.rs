use crate::frontend::generation::StageOpenAiBackend;
use crate::frontend::iteration_scheduler::iteration_work::{PromptStart, StepAside};
use crate::frontend::iteration_scheduler::{DirectSession, IterationScheduler};
use skippy_inference_api::{CancellationToken, InferenceError, InferenceResult};
use skippy_protocol::{BatchConfig, PrefillChunk};
use skippy_runtime::SamplingConfig;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

const MAX_NATIVE_ITERATION_TOKENS: usize = 2_048;

/// How many of a prompt's tokens each step of its prefill takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrefillChunking {
    /// The same count every step.
    Fixed(NonZeroUsize),
    /// A whole step while no other request is generating tokens. While some
    /// are, `shared` tokens less one for each of them, whose next tokens join
    /// the step: the prompt then holds them up by one shared step at a time.
    Adaptive {
        alone: NonZeroUsize,
        shared: NonZeroUsize,
    },
}

/// How long, in all, a prompt may step aside for requests generating tokens.
fn yield_budget(batch: &BatchConfig) -> Duration {
    batch.prefill_yield_ms.map_or(Duration::ZERO, |ms| {
        Duration::from_millis(u64::from(ms.get()))
    })
}

/// How a chunk handed in at `now` may step aside, with `yield_left` of the
/// prompt's budget unspent.
fn step_aside(yield_left: Duration, deadline: Instant, now: Instant) -> StepAside {
    if yield_left.is_zero() {
        return StepAside::Never;
    }
    StepAside::Until((now + yield_left).min(deadline))
}

impl PrefillChunking {
    /// `step_tokens` is the most one direct iteration may carry.
    fn resolve(batch: &BatchConfig, n_ubatch: Option<u32>, step_tokens: usize) -> Self {
        let microbatch = usize::try_from(n_ubatch.unwrap_or(256))
            .unwrap_or(MAX_NATIVE_ITERATION_TOKENS)
            .clamp(1, MAX_NATIVE_ITERATION_TOKENS);
        let step = step_tokens.clamp(1, MAX_NATIVE_ITERATION_TOKENS);
        let tokens = |count: usize| NonZeroUsize::new(count).unwrap_or(NonZeroUsize::MIN);
        match batch.prefill_chunk.unwrap_or(PrefillChunk::Adaptive) {
            PrefillChunk::Microbatch => Self::Fixed(tokens(microbatch)),
            PrefillChunk::Adaptive => Self::Adaptive {
                alone: tokens(step),
                shared: tokens(
                    batch
                        .prefill_shared_tokens
                        .and_then(|shared| usize::try_from(shared.get()).ok())
                        .unwrap_or(microbatch)
                        .min(step),
                ),
            },
        }
    }

    /// The tokens the next step takes of the `remaining` ones while
    /// `generating` other sessions generate tokens. At least one while any
    /// remain.
    fn next(self, remaining: usize, generating: usize) -> usize {
        let tokens = match self {
            Self::Fixed(tokens) => tokens.get(),
            Self::Adaptive { alone, .. } if generating == 0 => alone.get(),
            Self::Adaptive { shared, .. } => shared.get().saturating_sub(generating).max(1),
        };
        tokens.min(remaining)
    }
}

/// One prompt's cooperative prefill: what all of its segments and chunks
/// share. Begun once per prompt, so a checkpoint boundary cannot send the rest
/// of the prompt behind prompts that began later.
pub(super) struct PromptPrefill<'a> {
    session_id: &'a str,
    start: PromptStart,
    deadline: Instant,
    cancellation: Option<&'a CancellationToken>,
    /// How much longer the prompt's chunks may step aside for requests
    /// generating tokens.
    yield_left: Duration,
    /// Counts the prompt among the sessions the scheduler waits for, across
    /// its checkpoint boundaries too.
    _prefilling: DirectSession,
}

impl<'a> PromptPrefill<'a> {
    pub(super) fn begin(
        session_id: &'a str,
        deadline: Instant,
        cancellation: Option<&'a CancellationToken>,
        batch: &BatchConfig,
        scheduler: &IterationScheduler,
    ) -> Self {
        Self {
            session_id,
            start: PromptStart::next(),
            deadline,
            cancellation,
            yield_left: yield_budget(batch),
            _prefilling: scheduler.prefilling(),
        }
    }

    /// How the next chunk may step aside for requests generating tokens: for
    /// as long as the prompt still may in all, and never past its deadline.
    /// The worker keeps the chunk out of its queue meanwhile, so no batch
    /// waits for the prompt, and the prompt keeps its place among the prompts.
    fn step_aside(&self) -> StepAside {
        step_aside(self.yield_left, self.deadline, Instant::now())
    }

    fn ensure_active(&self) -> InferenceResult<()> {
        if self
            .cancellation
            .is_some_and(CancellationToken::is_cancelled)
        {
            return Err(InferenceError::cancelled(
                "request cancelled during deferred suffix prefill",
            ));
        }
        if Instant::now() >= self.deadline {
            return Err(InferenceError::timeout(
                "cache operation deadline exceeded during deferred suffix prefill",
            ));
        }
        Ok(())
    }
}

pub(in crate::frontend) struct SuffixPrefillOutcome {
    pub(in crate::frontend) predicted: Option<i32>,
    pub(in crate::frontend) chunk_count: usize,
    pub(in crate::frontend) max_batch_size: usize,
    pub(in crate::frontend) runtime_lock_wait_ms: f64,
    pub(in crate::frontend) runtime_lock_hold_ms: f64,
}

impl StageOpenAiBackend {
    /// Submit deferred suffix chunks as first-class native iterations.
    /// Concurrent requests can therefore share a mixed batch instead of each
    /// cache-aware restore closure monopolizing the runtime through its whole
    /// suffix. Sampling is deliberately restricted to the final chunk. Every
    /// chunk carries the prompt's start, so the batch policy keeps the
    /// prompt's place between chunks. Each chunk is sized when it is sent, from
    /// the sessions generating tokens then, and may step aside for them: the
    /// worker keeps it back, and what it reports comes off the prompt's budget.
    pub(super) fn prefill_suffix(
        &self,
        prompt: &mut PromptPrefill<'_>,
        suffix: &[i32],
        sampling: Option<&SamplingConfig>,
        sample_last: bool,
    ) -> InferenceResult<SuffixPrefillOutcome> {
        if suffix.is_empty() {
            return Err(InferenceError::backend(
                "deferred suffix prefill requires at least one token",
            ));
        }
        let chunking = PrefillChunking::resolve(
            &self.config.batch,
            self.config.n_ubatch,
            self.iteration_scheduler.max_iteration_tokens(),
        );
        let channel = self.iteration_scheduler.direct_iteration_channel();
        let mut predicted = None;
        let mut chunk_count = 0usize;
        let mut max_batch_size = 0usize;
        let mut runtime_lock_wait_ms = 0.0;
        let mut runtime_lock_hold_ms = 0.0;
        let mut rest = suffix;
        while !rest.is_empty() {
            prompt.ensure_active()?;
            let generating = self.iteration_scheduler.generating_sessions();
            let (chunk, tail) = rest.split_at(chunking.next(rest.len(), generating));
            let should_sample = sample_last && tail.is_empty();
            let outcome = self.iteration_scheduler.execute_prompt_chunk(
                &channel,
                prompt.session_id,
                chunk,
                sampling,
                should_sample,
                prompt.start,
                prompt.step_aside(),
                prompt.deadline,
                prompt.cancellation,
            )?;
            prompt.yield_left = prompt.yield_left.saturating_sub(outcome.stepped_aside);
            chunk_count = chunk_count.saturating_add(1);
            max_batch_size = max_batch_size.max(outcome.batch_size);
            runtime_lock_wait_ms += outcome.runtime_lock_wait_ms;
            runtime_lock_hold_ms += outcome.runtime_lock_hold_ms;
            if should_sample {
                predicted = Some(outcome.predicted);
            }
            rest = tail;
        }
        Ok(SuffixPrefillOutcome {
            predicted,
            chunk_count,
            max_batch_size,
            runtime_lock_wait_ms,
            runtime_lock_hold_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{PrefillChunking, StepAside, step_aside, yield_budget};
    use skippy_protocol::{BatchConfig, PrefillChunk};
    use std::num::NonZeroU32;
    use std::time::{Duration, Instant};

    fn adaptive(shared: Option<u32>) -> BatchConfig {
        BatchConfig {
            prefill_chunk: Some(PrefillChunk::Adaptive),
            prefill_shared_tokens: shared.and_then(NonZeroU32::new),
            ..BatchConfig::default()
        }
    }

    #[test]
    fn unset_chunking_is_adaptive() {
        assert_eq!(
            PrefillChunking::resolve(&BatchConfig::default(), Some(512), 2048),
            PrefillChunking::resolve(&adaptive(None), Some(512), 2048)
        );
    }

    #[test]
    fn microbatch_chunks_do_not_follow_load() {
        let microbatch = BatchConfig {
            prefill_chunk: Some(PrefillChunk::Microbatch),
            ..BatchConfig::default()
        };
        let chunking = PrefillChunking::resolve(&microbatch, Some(512), 2048);
        assert_eq!(chunking.next(4620, 0), 512);
        assert_eq!(chunking.next(4620, 3), 512);
        assert_eq!(chunking.next(7, 0), 7);
    }

    #[test]
    fn an_adaptive_prompt_takes_a_whole_step_alone_and_leaves_room_for_generated_tokens() {
        let chunking = PrefillChunking::resolve(&adaptive(None), Some(512), 2048);
        assert_eq!(chunking.next(4620, 0), 2048);
        assert_eq!(chunking.next(4620, 3), 509);
        assert_eq!(chunking.next(100, 3), 100);
        assert_eq!(chunking.next(4620, 600), 1);
    }

    #[test]
    fn the_shared_budget_never_exceeds_one_step() {
        let chunking = PrefillChunking::resolve(&adaptive(Some(4096)), Some(512), 2048);
        assert_eq!(chunking.next(4620, 1), 2047);
        // A stage that exports activations steps one microbatch at a time.
        let chunking = PrefillChunking::resolve(&adaptive(Some(4096)), Some(512), 512);
        assert_eq!(chunking.next(4620, 0), 512);
        assert_eq!(chunking.next(4620, 1), 511);
    }

    #[test]
    fn a_prompt_steps_aside_only_when_given_a_budget() {
        assert_eq!(yield_budget(&BatchConfig::default()), Duration::ZERO);
        let yielding = BatchConfig {
            prefill_yield_ms: NonZeroU32::new(1500),
            ..BatchConfig::default()
        };
        assert_eq!(yield_budget(&yielding), Duration::from_millis(1500));
    }

    #[test]
    fn a_chunk_may_step_aside_for_what_is_left_of_the_budget_and_never_past_the_deadline() {
        let now = Instant::now();
        let deadline = now + Duration::from_secs(10);
        assert_eq!(step_aside(Duration::ZERO, deadline, now), StepAside::Never);
        assert_eq!(
            step_aside(Duration::from_secs(2), deadline, now),
            StepAside::Until(now + Duration::from_secs(2))
        );
        assert_eq!(
            step_aside(Duration::from_secs(30), deadline, now),
            StepAside::Until(deadline)
        );
    }
}
