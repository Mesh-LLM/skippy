use crate::frontend::generation::LocalGeneration;
use crate::frontend::generation::StageOpenAiBackend;
use crate::frontend::iteration_scheduler::iteration_work::{
    GenerationProgress, PromptOffer, PromptStart, StepAside,
};
use crate::frontend::iteration_scheduler::{
    DirectIterationChannel, DirectSession, IterationScheduler, SchedulerIterationOutcome,
};
use skippy_inference_api::{CancellationToken, InferenceError, InferenceResult};
use skippy_protocol::{BatchConfig, BatchPolicyKind, PlanOutputBound, PrefillChunk};
use skippy_runtime::SamplingConfig;
use std::num::{NonZeroU32, NonZeroUsize};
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
    /// A whole step, offered to a planned batch policy, which cuts it.
    Offer(NonZeroUsize),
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

/// Whether a prompt step may spend the prompt's step-aside budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PromptStepAside {
    /// For as much of the budget as is left.
    FromBudget,
    /// Never: the step holds a granted snapshot's reserved sequence ids.
    Never,
}

impl PromptStepAside {
    fn step_aside(self, yield_left: Duration, deadline: Instant, now: Instant) -> StepAside {
        match self {
            Self::FromBudget => step_aside(yield_left, deadline, now),
            Self::Never => StepAside::Never,
        }
    }
}

impl PrefillChunking {
    /// `step_tokens` is the most one direct iteration may carry. The
    /// scheduler refused an explicit shared count above it when it started.
    fn resolve(batch: &BatchConfig, n_ubatch: Option<u32>, step_tokens: usize) -> Self {
        let microbatch = usize::try_from(n_ubatch.unwrap_or(256))
            .unwrap_or(MAX_NATIVE_ITERATION_TOKENS)
            .clamp(1, MAX_NATIVE_ITERATION_TOKENS);
        let step = step_tokens.clamp(1, MAX_NATIVE_ITERATION_TOKENS);
        let tokens = |count: usize| NonZeroUsize::new(count).unwrap_or(NonZeroUsize::MIN);
        if plans_steps(batch) {
            return Self::Offer(tokens(step));
        }
        match batch.prefill_chunk.unwrap_or(PrefillChunk::Adaptive {
            shared_tokens: None,
        }) {
            PrefillChunk::Microbatch => Self::Fixed(tokens(microbatch)),
            PrefillChunk::Adaptive { shared_tokens } => Self::Adaptive {
                alone: tokens(step),
                shared: tokens(
                    shared_tokens
                        .and_then(|shared| usize::try_from(shared.get()).ok())
                        .unwrap_or_else(|| microbatch.min(step)),
                ),
            },
        }
    }

    /// The tokens the next step takes of the `remaining` ones while
    /// `generating` other sessions generate tokens. At least one while any
    /// remain.
    fn next(self, remaining: usize, generating: usize) -> usize {
        let tokens = match self {
            Self::Fixed(tokens) | Self::Offer(tokens) => tokens.get(),
            Self::Adaptive { alone, .. } if generating == 0 => alone.get(),
            Self::Adaptive { shared, .. } => shared.get().saturating_sub(generating).max(1),
        };
        tokens.min(remaining)
    }
}

fn plans_steps(batch: &BatchConfig) -> bool {
    batch.policy.is_some_and(BatchPolicyKind::plans_steps)
}

/// The most a request will generate, when a planned policy may read it.
fn plan_output_bound(batch: &BatchConfig, max_tokens: u32) -> Option<NonZeroU32> {
    match batch.plan.output_bound.unwrap_or_default() {
        PlanOutputBound::None => None,
        PlanOutputBound::MaxTokens => NonZeroU32::new(max_tokens),
    }
}

/// What a prompt tells a planned batch policy with each chunk it offers.
#[derive(Clone, Copy, Debug)]
struct PromptFacts {
    prompt_tokens: usize,
    restored: usize,
    began: Instant,
    output_bound: Option<NonZeroU32>,
    /// The fewest tokens the policy cuts a chunk to.
    min_chunk: NonZeroUsize,
}

/// The fewest tokens a planned policy cuts a chunk to, unset.
const DEFAULT_MIN_CHUNK: NonZeroUsize = NonZeroUsize::new(256).unwrap();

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
    /// What a planned batch policy is told; nothing under any other.
    facts: Option<PromptFacts>,
    /// Where the prompt keeps checkpoints, in prompt order.
    checkpoints: Vec<usize>,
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
        request: &LocalGeneration<'_>,
        restored: usize,
    ) -> Self {
        let facts = plans_steps(batch).then(|| PromptFacts {
            prompt_tokens: request.prompt_token_ids.len(),
            restored,
            began: Instant::now(),
            output_bound: plan_output_bound(batch, request.max_tokens),
            min_chunk: batch
                .plan
                .min_chunk_tokens
                .and_then(|tokens| NonZeroUsize::try_from(tokens).ok())
                .unwrap_or(DEFAULT_MIN_CHUNK),
        });
        Self {
            session_id,
            start: PromptStart::next(),
            deadline,
            cancellation,
            yield_left: yield_budget(batch),
            facts,
            checkpoints: Vec::new(),
            _prefilling: scheduler.prefilling(),
        }
    }

    /// Where the prompt keeps its checkpoints, so its offers can say how far
    /// the next one is.
    pub(super) fn keep_checkpoints(&mut self, mut checkpoints: Vec<usize>) {
        checkpoints.sort_unstable();
        self.checkpoints = checkpoints;
    }

    /// The fewest tokens a planned policy cuts a chunk to; none, unplanned.
    pub(super) fn min_chunk(&self) -> Option<NonZeroUsize> {
        self.facts.map(|facts| facts.min_chunk)
    }

    /// The offer a chunk beginning `at` tokens into the prompt makes, which
    /// the policy cuts no shorter than `floor`.
    fn offer(&self, at: usize, floor: NonZeroUsize) -> Option<PromptOffer> {
        let facts = self.facts?;
        Some(PromptOffer {
            remaining: NonZeroUsize::new(facts.prompt_tokens.saturating_sub(at))?,
            done: at,
            restored: facts.restored,
            began: facts.began,
            floor,
            output_bound: facts.output_bound,
            next_checkpoint: self
                .checkpoints
                .iter()
                .find(|&&checkpoint| checkpoint > at)
                .and_then(|&checkpoint| NonZeroUsize::new(checkpoint - at)),
        })
    }

    pub(super) fn deadline(&self) -> Instant {
        self.deadline
    }

    /// How the next chunk may step aside for requests generating tokens: for
    /// as long as the prompt still may in all, and never past its deadline.
    /// The worker keeps the chunk out of its queue meanwhile, so no batch
    /// waits for the prompt, and the prompt keeps its place among the prompts.
    fn step_aside_for(&self, aside: PromptStepAside) -> StepAside {
        aside.step_aside(self.yield_left, self.deadline, Instant::now())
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

/// One prompt's prefill steps: how many tokens each takes, and where their
/// results come back.
pub(super) struct PrefillSteps {
    chunking: PrefillChunking,
    channel: DirectIterationChannel,
}

/// One step's share of a prompt's prefill.
pub(super) struct PrefillStep {
    pub(super) outcome: SchedulerIterationOutcome,
    pub(super) runtime_lock_wait_ms: f64,
    pub(super) runtime_lock_hold_ms: f64,
}

impl StageOpenAiBackend {
    pub(super) fn prefill_steps(&self) -> PrefillSteps {
        PrefillSteps {
            chunking: PrefillChunking::resolve(
                &self.config.batch,
                self.config.n_ubatch,
                self.iteration_scheduler.max_iteration_tokens(),
            ),
            channel: self.iteration_scheduler.direct_iteration_channel(),
        }
    }

    /// The tokens the next step takes of the `remaining` ones, sized now from
    /// the sessions generating tokens.
    pub(super) fn next_step_tokens(&self, steps: &PrefillSteps, remaining: usize) -> usize {
        steps
            .chunking
            .next(remaining, self.iteration_scheduler.generating_sessions())
    }

    /// Runs one step of `prompt`'s prefill. The step carries the prompt's
    /// start, so the batch policy keeps the prompt's place between steps, and
    /// what it stepped aside comes off the prompt's budget.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_prefill_step(
        &self,
        prompt: &mut PromptPrefill<'_>,
        steps: &PrefillSteps,
        chunk: &[i32],
        at: usize,
        floor: NonZeroUsize,
        sampling: Option<&SamplingConfig>,
        should_sample: bool,
        aside: PromptStepAside,
    ) -> InferenceResult<PrefillStep> {
        prompt.ensure_active()?;
        let outcome = self.iteration_scheduler.execute_prompt_chunk(
            &steps.channel,
            prompt.session_id,
            chunk,
            sampling,
            should_sample,
            prompt.start,
            prompt.step_aside_for(aside),
            prompt.offer(at, floor),
            prompt.deadline,
            prompt.cancellation,
        )?;
        prompt.yield_left = prompt.yield_left.saturating_sub(outcome.stepped_aside);
        Ok(PrefillStep {
            runtime_lock_wait_ms: outcome.runtime_lock_wait_ms,
            runtime_lock_hold_ms: outcome.runtime_lock_hold_ms,
            outcome,
        })
    }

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
        at: usize,
        sampling: Option<&SamplingConfig>,
        sample_last: bool,
    ) -> InferenceResult<SuffixPrefillOutcome> {
        if suffix.is_empty() {
            return Err(InferenceError::backend(
                "deferred suffix prefill requires at least one token",
            ));
        }
        let steps = self.prefill_steps();
        let mut predicted = None;
        let mut chunk_count = 0usize;
        let mut max_batch_size = 0usize;
        let mut runtime_lock_wait_ms = 0.0;
        let mut runtime_lock_hold_ms = 0.0;
        let mut rest = suffix;
        let mut at = at;
        while !rest.is_empty() {
            let (chunk, tail) = rest.split_at(self.next_step_tokens(&steps, rest.len()));
            let step = self.run_prefill_step(
                prompt,
                &steps,
                chunk,
                at,
                NonZeroUsize::MIN,
                sampling,
                sample_last && tail.is_empty(),
                PromptStepAside::FromBudget,
            )?;
            let taken = step.outcome.taken.tokens(chunk.len());
            let should_sample = sample_last && taken == rest.len();
            chunk_count = chunk_count.saturating_add(1);
            max_batch_size = max_batch_size.max(step.outcome.batch_size);
            runtime_lock_wait_ms += step.runtime_lock_wait_ms;
            runtime_lock_hold_ms += step.runtime_lock_hold_ms;
            if should_sample {
                predicted = Some(step.outcome.predicted);
            }
            rest = &rest[taken..];
            at += taken;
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

impl StageOpenAiBackend {
    /// What a planned batch policy may know of a request `produced` tokens
    /// into its output; nothing under any other policy.
    pub(super) fn generation_progress(
        &self,
        request: &LocalGeneration<'_>,
        produced: usize,
    ) -> Option<GenerationProgress> {
        plans_steps(&self.config.batch).then(|| GenerationProgress {
            produced: u32::try_from(produced).unwrap_or(u32::MAX),
            context_tokens: request.prompt_token_ids.len().saturating_add(produced),
            output_bound: plan_output_bound(&self.config.batch, request.max_tokens),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{PrefillChunking, PromptStepAside, StepAside, step_aside, yield_budget};
    use skippy_protocol::{BatchConfig, PrefillChunk};
    use std::num::NonZeroU32;
    use std::time::{Duration, Instant};

    fn adaptive(shared: Option<u32>) -> BatchConfig {
        BatchConfig {
            prefill_chunk: Some(PrefillChunk::Adaptive {
                shared_tokens: shared.and_then(NonZeroU32::new),
            }),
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
    fn an_explicit_shared_budget_is_taken_as_given() {
        let chunking = PrefillChunking::resolve(&adaptive(Some(1024)), Some(512), 2048);
        assert_eq!(chunking.next(4620, 0), 2048);
        assert_eq!(chunking.next(4620, 1), 1023);
    }

    #[test]
    fn the_default_shared_budget_never_exceeds_one_step() {
        let chunking = PrefillChunking::resolve(&adaptive(None), Some(1024), 512);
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

    #[test]
    fn only_a_step_from_the_budget_may_step_aside() {
        let now = Instant::now();
        let deadline = now + Duration::from_secs(10);
        let budget = Duration::from_secs(2);
        assert_eq!(
            PromptStepAside::FromBudget.step_aside(budget, deadline, now),
            StepAside::Until(now + budget)
        );
        assert_eq!(
            PromptStepAside::Never.step_aside(budget, deadline, now),
            StepAside::Never
        );
    }
}
