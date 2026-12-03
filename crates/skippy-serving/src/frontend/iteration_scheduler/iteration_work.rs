//! What a direct iteration does. The chunks of one prompt carry the place the
//! prompt took when it began, so a batch policy can still order two prompts
//! while one of them is between chunks and has nothing queued. A chunk also
//! says how long it may step aside for requests generating tokens.

use skippy_runtime::IterationBatchPhase;
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static NEXT_PROMPT: AtomicU64 = AtomicU64::new(0);

/// A prompt's place in the order prompts began in. Taken once per prompt;
/// no two are equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct PromptStart(u64);

impl PromptStart {
    /// A place after every one taken before it.
    pub(crate) fn next() -> Self {
        Self(NEXT_PROMPT.fetch_add(1, Ordering::Relaxed))
    }

    #[cfg(test)]
    pub(super) fn nth(place: u64) -> Self {
        Self(place)
    }

    pub(crate) const fn place(self) -> u64 {
        self.0
    }
}

/// A chunk of a prompt, or a generated token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IterationWork {
    Prompt(PromptStart),
    Generation,
}

impl IterationWork {
    /// The work of an iteration that is all of it: a prefill is a whole
    /// prompt, beginning now.
    pub(crate) fn unchunked(phase: IterationBatchPhase) -> Self {
        match phase {
            IterationBatchPhase::Prefill => Self::Prompt(PromptStart::next()),
            IterationBatchPhase::Decode => Self::Generation,
        }
    }

    pub(crate) const fn phase(self) -> IterationBatchPhase {
        match self {
            Self::Prompt(_) => IterationBatchPhase::Prefill,
            Self::Generation => IterationBatchPhase::Decode,
        }
    }

    pub(crate) const fn prompt_start(self) -> Option<PromptStart> {
        match self {
            Self::Prompt(start) => Some(start),
            Self::Generation => None,
        }
    }
}

/// Whether the worker may keep a prompt's chunk out of its queue for requests
/// generating tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepAside {
    /// The chunk is queued as it is handed in.
    Never,
    /// The chunk stays out of the queue while any request is generating
    /// tokens, until this instant at the latest.
    Until(Instant),
}

/// What a planned batch policy knows of a prompt chunk, from the lane that
/// offered it. The step may take all of the chunk, or part of it ending on
/// the grid and no shorter than `floor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PromptOffer {
    /// Tokens of the prompt still to prefill, this chunk's included.
    pub(crate) remaining: NonZeroUsize,
    /// Tokens of the prompt already in the session's state.
    pub(crate) done: usize,
    /// Of those, the ones restored from the prefix cache.
    pub(crate) restored: usize,
    /// When the prompt began.
    pub(crate) began: Instant,
    pub(crate) floor: NonZeroUsize,
    /// The most the request will generate, when the policy may read it.
    pub(crate) output_bound: Option<NonZeroU32>,
    /// Tokens past `done` to the next checkpoint the lane keeps, if any.
    pub(crate) next_checkpoint: Option<NonZeroUsize>,
}

/// What a planned batch policy knows of a request generating tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GenerationProgress {
    pub(crate) produced: u32,
    pub(crate) context_tokens: usize,
    pub(crate) output_bound: Option<NonZeroU32>,
}

/// How much of a prompt chunk its step ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChunkTaken {
    Whole,
    /// The first this many tokens; the rest goes back to the lane.
    Part(NonZeroUsize),
}

impl ChunkTaken {
    /// Tokens run of a chunk of `offered`.
    pub(crate) fn tokens(self, offered: usize) -> usize {
        match self {
            Self::Whole => offered,
            Self::Part(tokens) => tokens.get().min(offered),
        }
    }
}

/// What a lane tells a planned batch policy about its row. Rows sent under
/// any other policy carry nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RowFacts {
    None,
    Offer(PromptOffer),
    Progress(GenerationProgress),
}
