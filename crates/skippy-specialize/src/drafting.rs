//! How a resident engine drafts with the model's native MTP block.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Drafting {
    pub first_token: FirstToken,
    pub verify: VerifyLaunch,
}

/// When a request gets its first token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FirstToken {
    /// After the draft has read the prompt too.
    AfterDraft,
    /// As soon as the target has read the prompt. The draft reads it afterwards, before
    /// the first round.
    BeforeDraft,
}

/// How the kernels of a full verify are launched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyLaunch {
    Eager,
    /// Captured once per request as CUDA graphs, which later verifies replay.
    RoundGraph,
}
