//! What a drafter is to its target, whatever its family.
//!
//! A drafter proposes the tokens that follow the target's next input, and the
//! target verifies them. The layers above the runtime decide where a drafter
//! may run and what a restore costs it from its [`DrafterShape`], never from
//! its family's name. DFlash-family drafts are [`DrafterShape::RowMirror`]. A
//! drafter that reads the target's state where it lies implements
//! [`InPlaceDrafter`], which makes it a [`DrafterShape::StateReader`].

use std::fmt;
use std::marker::PhantomData;
use std::num::NonZeroU32;
use std::ops::Range;
use std::ptr::NonNull;
use std::time::Instant;

use skippy_ffi::Opaque;

use crate::{DFlashDraftInfo, DFlashProposal, StageModel, StageSession};

/// How a drafter relates to its target's state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DrafterShape {
    /// Reads the committed tokens and keeps state rebuilt from them alone.
    TokenFed,
    /// Reads rows the target publishes after each decode into a cache of its own.
    RowMirror,
    /// Reads the target's own state where it lies and keeps nothing.
    StateReader,
}

/// When a drafter can propose again after its target's state was replaced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DraftAfterRestore {
    /// At once: the restored state is all the context it has.
    AtOnce,
    /// Once it has been fed the restored tokens again.
    AfterTokenReplay,
    /// Only from the rows the target decodes after the restore point.
    AfterNewRows,
}

/// What a drafter needs of the memory that holds its target's state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DraftStateAccess {
    /// Nothing: it never reads target state.
    NoState,
    /// Rows the target copies out for it, which can cross to other memory.
    PublishedRows,
    /// The state itself, in the memory that holds it.
    InPlace,
}

impl DrafterShape {
    /// When a drafter of this shape proposes again after a restore.
    pub const fn after_restore(self) -> DraftAfterRestore {
        match self {
            Self::TokenFed => DraftAfterRestore::AfterTokenReplay,
            Self::RowMirror => DraftAfterRestore::AfterNewRows,
            Self::StateReader => DraftAfterRestore::AtOnce,
        }
    }

    /// What a drafter of this shape needs of the memory holding the state.
    pub const fn state_access(self) -> DraftStateAccess {
        match self {
            Self::TokenFed => DraftStateAccess::NoState,
            Self::RowMirror => DraftStateAccess::PublishedRows,
            Self::StateReader => DraftStateAccess::InPlace,
        }
    }
}

/// The most tokens a drafter proposes at once: at least one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DraftWindow(NonZeroU32);

/// Why a token count is not a draft window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftWindowError {
    /// A window drafts at least one token.
    Empty,
    /// More tokens than a window counts.
    TooLarge { tokens: usize },
}

impl fmt::Display for DraftWindowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("a draft window holds at least one token"),
            Self::TooLarge { tokens } => {
                write!(f, "a draft window cannot hold {tokens} tokens")
            }
        }
    }
}

impl std::error::Error for DraftWindowError {}

impl DraftWindow {
    /// A window of `tokens` draft tokens.
    pub fn new(tokens: usize) -> Result<Self, DraftWindowError> {
        let count = u32::try_from(tokens).map_err(|_| DraftWindowError::TooLarge { tokens })?;
        NonZeroU32::new(count)
            .map(Self)
            .ok_or(DraftWindowError::Empty)
    }

    /// The draft tokens in the window.
    pub const fn tokens(self) -> usize {
        self.0.get() as usize
    }

    /// Rows the target decodes to verify the window: its anchor and every draft.
    pub const fn verify_rows(self) -> u32 {
        self.0.get().saturating_add(1)
    }

    /// The window that fits one target batch of `batch_size` rows beside its
    /// anchor, or `None` when no draft fits.
    pub fn within_batch(self, batch_size: usize) -> Option<Self> {
        self.leaving_one_of(batch_size)
    }

    /// The window worth drafting with `remaining` tokens left to generate, or
    /// `None` when only a serial step is: a verified window commits one token
    /// past its drafts.
    pub fn within_remaining(self, remaining: usize) -> Option<Self> {
        self.leaving_one_of(remaining)
    }

    fn leaving_one_of(self, rows: usize) -> Option<Self> {
        Self::new(self.tokens().min(rows.saturating_sub(1))).ok()
    }
}

/// What an attached drafter is, for policy and telemetry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrafterInfo {
    /// The family's stable name, as telemetry spells it.
    pub family: &'static str,
    pub shape: DrafterShape,
    pub window: DraftWindow,
    /// The target layers it reads, ascending.
    pub target_layers: Vec<u32>,
}

impl DrafterInfo {
    /// What `drafter` is: reading in place is what makes it a state reader.
    pub fn of_in_place(drafter: &dyn InPlaceDrafter) -> Self {
        Self {
            family: drafter.family(),
            shape: DrafterShape::StateReader,
            window: drafter.window(),
            target_layers: drafter.target_layers().to_vec(),
        }
    }
}

impl TryFrom<&DFlashDraftInfo> for DrafterInfo {
    type Error = DraftWindowError;

    fn try_from(info: &DFlashDraftInfo) -> Result<Self, Self::Error> {
        Ok(Self {
            family: info.variant.as_str(),
            shape: DrafterShape::RowMirror,
            window: DraftWindow::new(info.max_draft_tokens)?,
            target_layers: info.target_layer_ids.clone(),
        })
    }
}

/// Tokens a drafter proposes to follow its target's next input.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DraftProposal {
    pub tokens: Vec<i32>,
    /// Time the drafter spent on this proposal.
    pub compute_us: u64,
}

impl From<DFlashProposal> for DraftProposal {
    fn from(proposal: DFlashProposal) -> Self {
        Self {
            tokens: proposal.tokens,
            compute_us: proposal.proposal_compute_us,
        }
    }
}

impl StageModel {
    /// What the drafter attached to this model is, whatever its family.
    /// `Ok(None)` when no drafter is attached.
    pub fn drafter_info(&self) -> Result<Option<DrafterInfo>, DraftWindowError> {
        self.dflash_info()
            .as_ref()
            .map(DrafterInfo::try_from)
            .transpose()
    }
}

/// One lane of a target as an in-place drafter may read it, for one proposal.
///
/// The view borrows the session, so the target cannot decode, rewind or be
/// restored while a drafter holds it.
#[derive(Debug)]
pub struct TargetView<'a> {
    context: NonNull<Opaque>,
    lane: i32,
    anchor_position: u64,
    _target: PhantomData<&'a mut StageSession>,
}

impl TargetView<'_> {
    /// The native context that holds the lane's state.
    pub fn context(&self) -> NonNull<Opaque> {
        self.context
    }

    /// The lane's native sequence.
    pub fn lane(&self) -> i32 {
        self.lane
    }

    /// Where the anchor sits. State at and after this position is not
    /// context the drafter may read.
    pub fn anchor_position(&self) -> u64 {
        self.anchor_position
    }
}

/// Why a session cannot be shown to an in-place drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftViewError {
    /// The session has no native state.
    NoNativeState,
    /// The session's native context is gone.
    NoContext,
    /// The session has no native sequence.
    NoLane,
    /// The native runtime reports no position for the session.
    PositionUnknown,
    /// The anchor lies past what the target has decoded.
    AnchorAhead { anchor_position: u64, position: u64 },
}

impl fmt::Display for DraftViewError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoNativeState => f.write_str("the session has no native state to draft from"),
            Self::NoContext => f.write_str("the session has no native context to draft from"),
            Self::NoLane => f.write_str("the session has no native sequence to draft from"),
            Self::PositionUnknown => f.write_str("the session's native position is unknown"),
            Self::AnchorAhead {
                anchor_position,
                position,
            } => write!(
                f,
                "the draft anchor at position {anchor_position} is past the target's position {position}"
            ),
        }
    }
}

impl std::error::Error for DraftViewError {}

impl StageSession {
    /// This session as an in-place drafter may read it, anchored at the token
    /// it consumes next.
    pub fn draft_view(&mut self) -> Result<TargetView<'_>, DraftViewError> {
        let position = self.draft_position()?;
        self.draft_view_from(position)
    }

    /// The same view anchored at `anchor_position`, for a target that has
    /// already decoded past the anchor.
    pub fn draft_view_at(
        &mut self,
        anchor_position: u64,
    ) -> Result<TargetView<'_>, DraftViewError> {
        let position = self.draft_position()?;
        if anchor_position > position {
            return Err(DraftViewError::AnchorAhead {
                anchor_position,
                position,
            });
        }
        self.draft_view_from(anchor_position)
    }

    fn draft_position(&self) -> Result<u64, DraftViewError> {
        if self.raw.is_null() {
            return Err(DraftViewError::NoNativeState);
        }
        self.native_position()
            .map_err(|_| DraftViewError::PositionUnknown)
    }

    fn draft_view_from(&mut self, anchor_position: u64) -> Result<TargetView<'_>, DraftViewError> {
        let context: *mut Opaque =
            unsafe { skippy_ffi::skippy_session_llama_context(self.raw) }.cast();
        let context = NonNull::new(context).ok_or(DraftViewError::NoContext)?;
        let lane = self
            .native_sequence_id()
            .map_err(|_| DraftViewError::NoLane)?;
        Ok(TargetView {
            context,
            lane,
            anchor_position,
            _target: PhantomData,
        })
    }

    /// Drafts at most `window` tokens to follow `anchor`, the token this
    /// session consumes next, with the draft that mirrors this session.
    /// `None` when it has none. An in-place drafter belongs to the model and
    /// not to a session: its caller uses [`draft_in_place`].
    pub fn draft_propose(
        &mut self,
        anchor: i32,
        window: DraftWindow,
    ) -> anyhow::Result<Option<DraftProposal>> {
        Ok(self
            .dflash_propose(anchor, window.tokens())?
            .map(DraftProposal::from))
    }

    /// Drafts to follow `anchor` at `anchor_position`, for a target that has
    /// already decoded past the anchor. `None` when no draft mirrors this
    /// session.
    pub fn draft_propose_at(
        &mut self,
        anchor: i32,
        anchor_position: u64,
        window: DraftWindow,
    ) -> anyhow::Result<Option<DraftProposal>> {
        Ok(self
            .dflash_propose_at(anchor, anchor_position, window.tokens())?
            .map(DraftProposal::from))
    }
}

/// A drafter that reads its target's state where it lies and keeps nothing
/// between proposals, so that no rewind, restore or handoff has to reach it.
pub trait InPlaceDrafter: Send {
    /// The family's stable name, as telemetry spells it.
    fn family(&self) -> &'static str;

    /// The most tokens it proposes at once.
    fn window(&self) -> DraftWindow;

    /// The target layers whose state it reads, ascending.
    fn target_layers(&self) -> &[u32];

    /// Proposes at most `window` tokens to follow `anchor` on the lane
    /// `target` shows. An empty proposal leaves the step to the target.
    fn propose(
        &mut self,
        target: &TargetView<'_>,
        anchor: i32,
        window: DraftWindow,
    ) -> anyhow::Result<Vec<i32>>;
}

/// What went wrong with one proposal. A drafter is advisory: the target
/// decodes that step serially.
#[derive(Debug)]
pub enum DraftFault {
    /// The drafter failed.
    Failed(anyhow::Error),
    /// It proposed more tokens than it was asked for.
    TooManyTokens { asked: usize, proposed: usize },
    /// It proposed something that is not a token.
    InvalidToken { index: usize, token: i32 },
}

impl fmt::Display for DraftFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Failed(error) => write!(f, "the drafter failed: {error:#}"),
            Self::TooManyTokens { asked, proposed } => write!(
                f,
                "the drafter proposed {proposed} tokens when asked for at most {asked}"
            ),
            Self::InvalidToken { index, token } => {
                write!(f, "the drafter proposed {token} as token {index}")
            }
        }
    }
}

impl std::error::Error for DraftFault {}

/// Drafts with `drafter` and holds what it returns to the drafter contract:
/// no more tokens than the smaller of `window` and its own, and only tokens.
pub fn draft_in_place(
    drafter: &mut dyn InPlaceDrafter,
    target: &TargetView<'_>,
    anchor: i32,
    window: DraftWindow,
) -> Result<DraftProposal, DraftFault> {
    let asked = window.min(drafter.window());
    let started = Instant::now();
    let tokens = drafter
        .propose(target, anchor, asked)
        .map_err(DraftFault::Failed)?;
    if tokens.len() > asked.tokens() {
        return Err(DraftFault::TooManyTokens {
            asked: asked.tokens(),
            proposed: tokens.len(),
        });
    }
    if let Some((index, token)) = tokens
        .iter()
        .copied()
        .enumerate()
        .find(|(_, token)| *token < 0)
    {
        return Err(DraftFault::InvalidToken { index, token });
    }
    Ok(DraftProposal {
        tokens,
        compute_us: u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
    })
}

/// Why a target stage cannot host an in-place drafter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InPlaceRejected {
    /// The drafter reads no layer.
    NoLayers,
    /// Its layers are not ascending without repeats.
    LayersUnordered,
    /// It reads layers this stage does not hold, so they are not here to
    /// read in place.
    LayersElsewhere { missing: Vec<u32> },
}

impl fmt::Display for InPlaceRejected {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoLayers => f.write_str("an in-place drafter reads at least one target layer"),
            Self::LayersUnordered => {
                f.write_str("an in-place drafter's target layers must ascend without repeats")
            }
            Self::LayersElsewhere { missing } => write!(
                f,
                "this stage does not hold target layers {missing:?}, which the drafter reads in place"
            ),
        }
    }
}

impl std::error::Error for InPlaceRejected {}

/// Checks that a stage holding the target layers `held` can host `drafter`.
/// A stage of a split target holds only its own layers' state.
pub fn check_in_place_stage(
    drafter: &dyn InPlaceDrafter,
    held: &Range<u32>,
) -> Result<(), InPlaceRejected> {
    let layers = drafter.target_layers();
    if layers.is_empty() {
        return Err(InPlaceRejected::NoLayers);
    }
    if layers.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(InPlaceRejected::LayersUnordered);
    }
    let missing = layers
        .iter()
        .copied()
        .filter(|layer| !held.contains(layer))
        .collect::<Vec<_>>();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(InPlaceRejected::LayersElsewhere { missing })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DFlashVariant;

    fn window(tokens: usize) -> DraftWindow {
        DraftWindow::new(tokens).unwrap()
    }

    /// A stand-in for a drafter that reads target state in place.
    struct ScriptedDrafter {
        window: DraftWindow,
        layers: Vec<u32>,
        reply: Option<Vec<i32>>,
        asked: Option<DraftWindow>,
        seen: Option<(i32, u64, i32)>,
    }

    impl ScriptedDrafter {
        fn replying(tokens: &[i32]) -> Self {
            Self {
                window: window(4),
                layers: vec![2, 5],
                reply: Some(tokens.to_vec()),
                asked: None,
                seen: None,
            }
        }

        fn failing() -> Self {
            Self {
                reply: None,
                ..Self::replying(&[])
            }
        }
    }

    impl InPlaceDrafter for ScriptedDrafter {
        fn family(&self) -> &'static str {
            "scripted"
        }

        fn window(&self) -> DraftWindow {
            self.window
        }

        fn target_layers(&self) -> &[u32] {
            &self.layers
        }

        fn propose(
            &mut self,
            target: &TargetView<'_>,
            anchor: i32,
            window: DraftWindow,
        ) -> anyhow::Result<Vec<i32>> {
            self.asked = Some(window);
            self.seen = Some((target.lane(), target.anchor_position(), anchor));
            self.reply
                .clone()
                .ok_or_else(|| anyhow::anyhow!("no adapter graph"))
        }
    }

    fn view<'a>(lane: i32, anchor_position: u64) -> TargetView<'a> {
        TargetView {
            context: NonNull::dangling(),
            lane,
            anchor_position,
            _target: PhantomData,
        }
    }

    #[test]
    fn each_shape_states_what_a_restore_costs_it() {
        assert_eq!(
            DrafterShape::TokenFed.after_restore(),
            DraftAfterRestore::AfterTokenReplay
        );
        assert_eq!(
            DrafterShape::RowMirror.after_restore(),
            DraftAfterRestore::AfterNewRows
        );
        assert_eq!(
            DrafterShape::StateReader.after_restore(),
            DraftAfterRestore::AtOnce
        );
    }

    #[test]
    fn each_shape_states_what_it_needs_of_the_state_memory() {
        assert_eq!(
            DrafterShape::TokenFed.state_access(),
            DraftStateAccess::NoState
        );
        assert_eq!(
            DrafterShape::RowMirror.state_access(),
            DraftStateAccess::PublishedRows
        );
        assert_eq!(
            DrafterShape::StateReader.state_access(),
            DraftStateAccess::InPlace
        );
    }

    #[test]
    fn a_window_holds_at_least_one_token() {
        assert_eq!(DraftWindow::new(0), Err(DraftWindowError::Empty));
        assert_eq!(window(1).tokens(), 1);
        assert_eq!(window(15).tokens(), 15);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn a_window_rejects_a_count_it_cannot_hold() {
        let tokens = u32::MAX as usize + 1;
        assert_eq!(
            DraftWindow::new(tokens),
            Err(DraftWindowError::TooLarge { tokens })
        );
    }

    #[test]
    fn verifying_a_window_costs_its_drafts_and_the_anchor() {
        assert_eq!(window(15).verify_rows(), 16);
        assert_eq!(window(6).verify_rows(), 7);
        assert_eq!(window(u32::MAX as usize).verify_rows(), u32::MAX);
    }

    #[test]
    fn a_window_fits_the_target_batch_with_its_anchor() {
        assert_eq!(window(15).within_batch(16), Some(window(15)));
        assert_eq!(window(15).within_batch(8), Some(window(7)));
        assert_eq!(window(15).within_batch(1), None);
        assert_eq!(window(15).within_batch(0), None);
    }

    #[test]
    fn a_window_leaves_the_last_token_to_a_serial_step() {
        assert_eq!(window(8).within_remaining(100), Some(window(8)));
        assert_eq!(window(8).within_remaining(5), Some(window(4)));
        assert_eq!(window(8).within_remaining(2), Some(window(1)));
        assert_eq!(window(8).within_remaining(1), None);
    }

    #[test]
    fn a_dflash_draft_is_a_row_mirror() {
        let dflash = DFlashDraftInfo {
            variant: DFlashVariant::DSpark,
            block_size: 16,
            max_draft_tokens: 15,
            target_layer_ids: vec![2, 62],
            selector_top_k: 0,
        };
        assert_eq!(
            DrafterInfo::try_from(&dflash),
            Ok(DrafterInfo {
                family: "dspark",
                shape: DrafterShape::RowMirror,
                window: window(15),
                target_layers: vec![2, 62],
            })
        );
    }

    #[test]
    fn a_dflash_draft_that_cannot_draft_has_no_window() {
        let dflash = DFlashDraftInfo {
            variant: DFlashVariant::DFlash,
            block_size: 16,
            max_draft_tokens: 0,
            target_layer_ids: vec![2],
            selector_top_k: 0,
        };
        assert_eq!(DrafterInfo::try_from(&dflash), Err(DraftWindowError::Empty));
    }

    #[test]
    fn a_dflash_proposal_is_a_draft_proposal() {
        let proposal = DraftProposal::from(DFlashProposal {
            tokens: vec![7, 8],
            proposal_compute_us: 42,
        });
        assert_eq!(
            proposal,
            DraftProposal {
                tokens: vec![7, 8],
                compute_us: 42
            }
        );
    }

    #[test]
    fn an_in_place_drafter_is_a_state_reader() {
        let drafter = ScriptedDrafter::replying(&[]);
        assert_eq!(
            DrafterInfo::of_in_place(&drafter),
            DrafterInfo {
                family: "scripted",
                shape: DrafterShape::StateReader,
                window: window(4),
                target_layers: vec![2, 5],
            }
        );
    }

    #[test]
    fn drafting_in_place_shows_the_drafter_the_lane_and_the_anchor() {
        let mut drafter = ScriptedDrafter::replying(&[11, 12, 13]);
        let proposal = draft_in_place(&mut drafter, &view(3, 9), 5, window(4)).unwrap();
        assert_eq!(proposal.tokens, vec![11, 12, 13]);
        assert_eq!(drafter.seen, Some((3, 9, 5)));
    }

    #[test]
    fn drafting_in_place_asks_for_the_smaller_of_the_two_windows() {
        let mut drafter = ScriptedDrafter::replying(&[11]);
        draft_in_place(&mut drafter, &view(0, 9), 5, window(15)).unwrap();
        assert_eq!(drafter.asked, Some(window(4)));

        let mut drafter = ScriptedDrafter::replying(&[11]);
        draft_in_place(&mut drafter, &view(0, 9), 5, window(2)).unwrap();
        assert_eq!(drafter.asked, Some(window(2)));
    }

    #[test]
    fn an_empty_proposal_is_not_a_fault() {
        let mut drafter = ScriptedDrafter::replying(&[]);
        let proposal = draft_in_place(&mut drafter, &view(0, 9), 5, window(4)).unwrap();
        assert!(proposal.tokens.is_empty());
    }

    #[test]
    fn a_proposal_longer_than_asked_is_a_fault() {
        let mut drafter = ScriptedDrafter::replying(&[11, 12, 13]);
        let fault = draft_in_place(&mut drafter, &view(0, 9), 5, window(2)).unwrap_err();
        assert!(matches!(
            fault,
            DraftFault::TooManyTokens {
                asked: 2,
                proposed: 3
            }
        ));
    }

    #[test]
    fn a_proposal_holding_a_non_token_is_a_fault() {
        let mut drafter = ScriptedDrafter::replying(&[11, -1, 13]);
        let fault = draft_in_place(&mut drafter, &view(0, 9), 5, window(4)).unwrap_err();
        assert!(matches!(
            fault,
            DraftFault::InvalidToken {
                index: 1,
                token: -1
            }
        ));
    }

    #[test]
    fn a_failing_drafter_is_a_fault_that_names_the_failure() {
        let mut drafter = ScriptedDrafter::failing();
        let fault = draft_in_place(&mut drafter, &view(0, 9), 5, window(4)).unwrap_err();
        assert!(matches!(fault, DraftFault::Failed(_)));
        assert!(fault.to_string().contains("no adapter graph"));
    }

    #[test]
    fn a_stage_hosts_an_in_place_drafter_only_with_every_layer_it_reads() {
        let drafter = ScriptedDrafter::replying(&[]);
        assert_eq!(check_in_place_stage(&drafter, &(0..12)), Ok(()));
        assert_eq!(
            check_in_place_stage(&drafter, &(0..5)),
            Err(InPlaceRejected::LayersElsewhere { missing: vec![5] })
        );
        assert_eq!(
            check_in_place_stage(&drafter, &(6..12)),
            Err(InPlaceRejected::LayersElsewhere {
                missing: vec![2, 5]
            })
        );
    }

    #[test]
    fn an_in_place_drafter_names_its_layers_once_and_in_order() {
        let mut drafter = ScriptedDrafter::replying(&[]);
        drafter.layers = Vec::new();
        assert_eq!(
            check_in_place_stage(&drafter, &(0..12)),
            Err(InPlaceRejected::NoLayers)
        );
        drafter.layers = vec![5, 5];
        assert_eq!(
            check_in_place_stage(&drafter, &(0..12)),
            Err(InPlaceRejected::LayersUnordered)
        );
        drafter.layers = vec![5, 2];
        assert_eq!(
            check_in_place_stage(&drafter, &(0..12)),
            Err(InPlaceRejected::LayersUnordered)
        );
    }

    #[test]
    fn a_session_without_native_state_gives_no_view() {
        let mut session = StageSession::detached_dflash_for_test();
        assert_eq!(
            session.draft_view().unwrap_err(),
            DraftViewError::NoNativeState
        );
        assert_eq!(
            session.draft_view_at(4).unwrap_err(),
            DraftViewError::NoNativeState
        );
    }

    #[test]
    fn a_session_without_a_drafter_proposes_nothing() {
        let mut session = StageSession::detached_dflash_for_test();
        session.dflash = None;
        assert_eq!(session.draft_propose(5, window(4)).unwrap(), None);
        assert_eq!(session.draft_propose_at(5, 9, window(4)).unwrap(), None);
    }

    #[test]
    fn a_session_drafts_through_its_attached_dflash_draft() {
        let mut session = StageSession::detached_dflash_for_test();
        // Position 9 with an empty draft: it has no context to draft from.
        let proposal = session.draft_propose_at(5, 9, window(4)).unwrap().unwrap();
        assert!(proposal.tokens.is_empty());
        assert_eq!(session.dflash_draft_stats().unwrap().proposals, 1);
    }
}
