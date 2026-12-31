//! Drafting: the draft reads the prompt, then each round proposes up to four tokens, runs
//! them through the target, drops the rejected rows and lets the draft read the kept ones.
mod propose;

use super::{Forward, RowPosition, session::Session};
use crate::{
    drafting::{Drafting, FirstToken, VerifyLaunch},
    kernels::{
        cuda::{
            driver::{Buffer, Context, TemplateApi},
            native_draft::{DraftKv, Input, NativeDraft},
            resident::{
                head::RowSelections,
                launch::{Chunk, Enqueue},
                scratch::Slot,
            },
            resident_gdn::GdnRecord,
        },
        proposals::{HeadCoverage, history::History, rescore::Rescorer},
        resident::{
            arena::SELECTION_BYTES,
            draft::{wide_chunks, wide_head},
            greedy,
            layout::{HIDDEN, VOCAB},
            memory, retirement,
            speculation::{Round, proposal_count},
        },
    },
    packages::qwen3_8_27b::native_source::NativeModelSource,
};
use anyhow::{Context as _, Result, ensure};
use std::num::NonZeroUsize;

/// Bytes of one hidden row.
const ROW: usize = HIDDEN * 2;

/// What drafting adds to the engine.
pub(super) struct Mtp<'ctx> {
    draft: NativeDraft<'ctx>,
    heads: HeadCoverage,
    record: GdnRecord<'ctx>,
    results: Buffer<'ctx>,
    logits: Buffer<'ctx>,
    /// The target's hidden rows before its final norm, at their positions.
    export: Buffer<'ctx>,
    pub(super) first_token: FirstToken,
    /// `None` when verifies are launched eagerly.
    pub(super) graphs: Option<TemplateApi>,
}

impl<'ctx> Mtp<'ctx> {
    pub(super) fn new(
        context: &'ctx Context,
        source: &mut NativeModelSource,
        capacity: NonZeroUsize,
        drafting: Drafting,
    ) -> Result<Self> {
        let graphs = match drafting.verify {
            VerifyLaunch::Eager => None,
            VerifyLaunch::RoundGraph => {
                Some(TemplateApi::load(context).context("load the CUDA graph functions")?)
            }
        };
        let draft = NativeDraft::new(context, source, capacity)?;
        let [results, logits, export] = memory::output_buffers(capacity);
        let mtp = Self {
            heads: HeadCoverage::new(&draft.proposal_ids()?, VOCAB)?,
            draft,
            record: GdnRecord::new(context)?,
            results: Buffer::new(context, results)?,
            logits: Buffer::new(context, logits)?,
            export: Buffer::new(context, export)?,
            first_token: drafting.first_token,
            graphs,
        };
        context.synchronize()?;
        Ok(mtp)
    }

    pub(super) fn bytes(&self) -> usize {
        self.draft.arena_bytes()
            + self.record.bytes()
            + self.results.bytes()
            + self.logits.bytes()
            + self.export.bytes()
    }

    pub(super) const fn record(&self) -> &GdnRecord<'ctx> {
        &self.record
    }

    pub(super) const fn selections(&self) -> RowSelections<'_, 'ctx> {
        RowSelections {
            logits: &self.logits,
            results: &self.results,
        }
    }

    /// Copy a forward's hidden rows to their positions from `past`.
    pub(super) fn export_rows(&self, e: &Enqueue<'_, '_, '_>, past: usize) -> Result<()> {
        // SAFETY: the scratch and the export outlive the drain that ends this forward.
        unsafe {
            e.stream.copy(
                e.scratch_at(Slot::Embed)?,
                (&self.export, past * ROW),
                e.rows * ROW,
            )
        }
    }

    /// Address of the exported row at `position`.
    fn exported(&self, position: usize) -> Result<u64> {
        Ok(self.export.pointer() + u64::try_from(position * ROW)?)
    }

    /// The tokens that a drained verify selected after each of its `rows`.
    pub(super) fn read_verify(&self, rows: usize) -> Result<Vec<u32>> {
        let mut bytes = vec![0; rows * SELECTION_BYTES];
        self.results.download_at(0, &mut bytes)?;
        let (records, _) = bytes.as_chunks::<SELECTION_BYTES>();
        records
            .iter()
            .map(|record| greedy::device(record, VOCAB).map(|(token, _)| token))
            .collect()
    }
}

/// The draft's side of one request.
pub(super) struct Speculative<'ctx> {
    kv: DraftKv<'ctx>,
    capacity: NonZeroUsize,
    /// Rows that the draft has read.
    past: usize,
    /// `None` until the draft has read the prompt.
    choices: Option<Choices>,
    last: Option<Round>,
}

/// What the next round's proposals are chosen from.
struct Choices {
    history: History,
    rescorer: Rescorer,
    /// The draft's own first proposal. `None` when the history predicts the whole round.
    first: Option<u32>,
}

impl<'ctx> Speculative<'ctx> {
    pub(super) fn new(context: &'ctx Context, capacity: NonZeroUsize) -> Result<Self> {
        Ok(Self {
            kv: DraftKv::new(context, capacity)?,
            capacity,
            past: 0,
            choices: None,
            last: None,
        })
    }

    /// Whether the draft has read the prompt.
    pub(super) const fn has_prompt(&self) -> bool {
        self.choices.is_some()
    }
}

impl<'ctx> Forward<'_, 'ctx> {
    /// Let the draft read the prompt after the target did. Its rows pair the target's
    /// hidden row of each prompt token with the token that follows, and end with `first`.
    pub(super) fn draft_prompt(
        &self,
        spec: &mut Speculative<'ctx>,
        prompt: &[u32],
        first: u32,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<()> {
        let mtp = self.mtp()?;
        let mut tokens = prompt[1..].to_vec();
        tokens.push(first);
        let head = wide_head(tokens.len());
        for (start, rows) in wide_chunks(head) {
            retirement::check(cancelled)?;
            let raw = mtp.exported(start)?;
            mtp.draft.upload_wide_tokens(&tokens[start..start + rows])?;
            self.launch_draft(spec, rows, start, |e, kv, position| {
                mtp.draft.enqueue_wide_kv(e, &self.rope, kv, position, raw)
            })?;
        }
        retirement::check(cancelled)?;
        let input = Input::TargetRaw(mtp.exported(head)?);
        let proposal = self.propose_after(spec, &tokens[head..], input, head)?;
        spec.past = tokens.len();
        spec.choices = Some(Choices {
            history: History::new(prompt.len(), first),
            rescorer: Rescorer::new(prompt, &mtp.heads),
            first: Some(proposal),
        });
        Ok(())
    }

    /// Feed `pending` and up to four proposals, of which `remaining` tokens limits the
    /// number, and return the tokens that the target emits.
    pub(super) fn round(
        &self,
        session: &mut Session<'ctx>,
        spec: &mut Speculative<'ctx>,
        pending: u32,
        remaining: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<u32>> {
        let base = session.cursor.past()?;
        ensure!(
            spec.past == base,
            "the draft and the target have read different rows"
        );
        let proposals = self.propose(spec, pending, proposal_count(remaining), cancelled)?;
        let selected = if proposals.is_empty() {
            vec![self.step(session, pending, cancelled)?]
        } else {
            let tokens = [&[pending], proposals.as_slice()].concat();
            self.verify(session, &tokens, cancelled)?
        };
        let round = Round::new(base, &proposals, &selected)?;
        let kept = round.emitted.len();
        if round.rejected {
            self.restore(session, base, kept)?;
        }
        if !proposals.is_empty() {
            self.teach(spec, &round, proposal_count(remaining - kept))?;
        }
        let emitted = round.emitted.clone();
        spec.last = Some(round);
        Ok(emitted)
    }

    /// Let the draft read the rows of `round`. When the history will predict all of the next
    /// round's `count` proposals, the draft makes none.
    fn teach(&self, spec: &mut Speculative<'ctx>, round: &Round, count: usize) -> Result<()> {
        let mtp = self.mtp()?;
        let base = round.base_past;
        let raw = mtp.exported(base)?;
        let choices = spec.choices.as_ref().context("the draft has no history")?;
        let first = if choices.history.will_predict(round, count) {
            mtp.draft.upload_tokens(&round.emitted)?;
            self.launch_draft(spec, round.emitted.len(), base, |e, kv, position| {
                mtp.draft.enqueue_kv(e, &self.rope, kv, position, raw)
            })?;
            None
        } else {
            Some(self.propose_after(spec, &round.emitted, Input::TargetRaw(raw), base)?)
        };
        spec.past = base + round.emitted.len();
        if let Some(choices) = &mut spec.choices {
            choices.first = first;
        }
        Ok(())
    }

    /// Drop the rows after the first `kept` tokens of the last round.
    pub(super) fn keep_prefix(
        &self,
        session: &mut Session<'ctx>,
        spec: &mut Speculative<'ctx>,
        kept: usize,
    ) -> Result<()> {
        let round = spec.last.as_ref().context("no round to shorten")?;
        self.restore(session, round.base_past, kept)?;
        spec.past = round.base_past + kept;
        Ok(())
    }

    /// Return the target to the state after the first `kept` rows of the verify at `base`.
    fn restore(&self, session: &mut Session<'ctx>, base: usize, kept: usize) -> Result<()> {
        session.cursor.rewind(base)?;
        let step = session.cursor.begin(NonZeroUsize::try_from(kept)?)?;
        let e = self.launcher(kept, Chunk::Step);
        let state = &session.state;
        self.drain(self.mtp()?.record.restore(&e, &state.buffer, &state.layout))?;
        step.commit();
        Ok(())
    }

    /// Run the draft over `tokens` from row `past` and return its proposal after them.
    fn propose_after(
        &self,
        spec: &Speculative<'ctx>,
        tokens: &[u32],
        input: Input,
        past: usize,
    ) -> Result<u32> {
        let draft = &self.mtp()?.draft;
        draft.upload_tokens(tokens)?;
        self.launch_draft(spec, tokens.len(), past, |e, kv, position| {
            draft.enqueue(e, &self.rope, kv, position, input)
        })?;
        draft.proposal(input.role())
    }

    /// Enqueue a draft launch over `rows` uploaded tokens from row `past`, and drain it.
    fn launch_draft(
        &self,
        spec: &Speculative<'ctx>,
        rows: usize,
        past: usize,
        enqueue: impl FnOnce(&Enqueue<'_, '_, '_>, [u64; 2], RowPosition) -> Result<()>,
    ) -> Result<()> {
        // The upload used the default stream, for which a nonblocking one does not wait.
        self.context.retire()?;
        let position = RowPosition {
            past,
            capacity: spec.capacity,
        };
        let e = self.launcher(rows, Chunk::Step);
        self.drain(enqueue(&e, spec.kv.pointers()?, position))
    }
}
