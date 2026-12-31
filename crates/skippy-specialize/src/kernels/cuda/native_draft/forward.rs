//! A draft forward of one to five rows: the stem that joins the target's hidden rows with
//! the next tokens, one attention block, its MLP, and the proposal head.
use super::{HeadRole, NativeDraft, Planes, project::Projection};
use crate::kernels::{
    cuda::{
        resident::launch::Enqueue,
        resident_attention::{RowPosition, state::Rope},
    },
    entry::Entry,
    resident::{
        draft::{Plane as P, Q8Launch, mlp::Projection as Mlp},
        layout::{EPSILON, HIDDEN, INTERMEDIATE, Tensor},
    },
};
use anyhow::{Result, ensure};

/// The hidden rows that a forward continues from.
#[derive(Clone, Copy)]
pub(in crate::kernels::cuda) enum Input {
    /// The target's rows before its final norm, at this address.
    TargetRaw(u64),
    /// The draft's own last row.
    Cache,
}

impl Input {
    pub(in crate::kernels::cuda) const fn role(self) -> HeadRole {
        match self {
            Self::TargetRaw(_) => HeadRole::Seed,
            Self::Cache => HeadRole::Recursive,
        }
    }
}

impl NativeDraft<'_> {
    /// Enqueue a forward of the uploaded tokens at `position`. It appends their K/V, keeps
    /// the last hidden row and selects the token after it.
    pub(in crate::kernels::cuda) fn enqueue(
        &self,
        e: &Enqueue<'_, '_, '_>,
        rope: &Rope<'_>,
        kv: [u64; 2],
        position: RowPosition,
        input: Input,
    ) -> Result<()> {
        let launch = Q8Launch::forward(e.rows)?;
        self.stem(e, &self.narrow, input, launch)?;
        self.append(e, rope, kv, position, launch)?;
        self.attention(e, kv, position, launch)?;
        self.feed_forward(e, launch, input.role())?;
        let Planes { buffer, plan } = &self.narrow;
        let last = plan.region(P::Output)?.offset() + (e.rows - 1) * HIDDEN * 2;
        // SAFETY: both planes belong to this draft and outlive the caller's drain.
        unsafe {
            e.stream.copy(
                (buffer, last),
                (buffer, plan.region(P::Cache)?.offset()),
                HIDDEN * 2,
            )
        }?;
        self.head(e, input.role())
    }

    /// The part of a forward from the target's rows at `raw` that later forwards read: its
    /// K/V. It leaves no hidden row and no proposal.
    pub(in crate::kernels::cuda) fn enqueue_kv(
        &self,
        e: &Enqueue<'_, '_, '_>,
        rope: &Rope<'_>,
        kv: [u64; 2],
        position: RowPosition,
        raw: u64,
    ) -> Result<()> {
        let launch = Q8Launch::forward(e.rows)?;
        self.stem(e, &self.narrow, Input::TargetRaw(raw), launch)?;
        self.append(e, rope, kv, position, launch)
    }

    /// The attention's normalized input rows, for a forward or a wide chunk.
    pub(super) fn stem(
        &self,
        e: &Enqueue<'_, '_, '_>,
        planes: &Planes<'_>,
        input: Input,
        launch: Q8Launch,
    ) -> Result<()> {
        let rows = e.rows;
        let [target_norm, stem_norm] = match launch {
            Q8Launch::Rows | Q8Launch::Windows => [Entry::EmbedNorm, Entry::MtpNorm],
            Q8Launch::Mma => [Entry::LayerNormPromptPairs; 2],
        };
        let hidden = match input {
            Input::TargetRaw(raw) => {
                let weight = e.w(Tensor::FinalNorm)?;
                self.norm(e, planes, target_norm, [raw, weight], P::TargetNorm)?;
                planes.p(P::TargetNorm)?
            }
            Input::Cache => {
                ensure!(
                    rows == 1,
                    "a forward from the draft's own row takes one token"
                );
                self.narrow.p(P::Cache)?
            }
        };
        let gathered = planes.p(P::Gathered)?;
        e.run(
            Entry::Embed,
            rows,
            &[
                e.w(Tensor::Embed)?,
                e.w(Tensor::EmbedScale)?,
                planes.p(P::Tokens)?,
                gathered,
            ],
            &[HIDDEN as u32],
        )?;
        let norms = &self.norms;
        self.norm(
            e,
            planes,
            stem_norm,
            [gathered, norms.embedding],
            P::EmbedNorm,
        )?;
        self.norm(e, planes, stem_norm, [hidden, norms.hidden], P::HiddenNorm)?;
        let count = rows * HIDDEN * 2;
        e.run(
            Entry::MtpConcat,
            count.div_ceil(256),
            &[
                planes.p(P::EmbedNorm)?,
                planes.p(P::HiddenNorm)?,
                planes.p(P::Concat)?,
            ],
            &[count as u32, HIDDEN as u32],
        )?;
        let projected = planes.p(P::Fc)?;
        Projection {
            row: Entry::Q8FcC4,
            windows: Entry::Q8FcC8,
            weights: self.fc,
            widths: [2 * HIDDEN, HIDDEN],
        }
        .enqueue(e, launch, [planes.p(P::Concat)?, projected])?;
        self.norm(e, planes, stem_norm, [projected, norms.input], P::InputNorm)
    }

    fn norm(
        &self,
        e: &Enqueue<'_, '_, '_>,
        planes: &Planes<'_>,
        entry: Entry,
        [input, weight]: [u64; 2],
        out: P,
    ) -> Result<()> {
        let output = planes.p(out)?;
        let scalars = [HIDDEN as u32, EPSILON.to_bits()];
        if entry == Entry::LayerNormPromptPairs {
            ensure!(
                (input | weight | output).is_multiple_of(4),
                "paired norms need word-aligned rows"
            );
            return e.run(entry, e.rows, &[input, weight, output], &scalars);
        }
        e.run(
            entry,
            e.rows,
            &[
                input,
                self.narrow.p(P::Identity)?,
                weight,
                planes.p(P::NormCopy)?,
                output,
                planes.p(P::NormRaw)?,
            ],
            &scalars,
        )
    }

    fn feed_forward(
        &self,
        e: &Enqueue<'_, '_, '_>,
        launch: Q8Launch,
        role: HeadRole,
    ) -> Result<()> {
        let planes = &self.narrow;
        self.project_mlp(e, launch, role, Mlp::GateUp)?;
        let count = e.rows * INTERMEDIATE;
        e.run(
            Entry::MtpSiluPaired,
            count.div_ceil(256),
            &[planes.p(P::GateUp)?, planes.p(P::Activation)?],
            &[count as u32, INTERMEDIATE as u32],
        )?;
        self.project_mlp(e, launch, role, Mlp::Down)?;
        let count = e.rows * HIDDEN;
        let residual = planes.p(P::Residual)?;
        e.run(
            Entry::ResidualAdd,
            count.div_ceil(256),
            &[planes.p(P::PostSum)?, planes.p(P::Down)?, residual],
            &[count as u32],
        )?;
        let weight = self.norms.final_norm;
        self.norm(e, planes, Entry::MtpNorm, [residual, weight], P::Output)
    }

    /// The first highest logit of the last hidden row, over the rows that `role` reads. The
    /// scales follow the codes of the whole head, however many rows are read.
    fn head(&self, e: &Enqueue<'_, '_, '_>, role: HeadRole) -> Result<()> {
        let planes = &self.narrow;
        let rows = u32::try_from(role.rows())?;
        let logits = planes.p(P::Logits)?;
        e.run(
            Entry::Q4Head,
            role.rows() / 4,
            &[
                planes.p(P::Cache)?,
                self.head.codes,
                planes.p(P::Identity)?,
                planes.p(P::HeadRaw)?,
                logits,
            ],
            &[rows, HIDDEN as u32, HIDDEN as u32, self.head.scale_offset],
        )?;
        let tiles = role.rows().div_ceil(1024);
        let partials = planes.p(P::Partials)?;
        e.run(Entry::GreedyTiles, tiles, &[logits, partials], &[rows])?;
        e.run(
            Entry::GreedyFinish,
            1,
            &[partials, planes.p(P::Selection)?],
            &[tiles as u32],
        )
    }
}
