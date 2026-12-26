//! The draft's attention block, and the K/V rows that wide chunks append without it.
use super::{Buffer, Context, NativeDraft, Planes, project::Projection};
use crate::kernels::{
    cuda::{
        resident::launch::Enqueue,
        resident_attention::{
            RowPosition,
            state::{ROTARY_DIM, Rope},
        },
    },
    entry::Entry,
    resident::{
        draft::{
            DRAFT_ROWS, GATE_START, KEY_START, Plane as P, Q8Launch, QKV_ROWS, QUERY_GATE,
            VALUE_START,
        },
        layout::{ATTN_WIDTH, EPSILON, HIDDEN, KV_HEADS, KV_INNER, QUERY_HEADS, QUERY_INNER},
        memory::grouped_workspace,
    },
};
use anyhow::{Result, ensure};
use std::num::NonZeroUsize;

/// The split attention reader of one to five rows, and the workspace of its partials.
pub(super) struct Reader<'ctx> {
    workspace: Buffer<'ctx>,
    capacity: NonZeroUsize,
    slots: usize,
}

impl<'ctx> Reader<'ctx> {
    pub(super) fn new(context: &'ctx Context, capacity: NonZeroUsize) -> Result<Self> {
        let (slots, bytes) = grouped_workspace(capacity);
        let workspace = Buffer::new(context, bytes)?;
        ensure!(
            workspace.pointer().is_multiple_of(256),
            "misaligned draft attention workspace"
        );
        Ok(Self {
            workspace,
            capacity,
            slots,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        self.workspace.bytes()
    }

    fn enqueue(
        &self,
        e: &Enqueue<'_, '_, '_>,
        position: RowPosition,
        [q, k, v]: [u64; 3],
        [rounded, raw]: [u64; 2],
    ) -> Result<()> {
        ensure!(
            position.capacity == self.capacity && (1..=DRAFT_ROWS).contains(&e.rows),
            "the draft attention reader has other extents"
        );
        let partials = self.workspace.pointer();
        let [rows, slots] = [u32::try_from(e.rows)?, u32::try_from(self.slots)?];
        let scale = 1.0_f32 / (ATTN_WIDTH as f32).sqrt();
        e.run_grid(
            Entry::AttentionSplitMma,
            [KV_HEADS, self.slots],
            &[q, k, v, partials],
            &[
                rows,
                QUERY_HEADS as u32,
                KV_HEADS as u32,
                ATTN_WIDTH as u32,
                u32::try_from(position.past)?,
                u32::try_from(self.capacity.get())?,
                slots,
                scale.to_bits(),
            ],
        )?;
        e.run(
            Entry::AttentionMergeNatural,
            e.rows * QUERY_HEADS,
            &[partials, rounded, raw],
            &[rows, slots],
        )
    }
}

/// Queries or keys on their way to the reader: normalized, then rotated.
struct Prepare {
    input: P,
    weight: u64,
    /// Rotated values, then normalized ones before and after rounding, then the gates.
    outputs: [P; 4],
    heads: usize,
    /// Whether the gates follow each input row.
    gated: bool,
}

impl NativeDraft<'_> {
    /// Project the stem's rows and append their K/V.
    pub(super) fn append(
        &self,
        e: &Enqueue<'_, '_, '_>,
        rope: &Rope<'_>,
        kv: [u64; 2],
        position: RowPosition,
        launch: Q8Launch,
    ) -> Result<()> {
        let planes = &self.narrow;
        Projection {
            row: Entry::Q8QkvC4,
            windows: Entry::Q8QkvC8,
            weights: self.qkv,
            widths: [HIDDEN, QKV_ROWS],
        }
        .enqueue(e, launch, [planes.p(P::InputNorm)?, planes.p(P::Qkv)?])?;
        self.gather(e, P::QueryGate, [0, GATE_START, QUERY_INNER, QUERY_GATE])?;
        self.gather(e, P::Key, [KEY_START, 0, KV_INNER, KV_INNER])?;
        let tables = rope.at(position.past, e.rows)?;
        let queries = Prepare {
            input: P::QueryGate,
            weight: self.norms.query,
            outputs: [
                P::QueryValues,
                P::QueryNormalized,
                P::QueryRaw,
                P::QueryGateOut,
            ],
            heads: QUERY_HEADS,
            gated: true,
        };
        queries.enqueue(e, planes, tables)?;
        self.prepare_keys(e, planes, tables)?;
        self.gather(e, P::Value, [VALUE_START, 0, KV_INNER, KV_INNER])?;
        append_kv(e, planes, kv, position)
    }

    /// Normalize and rotate the projected keys of `planes`.
    pub(super) fn prepare_keys(
        &self,
        e: &Enqueue<'_, '_, '_>,
        planes: &Planes<'_>,
        tables: [u64; 2],
    ) -> Result<()> {
        Prepare {
            input: P::Key,
            weight: self.norms.key,
            outputs: [P::KeyValues, P::KeyNormalized, P::KeyRaw, P::KeyGateOut],
            heads: KV_HEADS,
            gated: false,
        }
        .enqueue(e, planes, tables)
    }

    /// Copy `width` columns of the joint projection: `split` from `first`, the rest from
    /// `second`.
    fn gather(
        &self,
        e: &Enqueue<'_, '_, '_>,
        output: P,
        [first, second, split, width]: [usize; 4],
    ) -> Result<()> {
        let count = e.rows * width;
        e.run(
            Entry::MtpGather,
            count.div_ceil(256),
            &[self.narrow.p(P::Qkv)?, self.narrow.p(output)?],
            &[count, width, QKV_ROWS, first, second, split].map(|v| v as u32),
        )
    }

    /// Attention over the K/V up to `position`, its gates, its projection and residual.
    pub(super) fn attention(
        &self,
        e: &Enqueue<'_, '_, '_>,
        [k, v]: [u64; 2],
        position: RowPosition,
        launch: Q8Launch,
    ) -> Result<()> {
        let planes = &self.narrow;
        let attended = planes.p(P::Attention)?;
        self.reader.enqueue(
            e,
            position,
            [planes.p(P::QueryValues)?, k, v],
            [attended, planes.p(P::AttentionRaw)?],
        )?;
        let count = e.rows * QUERY_INNER;
        let gated = planes.p(P::Gated)?;
        e.run(
            Entry::MtpGate,
            count.div_ceil(256),
            &[attended, planes.p(P::QueryGateOut)?, gated],
            &[count as u32],
        )?;
        let projected = planes.p(P::Projected)?;
        Projection {
            row: Entry::Q8OutC4,
            windows: Entry::Q8OutC8,
            weights: self.output,
            widths: [QUERY_INNER, HIDDEN],
        }
        .enqueue(e, launch, [gated, projected])?;
        e.run(
            Entry::MtpResidualNorm,
            e.rows,
            &[
                planes.p(P::Fc)?,
                projected,
                self.norms.post_attention,
                planes.p(P::PostSum)?,
                planes.p(P::PostNorm)?,
                planes.p(P::NormRaw)?,
            ],
            &[HIDDEN as u32, EPSILON.to_bits()],
        )
    }
}

impl Prepare {
    fn enqueue(
        self,
        e: &Enqueue<'_, '_, '_>,
        planes: &Planes<'_>,
        [cos, sin]: [u64; 2],
    ) -> Result<()> {
        let [values, normalized, raw, gates] = self.outputs;
        e.run(
            Entry::AttentionPrepare,
            e.rows * self.heads,
            &[
                planes.p(self.input)?,
                self.weight,
                cos,
                sin,
                planes.p(values)?,
                planes.p(normalized)?,
                planes.p(raw)?,
                planes.p(gates)?,
            ],
            &[
                e.rows as u32,
                self.heads as u32,
                ATTN_WIDTH as u32,
                ROTARY_DIM as u32,
                self.gated.into(),
                EPSILON.to_bits(),
            ],
        )
    }
}

/// Append the prepared keys and the values of `planes` at `position`.
pub(super) fn append_kv(
    e: &Enqueue<'_, '_, '_>,
    planes: &Planes<'_>,
    [k, v]: [u64; 2],
    position: RowPosition,
) -> Result<()> {
    ensure!(
        position
            .past
            .checked_add(e.rows)
            .is_some_and(|end| end <= position.capacity.get()),
        "draft rows exceed the K/V capacity"
    );
    e.run(
        Entry::KvAppend,
        (e.rows * KV_INNER).div_ceil(256),
        &[planes.p(P::KeyValues)?, planes.p(P::Value)?, k, v],
        &[
            e.rows as u32,
            KV_HEADS as u32,
            ATTN_WIDTH as u32,
            u32::try_from(position.past)?,
            u32::try_from(position.capacity.get())?,
        ],
    )
}
