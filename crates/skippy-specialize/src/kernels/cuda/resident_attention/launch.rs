//! One attention layer's first block.
use super::{
    super::resident::{
        launch::{Chunk, Enqueue},
        scratch::Slot,
    },
    RowPosition,
    state::{ROTARY_DIM, Rope},
};
use crate::kernels::{
    entry::Entry, grouped_projections::Group, launch::Launch, prompt_attention,
    resident::layout::*, split_attention::Plan,
};
use anyhow::Result;

const _: () = assert!(ATTN_WIDTH == 256 && ROTARY_DIM == 64);

/// The query or the key preparation: input rows, norm weight, the rotated, normalized and
/// FP32 normalized outputs, heads, and whether the rows also hold the output gate.
pub(super) struct Preparation {
    pub(super) input: Slot,
    pub(super) weight: Tensor,
    pub(super) outputs: [Slot; 3],
    pub(super) heads: usize,
    pub(super) with_gate: bool,
}

pub(super) const PREPARATIONS: [Preparation; 2] = [
    Preparation {
        input: Slot::QueryProjection,
        weight: Tensor::QNorm,
        outputs: [Slot::QueryRope, Slot::QueryNorm, Slot::QueryNormRaw],
        heads: QUERY_HEADS,
        with_gate: true,
    },
    Preparation {
        input: Slot::KeyProjection,
        weight: Tensor::KNorm,
        outputs: [Slot::KeyRope, Slot::KeyNorm, Slot::KeyNormRaw],
        heads: KV_HEADS,
        with_gate: false,
    },
];

impl Enqueue<'_, '_, '_> {
    /// Append the rows to the layer's `[k, v]` cache, and leave their residual sum in
    /// `PostSum` and its norm in `PostNorm`.
    pub(in crate::kernels::cuda) fn attention(
        &self,
        kv: [u64; 2],
        rope: &Rope<'_>,
        position: RowPosition,
    ) -> Result<()> {
        self.input_norm(Slot::NormCopy, Slot::Norm)?;
        match self.chunk {
            Chunk::Prompt => self.fp8_attention()?,
            Chunk::Step => {
                self.grouped_projections(Group::StepAttention, Slot::Norm, Slot::Raw)?;
            }
            Chunk::Verify(_) => {
                self.recorded_projections(Group::FiveAttention, Slot::Norm, Slot::Raw)?;
            }
        }
        match self.chunk {
            Chunk::Prompt if self.rows >= prompt_attention::MIN_ROWS => {
                self.prompt_attention(kv, rope, position)?;
            }
            Chunk::Prompt => {
                self.prepare_and_append(kv, rope, position)?;
                self.causal_attention(kv, position)?;
                self.gate_attention()?;
            }
            Chunk::Step | Chunk::Verify(_) => {
                self.split_attention(kv, rope, position)?;
                self.gate_attention()?;
            }
        }
        self.finish_first_block([Tensor::Out, Tensor::OutScale])
    }

    fn split_attention(&self, kv: [u64; 2], rope: &Rope<'_>, position: RowPosition) -> Result<()> {
        for launch in self.positioned_launches(kv, rope, position)? {
            self.submit(&launch)?;
        }
        let plan = self.reader_plan(position)?;
        let partials = self.scratch.attention_partials(plan.bytes()?)?;
        let outputs = [self.p(Slot::Attention)?, self.p(Slot::AttentionRaw)?];
        self.submit(&plan.reduce(partials, outputs))
    }

    fn reader_plan(&self, RowPosition { past, capacity }: RowPosition) -> Result<Plan> {
        match self.chunk {
            Chunk::Verify(_) => Plan::recorded(self.rows, past, capacity),
            Chunk::Prompt | Chunk::Step => Plan::step(past, capacity),
        }
    }

    /// The launches of this layer whose arguments follow the position, in launch order:
    /// the query and key preparations, the K/V append and the partial reader. A captured
    /// round rewrites their nodes with these.
    pub(in crate::kernels::cuda) fn positioned_launches(
        &self,
        [k, v]: [u64; 2],
        rope: &Rope<'_>,
        position: RowPosition,
    ) -> Result<[Launch; 4]> {
        let plan = self.reader_plan(position)?;
        let partials = self.scratch.attention_partials(plan.bytes()?)?;
        let read = plan.read([self.p(Slot::QueryRope)?, k, v], partials)?;
        let [query, key] = self.preparations(rope, position)?;
        let append = self.append([k, v], position)?;
        Ok([query, key, append, read])
    }

    fn prepare_and_append(
        &self,
        kv: [u64; 2],
        rope: &Rope<'_>,
        position: RowPosition,
    ) -> Result<()> {
        for launch in self.preparations(rope, position)? {
            self.submit(&launch)?;
        }
        self.submit(&self.append(kv, position)?)
    }

    /// Normalize and rotate the queries, then the keys.
    fn preparations(&self, rope: &Rope<'_>, position: RowPosition) -> Result<[Launch; 2]> {
        let rows = self.rows;
        let [cos, sin] = rope.at(position.past, rows)?;
        let launch = |preparation: &Preparation| -> Result<Launch> {
            let [rotated, norm, raw] = preparation.outputs;
            let heads = preparation.heads;
            Ok(Launch::new(
                Entry::AttentionPrepare,
                [rows * heads, 1, 1],
                &[
                    self.p(preparation.input)?,
                    self.w(preparation.weight)?,
                    cos,
                    sin,
                    self.p(rotated)?,
                    self.p(norm)?,
                    self.p(raw)?,
                    self.p(Slot::QueryGate)?,
                ],
                &[
                    u32::try_from(rows)?,
                    u32::try_from(heads)?,
                    ATTN_WIDTH as u32,
                    ROTARY_DIM as u32,
                    u32::from(preparation.with_gate),
                    EPSILON.to_bits(),
                ],
            ))
        };
        let [query, key] = &PREPARATIONS;
        Ok([launch(query)?, launch(key)?])
    }

    pub(super) fn append(&self, [k, v]: [u64; 2], position: RowPosition) -> Result<Launch> {
        Ok(Launch::new(
            Entry::KvAppend,
            [(self.rows * KV_INNER).div_ceil(256), 1, 1],
            &[self.p(Slot::KeyRope)?, self.p(Slot::ValueProjection)?, k, v],
            &[
                u32::try_from(self.rows)?,
                KV_HEADS as u32,
                ATTN_WIDTH as u32,
                u32::try_from(position.past)?,
                u32::try_from(position.capacity.get())?,
            ],
        ))
    }

    /// The exact reader of a short prompt chunk.
    fn causal_attention(&self, [k, v]: [u64; 2], position: RowPosition) -> Result<()> {
        let scale = 1.0 / (ATTN_WIDTH as f32).sqrt();
        self.run(
            Entry::CausalAttention,
            self.rows * QUERY_HEADS,
            &[
                self.p(Slot::QueryRope)?,
                k,
                v,
                self.p(Slot::Attention)?,
                self.p(Slot::AttentionRaw)?,
            ],
            &[
                u32::try_from(self.rows)?,
                QUERY_HEADS as u32,
                KV_HEADS as u32,
                ATTN_WIDTH as u32,
                u32::try_from(position.past)?,
                u32::try_from(position.capacity.get())?,
                scale.to_bits(),
            ],
        )
    }

    /// Multiply the attention rows by the sigmoid of their gate.
    fn gate_attention(&self) -> Result<()> {
        let count = self.rows * QUERY_INNER;
        self.run(
            Entry::AttentionGate,
            count.div_ceil(256),
            &[
                self.p(Slot::Attention)?,
                self.p(Slot::QueryGate)?,
                self.p(Slot::Gated)?,
                self.p(Slot::SigmoidRaw)?,
                self.p(Slot::Sigmoid)?,
                self.p(Slot::AttentionProductRaw)?,
            ],
            &[u32::try_from(count)?],
        )
    }
}
