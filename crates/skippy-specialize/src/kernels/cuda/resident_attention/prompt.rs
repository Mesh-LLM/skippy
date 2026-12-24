//! Attention of prompt chunks. These entries write only the planes that a prompt reads.
use super::{
    super::resident::{launch::Enqueue, scratch::Slot},
    RowPosition,
    launch::PREPARATIONS,
    state::Rope,
};
use crate::kernels::{
    entry::Entry,
    prompt_attention::{gate_blocks, panel_reader, prepare_blocks, reader_grid},
    resident::layout::*,
};
use anyhow::Result;

impl Enqueue<'_, '_, '_> {
    pub(super) fn prompt_attention(
        &self,
        [k, v]: [u64; 2],
        rope: &Rope<'_>,
        position: RowPosition,
    ) -> Result<()> {
        self.prompt_preparations(rope, position)?;
        let past = u32::try_from(position.past)?;
        let capacity = u32::try_from(position.capacity.get())?;
        let (entry, values) = if self.fits_panel(position)? {
            let panel = self.p(Slot::Raw)?;
            self.run(
                Entry::KvAppendPanel,
                (position.past + self.rows).div_ceil(2),
                &[
                    self.p(Slot::KeyRope)?,
                    self.p(Slot::ValueProjection)?,
                    k,
                    v,
                    panel,
                ],
                &[self.rows as u32, past, capacity],
            )?;
            (panel_reader(self.rows, position.past), panel)
        } else {
            self.submit(&self.append([k, v], position)?)?;
            (Entry::PromptBf16, v)
        };
        let scale = 1.0 / (ATTN_WIDTH as f32).sqrt();
        self.run_grid(
            entry,
            reader_grid(self.rows),
            // A null FP32 plane: only the rounded rows are written.
            &[
                self.p(Slot::QueryRope)?,
                k,
                values,
                self.p(Slot::Attention)?,
                0,
            ],
            &[self.rows as u32, past, capacity, scale.to_bits()],
        )?;
        let count = self.rows * QUERY_INNER;
        self.run(
            Entry::AttentionGatePrompt,
            gate_blocks(count),
            &[
                self.p(Slot::Attention)?,
                self.p(Slot::QueryGate)?,
                self.p(Slot::Gated)?,
            ],
            &[u32::try_from(count)?],
        )
    }

    /// Whether the values of every live row fit the FP32 projection plane, which is dead
    /// during the attention, as a head-major copy.
    fn fits_panel(&self, position: RowPosition) -> Result<bool> {
        let live = position.past + self.rows;
        anyhow::ensure!(
            live <= position.capacity.get(),
            "attention rows exceed the K/V cache"
        );
        Ok(live <= self.scratch.region(Slot::Raw)?.bytes() / (2 * KV_INNER))
    }

    fn prompt_preparations(&self, rope: &Rope<'_>, position: RowPosition) -> Result<()> {
        let [cos, sin] = rope.at(position.past, self.rows)?;
        PREPARATIONS.iter().try_for_each(|preparation| {
            let [rotated, ..] = preparation.outputs;
            let heads = preparation.heads;
            self.run(
                Entry::AttentionPreparePrompt,
                prepare_blocks(self.rows * heads),
                &[
                    self.p(preparation.input)?,
                    self.w(preparation.weight)?,
                    cos,
                    sin,
                    self.p(rotated)?,
                    self.p(Slot::QueryGate)?,
                ],
                &[
                    self.rows as u32,
                    heads as u32,
                    u32::from(preparation.with_gate),
                    EPSILON.to_bits(),
                ],
            )
        })
    }
}
