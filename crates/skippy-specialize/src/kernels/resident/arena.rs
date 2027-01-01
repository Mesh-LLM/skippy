//! The planes of a target forward, placed so that planes live at the same time never
//! overlap and dead ones share storage.
mod program;
#[cfg(test)]
mod tests;

use super::{Region, draft::DRAFT_ROWS, layout::*, state::HISTORY_WORDS};
use crate::{
    artifact::schema::align_up,
    kernels::{gdn_prompt, split_attention},
};
use anyhow::{Context, Result, ensure};
use std::num::NonZeroUsize;

pub(in crate::kernels) const MAX_ROWS: usize = 2048;
pub(in crate::kernels) const GREEDY_TILES: usize = VOCAB.div_ceil(1024);
pub(in crate::kernels) const SELECTION_BYTES: usize = 16;

macro_rules! slots {
    ($($slot:ident : $bytes:expr;)+) => {
        #[derive(Clone, Copy, Debug)]
        pub(in crate::kernels) enum Slot { $($slot,)+ }
        impl Slot {
            const ALL: &[Self] = &[$(Self::$slot,)+];
            const fn row_bytes(self) -> usize {
                match self { $(Self::$slot => $bytes,)+ }
            }
        }
    };
}

slots! {
    Token: 4;
    Embed: 2 * HIDDEN;
    EntryNorm: 2 * HIDDEN;
    NormCopy: 2 * HIDDEN;
    Norm: 2 * HIDDEN;
    Qkv: 2 * QKV;
    Z: 2 * INNER;
    A: 2 * VALUE_HEADS;
    B: 2 * VALUE_HEADS;
    NextHistory: 2 * HISTORY_WORDS;
    Conv: 2 * QKV;
    ConvRaw: 4 * QKV;
    ConvSilu: 4 * QKV;
    Q: 4 * KEY_HEADS * WIDTH;
    K: 4 * KEY_HEADS * WIDTH;
    Beta: 2 * VALUE_HEADS;
    G: 4 * VALUE_HEADS;
    Decay: 4 * VALUE_HEADS;
    Recurrent: 2 * INNER;
    RecurrentRaw: 4 * INNER;
    Weighted: 2 * INNER;
    Gated: 2 * INNER;
    Out: 2 * HIDDEN;
    PostSum: 2 * HIDDEN;
    PostNorm: 2 * HIDDEN;
    MlpGate: 2 * INTERMEDIATE;
    MlpUp: 2 * INTERMEDIATE;
    MlpSilu: 2 * INTERMEDIATE;
    MlpProduct: 2 * INTERMEDIATE;
    MlpDown: 2 * HIDDEN;
    QueryProjection: 4 * QUERY_INNER;
    KeyProjection: 2 * KV_INNER;
    ValueProjection: 2 * KV_INNER;
    QueryNorm: 2 * QUERY_INNER;
    KeyNorm: 2 * KV_INNER;
    QueryNormRaw: 4 * QUERY_INNER;
    KeyNormRaw: 4 * KV_INNER;
    QueryRope: 2 * QUERY_INNER;
    KeyRope: 2 * KV_INNER;
    QueryGate: 2 * QUERY_INNER;
    Attention: 2 * QUERY_INNER;
    AttentionRaw: 4 * QUERY_INNER;
    Sigmoid: 2 * QUERY_INNER;
    SigmoidRaw: 4 * QUERY_INNER;
    AttentionProductRaw: 4 * QUERY_INNER;
    Raw: 4 * INTERMEDIATE;
    Raw2: 4 * INTERMEDIATE;
    Raw3: 4 * INNER;
    Codes: INTERMEDIATE;
    Scales: INTERMEDIATE / 16;
    Effective: 4 * INTERMEDIATE / 16;
    RowIds: 4;
    Logits: 2 * VOCAB;
    HeadRaw: 4 * VOCAB;
    GreedyPartials: GREEDY_TILES * SELECTION_BYTES;
    GreedyResult: SELECTION_BYTES;
}

impl Slot {
    const fn bytes(self, rows: usize) -> usize {
        match self {
            Self::NextHistory
            | Self::Logits
            | Self::HeadRaw
            | Self::GreedyPartials
            | Self::GreedyResult => self.row_bytes(),
            _ => self.row_bytes() * rows,
        }
    }
}

const COUNT: usize = Slot::ALL.len();

pub(in crate::kernels) struct ArenaPlan {
    /// `None` for a plane that the forward never writes.
    regions: [Option<Region>; COUNT],
    pub(in crate::kernels) attention_partials: Region,
    /// The arrival counters of the projected gates, zero between launches for as long as
    /// the arena lives. `None` when no chunk is long enough to project its gates.
    pub(in crate::kernels) gate_arrivals: Option<Region>,
    pub(in crate::kernels) bytes: usize,
}

impl ArenaPlan {
    /// Planes for prompt chunks of up to `rows` rows and single decoded rows.
    pub(in crate::kernels) fn ordinary(rows: usize, capacity: NonZeroUsize) -> Result<Self> {
        Self::new(rows, capacity, program::Hidden::Transient, 1)
    }

    /// Planes that also hold a recorded verify and keep the last hidden rows for the draft.
    pub(in crate::kernels) fn recorded(rows: usize, capacity: NonZeroUsize) -> Result<Self> {
        ensure!(
            rows >= DRAFT_ROWS,
            "a recorded arena holds at least {DRAFT_ROWS} rows"
        );
        let split_rows = DRAFT_ROWS.min(capacity.get());
        Self::new(rows, capacity, program::Hidden::Kept, split_rows)
    }

    fn new(
        rows: usize,
        capacity: NonZeroUsize,
        hidden: program::Hidden,
        split_rows: usize,
    ) -> Result<Self> {
        let (regions, mut bytes) = place(&program::forward(rows, hidden)?.live, rows)?;
        let mut append = |extent: usize| -> Result<Region> {
            let region = Region::new(aligned(bytes)?, extent, usize::MAX)?;
            bytes = region.offset() + region.bytes();
            Ok(region)
        };
        let row_partials = split_attention::Plan::step(0, capacity)?.bytes()?;
        let attention_partials = append(row_partials * split_rows)?;
        let gate_arrivals = gdn_prompt::projects_gates(rows)
            .then(|| append(gdn_prompt::gate_arrival_bytes(rows)))
            .transpose()?;
        Ok(Self {
            regions,
            attention_partials,
            gate_arrivals,
            bytes,
        })
    }

    pub(in crate::kernels) fn region(&self, slot: Slot) -> Result<Region> {
        self.regions[slot as usize].with_context(|| format!("unplanned arena slot {slot:?}"))
    }

    /// The code and scale planes of a packed SwiGLU product, in place of `MlpProduct`.
    pub(in crate::kernels) fn packed_product(&self, rows: usize) -> Result<[Region; 2]> {
        ensure!(matches!(rows, 1024 | 2048), "incomplete packed product");
        let product = self.region(Slot::MlpProduct)?;
        let values = rows * INTERMEDIATE;
        let end = product.offset() + product.bytes();
        let codes = Region::new(product.offset(), values / 2, end)?;
        let scales = Region::new(codes.offset() + codes.bytes(), values / 16, end)?;
        Ok([codes, scales])
    }

    /// Whether `Raw` holds the FP32 logits of every recorded row at once.
    pub(in crate::kernels) fn holds_recorded_logits(&self) -> Result<bool> {
        Ok(self.region(Slot::Raw)?.bytes() >= DRAFT_ROWS * VOCAB * size_of::<f32>())
    }
}

fn aligned(offset: usize) -> Result<usize> {
    Ok(usize::try_from(align_up(u64::try_from(offset)?)?)?)
}

/// Place the live slots, largest first, each at the lowest offset clear of every placed
/// slot whose lifetime meets its own.
fn place(lives: &[Option<Live>], rows: usize) -> Result<([Option<Region>; COUNT], usize)> {
    let mut placed = Vec::<(Live, Region)>::new();
    let mut regions = [None; COUNT];
    let mut bytes = 0;
    let mut slots: Vec<_> = Slot::ALL
        .iter()
        .filter_map(|&slot| Some((slot, lives[slot as usize]?)))
        .collect();
    slots.sort_by_key(|&(slot, _)| std::cmp::Reverse(slot.bytes(rows)));
    for (slot, live) in slots {
        let extent = slot.bytes(rows);
        let mut busy: Vec<_> = placed
            .iter()
            .filter_map(|&(other, region)| live.intersects(other).then_some(region))
            .collect();
        busy.sort_unstable_by_key(|region| region.offset());
        let mut region = Region::new(0, extent, usize::MAX)?;
        for other in busy {
            if region.disjoint(other).is_err() {
                region = Region::new(aligned(other.offset() + other.bytes())?, extent, usize::MAX)?;
            }
        }
        bytes = bytes.max(region.offset() + extent);
        placed.push((live, region));
        regions[slot as usize] = Some(region);
    }
    Ok((regions, bytes))
}

/// The first and last op that touch a slot.
#[derive(Clone, Copy)]
struct Live {
    first: usize,
    last: usize,
}

impl Live {
    const fn intersects(self, other: Self) -> bool {
        self.first <= other.last && other.first <= self.last
    }
}
