//! The native MTP draft: its planes, and the chunks in which it reads the prompt.
//!
//! A forward takes one to five rows. Most of the prompt only has to reach the draft's K/V,
//! which wide chunks of up to 2048 rows do without attention, MLP or head.
pub(in crate::kernels) mod mlp;

use super::{Region, arena::MAX_ROWS, layout::Layout};
use anyhow::{Context as _, Result, ensure};

pub(in crate::kernels) const DRAFT_ROWS: usize = 5;
pub(in crate::kernels) const PROPOSAL_ROWS: usize = 131_072;
pub(in crate::kernels) const QKV_ROWS: usize = 14_336;
pub(in crate::kernels) const QUERY_GATE: usize = 12_288;
pub(in crate::kernels) const GATE_START: usize = 7_168;
pub(in crate::kernels) const KEY_START: usize = 6_144;
pub(in crate::kernels) const VALUE_START: usize = 13_312;
pub(in crate::kernels) const GATE_UP: usize = 34_816;
const H: usize = 5_120;
const Q: usize = 6_144;
const KV: usize = 1_024;
const ACT: usize = 17_408;

macro_rules! planes {
    ($rows:ident => $($plane:ident : $bytes:expr;)+) => {
        #[derive(Clone, Copy, Debug)]
        pub(in crate::kernels) enum Plane { $($plane,)+ }
        impl Plane {
            const ALL: &[Self] = &[$(Self::$plane,)+];
            const fn bytes(self, $rows: usize) -> usize {
                match self { $(Self::$plane => $bytes,)+ }
            }
        }
    };
}

planes! { rows =>
    Tokens: 4 * rows;
    Identity: 4 * PROPOSAL_ROWS;
    NormCopy: 2 * H * rows;
    NormRaw: 4 * H * rows;
    TargetNorm: 2 * H * rows;
    Gathered: 2 * H * rows;
    EmbedNorm: 2 * H * rows;
    HiddenNorm: 2 * H * rows;
    Concat: 4 * H * rows;
    Fc: 2 * H * rows;
    InputNorm: 2 * H * rows;
    Qkv: 2 * QKV_ROWS * rows;
    QueryGate: 2 * QUERY_GATE * rows;
    Key: 2 * KV * rows;
    Value: 2 * KV * rows;
    QueryValues: 2 * Q * rows;
    QueryNormalized: 2 * Q * rows;
    QueryRaw: 4 * Q * rows;
    QueryGateOut: 2 * Q * rows;
    KeyValues: 2 * KV * rows;
    KeyNormalized: 2 * KV * rows;
    KeyRaw: 4 * KV * rows;
    KeyGateOut: 2 * KV * rows;
    Attention: 2 * Q * rows;
    AttentionRaw: 4 * Q * rows;
    Gated: 2 * Q * rows;
    Projected: 2 * H * rows;
    PostSum: 2 * H * rows;
    PostNorm: 2 * H * rows;
    GateUp: 2 * GATE_UP * rows;
    Activation: 2 * ACT * rows;
    Down: 2 * H * rows;
    Residual: 2 * H * rows;
    Output: 2 * H * rows;
    Cache: 2 * H;
    HeadRaw: 4 * PROPOSAL_ROWS;
    Logits: 2 * PROPOSAL_ROWS;
    Partials: 16 * PROPOSAL_ROWS.div_ceil(1024);
    Selection: 16;
}

/// Planes that a wide chunk writes: the projected inputs, K and V, and the prepared keys.
const WIDE_PLANES: [Plane; 16] = [
    Plane::Tokens,
    Plane::NormCopy,
    Plane::NormRaw,
    Plane::TargetNorm,
    Plane::Gathered,
    Plane::EmbedNorm,
    Plane::HiddenNorm,
    Plane::Concat,
    Plane::Fc,
    Plane::InputNorm,
    Plane::Key,
    Plane::Value,
    Plane::KeyValues,
    Plane::KeyNormalized,
    Plane::KeyRaw,
    Plane::KeyGateOut,
];

pub(in crate::kernels) struct DraftPlan {
    regions: Vec<Option<Region>>,
    pub(in crate::kernels) rows: usize,
    pub(in crate::kernels) bytes: usize,
}

impl DraftPlan {
    /// Every plane, sized for a forward of one to five rows.
    pub(in crate::kernels) fn new() -> Result<Self> {
        Self::place(Plane::ALL, DRAFT_ROWS)
    }

    /// The planes of wide chunks of up to `rows` rows.
    pub(in crate::kernels) fn wide(rows: usize) -> Result<Self> {
        Self::place(&WIDE_PLANES, rows)
    }

    fn place(planes: &[Plane], rows: usize) -> Result<Self> {
        let mut layout = Layout::default();
        let mut regions = vec![None; Plane::ALL.len()];
        for &plane in planes {
            regions[plane as usize] = Some(layout.place(plane.bytes(rows))?);
        }
        Ok(Self {
            regions,
            rows,
            bytes: layout.bytes(),
        })
    }

    pub(in crate::kernels) fn region(&self, plane: Plane) -> Result<Region> {
        self.regions[plane as usize].with_context(|| format!("draft plan has no {plane:?} plane"))
    }
}

/// Prompt rows that wide chunks read. The last one to five go through one forward, which
/// also makes the first proposal.
pub(in crate::kernels) fn wide_head(rows: usize) -> usize {
    rows - ((rows - 1) % DRAFT_ROWS + 1)
}

/// `(first, rows)` of each wide chunk over the first `head` prompt rows.
pub(in crate::kernels) fn wide_chunks(head: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..head)
        .step_by(MAX_ROWS)
        .map(move |first| (first, MAX_ROWS.min(head - first)))
}

/// How a Q8 projection of the draft is launched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::kernels) enum Q8Launch {
    /// The single-row entry, once per row.
    Rows,
    /// One launch over windows of five rows.
    Windows,
    /// A matrix product of the whole chunk.
    Mma,
}

impl Q8Launch {
    pub(in crate::kernels) fn forward(rows: usize) -> Result<Self> {
        ensure!(
            (1..=DRAFT_ROWS).contains(&rows),
            "a draft forward takes 1..={DRAFT_ROWS} rows"
        );
        Ok(if rows == 1 { Self::Rows } else { Self::Windows })
    }

    pub(in crate::kernels) const fn wide(rows: usize) -> Self {
        match rows {
            ..5 => Self::Rows,
            5..=48 => Self::Windows,
            49.. => Self::Mma,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planes_are_disjoint_aligned_and_cover_five_rows() {
        let plan = DraftPlan::new().unwrap();
        let regions: Vec<_> = Plane::ALL
            .iter()
            .map(|&p| plan.region(p).unwrap())
            .collect();
        for (index, region) in regions.iter().enumerate() {
            assert_eq!(region.offset() % 256, 0);
            for other in &regions[index + 1..] {
                region.disjoint(*other).unwrap();
            }
        }
        assert_eq!(plan.region(Plane::GateUp).unwrap().bytes(), 5 * 34_816 * 2);
        let last = plan.region(Plane::Selection).unwrap();
        assert_eq!(plan.bytes, last.offset() + last.bytes());
        assert_eq!(plan.region(Plane::Partials).unwrap().bytes(), 128 * 16);
        assert_eq!(QUERY_GATE, 2 * Q);
        assert_eq!(VALUE_START + KV, QKV_ROWS);
        assert_eq!(GATE_START, KEY_START + KV);
    }

    #[test]
    fn the_wide_plan_holds_only_the_planes_of_a_wide_chunk() {
        let plan = DraftPlan::wide(2048).unwrap();
        assert_eq!(plan.rows, 2048);
        assert_eq!(
            plan.region(Plane::Concat).unwrap().bytes(),
            4 * 5_120 * 2048
        );
        assert_eq!(plan.region(Plane::Key).unwrap().bytes(), 2 * 1_024 * 2048);
        assert!(plan.region(Plane::Qkv).is_err() && plan.region(Plane::Identity).is_err());
        let regions: Vec<_> = WIDE_PLANES
            .iter()
            .map(|&p| plan.region(p).unwrap())
            .collect();
        for (index, region) in regions.iter().enumerate() {
            for other in &regions[index + 1..] {
                region.disjoint(*other).unwrap();
            }
        }
        assert!(plan.bytes < 256 << 20, "{}", plan.bytes);
    }

    #[test]
    fn wide_chunks_and_the_last_forward_cover_the_prompt_in_order() {
        let tails: Vec<_> = [1, 5, 6, 10, 11, 512, 513]
            .into_iter()
            .map(|rows| rows - wide_head(rows))
            .collect();
        assert_eq!(tails, [1, 5, 1, 5, 1, 2, 3]);
        for rows in [1, 5, 6, 9, 16, 2048, 2049, 2052, 2055, 8192] {
            let head = wide_head(rows);
            assert_eq!(head % 5, 0);
            let mut next = 0;
            for (first, count) in wide_chunks(head) {
                assert_eq!(first, next);
                next += count;
            }
            assert_eq!(next, head);
            assert!((1..=DRAFT_ROWS).contains(&(rows - head)));
        }
        let suite: Vec<_> = wide_chunks(wide_head(8192)).collect();
        assert_eq!(suite, [(0, 2048), (2048, 2048), (4096, 2048), (6144, 2046)]);
        assert_eq!(wide_chunks(wide_head(2052)).last(), Some((2048, 2)));
    }

    #[test]
    fn q8_projections_take_whole_chunk_products_from_49_rows() {
        use Q8Launch::*;
        assert_eq!(
            [1, 4, 5, 48, 49, 2046, 2048].map(Q8Launch::wide),
            [Rows, Rows, Windows, Windows, Mma, Mma, Mma]
        );
        assert_eq!(
            [1, 2, 5].map(|rows| Q8Launch::forward(rows).unwrap()),
            [Rows, Windows, Windows]
        );
        assert!(Q8Launch::forward(0).is_err() && Q8Launch::forward(6).is_err());
    }
}
