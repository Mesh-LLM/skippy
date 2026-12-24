//! The native MTP draft: its tensors, planes and proposals.
mod attention;
mod forward;
mod mlp;
mod project;
mod shortlist;
mod weights;
mod wide;

pub(super) use forward::Input;

use super::driver::{Buffer, Context};
use crate::{
    kernels::{
        proposals::HeadRole,
        resident::{
            Region,
            arena::{MAX_ROWS, SELECTION_BYTES},
            draft::{DraftPlan, GATE_UP, KEY_START, PROPOSAL_ROWS, Plane, QKV_ROWS, VALUE_START},
            greedy,
            layout::{HIDDEN, Layout},
            state::kv_regions,
        },
    },
    packages::qwen3_8_27b::{native_mtp_views::ProposalTokenMap, native_source::NativeModelSource},
};
use anyhow::{Context as _, Result, ensure};
use std::num::NonZeroUsize;
use weights::{Parents, Q4, Q8};

struct Norms {
    embedding: u64,
    hidden: u64,
    input: u64,
    post_attention: u64,
    final_norm: u64,
    query: u64,
    key: u64,
}

/// The planes of one plan: a forward's, or a wide chunk's.
struct Planes<'ctx> {
    buffer: Buffer<'ctx>,
    plan: DraftPlan,
}

impl<'ctx> Planes<'ctx> {
    fn new(context: &'ctx Context, plan: DraftPlan) -> Result<Self> {
        Ok(Self {
            buffer: Buffer::new(context, plan.bytes)?,
            plan,
        })
    }

    fn p(&self, plane: Plane) -> Result<u64> {
        self.buffer.address(self.plan.region(plane)?)
    }

    fn upload(&self, plane: Plane, words: &[u32]) -> Result<()> {
        let region = self.plan.region(plane)?;
        let bytes: Vec<_> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
        Region::new(0, bytes.len(), region.bytes())?;
        self.buffer.upload_at(region.offset(), &bytes)
    }

    fn download(&self, plane: Plane, target: &mut [u8]) -> Result<()> {
        let region = self.plan.region(plane)?;
        Region::new(0, target.len(), region.bytes())?;
        self.buffer.download_at(region.offset(), target)
    }
}

pub(super) struct NativeDraft<'ctx> {
    /// Owns the tensors that the addresses below point into.
    parents: Parents<'ctx>,
    narrow: Planes<'ctx>,
    wide: Planes<'ctx>,
    reader: attention::Reader<'ctx>,
    recursive_mlp: mlp::Packed<'ctx>,
    fc: Q8,
    qkv: Q8,
    key: Q8,
    value: Q8,
    output: Q8,
    gate_up: Q8,
    down: Q8,
    head: Q4,
    norms: Norms,
    map: ProposalTokenMap,
}

impl<'ctx> NativeDraft<'ctx> {
    pub(super) fn new(
        context: &'ctx Context,
        source: &mut NativeModelSource,
        capacity: NonZeroUsize,
    ) -> Result<Self> {
        let views = source.native_mtp_views()?.clone();
        let parents = Parents::upload(context, source)?;
        ensure!(
            views.fc.source_rows.iter().copied().eq(0..HIDDEN),
            "the draft's input projection does not name its parent's rows in order"
        );
        let narrow = Planes::new(context, DraftPlan::new()?)?;
        let identity: Vec<_> = (0..u32::try_from(PROPOSAL_ROWS)?).collect();
        narrow.upload(Plane::Identity, &identity)?;
        let qkv = parents.q8(&views.query_gate, QKV_ROWS)?;
        let norms = &views.norms;
        Ok(Self {
            fc: parents.q8(&views.fc, HIDDEN)?,
            qkv,
            key: qkv.rows_from(KEY_START, HIDDEN)?,
            value: qkv.rows_from(VALUE_START, HIDDEN)?,
            output: parents.q8(&views.attention_output, HIDDEN)?,
            gate_up: parents.q8(&views.mlp_gate, GATE_UP)?,
            down: parents.q8(&views.mlp_down, HIDDEN)?,
            head: parents.q4(&views.proposal_head)?,
            norms: Norms {
                embedding: parents.norm(&norms.embedding)?,
                hidden: parents.norm(&norms.hidden)?,
                input: parents.norm(&norms.input)?,
                post_attention: parents.norm(&norms.post_attention)?,
                final_norm: parents.norm(&norms.final_norm)?,
                query: parents.norm(&norms.query)?,
                key: parents.norm(&norms.key)?,
            },
            recursive_mlp: mlp::Packed::new(context, &parents, [&views.mlp_gate, &views.mlp_down])?,
            wide: Planes::new(context, DraftPlan::wide(MAX_ROWS)?)?,
            reader: attention::Reader::new(context, capacity)?,
            map: views.proposal_tokens,
            parents,
            narrow,
        })
    }

    pub(super) fn arena_bytes(&self) -> usize {
        self.parents.bytes()
            + self.narrow.buffer.bytes()
            + self.wide.buffer.bytes()
            + self.reader.bytes()
            + self.recursive_mlp.bytes()
    }

    /// Upload a forward's tokens on the default stream. The caller retires the context
    /// before it enqueues the forward.
    pub(super) fn upload_tokens(&self, tokens: &[u32]) -> Result<()> {
        self.narrow.upload(Plane::Tokens, tokens)
    }

    /// [`Self::upload_tokens`] for a wide chunk.
    pub(super) fn upload_wide_tokens(&self, tokens: &[u32]) -> Result<()> {
        self.wide.upload(Plane::Tokens, tokens)
    }

    /// The token of the head's first highest logit, after a drained forward of `role`.
    pub(super) fn proposal(&self, role: HeadRole) -> Result<u32> {
        let mut record = [0; SELECTION_BYTES];
        self.narrow.download(Plane::Selection, &mut record)?;
        let (row, _) = greedy::device(&record, role.rows())?;
        self.token_of(row as usize)
    }

    /// The token of every row of the proposal head.
    pub(super) fn proposal_ids(&self) -> Result<Vec<u32>> {
        (0..PROPOSAL_ROWS).map(|row| self.token_of(row)).collect()
    }

    fn token_of(&self, row: usize) -> Result<u32> {
        self.map
            .target_id(row)
            .map(|id| id.value())
            .context("proposal row is missing from the target token map")
    }
}

/// A request's draft K/V, append-only like the target's.
pub(super) struct DraftKv<'ctx> {
    buffer: Buffer<'ctx>,
    regions: [Region; 2],
}

impl<'ctx> DraftKv<'ctx> {
    /// Allocate it with every byte zero.
    pub(super) fn new(context: &'ctx Context, capacity: NonZeroUsize) -> Result<Self> {
        let mut layout = Layout::default();
        let regions = kv_regions(&mut layout, capacity)?;
        let buffer = Buffer::new(context, layout.bytes())?;
        buffer.zero()?;
        Ok(Self { buffer, regions })
    }

    pub(super) fn pointers(&self) -> Result<[u64; 2]> {
        let [k, v] = self.regions;
        Ok([self.buffer.address(k)?, self.buffer.address(v)?])
    }
}
