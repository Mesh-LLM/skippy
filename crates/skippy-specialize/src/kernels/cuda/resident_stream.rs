//! The resident engine on the device: a forward over the decoder, the chunks and drafted
//! rounds that a request makes of it, and the thread that owns them.
mod chunks;
mod engine;
mod mtp;
mod request;
mod round_graph;
mod session;

pub use engine::{QwenResident, ResidentLaunch, ResidentMemory, with_qwen_resident};

use super::{
    driver::{Context, Module, Stream},
    resident::{
        launch::{Chunk, Enqueue, Program, complete},
        scratch::{Scratch, Slot},
        weights::Weights,
    },
    resident_attention::{RowPosition, state::Rope},
};
use crate::kernels::resident::{
    Region,
    arena::ArenaPlan,
    greedy,
    layout::{Layer, VOCAB},
    retirement::Lane,
};
use anyhow::{Context as _, Result};
use chunks::Pass;
use mtp::Mtp;
use session::State;
use std::{num::NonZeroUsize, time::Instant};

/// Everything on the device that outlives a request.
struct Forward<'m, 'ctx> {
    context: &'ctx Context,
    program: Program<'m, 'ctx>,
    stream: Stream<'ctx>,
    scratch: Scratch<'ctx>,
    rope: Rope<'ctx>,
    weights: Weights<'ctx>,
    /// Most rows of one chunk.
    max_rows: usize,
    lane: Lane,
    /// `None` for an engine that does not draft.
    mtp: Option<Mtp<'ctx>>,
}

impl<'m, 'ctx> Forward<'m, 'ctx> {
    /// `plan` places the scratch planes of chunks of up to `max_rows` rows.
    fn new(
        context: &'ctx Context,
        module: &'m Module<'ctx>,
        mut weights: Weights<'ctx>,
        capacity: NonZeroUsize,
        (max_rows, plan): (usize, ArenaPlan),
    ) -> Result<Self> {
        let scratch = Scratch::allocate(context, plan, max_rows)?;
        let rope = Rope::new(context, capacity)?;
        let program = Program::bind(module)?;
        weights.bind_fp8_large_maps(&program.maps)?;
        context.synchronize()?;
        Ok(Self {
            context,
            program,
            stream: Stream::new(context)?,
            scratch,
            rope,
            weights,
            max_rows,
            lane: Lane::default(),
            mtp: None,
        })
    }

    fn mtp(&self) -> Result<&Mtp<'ctx>> {
        self.mtp.as_ref().context("the engine does not draft")
    }

    /// Launches over the first layer. Those of another layer set `layer`.
    fn launcher<'a>(&'a self, rows: usize, chunk: Chunk<'a, 'ctx>) -> Enqueue<'a, 'm, 'ctx> {
        Enqueue {
            program: &self.program,
            stream: &self.stream,
            weights: &self.weights,
            scratch: &self.scratch,
            rows,
            layer: 0,
            chunk,
        }
    }

    /// Enqueue a forward of the uploaded tokens at `position`, which advances `state` and
    /// selects what `pass` asks for.
    fn enqueue(
        &self,
        rows: usize,
        state: &State<'ctx>,
        position: RowPosition,
        pass: Pass,
        after_first_enqueue: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let chunk = match pass {
            Pass::PromptStart | Pass::PromptEnd => Chunk::Prompt,
            Pass::Step => Chunk::Step,
            Pass::Verify => Chunk::Verify(self.mtp()?.record()),
        };
        let mut e = self.launcher(rows, chunk);
        e.gather()?;
        after_first_enqueue()?;
        // Row IDs name the rows in order, so the entry may copy its input onto itself.
        e.input_norm(Slot::Embed, Slot::EntryNorm)?;
        for (layer, &regions) in state.layout.layers.iter().enumerate() {
            e.layer = layer;
            self.enqueue_layer(&e, state, regions, position)
                .with_context(|| format!("enqueue layer {layer}"))?;
        }
        if let Some(mtp) = &self.mtp {
            mtp.export_rows(&e, position.past)?;
        }
        match pass {
            Pass::PromptStart => Ok(()),
            Pass::PromptEnd | Pass::Step => e.select_last(),
            Pass::Verify => e.select_every(self.mtp()?.selections()),
        }
    }

    fn enqueue_layer(
        &self,
        e: &Enqueue<'_, '_, 'ctx>,
        state: &State<'ctx>,
        regions: [Region; 2],
        position: RowPosition,
    ) -> Result<()> {
        match Layer::at(e.layer) {
            Layer::Gdn => e.gdn(&state.buffer, regions)?,
            Layer::Attention => e.attention(state.addresses(regions)?, &self.rope, position)?,
        }
        e.mlp()
    }

    /// Wait for the stream after `work` was enqueued. If its completion is uncertain, the
    /// context keeps every allocation and the lane takes no further request.
    fn drain(&self, work: Result<()>) -> Result<()> {
        let drain = self.stream.synchronize();
        if drain.is_err() || !self.context.can_release_children() {
            self.context.abandon();
            self.lane.stop();
        }
        complete(work, drain)
    }

    /// The token that a drained forward selected after its last row.
    fn read_selection(&self) -> Result<u32> {
        let (token, _) =
            greedy::device(&self.scratch.selection()?, VOCAB).context("read the selected token")?;
        Ok(token)
    }
}

fn elapsed_ns(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}
