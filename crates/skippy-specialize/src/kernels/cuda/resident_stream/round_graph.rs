//! Launching the verifies of a request from CUDA graphs; `kernels::round_graph` has the rules.
mod capture;

use super::{Forward, RowPosition, chunks::Pass, elapsed_ns, session::State};
use crate::{
    kernels::{
        cuda::{
            driver::{GraphPart, TemplateApi},
            resident::launch::{Chunk, Enqueue},
        },
        launch::Launch,
        resident::layout::Layer,
        round_graph::{Capture, Decision, POSITIONED_NODES, ROWS, decide},
        split_attention::Plan,
    },
    trace::RoundGraphTrace,
};
use anyhow::{Result, ensure};

/// The graphs of one request.
#[derive(Default)]
pub(super) struct RoundGraphs<'ctx> {
    capture: Capture<Captured<'ctx>>,
    pub(super) trace: RoundGraphTrace,
}

/// A captured verify, but for the copy that exports its hidden rows.
struct Captured<'ctx> {
    lead: GraphPart<'ctx>,
    /// Its updates are the nodes whose arguments follow the position.
    forward: GraphPart<'ctx>,
    head: GraphPart<'ctx>,
}

impl<'m, 'ctx> Forward<'m, 'ctx> {
    /// Launch the uploaded verify at `position`. `before_launch` runs after a capture and
    /// before the device gets any work.
    pub(super) fn enqueue_verify(
        &self,
        rows: usize,
        state: &State<'ctx>,
        graphs: &mut RoundGraphs<'ctx>,
        position: RowPosition,
        before_launch: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let Some(api) = self.mtp()?.graphs else {
            return self.enqueue(rows, state, position, Pass::Verify, before_launch);
        };
        let RoundGraphs { capture, trace } = graphs;
        let (reader, _) = Plan::recorded(rows, position.past, position.capacity)?.reader();
        match decide(rows, reader, capture) {
            Decision::Eager(fallback) => {
                trace.count(fallback);
                self.enqueue(rows, state, position, Pass::Verify, before_launch)
            }
            Decision::Capture => {
                *capture = self.capture_verify(api, trace, state, position, before_launch)?;
                Ok(())
            }
            Decision::Replay(captured) => {
                trace.parameter_updates +=
                    self.replay_verify(captured, state, position, before_launch)?;
                trace.replays += 1;
                Ok(())
            }
        }
    }

    /// Rewrite the position-dependent nodes behind the lead, then launch the rest. Returns
    /// how many nodes it rewrote.
    fn replay_verify(
        &self,
        captured: &Captured<'ctx>,
        state: &State<'ctx>,
        position: RowPosition,
        before_launch: impl FnOnce() -> Result<()>,
    ) -> Result<usize> {
        before_launch()?;
        self.launch_lead(captured)?;
        let launches = self.positioned_launches(state, position)?;
        ensure!(
            launches.len() == captured.forward.updates(),
            "{} launches for {} position-dependent nodes",
            launches.len(),
            captured.forward.updates()
        );
        for (index, launch) in launches.iter().enumerate() {
            let mut arguments = launch.arguments();
            // SAFETY: `arguments` points into `launch`, which outlives the call, and holds
            // the parameters of its entry. The capture checked that the node launches that
            // entry. The addresses belong to the engine and to the session of the capture.
            unsafe {
                captured
                    .forward
                    .set_update(index, launch.grid, &mut arguments)
            }?;
        }
        self.launch_rest(captured, position)?;
        Ok(launches.len())
    }

    fn launch_lead(&self, captured: &Captured<'ctx>) -> Result<()> {
        // SAFETY: the engine owns the module and every captured buffer but the session state.
        // The session that owns that state also owns this capture and drops it first, and
        // every chunk is drained before either can go.
        unsafe { captured.lead.exec().launch(&self.stream) }
    }

    /// Launch the rest of the forward, the export copy and the head.
    fn launch_rest(&self, captured: &Captured<'ctx>, position: RowPosition) -> Result<()> {
        // SAFETY: as for the lead.
        unsafe { captured.forward.exec().launch(&self.stream) }?;
        self.mtp()?
            .export_rows(&self.verify_launcher()?, position.past)?;
        // SAFETY: as for the lead.
        unsafe { captured.head.exec().launch(&self.stream) }
    }

    fn verify_launcher(&self) -> Result<Enqueue<'_, 'm, 'ctx>> {
        Ok(self.launcher(ROWS, Chunk::Verify(self.mtp()?.record())))
    }

    /// The launches of a full verify at `position` whose arguments follow the position, in
    /// launch order.
    fn positioned_launches(
        &self,
        state: &State<'ctx>,
        position: RowPosition,
    ) -> Result<Vec<Launch>> {
        let mut e = self.verify_launcher()?;
        let mut launches = Vec::with_capacity(POSITIONED_NODES);
        for (layer, &regions) in state.layout.layers.iter().enumerate() {
            if matches!(Layer::at(layer), Layer::Attention) {
                e.layer = layer;
                let kv = state.addresses(regions)?;
                launches.extend(e.positioned_launches(kv, &self.rope, position)?);
            }
        }
        Ok(launches)
    }
}
