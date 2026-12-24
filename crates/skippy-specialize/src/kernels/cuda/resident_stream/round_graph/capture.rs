//! Capturing a verify and splitting it into graphs.
use super::*;
use crate::kernels::{
    cuda::driver::{GraphTemplate, NodeKind},
    entry::Entry,
    round_graph::{self as rules, READER, Role},
};
use anyhow::Context as _;
use std::time::Instant;

impl<'ctx> Forward<'_, 'ctx> {
    /// Capture the uploaded verify, then launch what was captured. A capture that replays
    /// cannot rewrite is launched all the same, since it is this verify, and then dropped.
    pub(super) fn capture_verify(
        &self,
        api: TemplateApi,
        trace: &mut RoundGraphTrace,
        state: &State<'ctx>,
        position: RowPosition,
        before_launch: impl FnOnce() -> Result<()>,
    ) -> Result<Capture<Captured<'ctx>>> {
        let start = Instant::now();
        // SAFETY: a verify enqueues only kernels and device copies, on a stream that the
        // previous chunk left drained. The engine keeps the module and every buffer but the
        // session state in place, and the session drops its capture before that state.
        let template = unsafe {
            api.capture(&self.stream, || {
                self.enqueue(ROWS, state, position, Pass::Verify, || Ok(()))
            })
        }?;
        trace.captures += 1;
        trace.capture_ns += elapsed_ns(start);

        let start = Instant::now();
        let (captured, positioned) = match self.split(&template) {
            Ok(parts) => parts,
            Err(error) => {
                tracing::warn!(%error, "cannot split a captured verify");
                let whole = template.part(0..template.kinds().len())?;
                trace.verification_failures += 1;
                trace.instantiate_ns += elapsed_ns(start);
                before_launch()?;
                // SAFETY: as for the capture. The driver releases an executable that is
                // destroyed in flight once it completes.
                unsafe { whole.exec().launch(&self.stream) }?;
                return Ok(Capture::Rejected);
            }
        };
        trace.instantiate_ns += elapsed_ns(start);

        let start = Instant::now();
        let matched =
            positioned.and_then(|()| self.check_nodes(&captured.forward, state, position));
        trace.verify_ns += elapsed_ns(start);
        before_launch()?;
        self.launch_lead(&captured)?;
        self.launch_rest(&captured, position)?;
        match matched {
            Ok(()) => Ok(Capture::Verified(captured)),
            Err(error) => {
                tracing::warn!(%error, "a captured verify does not match its launches");
                trace.verification_failures += 1;
                Ok(Capture::Rejected)
            }
        }
    }

    /// Split a capture into its graphs. The second result tells whether the forward's
    /// position-dependent nodes were found, without which it cannot be replayed.
    fn split(&self, template: &GraphTemplate<'ctx>) -> Result<(Captured<'ctx>, Result<()>)> {
        let nodes = template.kinds();
        let kinds: Vec<_> = nodes.iter().copied().map(kind).collect();
        let rules::Split { forward, head, .. } = rules::split(&kinds)?;
        let kinds = &kinds[forward.clone()];
        let lead = self.roles(&nodes[forward.clone()]).and_then(|roles| {
            let lead = rules::lead_length(kinds, &roles)?;
            Ok((lead, rules::positioned_nodes(&roles[lead..])?))
        });
        let length = match &lead {
            Ok((length, _)) => *length,
            Err(_) => rules::lead_length(kinds, &vec![None; kinds.len()])?,
        };
        let boundary = forward.start + length;
        let mut captured = Captured {
            lead: template.part(forward.start..boundary)?,
            forward: template.part(boundary..forward.end)?,
            head: template.part(head)?,
        };
        let positioned = lead.and_then(|(_, nodes)| captured.forward.select_updates(&nodes));
        Ok((captured, positioned))
    }

    /// The role of each node, by the function it launches.
    fn roles(&self, nodes: &[NodeKind]) -> Result<Vec<Option<Role>>> {
        let functions = [
            (Entry::AttentionPrepare, Role::Prepare),
            (Entry::KvAppend, Role::Append),
            (READER, Role::Reader),
        ]
        .map(|(entry, role)| (self.program.handle_of(entry), role));
        nodes
            .iter()
            .map(|node| match node {
                NodeKind::Kernel(function) => {
                    let function = function.context("the driver names no function for a node")?;
                    let role = functions.iter().find(|(handle, _)| *handle == function);
                    Ok(role.map(|&(_, role)| role))
                }
                NodeKind::Memcpy | NodeKind::Other(_) => Ok(None),
            })
            .collect()
    }

    /// Check that every position-dependent node launches exactly what a replay at the same
    /// position would write into it.
    fn check_nodes(
        &self,
        forward: &GraphPart<'ctx>,
        state: &State<'ctx>,
        position: RowPosition,
    ) -> Result<()> {
        let launches = self.positioned_launches(state, position)?;
        ensure!(
            launches.len() == forward.updates(),
            "{} launches for {} position-dependent nodes",
            launches.len(),
            forward.updates()
        );
        for (index, launch) in launches.iter().enumerate() {
            let node = forward.captured(index, launch.entry.parameter_sizes())?;
            ensure!(
                node.function == self.program.handle_of(launch.entry)
                    && node.grid == launch.grid
                    && node.arguments == launch.argument_bytes(),
                "position-dependent node {index} does not launch {} as a replay would",
                launch.entry.name()
            );
        }
        Ok(())
    }
}

const fn kind(node: NodeKind) -> rules::NodeKind {
    match node {
        NodeKind::Kernel(_) => rules::NodeKind::Kernel,
        NodeKind::Memcpy => rules::NodeKind::Memcpy,
        NodeKind::Other(_) => rules::NodeKind::Other,
    }
}
