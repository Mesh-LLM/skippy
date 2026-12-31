//! Replaying a verify from CUDA graphs instead of launching each of its kernels.
//!
//! The first full verify of a request is captured and split into three graphs: a lead, the
//! rest of the forward, and the head. Later full verifies launch the lead, rewrite the
//! position-dependent attention nodes while it runs, then launch the other two. The copy of
//! the hidden rows between forward and head has a position-dependent target, so it stays an
//! ordinary call. Every other verify launches its kernels one by one.
use super::{
    entry::Entry,
    resident::{
        draft::DRAFT_ROWS,
        layout::{LAYERS, Layer},
    },
};
use crate::trace::RoundGraphTrace;
use anyhow::{Context as _, Result, ensure};
use std::ops::Range;

/// Rows of the verifies that are captured.
pub(super) const ROWS: usize = DRAFT_ROWS;
/// The attention reader of the verifies that are captured. Short histories need another.
pub(super) const READER: Entry = Entry::AttentionVerify;

const ATTENTION_LAYERS: usize = attention_layers();
/// The kernels of an attention layer whose arguments follow the position, in launch order:
/// the query and key preparations, the K/V append and the reader.
const POSITIONED: [Role; 4] = [Role::Prepare, Role::Prepare, Role::Append, Role::Reader];
/// Kernel nodes to rewrite before each replay.
pub(super) const POSITIONED_NODES: usize = ATTENTION_LAYERS * POSITIONED.len();

const fn attention_layers() -> usize {
    let mut count = 0;
    let mut layer = 0;
    while layer < LAYERS {
        if matches!(Layer::at(layer), Layer::Attention) {
            count += 1;
        }
        layer += 1;
    }
    count
}

const _: () = assert!(ATTENTION_LAYERS == 16 && POSITIONED_NODES == 64);

/// What a position-dependent kernel does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Role {
    Prepare,
    Append,
    Reader,
}

/// The indices in `roles` of the nodes to rewrite. They must be [`POSITIONED`], in order,
/// for every attention layer.
pub(super) fn positioned_nodes(roles: &[Option<Role>]) -> Result<Vec<usize>> {
    let selected: Vec<(usize, Role)> = roles
        .iter()
        .enumerate()
        .filter_map(|(index, role)| role.map(|role| (index, role)))
        .collect();
    ensure!(
        selected.len() == POSITIONED_NODES,
        "found {} position-dependent attention nodes, expected {POSITIONED_NODES}",
        selected.len()
    );
    for (layer, group) in selected.chunks(POSITIONED.len()).enumerate() {
        ensure!(
            group.iter().map(|&(_, role)| role).eq(POSITIONED),
            "attention layer {layer} does not launch prepare, prepare, append, reader"
        );
    }
    Ok(selected.into_iter().map(|(index, _)| index).collect())
}

/// What a captured node does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NodeKind {
    Kernel,
    Memcpy,
    Other,
}

/// A captured verify in launch order: the forward, the copy that exports its hidden rows,
/// and the head.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Split {
    pub(super) forward: Range<usize>,
    pub(super) export: usize,
    pub(super) head: Range<usize>,
}

/// The export is the last copy; only kernels follow it.
pub(super) fn split(kinds: &[NodeKind]) -> Result<Split> {
    let export = kinds
        .iter()
        .rposition(|&kind| kind == NodeKind::Memcpy)
        .context("the captured verify has no export copy")?;
    let head = export + 1..kinds.len();
    ensure!(
        export > 0 && !head.is_empty(),
        "the export copy must sit between the forward body and the head"
    );
    ensure!(
        kinds[head.clone()].iter().all(|&k| k == NodeKind::Kernel),
        "only kernels may follow the export copy"
    );
    Ok(Split {
        forward: 0..export,
        export,
        head,
    })
}

/// Kernels of the lead: the token embedding and the first GDN layer up to its projected
/// sum. The device works on them while the host rewrites the nodes that follow.
const LEAD_KERNELS: usize = 8;

/// Nodes of the lead, up to its last kernel. `roles` holds the role of each node of the
/// forward; the lead must have none, and must leave nodes for the rest.
pub(super) fn lead_length(kinds: &[NodeKind], roles: &[Option<Role>]) -> Result<usize> {
    ensure!(
        kinds.len() == roles.len(),
        "{} node kinds for {} roles",
        kinds.len(),
        roles.len()
    );
    let (last, _) = kinds
        .iter()
        .enumerate()
        .filter(|&(_, &kind)| kind == NodeKind::Kernel)
        .nth(LEAD_KERNELS - 1)
        .with_context(|| format!("the captured forward has fewer than {LEAD_KERNELS} kernels"))?;
    let length = last + 1;
    ensure!(
        roles[..length].iter().all(Option::is_none),
        "a position-dependent node lies in the lead"
    );
    ensure!(length < kinds.len(), "the lead leaves no forward graph");
    Ok(length)
}

/// What a request has captured.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Capture<T> {
    #[default]
    Missing,
    /// Graphs whose nodes match the launches they were captured from.
    Verified(T),
    /// Graphs that did not match. They were launched once and dropped.
    Rejected,
}

/// How to launch a verify.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Decision<'a, T> {
    /// Capture this verify, then launch its graphs.
    Capture,
    Replay(&'a T),
    Eager(Fallback),
}

/// Why a verify launches its kernels one by one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fallback {
    /// It has fewer than [`ROWS`] rows.
    Rows,
    /// Its history is too short for [`READER`].
    Reader,
    /// The capture was rejected.
    Unverified,
}

/// `reader` is the attention reader of a verify at this position.
pub(super) const fn decide<T>(rows: usize, reader: Entry, capture: &Capture<T>) -> Decision<'_, T> {
    if rows != ROWS {
        return Decision::Eager(Fallback::Rows);
    }
    if !matches!(reader, READER) {
        return Decision::Eager(Fallback::Reader);
    }
    match capture {
        Capture::Missing => Decision::Capture,
        Capture::Verified(graphs) => Decision::Replay(graphs),
        Capture::Rejected => Decision::Eager(Fallback::Unverified),
    }
}

impl RoundGraphTrace {
    pub(super) const fn count(&mut self, fallback: Fallback) {
        match fallback {
            Fallback::Rows => self.rows += 1,
            Fallback::Reader => self.reader += 1,
            Fallback::Unverified => self.unverified += 1,
        }
    }
}

#[cfg(test)]
mod tests;
