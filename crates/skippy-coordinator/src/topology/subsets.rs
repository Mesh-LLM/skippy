//! Candidate subsets for capacity placement. Bound the search before trying
//! rings: a fleet may have many more workers than a split can use.

use std::collections::BTreeSet;

use super::{TopologyPlanningInput, UsableNode};

// At most 1,023 nonempty subsets across all stage counts.
const EXACT_POOL: usize = 10;

/// Necessary condition on the largest budgets. At every capacity threshold
/// the layers too large for that node must all fit on strictly larger ones.
/// For example, two 90-byte layers cannot share the sole 100-byte node,
/// regardless of how many 50-byte workers are available.
#[must_use]
pub(super) fn large_layers_fit(nodes: &[UsableNode], required: &[u64]) -> bool {
    let mut larger = 0u128;
    let mut previous = None;
    for node in nodes {
        let budget = node.usable_vram_bytes;
        if previous != Some(budget) {
            let heavy: u128 = required
                .iter()
                .filter(|&&bytes| bytes > budget)
                .map(|&bytes| u128::from(bytes))
                .sum();
            if heavy > larger {
                return false;
            }
            previous = Some(budget);
        }
        larger += u128::from(budget);
    }
    true
}

#[must_use]
pub(super) fn candidates(
    input: &TopologyPlanningInput,
    nodes: &[UsableNode],
    count: usize,
    first: Option<&str>,
) -> Vec<Vec<UsableNode>> {
    let pinned = first.and_then(|id| nodes.iter().position(|node| node.node_id == id));
    let mut workers: Vec<_> = (0..nodes.len()).filter(|&i| Some(i) != pinned).collect();
    let needed = count - usize::from(pinned.is_some());
    let mut subsets = BTreeSet::new();
    let mut add = |workers: &[usize]| {
        let mut indexes: Vec<_> = pinned.into_iter().chain(workers.iter().copied()).collect();
        indexes.sort_unstable();
        subsets.insert(indexes);
    };
    if nodes.len() <= EXACT_POOL {
        for mask in 0usize..(1 << workers.len()) {
            if mask.count_ones() as usize == needed {
                let selected: Vec<_> = workers
                    .iter()
                    .copied()
                    .enumerate()
                    .filter_map(|(bit, index)| (mask & (1 << bit) != 0).then_some(index))
                    .collect();
                add(&selected);
            }
        }
    } else if needed == 1 {
        for worker in workers {
            add(&[worker]);
        }
    } else {
        // Substituting the largest budgets by rank preserves every cut
        // feasible in capacity order, including a smaller pinned head.
        add(&workers[..needed]);
        // A different set of workers can change the heuristic ring order.
        // Try dropping each prefix member in turn, then the closest workers.
        if needed < workers.len() && input.pairwise_rtt.is_some() {
            for index in 0..needed {
                workers.swap(index, needed);
                add(&workers[..needed]);
                workers.swap(index, needed);
            }
        }
        workers.sort_by_key(|&i| {
            first
                .and_then(|id| input.pairwise_rtt.as_ref()?.get(id, &nodes[i].node_id))
                .or(nodes[i].stage_transfer_latency_ms)
                .unwrap_or(u32::MAX)
        });
        add(&workers[..needed]);
    }
    subsets
        .into_iter()
        .map(|subset| subset.into_iter().map(|i| nodes[i].clone()).collect())
        .collect()
}
