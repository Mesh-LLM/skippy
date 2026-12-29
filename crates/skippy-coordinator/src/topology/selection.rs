//! Placement across orders. Fix context and lanes before comparing decode
//! times: a faster plan that quietly shrinks the workload is not a win.

use std::cmp::Reverse;
use std::collections::BTreeSet;

use super::{
    PlacementInput, PlacementObjective, TopologyPlan, TopologyPlanError, TopologyPlanningInput,
    TopologyStagePlan, UsableNode, decode_tpot_target_met, input_layer_required_bytes,
    layer_weight_bytes, minimum_valid_context, parallel_lane_candidates, performance,
    ring_orders_by_cost,
};

/// Match the ring solver's small-fleet limit. With stage zero pinned,
/// there are at most 325 non-empty worker prefixes at six nodes.
const EXACT_NODES: usize = 6;

#[derive(Clone, Copy)]
enum Search {
    Capacity,
    Measured,
}

struct Order<'a> {
    nodes: Vec<&'a UsableNode>,
    network_ms: Option<u32>,
    imputed_probes: usize,
    capacity: u128,
}

struct Workload {
    context: u32,
    lanes: usize,
    split: Costs,
    single: Option<Costs>,
}

struct Costs {
    required: Vec<u64>,
    total: u128,
}

impl Costs {
    fn new(required: Vec<u64>) -> Self {
        Self {
            total: required.iter().map(|&n| u128::from(n)).sum(),
            required,
        }
    }
}

impl Workload {
    fn new(request: PlacementInput<'_>, context: u32, lanes: usize) -> Option<Self> {
        let split = Costs::new(input_layer_required_bytes(request.input, context, lanes)?);
        let single = if request.input.minimum_nodes <= 1 && request.duplicate().is_some() {
            Some(Costs::new(request.required(context, lanes, 1)?))
        } else {
            None
        };
        Some(Self {
            context,
            lanes,
            split,
            single,
        })
    }

    fn costs(&self, stages: usize) -> &Costs {
        if stages == 1 {
            self.single.as_ref().unwrap_or(&self.split)
        } else {
            &self.split
        }
    }
}

fn no_fit(input: &TopologyPlanningInput, contexts: &[u32]) -> TopologyPlanError {
    TopologyPlanError::NoValidTopology {
        minimum_context: contexts
            .iter()
            .copied()
            .min()
            .unwrap_or_else(|| minimum_valid_context(input.native_context_length)),
    }
}

pub(super) fn plan(
    request: PlacementInput<'_>,
    first: Option<&str>,
    contexts: &[u32],
    admits: super::StageAdmissionWithShape<'_>,
) -> Result<TopologyPlan, TopologyPlanError> {
    let input = request.input;
    let nodes = super::usable_nodes(&input.nodes);
    let rated = |node: &UsableNode| matches!(node.decode_bytes_per_second, Some(1..));
    if !input.auto_balance {
        return plan_pool(request, nodes, first, contexts, admits, Search::Capacity);
    }
    if nodes.iter().all(rated) {
        return plan_pool(request, nodes, first, contexts, admits, Search::Measured);
    }

    // Never compare a timed stage to an untimed one. Try the rated pool
    // first, keeping the same coordinator, workload and device limits.
    let measured: Vec<_> = nodes.iter().filter(|node| rated(node)).cloned().collect();
    let capacity = || plan_pool(request, nodes, first, contexts, admits, Search::Capacity);
    if measured.len() < input.minimum_nodes.max(1)
        || first.is_some_and(|id| !measured.iter().any(|node| node.node_id == id))
    {
        return capacity();
    }
    let plan = match plan_pool(request, measured, first, contexts, admits, Search::Measured) {
        Ok(plan) => plan,
        Err(TopologyPlanError::NoValidTopology { .. }) => return capacity(),
        Err(error) => return Err(error),
    };
    // With automatic sizing, a rated subset may fit only by reducing
    // context or lanes. Keep the full pool available for that workload.
    let missed_target = plan.decode_tpot_target_met == Some(false);
    if contexts.len() == 1 && input.parallel_lanes_override.is_some() && !missed_target {
        return Ok(plan);
    }
    let workload = |p: &TopologyPlan| (p.context_length, p.parallel_lanes);
    match capacity() {
        Ok(full) if workload(&full) > workload(&plan) => Ok(full),
        Ok(full)
            if workload(&full) == workload(&plan)
                && missed_target
                && full.decode_tpot_target_met == Some(true) =>
        {
            Ok(full)
        }
        Ok(_) | Err(TopologyPlanError::NoValidTopology { .. }) => Ok(plan),
        Err(error) => Err(error),
    }
}

fn plan_pool(
    request: PlacementInput<'_>,
    mut nodes: Vec<UsableNode>,
    first: Option<&str>,
    contexts: &[u32],
    admits: super::StageAdmissionWithShape<'_>,
    search: Search,
) -> Result<TopologyPlan, TopologyPlanError> {
    // Check coverage within the pool being compared. An excluded node
    // must not invalidate a complete matrix among the remaining workers.
    let without_partial_rtt;
    let input = if super::rtt_covers_nodes(request.input, &nodes) {
        request.input
    } else {
        without_partial_rtt = TopologyPlanningInput {
            pairwise_rtt: None,
            ..request.input.clone()
        };
        &without_partial_rtt
    };
    let request = PlacementInput { input, ..request };
    if input
        .pairwise_rtt
        .as_ref()
        .is_none_or(super::PairwiseRtt::is_empty)
    {
        super::normalize_probes(&mut nodes, first);
    }
    if matches!(search, Search::Measured) {
        return plan_measured(request, &nodes, first, contexts, admits);
    }
    let packed = match super::capacity_plan(request, &nodes, first, contexts, admits) {
        Ok(plan) => Some(plan),
        Err(TopologyPlanError::NoValidTopology { .. }) => None,
        Err(error) => return Err(error),
    };
    recover_capacity(request, &nodes, first, contexts, packed, admits)
}

fn plan_measured(
    request: PlacementInput<'_>,
    nodes: &[UsableNode],
    first: Option<&str>,
    contexts: &[u32],
    admits: super::StageAdmissionWithShape<'_>,
) -> Result<TopologyPlan, TopologyPlanError> {
    let input = request.input;
    let unavailable = no_fit(input, contexts);
    let mut orders = candidate_orders(input, nodes, first, Search::Measured);
    let mut workload = select_workload(request, contexts, &orders, None, admits)?;
    // A shortlist can fit a smaller window while missing the only ring
    // that fits the original one. Keep the capacity policy's order in play
    // whenever sizing is negotiable or the shortlist found no fit.
    if nodes.len() > EXACT_NODES
        && !orders.is_empty()
        && (workload.is_none() || contexts.len() > 1 || input.parallel_lanes_override.is_none())
        && let Ok(plan) = super::capacity_plan(request, nodes, first, contexts, admits)
    {
        let order: Vec<_> = plan
            .stages
            .iter()
            .map(|stage| {
                nodes
                    .iter()
                    .find(|node| node.node_id == stage.node_id)
                    .expect("capacity placement only uses candidate nodes")
            })
            .collect();
        if !orders.iter().any(|candidate| candidate.nodes == order) {
            orders.push(Order::new(input, order));
            orders.sort_by_key(|order| (order.network_ms, order.imputed_probes, order.nodes.len()));
            workload = select_workload(request, contexts, &orders, None, admits)?;
        }
    }
    let (_, mut workload) = workload.ok_or(unavailable.clone())?;
    let weights = request.decode_weights();
    loop {
        let (_, mut best) = orders
            .iter()
            .filter(|order| order.capacity >= workload.costs(order.nodes.len()).total)
            .filter_map(|order| evaluate(input, order, &weights, &workload, admits))
            .min_by(|(left, _), (right, _)| left.cmp(right))
            .ok_or_else(|| unavailable.clone())?;
        request.restore_residency(&mut best.stages);
        let Some(larger) = grow_fixed_cut(request, nodes, contexts, &best, admits)? else {
            return Ok(best);
        };
        // Changing the lane count can change which cut runs fastest.
        // Only repeat for strictly more lanes, never shrinking context.
        if input.placement_objective == PlacementObjective::Throughput
            && larger.lanes > workload.lanes
        {
            workload = larger;
            continue;
        }
        best.context_length = larger.context;
        best.parallel_lanes = larger.lanes;
        return Ok(best);
    }
}

/// Greedy packing can leave a heavy layer on a small worker. Check alternative
/// orders and cuts over the largest budgets (plus any pinned head) through six
/// stages. Keep the packed plan unless the sizing policy strictly improves.
fn recover_capacity(
    request: PlacementInput<'_>,
    nodes: &[UsableNode],
    first: Option<&str>,
    contexts: &[u32],
    packed: Option<TopologyPlan>,
    admits: super::StageAdmissionWithShape<'_>,
) -> Result<TopologyPlan, TopologyPlanError> {
    let input = request.input;
    let orders = candidate_orders(input, nodes, first, Search::Capacity);
    let unavailable = no_fit(input, contexts);
    let incumbent = packed.as_ref().map(|plan| {
        let missing = nodes
            .iter()
            .filter(|node| {
                node.probe_imputed
                    && plan
                        .stages
                        .iter()
                        .any(|stage| stage.node_id == node.node_id)
            })
            .count();
        (plan, missing)
    });
    let Some((index, workload)) = select_workload(request, contexts, &orders, incumbent, admits)?
    else {
        return packed.ok_or(unavailable);
    };
    let order = &orders[index];
    let weights = request.weights(order.nodes.len());
    let mut starts = vec![vec![0; weights.len() + 1]; order.nodes.len()];
    trace_feasible(order, &workload, admits, None, |stage, start, end| {
        starts[stage][end] = start;
    })
    .ok_or(unavailable)?;
    let mut end = weights.len();
    let mut stages = Vec::with_capacity(order.nodes.len());
    for (index, node) in order.nodes.iter().enumerate().rev() {
        let start = starts[index][end];
        stages.push(TopologyStagePlan {
            stage_id: format!("stage-{index}"),
            stage_index: index as u32,
            node_id: node.node_id.clone(),
            layer_start: start as u32,
            layer_end: end as u32,
            parameter_bytes: weights[start..end].iter().sum(),
        });
        end = start;
    }
    stages.reverse();
    Ok(TopologyPlan {
        stages,
        context_length: workload.context,
        parallel_lanes: workload.lanes,
        estimated_decode_network_ms_per_token: order.network_ms,
        decode_tpot_target_met: decode_tpot_target_met(
            order.network_ms,
            input.target_decode_tpot_ms,
        ),
        throughput: None,
    })
}

/// A cheaper network can set the common workload, yet a faster order can
/// win with room to spare. Reclaim context or lanes only if the *same* cuts
/// fit without reducing either dimension.
fn grow_fixed_cut(
    request: PlacementInput<'_>,
    nodes: &[UsableNode],
    contexts: &[u32],
    plan: &TopologyPlan,
    admits: super::StageAdmissionWithShape<'_>,
) -> Result<Option<Workload>, TopologyPlanError> {
    let input = request.input;
    for &context in contexts {
        if context < plan.context_length {
            break;
        }
        for lanes in parallel_lane_candidates(
            input.parallel_lanes_override,
            context,
            input.kv_bytes_per_token,
            input.reserved_sequence_ids,
        )? {
            if lanes < plan.parallel_lanes
                || (lanes == plan.parallel_lanes && context == plan.context_length)
            {
                break;
            }
            let Some(workload) = Workload::new(request, context, lanes) else {
                continue;
            };
            let required = &workload.costs(plan.stages.len()).required;
            if plan.stages.iter().all(|stage| {
                let range = stage.layer_start as usize..stage.layer_end as usize;
                if admits.is_some_and(|admit| {
                    !admit(
                        &stage.node_id,
                        range.start,
                        &required[range.clone()],
                        context,
                        lanes,
                    )
                }) {
                    return false;
                }
                let used: u128 = required[range].iter().map(|&bytes| u128::from(bytes)).sum();
                nodes
                    .iter()
                    .any(|n| n.node_id == stage.node_id && u128::from(n.usable_vram_bytes) >= used)
            }) {
                return Ok(Some(workload));
            }
        }
    }
    Ok(None)
}

#[derive(Eq, Ord, PartialEq, PartialOrd)]
enum DecodeCost {
    MeasuredNetwork { total_ns: u128, stages: usize },
    // Without a transfer estimate, compare compute times only between
    // orders with the same number of stages. Do not invent a hop cost.
    UnknownNetwork { stages: usize, compute_ns: u128 },
}

#[derive(Eq, Ord, PartialEq, PartialOrd)]
struct Score {
    missed_network_target: bool,
    cost: DecodeCost,
    secondary_ns: u128,
    imputed_probes: usize,
    headroom: Reverse<u64>,
}

fn evaluate(
    input: &TopologyPlanningInput,
    order: &Order<'_>,
    weights: &[u64],
    workload: &Workload,
    admits: super::StageAdmissionWithShape<'_>,
) -> Option<(Score, TopologyPlan)> {
    let for_workload = admits.map(|admit| {
        move |node: &str, start, costs: &[u64]| {
            admit(node, start, costs, workload.context, workload.lanes)
        }
    });
    let required = &workload.costs(order.nodes.len()).required;
    let stages = performance::place_order(
        &order.nodes,
        weights,
        required,
        input.placement_objective,
        workload.lanes,
        for_workload.as_ref().map(|check| check as _),
    )?;
    let mut serial = 0;
    let mut slowest = 0;
    let mut headroom = u64::MAX;
    for (stage, node) in stages.iter().zip(&order.nodes) {
        let time =
            performance::stage_nanos(stage.parameter_bytes.into(), node.decode_bytes_per_second?);
        serial += time;
        slowest = slowest.max(time);
        let range = stage.layer_start as usize..stage.layer_end as usize;
        let used: u64 = required[range].iter().sum();
        headroom = headroom.min(node.usable_vram_bytes.checked_sub(used)?);
    }
    // For identical devices serial time is independent of the partition.
    // Round it once across all layers, as in the equal-rate cut solver.
    let first_rate = order.nodes.first()?.decode_bytes_per_second?;
    if order
        .nodes
        .iter()
        .all(|n| n.decode_bytes_per_second == Some(first_rate))
    {
        serial = performance::stage_nanos(weights.iter().map(|&w| u128::from(w)).sum(), first_rate);
    }
    let (primary, secondary_ns) = match input.placement_objective {
        PlacementObjective::Latency => (serial, slowest),
        PlacementObjective::Throughput => (
            performance::cycle_nanos(serial, slowest, workload.lanes),
            serial,
        ),
    };
    // Charge the same conservative closed-ring budget for both objectives.
    // A TPOT target in this API constrains the network term alone.
    let target_met = decode_tpot_target_met(order.network_ms, input.target_decode_tpot_ms);
    let score = Score {
        missed_network_target: target_met == Some(false),
        cost: match order.network_ms {
            Some(ms) => DecodeCost::MeasuredNetwork {
                total_ns: primary + u128::from(ms) * 1_000_000,
                stages: stages.len(),
            },
            None => DecodeCost::UnknownNetwork {
                stages: stages.len(),
                compute_ns: primary,
            },
        },
        secondary_ns,
        imputed_probes: order.imputed_probes,
        headroom: Reverse(headroom),
    };
    Some((
        score,
        TopologyPlan {
            stages,
            context_length: workload.context,
            parallel_lanes: workload.lanes,
            estimated_decode_network_ms_per_token: order.network_ms,
            decode_tpot_target_met: target_met,
            throughput: None,
        },
    ))
}

/// Preserve the sizing preference of capacity planning. With latency data
/// the cheapest feasible network comes first, followed by context and lanes.
/// Without it, prefer context, then fewer nodes, then lanes. Return a fitting
/// order for capacity recovery. Speed-aware placement only keeps the shape.
fn select_workload(
    request: PlacementInput<'_>,
    contexts: &[u32],
    orders: &[Order<'_>],
    packed: Option<(&TopologyPlan, usize)>,
    admits: super::StageAdmissionWithShape<'_>,
) -> Result<Option<(usize, Workload)>, TopologyPlanError> {
    let input = request.input;
    let priority = |network: Option<u32>, context, stages, lanes, imputed| {
        let count = network.is_none().then_some(stages);
        (network, Reverse(context), count, Reverse(lanes), imputed)
    };
    let allows_single = orders.iter().any(|order| order.nodes.len() == 1);
    let common_head = orders
        .first()
        .and_then(|order| order.nodes.first())
        .copied()
        .filter(|head| {
            admits.is_some()
                && orders
                    .iter()
                    .all(|order| order.nodes[0].node_id == head.node_id)
        });
    let mut best = None;
    let mut best_key = packed.map(|(plan, imputed)| {
        priority(
            plan.estimated_decode_network_ms_per_token,
            plan.context_length,
            plan.stages.len(),
            plan.parallel_lanes,
            imputed,
        )
    });
    for &context in contexts {
        for lanes in parallel_lane_candidates(
            input.parallel_lanes_override,
            context,
            input.kv_bytes_per_token,
            input.reserved_sequence_ids,
        )? {
            let Some(workload) = Workload::new(request, context, lanes) else {
                continue;
            };
            let head = common_head.map(|node| feasible_head(node, &workload, admits));
            if !allows_single && head.as_ref().is_some_and(|row| !row.contains(&true)) {
                continue;
            }
            for (index, order) in orders.iter().enumerate() {
                let key = priority(
                    order.network_ms,
                    context,
                    order.nodes.len(),
                    lanes,
                    order.imputed_probes,
                );
                if best_key.is_some_and(|current| current <= key) {
                    break;
                }
                if order.capacity >= workload.costs(order.nodes.len()).total
                    && trace_feasible(order, &workload, admits, head.as_deref(), |_, _, _| {})
                        .is_some()
                {
                    best_key = Some(key);
                    best = Some((index, workload));
                    break;
                }
            }
        }
    }
    Ok(best)
}

/// All orders with the same coordinator share these boundaries for this
/// context and lane count. A device-specific predicate need not be monotone.
fn feasible_head(
    node: &UsableNode,
    workload: &Workload,
    admits: super::StageAdmissionWithShape<'_>,
) -> Vec<bool> {
    let required = &workload.split.required;
    let mut row = vec![false; required.len() + 1];
    let mut remaining = node.usable_vram_bytes;
    for (i, &bytes) in required.iter().enumerate() {
        // A split must leave at least one layer for the next node.
        if i + 1 == required.len() {
            break;
        }
        let Some(left) = remaining.checked_sub(bytes) else {
            break;
        };
        remaining = left;
        row[i + 1] = admits.is_none_or(|admit| {
            admit(
                &node.node_id,
                0,
                &required[..=i],
                workload.context,
                workload.lanes,
            )
        });
    }
    row
}

/// For aggregate budgets the pass is linear per stage. Of all reachable starts before an end,
/// only the latest needs checking: it has the smallest nonnegative byte sum.
/// Record the predecessor of each reachable boundary only when a caller
/// needs to reconstruct a cut. Sizing needs just one row of reachability.
#[must_use]
fn trace_feasible(
    order: &Order<'_>,
    workload: &Workload,
    admits: super::StageAdmissionWithShape<'_>,
    head: Option<&[bool]>,
    mut record: impl FnMut(usize, usize, usize),
) -> Option<()> {
    let required = &workload.costs(order.nodes.len()).required;
    // A single stage owns both endpoints and needs its own admission check.
    let head = head.filter(|_| order.nodes.len() > 1);
    let mut reachable = head.map_or_else(
        || {
            let mut row = vec![false; required.len() + 1];
            row[0] = true;
            row
        },
        <[bool]>::to_vec,
    );
    for (stage, node) in order
        .nodes
        .iter()
        .enumerate()
        .skip(usize::from(head.is_some()))
    {
        if !reachable.contains(&true) {
            return None;
        }
        // Extending a slice can move a heavy block to another device.
        // The shortest suffix is not necessarily the only one worth trying.
        if let Some(admit) = admits {
            for end in (1..=required.len()).rev() {
                // Only the final stage can own the last layer, and it must.
                if (stage + 1 == order.nodes.len()) != (end == required.len()) {
                    reachable[end] = false;
                    continue;
                }
                let mut used = 0u128;
                reachable[end] = (0..end)
                    .rev()
                    .take_while(|&start| {
                        used += u128::from(required[start]);
                        used <= u128::from(node.usable_vram_bytes)
                    })
                    .any(|start| {
                        if !reachable[start]
                            || !admit(
                                &node.node_id,
                                start,
                                &required[start..end],
                                workload.context,
                                workload.lanes,
                            )
                        {
                            return false;
                        }
                        record(stage, start, end);
                        true
                    });
            }
            reachable[0] = false;
            continue;
        }
        let mut suffix = None;
        let mut can_start = std::mem::take(&mut reachable[0]);
        for (index, &bytes) in required.iter().enumerate() {
            if can_start {
                suffix = Some((index, 0u128));
            }
            let end = index + 1;
            can_start = std::mem::take(&mut reachable[end]);
            if let Some((start, used)) = &mut suffix {
                *used += u128::from(bytes);
                if *used <= u128::from(node.usable_vram_bytes) {
                    reachable[end] = true;
                    record(stage, *start, end);
                }
            }
        }
    }
    reachable[required.len()].then_some(())
}

fn candidate_orders<'a>(
    input: &TopologyPlanningInput,
    nodes: &'a [UsableNode],
    first: Option<&str>,
    search: Search,
) -> Vec<Order<'a>> {
    let mut indexes: Vec<_> = (0..nodes.len()).collect();
    let mut prefix = Vec::new();
    if let Some(id) = first {
        let Some(index) = nodes.iter().position(|node| node.node_id == id) else {
            return Vec::new();
        };
        prefix.push(indexes.remove(index));
    }
    let min = input.minimum_nodes.max(1);
    let max = (input.layer_count as usize).min(nodes.len());
    if min > max {
        return Vec::new();
    }
    let mut candidates = BTreeSet::new();
    // For any feasible k-worker order, substituting the k largest budgets
    // by capacity rank preserves its cuts. Keep *every* permutation of
    // those budgets, even in a much larger pool. A heavy output layer may
    // require the largest worker last, or a large interior layer midway.
    let exact = indexes.len().min(EXACT_NODES - prefix.len());
    enumerate(
        &mut prefix,
        &mut indexes[..exact],
        min,
        max,
        &mut candidates,
    );
    if indexes.len() > exact {
        // Every single-worker alternative is cheap to score (linear in
        // layers), including a fast peer outside the largest budgets.
        if min <= prefix.len() + 1 && prefix.len() < max {
            for &worker in &indexes {
                let mut order = prefix.clone();
                order.push(worker);
                candidates.insert(order);
            }
        }
        shortlist(input, nodes, &prefix, indexes, search, &mut candidates);
    }
    let mut orders = Vec::with_capacity(candidates.len());
    for indexes in candidates {
        let order: Vec<_> = indexes.iter().map(|&i| &nodes[i]).collect();
        orders.push(Order::new(input, order));
    }
    // Stable sort retains the canonical capacity/id order on exact ties.
    orders.sort_by_key(|order| (order.network_ms, order.imputed_probes, order.nodes.len()));
    orders
}

impl<'a> Order<'a> {
    #[must_use]
    fn new(input: &TopologyPlanningInput, order: Vec<&'a UsableNode>) -> Self {
        let network_ms =
            if let Some(rtt) = input.pairwise_rtt.as_ref().filter(|rtt| !rtt.is_empty()) {
                let ids: Vec<_> = order.iter().map(|node| node.node_id.as_str()).collect();
                rtt.ring_rtt_ms(&ids)
            } else {
                super::estimate_decode_network_ms_per_token(order.iter().copied())
            };
        Self {
            network_ms,
            imputed_probes: order.iter().filter(|node| node.probe_imputed).count(),
            capacity: order
                .iter()
                .map(|node| u128::from(node.usable_vram_bytes))
                .sum(),
            nodes: order,
        }
    }
}

fn enumerate(
    prefix: &mut Vec<usize>,
    rest: &mut [usize],
    min: usize,
    max: usize,
    out: &mut BTreeSet<Vec<usize>>,
) {
    if prefix.len() >= min {
        out.insert(prefix.clone());
    }
    if prefix.len() == max {
        return;
    }
    for index in 0..rest.len() {
        rest.swap(index, 0);
        prefix.push(rest[0]);
        enumerate(prefix, &mut rest[1..], min, max, out);
        prefix.pop();
        rest.swap(index, 0);
    }
}

/// Large pools use capacity, speed and proximity prefixes. Consider both
/// packing order and the network's cheapest ring for each such subset.
fn shortlist(
    input: &TopologyPlanningInput,
    nodes: &[UsableNode],
    prefix: &[usize],
    mut workers: Vec<usize>,
    search: Search,
    out: &mut BTreeSet<Vec<usize>>,
) {
    let min = input.minimum_nodes.max(1);
    let max = (input.layer_count as usize).min(nodes.len());
    let mut prefixes = BTreeSet::new();
    let mut add = |workers: &[usize]| {
        for count in min..=max {
            let order: Vec<_> = prefix.iter().chain(workers).take(count).copied().collect();
            if !prefixes.insert(order.clone()) {
                continue;
            }
            if let Some(rtt) = &input.pairwise_rtt {
                let ids: Vec<_> = order.iter().map(|&i| nodes[i].node_id.as_str()).collect();
                if let Some(rings) = ring_orders_by_cost(rtt, &ids, ids.first().copied())
                    && let Some(ring) = rings.first()
                {
                    let ring: Vec<_> = ring
                        .iter()
                        .map(|id| {
                            order
                                .iter()
                                .copied()
                                .find(|&i| nodes[i].node_id == *id)
                                .expect("a ring only contains members of the requested order")
                        })
                        .collect();
                    out.insert(ring);
                }
            }
            out.insert(order.clone());
            let mut reversed = order;
            reversed[prefix.len()..].reverse();
            out.insert(reversed);
        }
    };
    add(&workers);
    // When every stage must own exactly one layer, match the largest
    // budgets to the heaviest layers, without consulting partial speeds.
    if max == input.layer_count as usize {
        let context = input
            .context_length_override
            .unwrap_or(input.native_context_length);
        let lanes = input.parallel_lanes_override.unwrap_or(1);
        let bytes = input_layer_required_bytes(input, context, lanes)
            .unwrap_or_else(|| layer_weight_bytes(input));
        let mut layers: Vec<_> = (prefix.len()..max).collect();
        layers.sort_by_key(|&i| Reverse(bytes[i]));
        let mut by_weight = vec![0; layers.len()];
        for (layer, worker) in layers.into_iter().zip(workers.iter().copied()) {
            by_weight[layer - prefix.len()] = worker;
        }
        add(&by_weight);
    }
    if matches!(search, Search::Measured) {
        let mut fastest = workers.clone();
        fastest.sort_by_key(|&i| Reverse(nodes[i].decode_bytes_per_second));
        add(&fastest);
    }
    workers.sort_by_key(|&i| {
        prefix
            .first()
            .and_then(|&head| {
                input
                    .pairwise_rtt
                    .as_ref()?
                    .get(&nodes[head].node_id, &nodes[i].node_id)
            })
            .or(nodes[i].stage_transfer_latency_ms)
            .unwrap_or(u32::MAX)
    });
    add(&workers);
}
