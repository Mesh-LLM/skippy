//! Throughput-balanced layer placement.
//!
//! Memory-only placement fills the largest node first, which on a
//! heterogeneous split leaves the pipeline paced by whichever stage is slowest
//! while the faster stages idle. At saturation the slowest stage sets the
//! cycle time. With fewer independent requests than stages, the total work
//! per token divided by the available lanes also bounds the cycle time.
//!
//! Decode is weight-bandwidth bound: a stage's per-token time is approximately
//! the weight bytes it holds divided by the rate its node streams weights. That
//! rate — `decode_bytes_per_second` on [`TopologyNode`](super::TopologyNode) —
//! is either estimated before load or measured from a running stage (weight
//! bytes resident on the stage divided by its observed per-token compute
//! time), so the same solver serves initial placement and runtime rebalancing.
//!
//! # Two objectives, because throughput and latency do not want the same cut
//!
//! A single in-flight request is not paced by the bottleneck. Its stages run
//! serialised per token, so its decode time is the *sum* over stages of
//! `bytes_i / rate_i` — the ring's network cost is the same for
//! every cut over a fixed node set and therefore does not affect the choice.
//! Minimising a sum, not a maximum, means packing the fastest node to its
//! memory limit and spilling only what will not fit. That is a different cut:
//! on the two-mini pair in Mesh-LLM/mesh-llm#1935 the min-max objective chose
//! 12/24, while min-sum pushes layers onto the faster node.
//!
//! This is also why memory-first placement is not already the latency answer.
//! It fills nodes in *node order*, which is the order the mesh happened to
//! supply; min-sum fills in *speed order*.

use super::{TopologyStagePlan, UsableNode, sum_u64};

const NANOS_PER_SECOND: u128 = 1_000_000_000;

/// What a placement is being optimised for.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PlacementObjective {
    /// Minimise the pipeline cycle given its bottleneck and available lanes.
    #[default]
    Throughput,
    /// Minimise total serial decode time for one in-flight request.
    Latency,
}

/// Running cost of a partial placement, ordered lexicographically.
///
/// A pair rather than one number because `Latency` needs a tie-break with
/// meaning. Its objective — total serial decode time — is *placement-invariant*
/// when every node streams weights at the same rate: `Σ bytes_i / rate` is just
/// `total_bytes / rate`, so every cut ties. Left to the raw tie-break that
/// would pick 9/1 on an equal pair, which is latency-neutral but wastes the
/// second node's headroom and collapses the moment concurrency arrives.
///
/// So among equally fast cuts, prefer the one that is also better balanced.
type Cost = (u128, u128);

const UNREACHABLE: Cost = (u128::MAX, u128::MAX);

impl PlacementObjective {
    /// Fold a stage's cost into the running cost of the stages before it.
    fn accumulate(self, before: Cost, stage: u128) -> Cost {
        // Saturating throughout because `UNREACHABLE` is `u128::MAX`; a sum
        // that overflowed would otherwise wrap into a cheap-looking cut.
        match self {
            // First minimise the bottleneck. A later stage can erase the
            // advantage of a lower prefix maximum, so comparing serial time
            // here would discard potentially better prefixes.
            Self::Throughput => (before.0.max(stage), 0),
            // Primary: total serial time. Secondary: the bottleneck, so the
            // flattest of the latency-optimal cuts wins.
            Self::Latency => (before.0.saturating_add(stage), before.1.max(stage)),
        }
    }
}

/// Per-stage decode estimate for a placement.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StageDecodeEstimate {
    pub stage_index: u32,
    pub node_id: String,
    pub layer_start: u32,
    pub layer_end: u32,
    /// Estimated compute time for one decode step on this stage.
    pub decode_nanos: u64,
}

/// Throughput view of a placement: per-stage times and the stage that paces
/// the pipeline.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ThroughputEstimate {
    pub stages: Vec<StageDecodeEstimate>,
    /// Largest per-stage time, the compute cycle at saturation.
    pub bottleneck_decode_nanos: u64,
}

impl ThroughputEstimate {
    /// Compute time per token at the requested concurrency, excluding links.
    /// Below saturation the serial work per lane can dominate the slowest stage.
    #[must_use]
    pub fn cycle_nanos(&self, lanes: std::num::NonZeroUsize) -> u128 {
        let serial = self.stages.iter().map(|s| u128::from(s.decode_nanos)).sum();
        cycle_nanos(serial, self.bottleneck_decode_nanos.into(), lanes.get())
    }

    /// Fraction of the pipeline cycle each stage spends idle waiting for the
    /// bottleneck, in basis points (0 = never idle, 10_000 = always idle).
    pub fn idle_basis_points(&self) -> Vec<u32> {
        self.idle_basis_points_for_lanes(std::num::NonZeroUsize::MAX)
    }

    /// Share of the compute cycle spent idle, including finite lane count.
    #[must_use]
    pub fn idle_basis_points_for_lanes(&self, lanes: std::num::NonZeroUsize) -> Vec<u32> {
        let bottleneck = self.cycle_nanos(lanes).max(1);
        self.stages
            .iter()
            .map(|stage| {
                let busy = u128::from(stage.decode_nanos).min(bottleneck);
                (((bottleneck - busy) * 10_000) / bottleneck) as u32
            })
            .collect()
    }
}

/// Estimate per-stage decode time for `stages` using each node's speed.
///
/// Returns `None` when any stage's node has no speed estimate, because a
/// partial estimate cannot identify the bottleneck.
pub(super) fn estimate_throughput(
    stages: &[TopologyStagePlan],
    nodes: &[UsableNode],
    layer_weights: &[u64],
) -> Option<ThroughputEstimate> {
    let mut estimates = Vec::with_capacity(stages.len());
    for stage in stages {
        let speed = node_speed(nodes, &stage.node_id)?;
        let bytes =
            sum_u64(layer_weights.get(stage.layer_start as usize..stage.layer_end as usize)?);
        estimates.push(StageDecodeEstimate {
            stage_index: stage.stage_index,
            node_id: stage.node_id.clone(),
            layer_start: stage.layer_start,
            layer_end: stage.layer_end,
            decode_nanos: decode_nanos(bytes, speed),
        });
    }
    let bottleneck_decode_nanos = estimates
        .iter()
        .map(|stage| stage.decode_nanos)
        .max()
        .unwrap_or_default();
    Some(ThroughputEstimate {
        stages: estimates,
        bottleneck_decode_nanos,
    })
}

/// Re-cut the layer boundaries of `stages` for `objective`, keeping the node
/// order (and so stage 0) and each node's memory limit.
///
/// `Throughput` minimises the estimated cycle time; `Latency`
/// minimises the total serial decode time of one request. Returns `None` when a
/// node lacks a speed estimate or no feasible cut exists; callers keep the
/// memory-only placement in that case. The result is exact for either
/// objective. Each partition pass is `O(stages · layers²)`.
pub(super) fn balance_stages(
    stages: &[TopologyStagePlan],
    nodes: &[UsableNode],
    layer_weights: &[u64],
    layer_required_bytes: &[u64],
    objective: PlacementObjective,
    lanes: usize,
    admits: super::StageAdmission<'_>,
) -> Option<Vec<TopologyStagePlan>> {
    let order = stages
        .iter()
        .map(|stage| nodes.iter().find(|node| node.node_id == stage.node_id))
        .collect::<Option<Vec<_>>>()?;
    let mut balanced = place_order(
        &order,
        layer_weights,
        layer_required_bytes,
        objective,
        lanes,
        admits,
    )?;
    for (new, current) in balanced.iter_mut().zip(stages) {
        new.stage_id.clone_from(&current.stage_id);
        new.stage_index = current.stage_index;
    }
    Some(balanced)
}

/// Solve a candidate order directly. Greedily filling an earlier stage can
/// strand a large layer on a small worker even when a legal partition exists.
pub(super) fn place_order(
    order: &[&UsableNode],
    layer_weights: &[u64],
    layer_required_bytes: &[u64],
    objective: PlacementObjective,
    lanes: usize,
    admits: super::StageAdmission<'_>,
) -> Option<Vec<TopologyStagePlan>> {
    let layer_count = layer_weights.len();
    let stage_count = order.len();
    if stage_count == 0 || stage_count > layer_count || layer_required_bytes.len() != layer_count {
        return None;
    }
    let mut speeds = Vec::with_capacity(stage_count);
    let mut capacities = Vec::with_capacity(stage_count);
    for node in order {
        speeds.push(node.decode_bytes_per_second.filter(|speed| *speed > 0)?);
        capacities.push(node.usable_vram_bytes);
    }
    // Equal rates make the serial cost constant. Rounding each stage up
    // separately can otherwise prefer an 11/1 cut over 6/6 by one ns.
    let uniform = speeds.iter().all(|&speed| speed == speeds[0]);
    let objective = if uniform {
        PlacementObjective::Throughput
    } else {
        objective
    };

    let weight_prefix = prefix_sums(layer_weights);
    let required_prefix = prefix_sums(layer_required_bytes);
    let solve = |objective, limit| {
        partition(
            &weight_prefix,
            &required_prefix,
            &speeds,
            &capacities,
            objective,
            limit,
            |stage, start, end| {
                admits.is_none_or(|admit| {
                    admit(
                        &order[stage].node_id,
                        start,
                        &layer_required_bytes[start..end],
                    )
                })
            },
        )
    };
    let ends = if uniform || objective == PlacementObjective::Latency {
        solve(objective, None)?.1
    } else {
        throughput_cut(lanes, stage_count, solve)?
    };
    let mut start = 0usize;
    let balanced = order
        .iter()
        .zip(ends)
        .enumerate()
        .map(|(index, (node, end))| {
            let plan = TopologyStagePlan {
                stage_id: format!("stage-{index}"),
                stage_index: index as u32,
                node_id: node.node_id.clone(),
                layer_start: start as u32,
                layer_end: end as u32,
                parameter_bytes: (weight_prefix[end] - weight_prefix[start]) as u64,
            };
            start = end;
            plan
        })
        .collect();
    Some(balanced)
}

pub(super) fn cycle_nanos(serial: u128, bottleneck: u128, lanes: usize) -> u128 {
    bottleneck.max(serial.div_ceil(lanes as u128))
}

/// A cycle of T ns is possible exactly when every stage takes at most T
/// and the least serial work under that cap fits in lanes * T. The predicate
/// is monotone. Only search between the saturated and serial optima when
/// neither alone reaches the bound. Retain the fastest serial cut on ties.
fn throughput_cut(
    lanes: usize,
    stages: usize,
    solve: impl Fn(PlacementObjective, Option<u128>) -> Option<(Cost, Vec<usize>)>,
) -> Option<Vec<usize>> {
    use PlacementObjective::{Latency, Throughput};
    if lanes == 1 {
        return Some(solve(Latency, None)?.1);
    }
    let peak = solve(Throughput, None)?.0.0;
    let ((work, _), balanced) = solve(Latency, Some(peak))?;
    if lanes >= stages || cycle_nanos(work, peak, lanes) == peak {
        return Some(balanced);
    }
    let ((serial, slowest), fastest) = solve(Latency, None)?;
    let mut low = cycle_nanos(serial, peak, lanes);
    if slowest <= low {
        return Some(fastest);
    }
    let mut high = slowest.min(cycle_nanos(work, peak, lanes));
    while low < high {
        let mid = low + (high - low) / 2;
        let ((total, _), _) = solve(Latency, Some(mid))?;
        if total.div_ceil(lanes as u128) <= mid {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    Some(solve(Latency, Some(low))?.1)
}

/// Each row holds the minimum cost of placing a prefix ending at a given
/// layer boundary. Only the previous row and the chosen starts are needed
/// for the next row and reconstruction respectively.
#[must_use]
fn partition(
    weights: &[u128],
    required: &[u128],
    speeds: &[u64],
    capacities: &[u64],
    objective: PlacementObjective,
    limit: Option<u128>,
    admits: impl Fn(usize, usize, usize) -> bool,
) -> Option<(Cost, Vec<usize>)> {
    let layers = weights.len() - 1;
    let mut previous = vec![UNREACHABLE; layers + 1];
    previous[0] = (0, 0);
    let mut cuts = vec![vec![0; layers + 1]; speeds.len()];
    for (stage, starts) in cuts.iter_mut().enumerate() {
        let mut current = vec![UNREACHABLE; layers + 1];
        let remaining = speeds.len() - stage - 1;
        let first_end = if remaining == 0 { layers } else { stage + 1 };
        for end in first_end..=layers - remaining {
            let last_start = if stage == 0 { 0 } else { end - 1 };
            // A longer suffix cannot reduce memory or compute cost. On
            // exact ties retain the later start for deterministic cuts.
            for start in (stage..=last_start).rev() {
                if required[end] - required[start] > u128::from(capacities[stage]) {
                    break;
                }
                if previous[start] == UNREACHABLE || !admits(stage, start, end) {
                    continue;
                }
                let time = stage_nanos(weights[end] - weights[start], speeds[stage]);
                if limit.is_some_and(|max| time > max) {
                    break;
                }
                let cost = objective.accumulate(previous[start], time);
                if cost < current[end] {
                    current[end] = cost;
                    starts[end] = start;
                }
            }
        }
        previous = current;
    }
    if previous[layers] == UNREACHABLE {
        return None;
    }
    let mut end = layers;
    let mut ends = vec![0; speeds.len()];
    for (slot, starts) in ends.iter_mut().zip(cuts).rev() {
        *slot = end;
        end = starts[end];
    }
    Some((previous[layers], ends))
}

fn node_speed(nodes: &[UsableNode], node_id: &str) -> Option<u64> {
    nodes
        .iter()
        .find(|node| node.node_id == node_id)?
        .decode_bytes_per_second
        .filter(|speed| *speed > 0)
}

fn decode_nanos(bytes: u64, bytes_per_second: u64) -> u64 {
    stage_nanos(u128::from(bytes), bytes_per_second).min(u128::from(u64::MAX)) as u64
}

pub(super) fn stage_nanos(bytes: u128, bytes_per_second: u64) -> u128 {
    (bytes * NANOS_PER_SECOND).div_ceil(u128::from(bytes_per_second))
}

fn prefix_sums(values: &[u64]) -> Vec<u128> {
    let mut sums = Vec::with_capacity(values.len() + 1);
    sums.push(0u128);
    for value in values {
        let last = *sums.last().unwrap_or(&0);
        sums.push(last + u128::from(*value));
    }
    sums
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1_000_000_000;

    fn node(id: &str, usable: u64, speed: Option<u64>) -> UsableNode {
        UsableNode {
            node_id: id.to_string(),
            usable_vram_bytes: usable,
            stage_transfer_latency_ms: None,
            probe_imputed: false,
            decode_bytes_per_second: speed,
        }
    }

    fn stage(index: u32, node_id: &str, start: u32, end: u32) -> TopologyStagePlan {
        TopologyStagePlan {
            stage_id: format!("stage-{index}"),
            stage_index: index,
            node_id: node_id.to_string(),
            layer_start: start,
            layer_end: end,
            parameter_bytes: 0,
        }
    }

    #[test]
    fn idle_time_includes_the_wait_for_the_next_lane() {
        let nodes = [
            node("a", 100, Some(1000)),
            node("b", 100, Some(1000)),
            node("c", 100, Some(1000)),
        ];
        let stages = [
            stage(0, "a", 0, 1),
            stage(1, "b", 1, 2),
            stage(2, "c", 2, 3),
        ];
        let estimate = estimate_throughput(&stages, &nodes, &[1, 1, 1]).unwrap();
        assert_eq!(estimate.idle_basis_points(), [0; 3]);
        assert_eq!(
            estimate.idle_basis_points_for_lanes(std::num::NonZeroUsize::new(2).unwrap()),
            [3333; 3],
        );
    }

    #[test]
    fn rebalance_keeps_searching_when_the_fastest_cut_exceeds_a_device_limit() {
        let weights = [100; 6];
        let nodes = [node("fast", 1000, Some(800)), node("slow", 1000, Some(100))];
        let stages = [stage(0, "fast", 0, 1), stage(1, "slow", 1, 6)];
        let balanced = balance_stages(
            &stages,
            &nodes,
            &weights,
            &weights,
            PlacementObjective::Throughput,
            2,
            Some(&|id, start, costs| id == "fast" || (start == 2 && costs.len() == 4)),
        )
        .unwrap();
        assert_eq!(balanced[0].layer_end, 2);
        assert_eq!(balanced[1].layer_start, 2);
    }

    #[test]
    fn slow_first_stage_takes_fewer_layers() {
        // 36 equal layers; M1-class ~68 GB/s vs M4-class ~120 GB/s.
        let weights = vec![130_000_000u64; 36];
        let required = weights.clone();
        let nodes = [
            node("m1", 12 * GB, Some(68 * GB)),
            node("m4", 12 * GB, Some(120 * GB)),
        ];
        let stages = [stage(0, "m1", 0, 18), stage(1, "m4", 18, 36)];

        let balanced = balance_stages(
            &stages,
            &nodes,
            &weights,
            &required,
            PlacementObjective::Throughput,
            stages.len(),
            None,
        )
        .unwrap();

        assert_eq!((balanced[0].layer_start, balanced[0].layer_end), (0, 13));
        assert_eq!((balanced[1].layer_start, balanced[1].layer_end), (13, 36));
        assert_eq!(balanced[0].node_id, "m1", "stage order is preserved");
        let before = estimate_throughput(&stages, &nodes, &weights).unwrap();
        let after = estimate_throughput(&balanced, &nodes, &weights).unwrap();
        assert!(after.bottleneck_decode_nanos < before.bottleneck_decode_nanos);
        assert_eq!(
            after.cycle_nanos(std::num::NonZeroUsize::MIN),
            u128::from(after.stages[0].decode_nanos) + u128::from(after.stages[1].decode_nanos)
        );
        assert_eq!(
            after.cycle_nanos(std::num::NonZeroUsize::new(2).unwrap()),
            u128::from(after.bottleneck_decode_nanos)
        );
    }

    #[test]
    fn equal_nodes_split_evenly() {
        let weights = vec![100u64; 10];
        let nodes = [
            node("a", 10_000, Some(1_000)),
            node("b", 10_000, Some(1_000)),
        ];
        let stages = [stage(0, "a", 0, 9), stage(1, "b", 9, 10)];

        let balanced = balance_stages(
            &stages,
            &nodes,
            &weights,
            &weights,
            PlacementObjective::Throughput,
            stages.len(),
            None,
        )
        .unwrap();

        assert_eq!(balanced[0].layer_end, 5);
    }

    /// The finding behind two objectives: on Mesh-LLM/mesh-llm#1935's own
    /// pair they disagree.
    ///
    /// Min-max levels the stages so the saturated pipeline cycles faster.
    /// Min-sum pushes layers onto the faster node, because a single request
    /// pays the sum of its stages rather than their maximum.
    #[test]
    fn the_two_objectives_choose_different_cuts_on_an_unequal_pair() {
        let weights = vec![130_000_000u64; 36];
        let required = weights.clone();
        let nodes = [
            node("m1", 12 * GB, Some(68 * GB)),
            node("m4", 12 * GB, Some(120 * GB)),
        ];
        let stages = [stage(0, "m1", 0, 18), stage(1, "m4", 18, 36)];

        let throughput = balance_stages(
            &stages,
            &nodes,
            &weights,
            &required,
            PlacementObjective::Throughput,
            stages.len(),
            None,
        )
        .unwrap();
        let latency = balance_stages(
            &stages,
            &nodes,
            &weights,
            &required,
            PlacementObjective::Latency,
            stages.len(),
            None,
        )
        .unwrap();

        assert_ne!(
            throughput[0].layer_end, latency[0].layer_end,
            "if these agreed there would be no reason for two objectives"
        );
        // The slow node keeps fewer layers under min-sum.
        assert!(
            latency[0].layer_end < throughput[0].layer_end,
            "min-sum should move layers to the faster node: {} vs {}",
            latency[0].layer_end,
            throughput[0].layer_end
        );
    }

    /// Min-sum is exactly "pack the fastest node, spill the rest", which is why
    /// it is the right objective for one in-flight request.
    #[test]
    fn min_sum_packs_the_faster_node_to_its_memory_limit() {
        let weights = vec![100u64; 10];
        // The fast node fits 6 layers; the slow one has room to spare.
        let nodes = [
            node("slow", 10_000, Some(250)),
            node("fast", 600, Some(1_000)),
        ];
        let stages = [stage(0, "slow", 0, 5), stage(1, "fast", 5, 10)];

        let latency = balance_stages(
            &stages,
            &nodes,
            &weights,
            &weights,
            PlacementObjective::Latency,
            stages.len(),
            None,
        )
        .unwrap();

        assert_eq!(
            (latency[1].layer_start, latency[1].layer_end),
            (4, 10),
            "the fast node should hold every layer its memory allows"
        );
    }

    /// Min-sum is placement-invariant on equal nodes, so every cut ties on the
    /// primary objective. This pins the secondary: the flattest of the tied
    /// cuts wins, rather than whatever the raw tie-break happened to reach
    /// (which was 9/1 — latency-neutral, but it wastes the second node's
    /// headroom and collapses as soon as concurrency arrives).
    #[test]
    fn equal_nodes_agree_under_both_objectives() {
        let weights = vec![100u64; 10];
        let nodes = [
            node("a", 10_000, Some(1_000)),
            node("b", 10_000, Some(1_000)),
        ];
        let stages = [stage(0, "a", 0, 9), stage(1, "b", 9, 10)];

        for objective in [PlacementObjective::Throughput, PlacementObjective::Latency] {
            let balanced = balance_stages(
                &stages,
                &nodes,
                &weights,
                &weights,
                objective,
                stages.len(),
                None,
            )
            .unwrap();
            assert_eq!(balanced[0].layer_end, 5, "{objective:?}");
        }
    }

    /// Min-sum still has to respect memory, and still has to give every stage
    /// at least one layer — an infeasible plan is `None` under either.
    #[test]
    fn min_sum_refuses_an_infeasible_plan_like_min_max() {
        let weights = vec![1_000u64; 4];
        // Neither node can hold even two layers' required bytes.
        let nodes = [node("a", 1_000, Some(500)), node("b", 1_000, Some(500))];
        let stages = [stage(0, "a", 0, 2), stage(1, "b", 2, 4)];

        assert!(
            balance_stages(
                &stages,
                &nodes,
                &weights,
                &weights,
                PlacementObjective::Latency,
                stages.len(),
                None,
            )
            .is_none()
        );
        assert!(
            balance_stages(
                &stages,
                &nodes,
                &weights,
                &weights,
                PlacementObjective::Throughput,
                stages.len(),
                None,
            )
            .is_none()
        );
    }

    #[test]
    fn memory_cap_binds_before_speed() {
        // The fast node would take 8 of 10 layers but only fits 6.
        let weights = vec![100u64; 10];
        let nodes = [
            node("slow", 10_000, Some(250)),
            node("fast", 600, Some(1_000)),
        ];
        let stages = [stage(0, "slow", 0, 5), stage(1, "fast", 5, 10)];

        let balanced = balance_stages(
            &stages,
            &nodes,
            &weights,
            &weights,
            PlacementObjective::Throughput,
            stages.len(),
            None,
        )
        .unwrap();

        assert_eq!((balanced[1].layer_start, balanced[1].layer_end), (4, 10));
    }

    #[test]
    fn heavy_layers_count_by_bytes_not_by_index() {
        // The last layer carries the output head; bytes, not layer count, set cost.
        let mut weights = vec![100u64; 8];
        weights[7] = 800;
        let nodes = [
            node("a", 10_000, Some(1_000)),
            node("b", 10_000, Some(1_000)),
        ];
        let stages = [stage(0, "a", 0, 4), stage(1, "b", 4, 8)];

        let balanced = balance_stages(
            &stages,
            &nodes,
            &weights,
            &weights,
            PlacementObjective::Throughput,
            stages.len(),
            None,
        )
        .unwrap();

        assert_eq!(
            balanced[0].layer_end, 7,
            "stage 1 keeps only the heavy output layer"
        );
    }

    #[test]
    fn missing_speed_leaves_placement_alone() {
        let weights = vec![100u64; 4];
        let nodes = [node("a", 10_000, Some(1_000)), node("b", 10_000, None)];
        let stages = [stage(0, "a", 0, 2), stage(1, "b", 2, 4)];

        assert!(
            balance_stages(
                &stages,
                &nodes,
                &weights,
                &weights,
                PlacementObjective::Throughput,
                stages.len(),
                None,
            )
            .is_none()
        );
        assert!(estimate_throughput(&stages, &nodes, &weights).is_none());
    }

    #[test]
    fn infeasible_memory_returns_none() {
        let weights = vec![100u64; 4];
        let nodes = [node("a", 150, Some(1_000)), node("b", 150, Some(1_000))];
        let stages = [stage(0, "a", 0, 2), stage(1, "b", 2, 4)];

        assert!(
            balance_stages(
                &stages,
                &nodes,
                &weights,
                &weights,
                PlacementObjective::Throughput,
                stages.len(),
                None,
            )
            .is_none()
        );
    }

    #[test]
    fn three_stages_every_stage_keeps_a_layer() {
        let weights = vec![100u64; 5];
        let nodes = [
            node("a", 10_000, Some(10_000)),
            node("b", 10_000, Some(1)),
            node("c", 10_000, Some(10_000)),
        ];
        let stages = [
            stage(0, "a", 0, 2),
            stage(1, "b", 2, 4),
            stage(2, "c", 4, 5),
        ];

        let balanced = balance_stages(
            &stages,
            &nodes,
            &weights,
            &weights,
            PlacementObjective::Throughput,
            stages.len(),
            None,
        )
        .unwrap();

        assert_eq!(balanced[1].layer_end - balanced[1].layer_start, 1);
        assert!(
            balanced
                .iter()
                .all(|stage| stage.layer_end > stage.layer_start)
        );
    }

    #[test]
    fn idle_share_reports_the_waiting_stage() {
        let weights = vec![130_000_000u64; 36];
        let nodes = [
            node("m1", 12 * GB, Some(68 * GB)),
            node("m4", 12 * GB, Some(120 * GB)),
        ];
        let stages = [stage(0, "m1", 0, 18), stage(1, "m4", 18, 36)];

        let idle = estimate_throughput(&stages, &nodes, &weights)
            .unwrap()
            .idle_basis_points();

        assert_eq!(idle[0], 0, "the M1 stage is the bottleneck");
        assert!(
            (4_000..=4_500).contains(&idle[1]),
            "M4 idles ~43%: {}",
            idle[1]
        );
    }
}
