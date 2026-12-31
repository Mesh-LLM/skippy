use super::{
    CandidatePlan, PlacementInput, TopologyPlan, TopologyPlanError, TopologyPlanningInput,
    TopologyStagePlan, UsableNode, context_candidates, decode_tpot_target_met,
    estimate_decode_network_ms_per_token, minimum_valid_context, parallel_lane_candidates,
    smallest_evaluated_context, sum_u64, usable_nodes, validate_input,
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LockedTopologyStage {
    pub node_id: String,
    pub layer_start: u32,
    pub layer_end: u32,
}

pub fn plan_locked_topology<'a>(
    input: impl Into<PlacementInput<'a>>,
    locked_stages: &[LockedTopologyStage],
) -> Result<TopologyPlan, TopologyPlanError> {
    plan_locked_topology_with_stage_admission(input, locked_stages, |_, _, _, _, _| true)
}

/// Keep the owners and boundaries locked. Test each candidate context and
/// lane count against the host's per-device limits before accepting the plan.
#[must_use = "a locked plan can fail admission"]
pub fn plan_locked_topology_with_stage_admission<'a>(
    request: impl Into<PlacementInput<'a>>,
    locked_stages: &[LockedTopologyStage],
    mut admits: impl FnMut(&str, usize, &[u64], u32, usize) -> bool,
) -> Result<TopologyPlan, TopologyPlanError> {
    let request = request.into();
    let input = request.input;
    validate_input(input)?;
    validate_locked_stages(input, locked_stages)?;

    let minimum_context = minimum_valid_context(input.native_context_length);
    let context_candidates = context_candidates(
        input.native_context_length,
        minimum_context,
        input.context_length_override,
    )?;
    let smallest_context = smallest_evaluated_context(&context_candidates, minimum_context);
    let mut nodes = usable_nodes(&input.nodes);
    super::normalize_probes(
        &mut nodes,
        locked_stages.first().map(|stage| stage.node_id.as_str()),
    );
    let locked_nodes = locked_stage_nodes(&nodes, locked_stages)?;

    for context_length in context_candidates {
        let lane_candidates = parallel_lane_candidates(
            input.parallel_lanes_override,
            context_length,
            input.kv_bytes_per_token,
            input.reserved_sequence_ids,
        )?;
        for parallel_lanes in lane_candidates.iter().copied() {
            if let Some(candidate) = fit_locked_candidate(
                request,
                locked_stages,
                &locked_nodes,
                context_length,
                parallel_lanes,
                &mut admits,
            ) {
                // A lock pins the boundaries, so auto-balance planning only
                // reports the throughput estimate here; it never moves the cut.
                let throughput = super::estimate_plan_throughput(request, &candidate.plan);
                return Ok(TopologyPlan {
                    throughput,
                    ..candidate.plan
                });
            }
        }
    }

    Err(TopologyPlanError::LockedTopologyDoesNotFit {
        minimum_context: smallest_context,
    })
}

fn validate_locked_stages(
    input: &TopologyPlanningInput,
    locked_stages: &[LockedTopologyStage],
) -> Result<(), TopologyPlanError> {
    let minimum = input.minimum_nodes.max(1);
    if locked_stages.len() < minimum {
        return Err(TopologyPlanError::LockedStageCount {
            minimum,
            actual: locked_stages.len(),
        });
    }

    let mut expected_start = 0;
    let mut seen_nodes = std::collections::HashSet::new();
    for (stage_index, stage) in locked_stages.iter().enumerate() {
        if stage.layer_end <= stage.layer_start {
            return Err(TopologyPlanError::LockedInvalidRange {
                stage_index,
                start: stage.layer_start,
                end: stage.layer_end,
            });
        }
        if stage.layer_start != expected_start {
            return Err(TopologyPlanError::LockedNonContiguousRange {
                stage_index,
                expected_start,
                actual_start: stage.layer_start,
            });
        }
        if !seen_nodes.insert(stage.node_id.as_str()) {
            return Err(TopologyPlanError::LockedDuplicateNode {
                node_id: stage.node_id.clone(),
            });
        }
        expected_start = stage.layer_end;
    }
    if expected_start != input.layer_count {
        return Err(TopologyPlanError::LockedIncompleteCoverage {
            actual_end: expected_start,
            layer_count: input.layer_count,
        });
    }
    Ok(())
}

fn locked_stage_nodes(
    nodes: &[UsableNode],
    locked_stages: &[LockedTopologyStage],
) -> Result<Vec<UsableNode>, TopologyPlanError> {
    locked_stages
        .iter()
        .map(|stage| {
            nodes
                .iter()
                .find(|node| node.node_id == stage.node_id)
                .cloned()
                .ok_or_else(|| TopologyPlanError::LockedUnknownNode {
                    node_id: stage.node_id.clone(),
                })
        })
        .collect()
}

fn fit_locked_candidate(
    request: PlacementInput<'_>,
    locked_stages: &[LockedTopologyStage],
    nodes: &[UsableNode],
    context_length: u32,
    parallel_lanes: usize,
    mut admits: impl FnMut(&str, usize, &[u64], u32, usize) -> bool,
) -> Option<CandidatePlan> {
    let input = request.input;
    let layer_weights = request.weights(locked_stages.len());
    let layer_required_bytes =
        request.required(context_length, parallel_lanes, locked_stages.len())?;
    let mut stages = Vec::with_capacity(locked_stages.len());
    let mut minimum_remaining_vram = u64::MAX;
    let mut total_remaining_vram = 0u128;

    for (stage_index, (locked, node)) in locked_stages.iter().zip(nodes).enumerate() {
        let range = locked.layer_start as usize..locked.layer_end as usize;
        let parameter_bytes = sum_u64(&layer_weights[range.clone()]);
        let costs = &layer_required_bytes[range.clone()];
        let required_bytes = costs
            .iter()
            .try_fold(0u64, |sum, &cost| sum.checked_add(cost))?;
        if required_bytes > node.usable_vram_bytes
            || !admits(
                &locked.node_id,
                range.start,
                costs,
                context_length,
                parallel_lanes,
            )
        {
            return None;
        }
        let remaining = node.usable_vram_bytes - required_bytes;
        minimum_remaining_vram = minimum_remaining_vram.min(remaining);
        total_remaining_vram += u128::from(remaining);
        stages.push(TopologyStagePlan {
            stage_id: format!("stage-{stage_index}"),
            stage_index: stage_index as u32,
            node_id: locked.node_id.clone(),
            layer_start: locked.layer_start,
            layer_end: locked.layer_end,
            parameter_bytes,
        });
    }

    // Only the locked owners can participate. Price their actual order,
    // including the return hop, without trying to optimise the ring.
    let ids: Vec<_> = nodes.iter().map(|node| node.node_id.as_str()).collect();
    let estimated_decode_network_ms_per_token = input
        .pairwise_rtt
        .as_ref()
        .filter(|rtt| !rtt.is_empty() && rtt.covers(&ids))
        .and_then(|rtt| rtt.ring_rtt_ms(&ids))
        .or_else(|| estimate_decode_network_ms_per_token(nodes.iter()));
    Some(CandidatePlan {
        plan: TopologyPlan {
            context_length,
            parallel_lanes,
            stages,
            estimated_decode_network_ms_per_token,
            decode_tpot_target_met: decode_tpot_target_met(
                estimated_decode_network_ms_per_token,
                input.target_decode_tpot_ms,
            ),
            throughput: None,
        },
        imputed_probes: nodes.iter().filter(|node| node.probe_imputed).count(),
        minimum_remaining_vram,
        total_remaining_vram,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::TopologyNode;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn node(id: &str, gib: u64) -> TopologyNode {
        TopologyNode {
            node_id: id.to_string(),
            detected_vram_bytes: gib * GIB,
            max_vram_bytes: None,
            runtime_headroom_bytes: 0,
            stage_transfer_latency_ms: None,
            decode_bytes_per_second: None,
        }
    }

    fn input(nodes: Vec<TopologyNode>) -> TopologyPlanningInput {
        TopologyPlanningInput {
            native_context_length: 65_536,
            layer_count: 40,
            model_weight_bytes: 40 * GIB,
            layer_weight_bytes: Vec::new(),
            input_lookup_bytes: 0,
            kv_bytes_per_token: 64 * 1024,
            kv_bytes_per_token_by_layer: Vec::new(),
            recurrent_bytes_per_sequence_by_layer: Vec::new(),
            reserved_sequence_ids: 16,
            minimum_nodes: 2,
            nodes,
            context_length_override: None,
            parallel_lanes_override: None,
            target_decode_tpot_ms: None,
            auto_balance: false,
            placement_objective: Default::default(),
            pairwise_rtt: None,
            final_layer_kv_bytes_per_token: 0,
        }
    }

    fn stage(node_id: &str, layer_start: u32, layer_end: u32) -> LockedTopologyStage {
        LockedTopologyStage {
            node_id: node_id.to_string(),
            layer_start,
            layer_end,
        }
    }

    #[test]
    fn preserves_node_order_and_layer_ranges() {
        let request = input(vec![node("large", 48), node("small", 24)]);
        let locked = vec![stage("small", 0, 12), stage("large", 12, 40)];

        let plan = plan_locked_topology(&request, &locked).unwrap();

        assert_eq!(
            plan.stages
                .iter()
                .map(|stage| (stage.node_id.as_str(), stage.layer_start, stage.layer_end))
                .collect::<Vec<_>>(),
            vec![("small", 0, 12), ("large", 12, 40)]
        );
    }

    #[test]
    fn locked_admission_retries_only_unpinned_workload_dimensions() {
        let mut request = input(vec![node("a", 80), node("b", 80)]);
        request.native_context_length = 131_072;
        let locked = [stage("a", 0, 20), stage("b", 20, 40)];
        let plan = |input: &TopologyPlanningInput| {
            plan_locked_topology_with_stage_admission(
                input,
                &locked,
                |id, start, costs, ctx, lanes| {
                    assert_eq!(costs.len(), 20);
                    assert_eq!(start, if id == "a" { 0 } else { 20 });
                    id == "a" || (ctx <= 65_536 && lanes <= 2)
                },
            )
        };
        let sized = plan(&request).unwrap();
        assert_eq!((sized.context_length, sized.parallel_lanes), (65_536, 2));
        request.parallel_lanes_override = Some(3);
        assert!(matches!(
            plan(&request),
            Err(TopologyPlanError::LockedTopologyDoesNotFit { .. })
        ));
        request.parallel_lanes_override = None;
        request.context_length_override = Some(131_072);
        assert!(matches!(
            plan(&request),
            Err(TopologyPlanError::LockedTopologyDoesNotFit { .. })
        ));
    }

    #[test]
    fn locked_ring_prices_the_actual_hops_and_falls_back_on_partial_coverage() {
        let mut request = input(vec![
            node("a", 48),
            node("b", 48),
            node("c", 48),
            node("d", 48),
        ]);
        let locked = [stage("a", 0, 12), stage("b", 12, 24), stage("c", 24, 40)];
        request.target_decode_tpot_ms = Some(10);
        request.nodes[1].stage_transfer_latency_ms = Some(1);
        request.nodes[2].stage_transfer_latency_ms = Some(1);
        request.nodes[3].stage_transfer_latency_ms = Some(8);
        let mut rtt = crate::topology::PairwiseRtt::new();
        rtt.insert("a", "b", 1);
        rtt.insert("a", "c", 1);
        request.pairwise_rtt = Some(rtt.clone());
        let partial = plan_locked_topology(&request, &locked).unwrap();
        assert_eq!(partial.estimated_decode_network_ms_per_token, Some(3));
        assert_eq!(partial.decode_tpot_target_met, Some(true));

        request.nodes[2].stage_transfer_latency_ms = None;
        let imputed = plan_locked_topology(&request, &locked).unwrap();
        assert_eq!(imputed.estimated_decode_network_ms_per_token, Some(24));
        assert_eq!(imputed.decode_tpot_target_met, Some(false));

        rtt.insert("b", "c", 80);
        request.pairwise_rtt = Some(rtt);
        let complete = plan_locked_topology(&request, &locked).unwrap();
        assert_eq!(complete.estimated_decode_network_ms_per_token, Some(82));
        assert_eq!(complete.decode_tpot_target_met, Some(false));
        assert_eq!(complete.stages, partial.stages);
    }

    #[test]
    fn rejects_too_few_stages() {
        let request = input(vec![node("a", 80), node("b", 80)]);

        assert_eq!(
            plan_locked_topology(&request, &[stage("a", 0, 40)]),
            Err(TopologyPlanError::LockedStageCount {
                minimum: 2,
                actual: 1,
            })
        );
    }

    #[test]
    fn rejects_unknown_node() {
        let request = input(vec![node("a", 48), node("b", 48)]);
        let locked = vec![stage("a", 0, 20), stage("missing", 20, 40)];

        assert_eq!(
            plan_locked_topology(&request, &locked),
            Err(TopologyPlanError::LockedUnknownNode {
                node_id: "missing".to_string(),
            })
        );
    }

    #[test]
    fn rejects_duplicate_node() {
        let request = input(vec![node("a", 48), node("b", 48)]);
        let locked = vec![stage("a", 0, 20), stage("a", 20, 40)];

        assert_eq!(
            plan_locked_topology(&request, &locked),
            Err(TopologyPlanError::LockedDuplicateNode {
                node_id: "a".to_string(),
            })
        );
    }

    #[test]
    fn rejects_invalid_range() {
        let request = input(vec![node("a", 48), node("b", 48)]);
        let locked = vec![stage("a", 0, 20), stage("b", 20, 20)];

        assert_eq!(
            plan_locked_topology(&request, &locked),
            Err(TopologyPlanError::LockedInvalidRange {
                stage_index: 1,
                start: 20,
                end: 20,
            })
        );
    }

    #[test]
    fn rejects_non_contiguous_ranges() {
        let request = input(vec![node("a", 48), node("b", 48)]);
        let locked = vec![stage("a", 0, 19), stage("b", 20, 40)];

        assert_eq!(
            plan_locked_topology(&request, &locked),
            Err(TopologyPlanError::LockedNonContiguousRange {
                stage_index: 1,
                expected_start: 19,
                actual_start: 20,
            })
        );
    }

    #[test]
    fn rejects_incomplete_coverage() {
        let request = input(vec![node("a", 48), node("b", 48)]);
        let locked = vec![stage("a", 0, 20), stage("b", 20, 39)];

        assert_eq!(
            plan_locked_topology(&request, &locked),
            Err(TopologyPlanError::LockedIncompleteCoverage {
                actual_end: 39,
                layer_count: 40,
            })
        );
    }

    /// Qwen1.5-MoE-A2.7B's shape: 24 layers, a 32k native context and no
    /// GQA, so 8 KiB of f16 KV per layer per token. Two 12-layer stages fit at
    /// a 2k context but not at the 32k auto floor.
    fn big_kv_request(node_gib: u64) -> TopologyPlanningInput {
        TopologyPlanningInput {
            native_context_length: 32_768,
            layer_count: 24,
            model_weight_bytes: 8 * GIB,
            kv_bytes_per_token: 24 * 8 * 1024,
            ..input(vec![node("a", node_gib), node("b", node_gib)])
        }
    }

    #[test]
    fn checks_the_lock_at_an_explicit_context_below_the_floor() {
        let locked = vec![stage("a", 0, 12), stage("b", 12, 24)];
        let mut request = big_kv_request(6);

        assert_eq!(
            plan_locked_topology(&request, &locked),
            Err(TopologyPlanError::LockedTopologyDoesNotFit {
                minimum_context: 32_768,
            })
        );

        request.context_length_override = Some(2048);
        let plan = plan_locked_topology(&request, &locked).unwrap();
        assert_eq!(plan.context_length, 2048);
        assert_eq!(plan.parallel_lanes, 1);
    }

    #[test]
    fn no_fit_reports_the_overridden_context_not_the_floor() {
        let locked = vec![stage("a", 0, 12), stage("b", 12, 24)];
        let mut request = big_kv_request(4);
        request.context_length_override = Some(2048);

        assert_eq!(
            plan_locked_topology(&request, &locked),
            Err(TopologyPlanError::LockedTopologyDoesNotFit {
                minimum_context: 2048,
            })
        );
    }

    #[test]
    fn fails_when_pinned_stage_exceeds_node_capacity() {
        let request = input(vec![node("small", 12), node("large", 48)]);
        let locked = vec![stage("small", 0, 30), stage("large", 30, 40)];

        assert_eq!(
            plan_locked_topology(&request, &locked),
            Err(TopologyPlanError::LockedTopologyDoesNotFit {
                minimum_context: 65_536,
            })
        );
    }
}
