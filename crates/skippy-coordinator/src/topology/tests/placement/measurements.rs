use super::*;

fn equal_layers(nodes: usize) -> TopologyPlanningInput {
    let mut input = irregular(&[128 << 20; 36], &vec![6 * GIB; nodes]);
    input.parallel_lanes_override = Some(8);
    input.placement_objective = PlacementObjective::Throughput;
    input
}

#[test]
fn an_unrated_bystander_does_not_disable_balancing() {
    let mut input = equal_layers(2);
    input.nodes[1].decode_bytes_per_second = Some(400_000_000_000);
    let expected = plan_topology_with_stage0(&input, "0").unwrap();
    assert_eq!(layers_on(&expected, "0"), 7);
    assert_eq!(layers_on(&expected, "1"), 29);

    for rate in [None, Some(0)] {
        for gib in [0, 12] {
            input.nodes.push(TopologyNode {
                decode_bytes_per_second: rate,
                ..node("unrated", gib)
            });
            let plan = plan_topology_with_stage0(&input, "0").unwrap();
            assert_eq!(layers_on(&plan, "0"), 7);
            assert_eq!(plan, expected);
            input.nodes.pop();
        }
    }
}

#[test]
fn partial_rates_keep_the_required_coordinator_and_fall_back_when_needed() {
    for absent in [None, Some(0)] {
        for missing in 0..3 {
            let mut input = heterogeneous();
            input.nodes[missing].decode_bytes_per_second = absent;
            let plan = plan_topology_with_stage0(&input, "coordinator").unwrap();
            if missing == 0 {
                input.auto_balance = false;
            } else {
                input.nodes.remove(missing);
            }
            assert_eq!(
                plan,
                plan_topology_with_stage0(&input, "coordinator").unwrap()
            );
        }
    }
}

#[test]
fn an_unrated_worker_can_be_required_by_memory_or_device_admission() {
    let mut input = irregular(&[9; 6], &[20, 20, 20]);
    input.nodes[2].decode_bytes_per_second = None;
    let tight = plan_topology_with_stage0(&input, "0").unwrap();
    assert_eq!(tight.stages.len(), 3);
    assert!(tight.throughput.is_none());

    for node in &mut input.nodes {
        node.detected_vram_bytes = 60;
    }
    let admitted =
        plan_topology_with_stage_admission(&input, "0", |id, _, _, _, _| id != "1").unwrap();
    assert_eq!(stage_order(&admitted), ["0", "2"]);
    assert!(admitted.throughput.is_none());
}

#[test]
fn dropping_an_unrated_worker_cannot_reduce_the_workload() {
    let mut input = irregular(&[1; 4], &[6, 6, 12]);
    input.nodes[2].decode_bytes_per_second = None;
    input.parallel_lanes_override = None;
    let plan = plan_topology_with_stage0(&input, "0").unwrap();
    assert_eq!(plan.parallel_lanes, 3);
    assert!(plan.throughput.is_none());
}

#[test]
fn an_unrated_worker_cannot_invalidate_rtt_coverage_of_the_rated_pool() {
    let mut input = heterogeneous();
    input.nodes[1].decode_bytes_per_second = None;
    let mut rtt = PairwiseRtt::new();
    rtt.insert("coordinator", "quick", 4);
    input.pairwise_rtt = Some(rtt);
    let plan = plan_topology_with_stage0(&input, "coordinator").unwrap();
    assert_eq!(stage_order(&plan), ["coordinator", "quick"]);
    assert_eq!(plan.estimated_decode_network_ms_per_token, Some(8));

    // A complete matrix can justify using the unrated worker to meet a target.
    let rtt = input.pairwise_rtt.as_mut().unwrap();
    rtt.insert("coordinator", "spacious", 1);
    rtt.insert("spacious", "quick", 4);
    input.target_decode_tpot_ms = Some(3);
    let full = plan_topology_with_stage0(&input, "coordinator").unwrap();
    assert_eq!(stage_order(&full), ["coordinator", "spacious"]);
    assert_eq!(full.decode_tpot_target_met, Some(true));
    assert!(full.throughput.is_none());
}

#[test]
fn an_unpinned_pool_uses_rates_unless_the_minimum_requires_more_nodes() {
    let mut input = equal_layers(3);
    input.nodes[0].decode_bytes_per_second = None;
    let plan = plan_topology(&input).unwrap();
    assert!(plan.throughput.is_some());
    assert_eq!(plan.stages.len(), 2);
    assert!(plan.stages.iter().all(|stage| stage.node_id != "0"));
    input.minimum_nodes = 3;
    let required = plan_topology(&input).unwrap();
    assert_eq!(required.stages.len(), 3);
    assert!(required.throughput.is_none());
}

#[test]
fn unknown_network_minimizes_stages_before_compute_cost() {
    let mut input = equal_layers(6);
    input.target_decode_tpot_ms = Some(20);
    let plan = plan_topology_with_stage0(&input, "0").unwrap();
    assert_eq!(plan.stages.len(), 2);
    assert_eq!(plan.stages[0].layer_end, 18);
    assert_eq!(plan.estimated_decode_network_ms_per_token, None);
    assert_eq!(plan.decode_tpot_target_met, None);

    // Explicit zero, a fast LAN and a slower LAN are all actual observations.
    for (ms, count) in [(0, 6), (1, 6), (5, 3)] {
        for node in &mut input.nodes {
            node.stage_transfer_latency_ms = Some(ms);
        }
        let plan = plan_topology_with_stage0(&input, "0").unwrap();
        assert_eq!(plan.stages.len(), count);
        assert_eq!(
            plan.estimated_decode_network_ms_per_token,
            Some(ms * count as u32)
        );
        assert_eq!(plan.decode_tpot_target_met, Some(true));
    }
}

#[test]
fn unknown_network_still_allows_all_stages_needed_for_memory() {
    let mut input = equal_layers(3);
    for node in &mut input.nodes {
        node.detected_vram_bytes = 2 * GIB;
    }
    let plan = plan_topology_with_stage0(&input, "0").unwrap();
    assert_eq!(plan.stages.len(), 3);
    assert_eq!(plan.estimated_decode_network_ms_per_token, None);
    assert!(
        plan.stages
            .iter()
            .all(|s| s.layer_end - s.layer_start == 12)
    );
}
