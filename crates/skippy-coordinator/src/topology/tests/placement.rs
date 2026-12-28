use super::*;

fn heterogeneous() -> TopologyPlanningInput {
    let mut request = mini_pair_input(true);
    request.nodes = vec![
        speed_node("coordinator", 16, 100),
        speed_node("spacious", 12, 60),
        speed_node("quick", 9, 420),
    ];
    request.placement_objective = PlacementObjective::Latency;
    request
}

#[test]
fn faster_smaller_worker_displaces_a_roomier_one_before_cutting() {
    let mut request = heterogeneous();
    let measured = plan_topology_with_stage0(&request, "coordinator").unwrap();
    assert_eq!(stage_order(&measured), ["coordinator", "quick"]);
    assert_eq!(layers_on(&measured, "quick"), 35);
    request.nodes.reverse();
    assert_eq!(
        plan_topology_with_stage0(&request, "coordinator").unwrap(),
        measured
    );

    request.auto_balance = false;
    let capacity = plan_topology_with_stage0(&request, "coordinator").unwrap();
    assert_eq!(stage_order(&capacity), ["coordinator", "spacious"]);
    assert_eq!(capacity.context_length, measured.context_length);
    assert_eq!(capacity.parallel_lanes, measured.parallel_lanes);
}

#[test]
fn partial_rates_preserve_the_entire_capacity_plan() {
    for absent in [None, Some(0)] {
        for missing in 0..3 {
            let mut request = heterogeneous();
            request.nodes[missing].decode_bytes_per_second = absent;
            let plan = plan_topology_with_stage0(&request, "coordinator").unwrap();
            request.auto_balance = false;
            assert_eq!(
                plan,
                plan_topology_with_stage0(&request, "coordinator").unwrap()
            );
        }
    }
}

#[test]
fn bandwidth_cannot_override_memory_or_network_cost() {
    let mut request = heterogeneous();
    request.nodes[2].max_vram_bytes = Some(GIB);
    request.nodes[2].runtime_headroom_bytes = GIB;
    let plan = plan_topology_with_stage0(&request, "coordinator").unwrap();
    assert_eq!(stage_order(&plan), ["coordinator", "spacious"]);

    let mut request = heterogeneous();
    request.nodes[1].stage_transfer_latency_ms = Some(1);
    request.nodes[2].stage_transfer_latency_ms = Some(60);
    let plan = plan_topology_with_stage0(&request, "coordinator").unwrap();
    assert_eq!(stage_order(&plan), ["coordinator", "spacious"]);
    assert_eq!(plan.estimated_decode_network_ms_per_token, Some(2));
    // A partial matrix must not make the unmeasured rings free.
    let mut rtt = PairwiseRtt::new();
    rtt.insert("coordinator", "quick", 1);
    request.pairwise_rtt = Some(rtt);
    assert_eq!(
        plan_topology_with_stage0(&request, "coordinator").unwrap(),
        plan
    );
}

#[test]
fn stage_zero_stays_pinned_without_a_matrix_even_when_smaller() {
    for measured in [true, false] {
        let mut request = heterogeneous();
        request.auto_balance = measured;
        let plan = plan_topology_with_stage0(&request, "quick").unwrap();
        assert_eq!(plan.stages[0].node_id, "quick");
        assert!(plan_topology_with_stage0(&request, "absent").is_err());
    }
}

#[test]
fn losing_the_only_rtt_sample_keeps_the_smaller_coordinator() {
    let mut request = input(vec![node("worker", 48), node("coordinator", 24)]);
    request.model_weight_bytes = 50 * GIB;
    let mut measured = PairwiseRtt::new();
    measured.insert("coordinator", "worker", 3);
    for matrix in [Some(measured), Some(PairwiseRtt::new()), None] {
        request.pairwise_rtt = matrix;
        let plan = plan_topology_with_stage0(&request, "coordinator").unwrap();
        assert_eq!(stage_order(&plan), ["coordinator", "worker"]);
        assert_eq!(plan.stages[0].layer_start, 0);
        assert_eq!(plan.stages[0].layer_end, plan.stages[1].layer_start);
        assert_eq!(plan.stages[1].layer_end, request.layer_count);
    }
}

#[test]
fn a_recut_rechecks_cost_metadata_and_stage_ownership() {
    let mut input = mini_pair_input(false);
    let mut plan = plan_topology(&input).unwrap();
    assert!(rebalance_topology(&input, &plan).is_some());
    input.recurrent_bytes_per_sequence_by_layer = vec![1];
    assert!(rebalance_topology(&input, &plan).is_none());
    input.recurrent_bytes_per_sequence_by_layer.clear();
    plan.stages[1].node_id = plan.stages[0].node_id.clone();
    assert!(rebalance_topology(&input, &plan).is_none());
}

#[test]
fn incomplete_layer_costs_cannot_silently_reduce_a_memory_budget() {
    for measured in [true, false] {
        let mut input = heterogeneous();
        input.auto_balance = measured;
        input.recurrent_bytes_per_sequence_by_layer = vec![1, 2];
        assert!(matches!(
            plan_topology(&input),
            Err(TopologyPlanError::LayerCountMismatch {
                resource: "recurrent state",
                ..
            })
        ));
        input.recurrent_bytes_per_sequence_by_layer.clear();
        input.layer_weight_bytes = vec![1];
        assert!(matches!(
            plan_topology(&input),
            Err(TopologyPlanError::LayerCountMismatch {
                resource: "weights",
                ..
            })
        ));
    }
}

#[test]
fn duplicate_node_cannot_spend_the_same_budget_twice() {
    let mut request = heterogeneous();
    request.nodes[2].node_id = "spacious".to_owned();
    assert_eq!(
        plan_topology(&request),
        Err(TopologyPlanError::DuplicateNode {
            node_id: "spacious".to_owned(),
        })
    );
}

fn irregular(weights: &[u64], budgets: &[u64]) -> TopologyPlanningInput {
    let mut request = heterogeneous();
    request.model_weight_bytes = weights.iter().sum();
    request.layer_count = weights.len() as u32;
    request.layer_weight_bytes = weights.to_vec();
    request.kv_bytes_per_token = 0;
    request.recurrent_bytes_per_sequence_by_layer = vec![1; weights.len()];
    request.parallel_lanes_override = Some(1);
    request.nodes = budgets
        .iter()
        .enumerate()
        .map(|(i, &bytes)| TopologyNode {
            detected_vram_bytes: bytes,
            ..speed_node(&i.to_string(), 1, 100)
        })
        .collect();
    request
}

#[test]
fn invalid_partial_weights_never_discount_a_synthetic_layer() {
    let mut request = irregular(&[5, 5], &[100, 100]);
    let plan = plan_topology(&request).unwrap();
    request.layer_weight_bytes = vec![10];
    request.input_lookup_bytes = 9;
    assert!(estimate_plan_throughput(&request, &plan).is_none());
}

#[test]
fn lookup_only_layer_stays_resident_without_streaming_the_table() {
    let mut input = irregular(&[100, 150], &[101, 151]);
    for node in &mut input.nodes {
        node.decode_bytes_per_second = Some(1_000_000_000);
    }
    let table = std::num::NonZeroU64::new(100).unwrap();
    for (lookup, embedding, expected) in [
        (99, None, [1, 150]),
        (100, None, [0, 150]),
        (101, None, [100, 150]),
        (0, Some(TokenEmbedding::TiedOutput(table)), [0, 150]),
        (0, Some(TokenEmbedding::SharedWithNextN(table)), [0, 50]),
    ] {
        input.input_lookup_bytes = lookup;
        let plan = plan_topology_with_stage0(input.with_embedding(embedding), "0").unwrap();
        assert_eq!(plan.stages[0].parameter_bytes, 100);
        assert_eq!(plan.stages[1].parameter_bytes, 150);
        let stages = plan.throughput.unwrap().stages;
        assert_eq!([stages[0].decode_nanos, stages[1].decode_nanos], expected);
    }
}

#[test]
fn endpoint_residency_follows_the_cut_in_measured_and_capacity_plans() {
    let table = std::num::NonZeroU64::new(2 * GIB).unwrap();
    for measured in [true, false] {
        let mut input = irregular(&[4 * GIB, 4 * GIB], &[7 * GIB, 5 * GIB]);
        input.minimum_nodes = 1;
        input.auto_balance = measured;
        input.input_lookup_bytes = table.get();
        let tied = input.with_embedding(Some(TokenEmbedding::TiedOutput(table)));
        let separate = input.with_embedding(Some(TokenEmbedding::InputOnly(table)));
        let plan = plan_topology_with_stage_admission(tied, "0", |_, first, costs, ctx, lanes| {
            let range = first as u32..(first + costs.len()) as u32;
            assert_eq!(
                tied.required_stage_bytes(range, ctx, lanes),
                Some(costs.iter().sum())
            );
            costs == [2 * GIB + 1, 4 * GIB + 1]
        })
        .unwrap();
        assert_eq!(plan.stages.len(), 1);
        assert_eq!(plan.stages[0].parameter_bytes, 6 * GIB);
        assert_eq!(
            tied.required_stage_bytes(0..2, 12_288, 1),
            Some(6 * GIB + 2)
        );
        assert_eq!(
            tied.required_stage_bytes(0..1, 12_288, 1),
            Some(4 * GIB + 1)
        );
        assert_eq!(
            tied.required_stage_bytes(1..2, 12_288, 1),
            Some(4 * GIB + 1)
        );
        let locked = [LockedTopologyStage {
            node_id: "0".into(),
            layer_start: 0,
            layer_end: 2,
        }];
        let locked_plan = plan_locked_topology(tied, &locked).unwrap();
        assert_eq!(plan.stages, locked_plan.stages);
        assert_eq!(plan.throughput, locked_plan.throughput);
        assert!(plan_locked_topology(separate, &locked).is_err());
        assert_eq!(plan_topology(separate).unwrap().stages.len(), 2);
        assert_eq!(plan_topology(&input).unwrap().stages.len(), 2);

        let nextn = input.with_embedding(Some(TokenEmbedding::SharedWithNextN(table)));
        let plan =
            plan_locked_topology_with_stage_admission(nextn, &locked, |_, _, costs, _, _| {
                costs == [4 * GIB + 1, 2 * GIB + 1]
            })
            .unwrap();
        assert_eq!(plan.stages[0].parameter_bytes, 6 * GIB);
        assert_eq!(
            plan.throughput.unwrap().stages[0].decode_nanos,
            performance::stage_nanos(u128::from(4 * GIB), 100_000_000_000) as u64
        );
        input.nodes[0].detected_vram_bytes = 5 * GIB;
        let tied = input.with_embedding(Some(TokenEmbedding::TiedOutput(table)));
        let split = plan_topology(tied).unwrap();
        assert_eq!(split.stages.len(), 2);
        assert!(split.stages.iter().all(|s| s.parameter_bytes == 4 * GIB));
    }
}

#[test]
fn rebalancing_uses_the_same_embedding_as_initial_placement() {
    let mut input = irregular(&[110, 10, 10, 110], &[300, 300]);
    for node in &mut input.nodes {
        node.decode_bytes_per_second = Some(1_000_000_000);
    }
    let bytes = std::num::NonZeroU64::new(100).unwrap();
    let request = input.with_embedding(Some(TokenEmbedding::TiedOutput(bytes)));
    let plan = plan_topology(request).unwrap();
    assert_eq!(plan.stages[0].layer_end, 3);
    assert_eq!(plan.stages[0].parameter_bytes, 130);
    assert!(rebalance_topology(request, &plan).is_none());
    // Without the lookup discount the same two nodes prefer an even cut.
    let other = rebalance_topology(&input, &plan).unwrap();
    assert_eq!(other.stages[0].layer_end, 2);
}

#[test]
fn mandatory_split_never_admits_a_full_model_prefix() {
    let mut input = irregular(&[110, 10, 10, 110], &[300, 300]);
    input.minimum_nodes = 2;
    let bytes = std::num::NonZeroU64::new(100).unwrap();
    let request = input.with_embedding(Some(TokenEmbedding::TiedOutput(bytes)));
    let plan = plan_topology_with_stage_admission(request, "0", |_, start, costs, ctx, lanes| {
        assert!(costs.len() < input.layer_count as usize);
        let range = start as u32..(start + costs.len()) as u32;
        assert_eq!(
            request.required_stage_bytes(range, ctx, lanes),
            Some(costs.iter().sum())
        );
        true
    })
    .unwrap();
    assert_eq!(plan.stages.len(), 2);
}

#[test]
fn a_single_layer_only_discounts_a_proven_input_only_lookup() {
    let mut input = irregular(&[110], &[111]);
    input.minimum_nodes = 1;
    input.nodes[0].decode_bytes_per_second = Some(100);
    input.input_lookup_bytes = 100;
    let bytes = std::num::NonZeroU64::new(100).unwrap();
    for (embedding, nanos) in [
        (None, 1_100_000_000),
        (Some(TokenEmbedding::TiedOutput(bytes)), 1_100_000_000),
        (Some(TokenEmbedding::InputOnly(bytes)), 100_000_000),
    ] {
        let plan = plan_topology(input.with_embedding(embedding)).unwrap();
        assert_eq!(plan.stages[0].parameter_bytes, 110);
        assert_eq!(plan.throughput.unwrap().stages[0].decode_nanos, nanos);
    }
}

#[test]
fn stage_recheck_matches_admission_for_skewed_kv_and_the_final_cache() {
    let mut input = irregular(&[10, 20], &[4_012, 4_022]);
    input.kv_bytes_per_token = 255;
    input.kv_bytes_per_token_by_layer = vec![170, 85];
    input.final_layer_kv_bytes_per_token = 85;
    input.context_length_override = Some(10);
    input.parallel_lanes_override = Some(2);
    let request = PlacementInput::from(&input);
    assert_eq!(request.required_stage_bytes(0..1, 10, 2), Some(4012));
    assert_eq!(request.required_stage_bytes(1..2, 10, 2), Some(4022));
    assert_eq!(request.required_stage_bytes(0..0, 10, 2), None);
    assert_eq!(request.required_stage_bytes(0..3, 10, 2), None);
    let plan = plan_topology_with_stage_admission(request, "0", |_, first, costs, ctx, lanes| {
        let range = first as u32..(first + costs.len()) as u32;
        request.required_stage_bytes(range, ctx, lanes) == Some(costs.iter().sum())
    })
    .unwrap();
    assert_eq!(plan.stages.len(), 2);
    input.nodes[1].detected_vram_bytes -= 1;
    assert!(plan_topology_with_stage0(&input, "0").is_err());
}

#[test]
fn range_admission_checks_non_monotone_cuts_at_each_workload() {
    let mut request = irregular(&[10; 6], &[200, 200, 200]);
    request.minimum_nodes = 3;
    request.parallel_lanes_override = None;
    let admit = |node: &str, offset: usize, costs: &[u64], _, _| {
        costs.iter().all(|&cost| cost <= 12)
            && match node {
                "0" => costs.len() <= 2,
                "1" => offset == 1 && costs.len() == 3,
                "2" => offset == 4,
                _ => false,
            }
    };
    for balance in [false, true] {
        request.auto_balance = balance;
        let plan = plan_topology_with_stage_admission(&request, "0", admit).unwrap();
        assert_eq!(plan.parallel_lanes, 2);
        assert_eq!(stage_order(&plan), ["0", "1", "2"]);
        assert_eq!(plan.stages[0].layer_end, 1);
        assert_eq!(plan.stages[1].layer_end, 4);
        let rejected = plan_topology_with_stage_admission(&request, "0", |_, _, _, _, _| false);
        assert!(matches!(
            rejected,
            Err(TopologyPlanError::NoValidTopology { .. })
        ));
    }
}

#[test]
fn per_device_kv_limits_apply_to_each_candidate_shape_even_when_weights_are_equal() {
    let mut request = irregular(&[10; 4], &[100_000, 100_000]);
    request.context_length_override = Some(8192);
    request.parallel_lanes_override = None;
    request.kv_bytes_per_token = 4;
    request.recurrent_bytes_per_sequence_by_layer.clear();
    for balance in [false, true] {
        request.auto_balance = balance;
        assert_eq!(
            plan_topology_with_stage0(&request, "0")
                .unwrap()
                .parallel_lanes,
            2
        );
        let fits = |_: &str, _: usize, _: &[u64], ctx, lanes| ctx == 8192 && lanes == 1;
        let plan = plan_topology_with_stage_admission(&request, "0", fits).unwrap();
        assert_eq!((plan.context_length, plan.parallel_lanes), (8192, 1));
        request.parallel_lanes_override = Some(2);
        assert!(matches!(
            plan_topology_with_stage_admission(&request, "0", fits),
            Err(TopologyPlanError::NoValidTopology { .. })
        ));
        request.parallel_lanes_override = None;
    }
}

#[test]
fn a_feasible_partition_can_require_leaving_room_on_the_first_stage() {
    // Two small layers fit on the coordinator, but then the middle worker
    // would face the large layer. Each layer also has one recurrent byte.
    let mut request = irregular(&[1, 1, 10, 2], &[4, 2, 14]);
    request.minimum_nodes = 3;
    request.nodes[0].decode_bytes_per_second = Some(100);
    request.nodes[1].decode_bytes_per_second = Some(100);
    request.nodes[2].decode_bytes_per_second = Some(1000);
    let plan = plan_topology_with_stage0(&request, "0").unwrap();
    assert_eq!(stage_order(&plan), ["0", "1", "2"]);
    assert_eq!(plan.stages[0].layer_end, 1);
    assert_eq!(plan.stages[1].layer_end, 2);
}

#[test]
fn capacity_recovers_a_heavy_final_layer_without_a_speed_or_complete_matrix() {
    // Each layer also holds one recurrent byte. The two largest budgets
    // cannot fit the model, and descending order strands 10 bytes on 5.
    let mut request = irregular(&[9, 4, 4, 9], &[15, 10, 5]);
    request.nodes[1].decode_bytes_per_second = None;
    request.nodes[1].stage_transfer_latency_ms = Some(2);
    request.target_decode_tpot_ms = Some(5);
    let mut rtt = PairwiseRtt::new();
    rtt.insert("0", "1", 2);
    request.pairwise_rtt = Some(rtt);
    let plan = plan_topology_with_stage0(&request, "0").unwrap();
    assert_eq!(stage_order(&plan), ["0", "2", "1"]);
    assert_eq!(plan.estimated_decode_network_ms_per_token, Some(6));
    assert_eq!(plan.decode_tpot_target_met, Some(false));
    assert!(plan.throughput.is_none());
    let cuts: Vec<_> = plan
        .stages
        .iter()
        .map(|stage| (stage.layer_start, stage.layer_end, stage.parameter_bytes))
        .collect();
    assert_eq!(cuts, [(0, 2, 13), (2, 3, 4), (3, 4, 9)]);

    request.auto_balance = false;
    request.nodes.reverse();
    assert_eq!(plan_topology_with_stage0(&request, "0").unwrap(), plan);
    request.nodes.extend((3..32).map(|i| TopologyNode {
        detected_vram_bytes: 1,
        ..node(&i.to_string(), 1)
    }));
    assert_eq!(plan_topology_with_stage0(&request, "0").unwrap(), plan);
}

#[test]
fn capacity_reorders_before_reducing_context_or_lanes() {
    // At 131072 cells only worker 1 can take the last layer. Capacity order
    // puts it in the middle and can only fit half the cells.
    let mut request = irregular(
        &[20_000_000, 20_000_000, 24_000_000],
        &[34_000_000, 38_000_000, 34_000_000],
    );
    request.nodes[1].decode_bytes_per_second = None;
    request.context_length_override = None;
    request.recurrent_bytes_per_sequence_by_layer.clear();
    request.kv_bytes_per_token = 3 * 85;
    for (native, lanes, expected) in [(131_072, Some(1), 1), (65_536, None, 2)] {
        request.native_context_length = native;
        request.parallel_lanes_override = lanes;
        for probe in [None, Some(2)] {
            request.nodes[1].stage_transfer_latency_ms = probe;
            request.nodes[2].stage_transfer_latency_ms = probe;
            let plan = plan_topology_with_stage0(&request, "0").unwrap();
            assert_eq!(stage_order(&plan), ["0", "2", "1"]);
            assert_eq!(
                (plan.context_length, plan.parallel_lanes),
                (native, expected)
            );
            assert_eq!(
                plan.estimated_decode_network_ms_per_token,
                probe.map(|ms| 3 * ms)
            );
        }
    }
}

#[test]
fn recovered_routes_prefer_measured_hops_at_equal_cost() {
    let mut request = irregular(&[1, 4, 8], &[2, 9, 5, 6]);
    request.auto_balance = false;
    request.nodes[1].stage_transfer_latency_ms = Some(2);
    request.nodes[2].stage_transfer_latency_ms = Some(2);
    // Worker 3 has more capacity than 2 but no probe. Both can only
    // execute the middle stage at the same estimated network cost.
    let measured = plan_topology_with_stage0(&request, "0").unwrap();
    assert_eq!(stage_order(&measured), ["0", "2", "1"]);
    assert_eq!(measured.estimated_decode_network_ms_per_token, Some(6));
    // A fitting greedy plan must also yield to an equally priced measured route.
    request.nodes[3].detected_vram_bytes = 10;
    let packed = plan_topology_with_stage0(&request, "0").unwrap();
    assert_eq!(stage_order(&packed), ["0", "2", "1"]);
}

#[test]
fn capacity_keeps_greedy_ties_but_recovers_a_cheaper_route() {
    let mut request = irregular(&[1, 4, 8], &[2, 9, 5, 10]);
    request.auto_balance = false;
    for node in &mut request.nodes {
        node.stage_transfer_latency_ms = Some(2);
    }
    // Only 3 then 1 fits in descending capacity order.
    let tied = plan_topology_with_stage0(&request, "0").unwrap();
    assert_eq!(stage_order(&tied), ["0", "3", "1"]);
    request.nodes[3].stage_transfer_latency_ms = Some(30);
    let cheaper = plan_topology_with_stage0(&request, "0").unwrap();
    assert_eq!(stage_order(&cheaper), ["0", "2", "1"]);
    assert_eq!(cheaper.estimated_decode_network_ms_per_token, Some(6));
}

#[test]
fn capacity_recovers_a_non_greedy_cut_with_the_coordinator_pinned() {
    // Both worker orders fail greedy packing. The first stage must stop
    // early to leave a small layer for the worker between the two larger ones.
    let mut request = irregular(&[1, 1, 10, 2], &[4, 2, 14]);
    request.minimum_nodes = 3;
    request.nodes[0].decode_bytes_per_second = Some(0);
    let mut rtt = PairwiseRtt::new();
    rtt.insert("0", "1", 1);
    rtt.insert("1", "2", 2);
    rtt.insert("2", "0", 3);
    for matrix in [None, Some(rtt)] {
        request.pairwise_rtt = matrix;
        let plan = plan_topology_with_stage0(&request, "0").unwrap();
        assert_eq!(stage_order(&plan), ["0", "1", "2"]);
        assert_eq!(plan.stages[0].layer_end, 1);
        assert_eq!(plan.stages[1].layer_end, 2);
        assert_eq!(plan.stages[2].layer_end, 4);
        assert_eq!(
            plan.estimated_decode_network_ms_per_token,
            request.pairwise_rtt.as_ref().map(|_| 6)
        );
    }
}

#[test]
fn concurrent_work_can_justify_an_extra_stage_for_the_same_workload() {
    let mut input = irregular(&[100_000_000; 36], &[4_000_000_000; 3]);
    input.parallel_lanes_override = Some(3);
    input.nodes[1].stage_transfer_latency_ms = Some(1);
    // Missing probe for the other worker must not make that route free.
    let latency = plan_topology_with_stage0(&input, "0").unwrap();
    assert_eq!(latency.stages.len(), 2);
    assert_eq!(latency.estimated_decode_network_ms_per_token, Some(2));
    input.placement_objective = PlacementObjective::Throughput;
    let throughput = plan_topology_with_stage0(&input, "0").unwrap();
    assert_eq!(throughput.stages.len(), 3);
    assert_eq!(throughput.estimated_decode_network_ms_per_token, Some(3));
    assert_eq!(throughput.context_length, latency.context_length);
    assert_eq!(throughput.parallel_lanes, latency.parallel_lanes);
    assert!(
        throughput
            .stages
            .iter()
            .all(|stage| stage.layer_end - stage.layer_start == 12)
    );
}

#[test]
fn equal_rates_balance_without_spending_extra_hops_on_rounding_noise() {
    for speed in [100, 110] {
        let mut request = irregular(&[100_000_000; 12], &[2_000_000_000; 6]);
        for node in &mut request.nodes {
            node.decode_bytes_per_second = Some(speed * 1_000_000_000);
            node.stage_transfer_latency_ms = None;
        }
        let plan = plan_topology_with_stage0(&request, "0").unwrap();
        assert_eq!(plan.stages.len(), 2);
        assert_eq!(plan.stages[0].layer_end, 6);
    }
}

#[test]
fn six_unpinned_nodes_can_require_a_non_monotone_order() {
    // At one layer per stage the recurrent byte fills each budget exactly.
    let mut request = irregular(&[99, 79, 89, 69, 59, 49], &[100, 90, 80, 70, 60, 50]);
    request.minimum_nodes = 6;
    for measured in [true, false] {
        request.auto_balance = measured;
        let plan = plan_topology(&request).unwrap();
        assert_eq!(stage_order(&plan), ["0", "2", "1", "3", "4", "5"]);
    }
}

#[test]
fn large_pool_keeps_the_only_feasible_middle_worker() {
    let mut request = irregular(&[1, 1, 8, 1], &[2, 9, 2, 2, 2, 2, 2]);
    let mut rtt = PairwiseRtt::new();
    for a in &request.nodes {
        for b in &request.nodes {
            rtt.insert(&a.node_id, &b.node_id, 1);
        }
    }
    request.pairwise_rtt = Some(rtt);
    let plan = plan_topology_with_stage0(&request, "0").unwrap();
    assert_eq!(plan.stages.len(), 4);
    assert_eq!(plan.stages[2].node_id, "1");
    assert_eq!(plan.estimated_decode_network_ms_per_token, Some(4));
}

#[test]
fn a_large_pool_cannot_substitute_a_worker_for_an_underfunded_coordinator() {
    let mut budgets = [100; 32];
    budgets[0] = 1;
    let mut request = irregular(&[1; 32], &budgets);
    for measured in [true, false] {
        request.auto_balance = measured;
        assert!(matches!(
            plan_topology_with_stage0(&request, "0"),
            Err(TopologyPlanError::NoValidTopology { .. })
        ));
    }
}

#[test]
fn a_shortlist_miss_does_not_reject_a_capacity_feasible_ring() {
    let mut request = irregular(&[1, 1, 1, 8, 1, 1, 1], &[2, 2, 2, 2, 9, 2, 2, 2]);
    let mut rtt = PairwiseRtt::new();
    for a in &request.nodes {
        for b in &request.nodes {
            rtt.insert(&a.node_id, &b.node_id, 1);
        }
    }
    request.pairwise_rtt = Some(rtt);
    let plan = plan_topology_with_stage0(&request, "0").unwrap();
    assert_eq!(plan.stages.len(), 7);
    assert_eq!(plan.stages[3].node_id, "4");
    assert_eq!(plan.estimated_decode_network_ms_per_token, Some(7));
}

#[test]
fn a_large_fleet_considers_each_worker_and_is_input_order_independent() {
    let mut request = heterogeneous();
    request
        .nodes
        .extend((0..12).map(|i| speed_node(&format!("other-{i}"), 10, 80)));
    let plan = plan_topology_with_stage0(&request, "coordinator").unwrap();
    assert_eq!(stage_order(&plan), ["coordinator", "quick"]);
    request.nodes.rotate_left(4);
    assert_eq!(
        plan_topology_with_stage0(&request, "coordinator").unwrap(),
        plan
    );
}

#[test]
fn a_missing_remote_probe_does_not_beat_a_measured_route() {
    // The unmeasured worker has more memory. A partial matrix cannot rank
    // these routes, so both placement policies must use the stage probes.
    let mut request = irregular(&[10, 10], &[20, 100, 30]);
    request.nodes[2].stage_transfer_latency_ms = Some(2);
    request.target_decode_tpot_ms = Some(3);
    let mut matrix = PairwiseRtt::new();
    matrix.insert("0", "2", 2);
    request.pairwise_rtt = Some(matrix);
    for rate in [Some(100_000_000_000), None] {
        request.nodes[1].decode_bytes_per_second = rate;
        request.nodes[2].max_vram_bytes = None;
        let direct = plan_topology_with_stage0(&request, "0").unwrap();
        assert_eq!(stage_order(&direct), ["0", "2"]);
        assert_eq!(direct.estimated_decode_network_ms_per_token, Some(4));
        request.nodes[2].max_vram_bytes = Some(0);
        let fallback = plan_topology_with_stage0(&request, "0").unwrap();
        assert_eq!(stage_order(&fallback), ["0", "1"]);
        assert_eq!(fallback.estimated_decode_network_ms_per_token, Some(4));
        assert_eq!(fallback.decode_tpot_target_met, Some(false));
    }
}

#[test]
fn a_feasible_shorter_window_does_not_hide_a_native_capacity_ring() {
    let mut weights = [20_000_000; 7];
    weights[3] = 24_000_000;
    let mut budgets = [34_000_000; 8];
    budgets[4] = 38_000_000;
    let mut request = irregular(&weights, &budgets);
    request.native_context_length = 131_072;
    request.context_length_override = None;
    request.recurrent_bytes_per_sequence_by_layer.clear();
    request.kv_bytes_per_token = 7 * 85;
    let mut rtt = PairwiseRtt::new();
    for a in &request.nodes {
        for b in &request.nodes {
            rtt.insert(&a.node_id, &b.node_id, 1);
        }
    }
    request.pairwise_rtt = Some(rtt);
    for measured in [false, true] {
        request.auto_balance = measured;
        let plan = plan_topology_with_stage0(&request, "0").unwrap();
        assert_eq!(plan.context_length, 131_072);
        assert_eq!(plan.stages[3].node_id, "4");
        assert_eq!(plan.estimated_decode_network_ms_per_token, Some(7));
    }
}

#[test]
fn a_faster_winner_keeps_the_context_its_own_cut_can_fit() {
    let mut request = irregular(&[20_000_000; 2], &[40_000_000, 30_000_000, 35_000_000]);
    request.native_context_length = 131_072;
    request.context_length_override = None;
    request.recurrent_bytes_per_sequence_by_layer.clear();
    request.kv_bytes_per_token = 170;
    request.nodes[0].decode_bytes_per_second = Some(1_000_000_000);
    request.nodes[1].decode_bytes_per_second = Some(100_000_000);
    request.nodes[1].stage_transfer_latency_ms = Some(1);
    request.nodes[2].decode_bytes_per_second = Some(2_000_000_000);
    request.nodes[2].stage_transfer_latency_ms = Some(2);
    let plan = plan_topology_with_stage0(&request, "0").unwrap();
    assert_eq!(stage_order(&plan), ["0", "2"]);
    assert_eq!(plan.context_length, 131_072);
    assert_eq!(plan.parallel_lanes, 1);
    request.context_length_override = Some(65_536);
    let fixed = plan_topology_with_stage0(&request, "0").unwrap();
    assert_eq!(fixed.context_length, 65_536);
    assert_eq!(fixed.stages, plan.stages);
}

#[test]
fn a_large_fleet_cannot_spend_its_only_large_budget_twice() {
    let mut weights = [1; 32];
    weights[..2].fill(89);
    let mut budgets = [50; 32];
    budgets[0] = 100;
    let mut request = irregular(&weights, &budgets);
    let nodes = usable_nodes(&request.nodes);
    let required = input_layer_required_bytes(&request, 12_288, 1).unwrap();
    assert!(!subsets::large_layers_fit(&nodes, &required));
    for measured in [true, false] {
        request.auto_balance = measured;
        assert!(matches!(
            plan_topology_with_stage0(&request, "0"),
            Err(TopologyPlanError::NoValidTopology { .. })
        ));
    }
}

#[test]
fn large_capacity_search_is_bounded_and_keeps_a_small_pinned_node() {
    let mut budgets = [12; 32];
    budgets[0] = 2;
    let mut request = irregular(&[1; 32], &budgets);
    request.auto_balance = false;
    let nodes = usable_nodes(&request.nodes);
    for count in 2..=nodes.len() {
        let candidates = subsets::candidates(&request, &nodes, count, Some("0"));
        assert!(candidates.len() <= nodes.len());
        assert!(
            candidates.iter().all(
                |subset| subset.len() == count && subset.iter().any(|node| node.node_id == "0")
            )
        );
    }
    let plan = plan_topology_with_stage0(&request, "0").unwrap();
    assert_eq!(plan.stages[0].node_id, "0");
    assert_eq!(plan.stages[0].layer_end, 1);
    assert_eq!(plan.stages.len(), 7);
}

#[test]
fn a_recut_checks_current_context_and_sequence_reservations() {
    let mut input = mini_pair_input(false);
    let mut plan = plan_topology(&input).unwrap();
    assert!(rebalance_topology(&input, &plan).is_some());
    input.reserved_sequence_ids = LLAMA_MAX_SEQ - 3;
    assert!(rebalance_topology(&input, &plan).is_none());
    input.reserved_sequence_ids = 0;
    plan.context_length = 0;
    assert!(rebalance_topology(&input, &plan).is_none());
    input.context_length_override = Some(0);
    assert_eq!(
        plan_topology(&input),
        Err(TopologyPlanError::ContextBelowMinimum {
            requested: 0,
            minimum: 1
        })
    );
}

#[test]
fn throughput_breaks_bottleneck_ties_by_total_stage_time() {
    for weights in [&[1, 1, 3][..], &[1, 1, 5, 100][..]] {
        // In the three-stage case the final stage dominates. The best
        // serial cut has a higher *prefix* maximum than its alternative.
        let mut request = irregular(weights, &[16, 16, 101]);
        request.nodes.truncate(weights.len() - 1);
        request.minimum_nodes = request.nodes.len();
        request.placement_objective = PlacementObjective::Throughput;
        for (node, rate) in request.nodes.iter_mut().zip([1, 2, 1]) {
            node.decode_bytes_per_second = Some(rate);
        }
        let plan = plan_topology_with_stage0(&request, "0").unwrap();
        assert_eq!(plan.stages[0].layer_end, 1);
    }
}

#[test]
fn reclaiming_lanes_reprices_a_throughput_cut() {
    // The closest worker can hold one block at one lane. The faster
    // worker fits three lanes, at which point two blocks belong on stage 0.
    let mut input = irregular(&[10_000_000; 6], &[60_000_000, 11_000_000, 65_000_000]);
    input.parallel_lanes_override = None;
    input.recurrent_bytes_per_sequence_by_layer = vec![1_000_000; 6];
    input.placement_objective = PlacementObjective::Throughput;
    for (node, rate) in input.nodes.iter_mut().zip([1000, 100, 2000]) {
        node.decode_bytes_per_second = Some(rate * 1_000_000);
    }
    input.nodes[1].stage_transfer_latency_ms = Some(1);
    input.nodes[2].stage_transfer_latency_ms = Some(2);
    let plan = plan_topology_with_stage0(&input, "0").unwrap();
    assert_eq!(plan.parallel_lanes, 3);
    assert_eq!(stage_order(&plan), ["0", "2"]);
    assert_eq!(plan.stages[0].layer_end, 2);
    input.parallel_lanes_override = Some(1);
    let single = plan_topology_with_stage0(&input, "0").unwrap();
    assert_eq!(single.stages[0].layer_end, 1);
}

#[test]
fn two_lanes_do_not_pay_for_a_third_hop_until_required_by_capacity() {
    // Qwen3-4B Q4_K_M. The tied projection streams on the last host.
    // The first host holds the same table but reads a single input row.
    let table = 319_065_600;
    let mut weights = vec![63_888_384; 36];
    for (i, bytes) in weights.iter_mut().enumerate().take(30).skip(4) {
        if i % 3 != 0 {
            *bytes = 56_792_064;
        }
    }
    weights[0] += table;
    weights[35] += table + 10_240;
    let mut request = irregular(&weights, &[3_600_000_000, 3_500_000_000, 3_400_000_000]);
    request.input_lookup_bytes = table;
    request.native_context_length = 2048;
    request.context_length_override = Some(2048);
    request.parallel_lanes_override = Some(2);
    request.kv_bytes_per_token = 4096 * 36;
    request.recurrent_bytes_per_sequence_by_layer.clear();
    let mut rtt = PairwiseRtt::new();
    for (a, b) in [("0", "1"), ("0", "2"), ("1", "2")] {
        rtt.insert(a, b, 1);
    }
    request.pairwise_rtt = Some(rtt);
    for (node, rate) in request.nodes.iter_mut().zip([212_200, 263_180, 951_520]) {
        node.decode_bytes_per_second = Some(rate * 1_000_000);
        node.runtime_headroom_bytes = default_runtime_headroom_bytes(node.detected_vram_bytes);
    }
    request.placement_objective = PlacementObjective::Throughput;
    let plan = plan_topology_with_stage0(&request, "0").unwrap();
    assert_eq!(plan.stages.len(), 2);
    assert_eq!(plan.stages[0].layer_end, 11);
    assert_eq!(plan.stages[1].node_id, "2");
    let resident = weights[..11].iter().sum::<u64>();
    assert_eq!(plan.stages[0].parameter_bytes, resident);
    let estimate = plan.throughput.unwrap();
    assert_eq!(
        estimate.stages[0].decode_nanos,
        (u128::from(resident - table) * 1_000_000_000).div_ceil(212_200_000_000) as u64
    );
    for node in &mut request.nodes {
        node.detected_vram_bytes -= 1_100_000_000;
        node.runtime_headroom_bytes = default_runtime_headroom_bytes(node.detected_vram_bytes);
    }
    let tight = plan_topology_with_stage0(&request, "0").unwrap();
    let ends: Vec<_> = tight.stages.iter().map(|stage| stage.layer_end).collect();
    assert_eq!(ends, [9, 25, 36]);
}

#[test]
fn capacity_shortlist_ignores_partial_rates_and_accepts_a_trivial_predicate() {
    let mut input = irregular(&[1, 1, 1, 8, 1, 1, 1], &[2, 9, 2, 2, 2, 2, 2]);
    input.minimum_nodes = 2;
    for node in &mut input.nodes {
        node.decode_bytes_per_second = None;
    }
    let expected = plan_topology_with_stage0(&input, "0").unwrap();
    assert_eq!(expected.stages[3].node_id, "1");
    let mut recurrent = irregular(&[1; 7], &[2, 9, 2, 2, 2, 2, 2]);
    recurrent.recurrent_bytes_per_sequence_by_layer[3] = 8;
    assert_eq!(
        plan_topology_with_stage0(&recurrent, "0").unwrap().stages[3].node_id,
        "1"
    );
    input.nodes[2].decode_bytes_per_second = Some(100);
    input.nodes[3].decode_bytes_per_second = Some(200);
    for auto in [false, true] {
        input.auto_balance = auto;
        assert_eq!(plan_topology_with_stage0(&input, "0").unwrap(), expected);
        let plan = plan_topology_with_stage_admission(&input, "0", |_, _, _, _, _| true).unwrap();
        assert_eq!(plan, expected);
    }
}

#[test]
fn rejected_worker_does_not_hide_an_already_enumerated_subset() {
    for excluded in ["1", "5"] {
        let mut input = irregular(&[1; 6], &[2; 7]);
        if excluded == "5" {
            for (index, node) in input.nodes.iter_mut().enumerate() {
                node.stage_transfer_latency_ms = Some(if matches!(index, 4 | 5) { 2 } else { 1 });
            }
            input.nodes[5].decode_bytes_per_second = Some(200_000_000_000);
        }
        for auto in [false, true] {
            input.auto_balance = auto;
            let plan =
                plan_topology_with_stage_admission(&input, "0", |id, _, _, _, _| id != excluded)
                    .unwrap();
            assert_eq!(plan.stages.len(), 6);
            assert!(plan.stages.iter().all(|stage| stage.node_id != excluded));
        }
    }
}

#[test]
fn a_rejected_coordinator_is_checked_once_per_prefix_and_workload() {
    let mut request = irregular(&[1; 80], &[3_000; 6]);
    request.native_context_length = 131_072;
    request.context_length_override = None;
    request.parallel_lanes_override = None;
    let probes = std::cell::RefCell::new(std::collections::BTreeSet::new());
    let result =
        plan_topology_with_stage_admission(&request, "0", |owner, start, costs, context, lanes| {
            assert_eq!((owner, start), ("0", 0));
            assert!(probes.borrow_mut().insert((context, lanes, costs.len())));
            false
        });
    assert!(matches!(
        result,
        Err(TopologyPlanError::NoValidTopology { .. })
    ));
    assert!(!probes.into_inner().is_empty());
}

#[test]
fn device_admission_failure_keeps_the_requested_workload_in_the_error() {
    let mut request = heterogeneous();
    request.context_length_override = Some(2_048);
    for auto in [true, false] {
        request.auto_balance = auto;
        assert_eq!(
            plan_topology_with_stage_admission(&request, "coordinator", |_, _, _, _, _| false),
            Err(TopologyPlanError::NoValidTopology {
                minimum_context: 2_048
            })
        );
    }
}
