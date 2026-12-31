//! Compare the production planner with exhaustive per-layer assignment on a tiny fleet.

use skippy_coordinator::topology::{
    PairwiseRtt, PlacementObjective, TopologyNode, TopologyPlanError, TopologyPlanningInput,
    plan_topology, plan_topology_with_stage0,
};

const UNIT: u64 = 1_024_000;

fn fleet(objective: PlacementObjective) -> TopologyPlanningInput {
    let mut rtt = PairwiseRtt::new();
    for (a, b, ms) in [
        ("a", "b", 6),
        ("a", "c", 1),
        ("a", "d", 1),
        ("b", "c", 1),
        ("b", "d", 9),
        ("c", "d", 1),
    ] {
        rtt.insert(a, b, ms);
    }
    let nodes = [
        ("a", 26, 200),
        ("b", 24, 1400),
        ("c", 20, 4100),
        ("d", 16, 600),
    ]
    .into_iter()
    .map(|(id, budget, mbps)| TopologyNode {
        node_id: id.into(),
        detected_vram_bytes: 40 * UNIT,
        max_vram_bytes: Some((budget + 1) * UNIT),
        runtime_headroom_bytes: UNIT,
        stage_transfer_latency_ms: None,
        decode_bytes_per_second: Some(mbps * 1_000_000),
    })
    .collect();
    let weights = [3, 6, 2, 7, 4, 5].map(|w| w * UNIT);
    TopologyPlanningInput {
        native_context_length: 1024,
        context_length_override: Some(1024),
        parallel_lanes_override: Some(2),
        layer_count: 6,
        model_weight_bytes: weights.iter().sum(),
        layer_weight_bytes: weights.into(),
        input_lookup_bytes: 0,
        kv_bytes_per_token: 6 * 850,
        kv_bytes_per_token_by_layer: Vec::new(),
        final_layer_kv_bytes_per_token: 425,
        recurrent_bytes_per_sequence_by_layer: vec![0, 0, UNIT / 2, 0, 0, 0],
        reserved_sequence_ids: 0,
        minimum_nodes: 2,
        nodes,
        target_decode_tpot_ms: None,
        auto_balance: true,
        placement_objective: objective,
        pairwise_rtt: Some(rtt),
    }
}

// Independent byte ledger. All cases use a fixed context and an integral
// uniform KV share unless the per-layer vector is explicitly provided.
fn required(input: &TopologyPlanningInput) -> Vec<u64> {
    let lanes = input.parallel_lanes_override.unwrap() as u64;
    let cache = |b: u64| (b * lanes * 1024 * 100).div_ceil(85);
    let mut bytes = input.layer_weight_bytes.clone();
    for (i, layer) in bytes.iter_mut().enumerate() {
        let kv = input
            .kv_bytes_per_token_by_layer
            .get(i)
            .copied()
            .unwrap_or(input.kv_bytes_per_token / u64::from(input.layer_count));
        *layer += cache(kv) + lanes * input.recurrent_bytes_per_sequence_by_layer[i];
    }
    *bytes.last_mut().unwrap() += cache(input.final_layer_kv_bytes_per_token);
    bytes
}

fn score(
    input: &TopologyPlanningInput,
    costs: &[u64],
    owners: &[usize],
) -> Option<(bool, u128, usize, u128)> {
    let mut order = Vec::new();
    let mut serial = 0u128;
    let mut slowest = 0u128;
    let mut start = 0;
    for run in owners.chunk_by(|a, b| a == b) {
        let node = &input.nodes[run[0]];
        let end = start + run.len();
        let required = costs[start..end].iter().sum::<u64>();
        let limit = node.detected_vram_bytes.min(node.max_vram_bytes.unwrap());
        if required + node.runtime_headroom_bytes > limit || order.contains(&node.node_id.as_str())
        {
            return None;
        }
        order.push(node.node_id.as_str());
        let mut bytes: u64 = input.layer_weight_bytes[start..end].iter().sum();
        if start == 0 {
            bytes -= input.input_lookup_bytes;
        }
        let ns = (u128::from(bytes) * 1_000_000_000)
            .div_ceil(u128::from(node.decode_bytes_per_second.unwrap()));
        serial += ns;
        slowest = slowest.max(ns);
        start = end;
    }
    if order.len() < input.minimum_nodes {
        return None;
    }
    let rtt = input.pairwise_rtt.as_ref().unwrap();
    let mut previous = *order.last().unwrap();
    let mut ms = 0;
    for &id in &order {
        ms += rtt.get(previous, id).unwrap();
        previous = id;
    }
    let missed = input
        .target_decode_tpot_ms
        .is_some_and(|target| ms > target);
    let (primary, secondary) = match input.placement_objective {
        PlacementObjective::Latency => (serial, slowest),
        PlacementObjective::Throughput => {
            let lanes = input.parallel_lanes_override.unwrap() as u128;
            (slowest.max(serial.div_ceil(lanes)), serial)
        }
    };
    Some((
        missed,
        primary + u128::from(ms) * 1_000_000,
        order.len(),
        secondary,
    ))
}

fn check(input: &TopologyPlanningInput, coordinator: Option<&str>) {
    let costs = required(input);
    // Base-N digits include every subset, order and boundary, even invalid
    // assignments such as returning to a worker after an intermediate stage.
    let n = input.nodes.len();
    let best = (0..n.pow(input.layer_count))
        .filter(|code| coordinator.is_none_or(|id| input.nodes[code % n].node_id == id))
        .filter_map(|mut code| {
            let mut assignment = [0; 6];
            let owners = &mut assignment[..input.layer_count as usize];
            for owner in owners.iter_mut() {
                *owner = code % n;
                code /= n;
            }
            score(input, &costs, owners)
        })
        .min();
    let plan = match coordinator {
        Some(id) => plan_topology_with_stage0(input, id),
        None => plan_topology(input),
    };
    if best.is_none() {
        assert!(
            matches!(plan, Err(TopologyPlanError::NoValidTopology { .. })),
            "{input:?} {plan:?}"
        );
        return;
    }
    let plan = plan.unwrap();
    assert_eq!(plan.context_length, 1024);
    assert_eq!(Some(plan.parallel_lanes), input.parallel_lanes_override);
    if let Some(id) = coordinator {
        assert_eq!(plan.stages[0].node_id, id);
    }
    let mut owners = Vec::new();
    for stage in &plan.stages {
        assert_eq!(stage.layer_start as usize, owners.len());
        assert!(stage.layer_end > stage.layer_start && stage.layer_end <= input.layer_count);
        assert_eq!(
            stage.parameter_bytes,
            input.layer_weight_bytes[owners.len()..stage.layer_end as usize]
                .iter()
                .sum::<u64>()
        );
        let index = input
            .nodes
            .iter()
            .position(|n| n.node_id == stage.node_id)
            .unwrap();
        assert!(!owners.contains(&index));
        owners.resize(stage.layer_end as usize, index);
    }
    assert_eq!(owners.len(), input.layer_count as usize);
    assert_eq!(score(input, &costs, &owners), best, "{input:?} {plan:?}");
}

#[test]
fn measured_placement_matches_exhaustive_legal_assignments() {
    for objective in [PlacementObjective::Latency, PlacementObjective::Throughput] {
        let mut input = fleet(objective);
        for target in [None, Some(4), Some(1)] {
            input.target_decode_tpot_ms = target;
            for coordinator in [None, Some("a"), Some("b"), Some("c"), Some("d")] {
                check(&input, coordinator);
            }
        }
    }
}

#[test]
fn heterogeneous_shapes_match_exhaustive_assignments() {
    let mut seed = 20261228_u64;
    let mut draw = |bound| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) % bound
    };
    for round in 0..1024 {
        let mut input = fleet(PlacementObjective::Latency);
        let n = 2 + draw(3) as usize;
        input.nodes.truncate(n);
        input.minimum_nodes = 2 + draw((n - 1) as u64) as usize;
        input.parallel_lanes_override = Some(1 + draw(4) as usize);
        for (i, node) in input.nodes.iter_mut().enumerate() {
            node.max_vram_bytes = Some((6 + draw(38)) * UNIT);
            // Distinct, exact integer ns per unit to isolate objective ties.
            node.decode_bytes_per_second = Some((1 << (i + draw(3) as usize * 4)) * 1_000_000);
        }
        let count = 3 + draw(4) as usize;
        input.layer_count = count as u32;
        input.layer_weight_bytes = (0..count).map(|_| (1 + draw(8)) * UNIT).collect();
        input.input_lookup_bytes = draw(5) * UNIT;
        input.layer_weight_bytes[0] += input.input_lookup_bytes;
        input.model_weight_bytes = input.layer_weight_bytes.iter().sum();
        input.kv_bytes_per_token_by_layer = (0..count).map(|_| draw(5) * 425).collect();
        input.kv_bytes_per_token_by_layer[0] += 425;
        input.kv_bytes_per_token = input.kv_bytes_per_token_by_layer.iter().sum();
        input.final_layer_kv_bytes_per_token = draw(3) * 425;
        input.recurrent_bytes_per_sequence_by_layer =
            (0..count).map(|_| draw(4) * UNIT / 4).collect();
        input.target_decode_tpot_ms = (round % 2 == 0).then(|| draw(14) as u32);
        let coordinator = [None, Some("a"), Some("b")][round % 3];
        check(&input, coordinator);
        input.placement_objective = PlacementObjective::Throughput;
        check(&input, coordinator);
    }
}
