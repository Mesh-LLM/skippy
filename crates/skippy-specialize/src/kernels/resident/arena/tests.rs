use super::*;
use Slot::*;

const CAPACITY: NonZeroUsize = NonZeroUsize::new(40_960).unwrap();

/// Every ordinary row count, then every recorded one.
fn every_plan() -> impl Iterator<Item = (usize, ArenaPlan)> {
    let ordinary = (1..=MAX_ROWS).map(|rows| (rows, ArenaPlan::ordinary(rows, CAPACITY).unwrap()));
    let recorded =
        (DRAFT_ROWS..=MAX_ROWS).map(|rows| (rows, ArenaPlan::recorded(rows, CAPACITY).unwrap()));
    ordinary.chain(recorded)
}

fn assert_disjoint(rows: usize, regions: &[Region]) {
    for (index, &region) in regions.iter().enumerate() {
        for &other in &regions[..index] {
            region
                .disjoint(other)
                .unwrap_or_else(|error| panic!("rows={rows}: {region:?} {other:?}: {error}"));
        }
    }
}

/// The planes that one launch, or launches without a drain between them, use together.
const TOGETHER: &[&[Slot]] = &[
    &[ConvRaw, Embed, RowIds, Beta, Decay, Norm, Z, Qkv, Conv],
    &[Gated, Embed, PostSum, RowIds],
    &[Embed, PostSum, RowIds, PostNorm, Raw],
    &[
        Embed,
        RowIds,
        Norm,
        Raw,
        QueryProjection,
        KeyProjection,
        ValueProjection,
    ],
    &[PostNorm, MlpProduct, PostSum, RowIds],
    &[
        PostNorm, MlpGate, MlpUp, MlpProduct, Raw, MlpSilu, Raw2, PostSum, RowIds,
    ],
    &[MlpProduct, PostSum, Embed, RowIds],
    &[MlpProduct, Codes, Scales, PostSum, Embed, RowIds],
    &[Embed, RowIds, Norm, NormCopy, Raw],
    &[RowIds, Norm, Logits, HeadRaw],
    &[RowIds, Logits, GreedyPartials, GreedyResult],
];

#[test]
fn planes_used_together_never_overlap() {
    for (rows, plan) in every_plan() {
        for slots in TOGETHER {
            let regions: Vec<_> = slots.iter().map(|&s| plan.region(s).unwrap()).collect();
            assert_disjoint(rows, &regions);
        }
    }
}

/// The value panel is staged in `Raw` while the queries and keys are read.
#[test]
fn the_attention_panel_is_clear_of_its_inputs_and_outputs() {
    for (rows, plan) in every_plan() {
        let panel = plan.region(Raw).unwrap();
        for slot in [
            RowIds,
            Embed,
            QueryRope,
            QueryGate,
            KeyRope,
            ValueProjection,
            Attention,
        ] {
            panel
                .disjoint(plan.region(slot).unwrap())
                .unwrap_or_else(|_| panic!("rows={rows}: the panel overlaps {slot:?}"));
        }
    }
}

#[test]
fn every_chunk_of_an_arena_can_stage_its_gate_partials() {
    for (rows, plan) in every_plan() {
        let raw = plan.region(Raw).unwrap().bytes();
        for tail in (1..=rows).filter(|&tail| gdn_prompt::projects_gates(tail)) {
            let [tiles, heads, parts] = gdn_prompt::gate_grid(tail);
            assert!(tiles * heads * parts * 2048 * 8 <= raw, "{tail} of {rows}");
        }
    }
}

#[test]
fn workspaces_follow_every_plane() {
    for (rows, plan) in every_plan() {
        let mut regions = vec![plan.attention_partials];
        regions.extend(plan.gate_arrivals);
        assert_disjoint(rows, &regions);
        for &workspace in &regions {
            assert!(workspace.offset().is_multiple_of(256));
            for plane in plan.regions.iter().flatten() {
                workspace.disjoint(*plane).unwrap();
            }
        }
        assert_eq!(plan.gate_arrivals.is_some(), rows > 8);
        assert_eq!(
            plan.gate_arrivals.map_or(0, Region::bytes),
            if rows > 8 { rows.div_ceil(128) * 12 } else { 0 }
        );
    }
}

#[test]
fn every_plane_is_aligned_for_vector_loads() {
    for (rows, plan) in every_plan() {
        for plane in plan.regions.iter().flatten() {
            assert!(plane.offset().is_multiple_of(256), "rows={rows}: {plane:?}");
            assert!(plane.offset() + plane.bytes() <= plan.bytes);
        }
    }
}

/// The down projection reads the packed product while it writes `Embed`.
#[test]
fn a_packed_product_is_clear_of_the_down_projection() {
    for rows in [1024, 2048] {
        let plan = ArenaPlan::recorded(rows, CAPACITY).unwrap();
        let [codes, scales] = plan.packed_product(rows).unwrap();
        assert_eq!(codes.bytes(), rows * INTERMEDIATE / 2);
        assert_eq!(scales.bytes(), rows * INTERMEDIATE / 16);
        assert!(codes.offset().is_multiple_of(256) && scales.offset().is_multiple_of(256));
        let mut regions = vec![codes, scales];
        for slot in [Codes, Scales, RowIds, PostSum, Embed] {
            regions.push(plan.region(slot).unwrap());
        }
        assert_disjoint(rows, &regions);
    }
    let plan = ArenaPlan::recorded(2047, CAPACITY).unwrap();
    assert!(plan.packed_product(2047).is_err());
}

#[test]
fn five_logit_rows_fit_the_raw_plane_from_72_rows() {
    for (rows, plan) in every_plan() {
        assert_eq!(
            plan.holds_recorded_logits().unwrap(),
            rows >= 72,
            "rows={rows}"
        );
    }
}

/// `(op, slot)` of each write, in launch order.
fn writes(program: &program::Program) -> impl Iterator<Item = (usize, Slot)> {
    program
        .ops
        .iter()
        .enumerate()
        .flat_map(|(op, (_, writes))| writes.iter().map(move |&slot| (op, slot)))
}

/// The head projects one row, so its plane never grows with the chunk.
#[test]
fn the_head_projects_one_row() {
    use super::super::{layout::VOCAB, projections::HEAD};
    assert_eq!(HEAD.channels, VOCAB);
    for rows in [1, 5, MAX_ROWS] {
        assert_eq!(HEAD.output.bytes(rows), VOCAB * 2);
    }
}

/// A group of projections quantizes its input once, so nothing may write into the shared
/// codes between its first projection and its last.
#[test]
fn shared_codes_survive_every_grouped_projection() {
    use super::super::projections;
    let groups = [
        &projections::GDN[..],
        &projections::ATTENTION[..],
        &projections::MLP[..],
    ];
    for hidden in [program::Hidden::Transient, program::Hidden::Kept] {
        for rows in 1..=MAX_ROWS {
            let program = program::forward(rows, hidden).unwrap();
            let (regions, _) = place(&program.live, rows).unwrap();
            let region = |slot: Slot| regions[slot as usize].unwrap();
            for group in groups {
                let ops: Vec<usize> = group
                    .iter()
                    .map(|projection| {
                        writes(&program)
                            .filter(|&(op, slot)| {
                                slot as usize == projection.output as usize
                                    && program.ops[op].0.iter().any(|&s| matches!(s, Codes))
                            })
                            .map(|(op, _)| op)
                            .next()
                            .unwrap()
                    })
                    .collect();
                let between = ops[0]..*ops.last().unwrap();
                for (op, slot) in writes(&program) {
                    let quantizes = matches!(slot, Codes | Scales | Effective);
                    if between.contains(&op) && !quantizes {
                        for codes in [Codes, Scales] {
                            region(slot).disjoint(region(codes)).unwrap_or_else(|_| {
                                panic!("rows={rows}: {slot:?} overwrites {codes:?}")
                            });
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn row_ids_and_kept_hidden_rows_survive_the_head() {
    let head = [
        NormCopy,
        Norm,
        Raw,
        Codes,
        Scales,
        HeadRaw,
        Logits,
        GreedyPartials,
        GreedyResult,
    ];
    for (rows, plan) in every_plan() {
        let ids = plan.region(RowIds).unwrap();
        for (index, plane) in plan.regions.iter().enumerate() {
            if index != RowIds as usize
                && let Some(plane) = plane
            {
                ids.disjoint(*plane).unwrap();
            }
        }
        assert_eq!(ids.bytes(), rows * 4);
    }
    for rows in DRAFT_ROWS..=MAX_ROWS {
        let plan = ArenaPlan::recorded(rows, CAPACITY).unwrap();
        let hidden = plan.region(Embed).unwrap();
        for slot in head {
            hidden.disjoint(plan.region(slot).unwrap()).unwrap();
        }
    }
}

/// The step norm's copy may alias a live plane only because nothing reads it back.
#[test]
fn nothing_reads_the_norm_copy_or_the_raw_plane() {
    for hidden in [program::Hidden::Transient, program::Hidden::Kept] {
        let program = program::forward(5, hidden).unwrap();
        for (reads, _) in &program.ops {
            assert!(!reads.iter().any(|slot| matches!(slot, NormCopy | Raw)));
        }
    }
}

#[test]
fn dead_planes_share_storage() {
    let plan = ArenaPlan::ordinary(MAX_ROWS, CAPACITY).unwrap();
    let separate: usize = plan.regions.iter().flatten().map(|r| r.bytes()).sum();
    assert!(plan.bytes < separate / 2, "{} of {separate}", plan.bytes);
}

#[test]
fn row_counts_outside_the_arena_are_rejected() {
    for rows in [0, MAX_ROWS + 1] {
        assert!(ArenaPlan::ordinary(rows, CAPACITY).is_err());
        assert!(ArenaPlan::recorded(rows, CAPACITY).is_err());
    }
    assert!(ArenaPlan::recorded(DRAFT_ROWS - 1, CAPACITY).is_err());
}

/// The recorded reader keeps the partials of every row a verify can have.
#[test]
fn attention_partials_hold_the_widest_verify() {
    for (capacity, verify_rows) in [(1, 1), (4, 4), (5, 5), (64, 5), (40_960, 5)] {
        let capacity = NonZeroUsize::new(capacity).unwrap();
        let row = split_attention::Plan::step(0, capacity)
            .unwrap()
            .bytes()
            .unwrap();
        let bytes = |plan: ArenaPlan| plan.attention_partials.bytes();
        assert_eq!(bytes(ArenaPlan::ordinary(5, capacity).unwrap()), row);
        assert_eq!(
            bytes(ArenaPlan::recorded(5, capacity).unwrap()),
            row * verify_rows
        );
    }
}
