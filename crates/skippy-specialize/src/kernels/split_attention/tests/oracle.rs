//! Synthetic FP32 partials checked against the FP64 causal reader.
use super::{super::layout, *};
use crate::{
    reference::embedding_norm::{bf16_to_f32, round_bf16},
    reference::{causal, gate, prepare},
};
use anyhow::{Result, ensure};

const CHANNELS: [usize; 2] = [0, ATTN_WIDTH - 1];
const ROTARY: usize = 64;
const POISON: u16 = 0x7fc1;

fn prepared(positions: &[u32], heads: usize, with_gate: bool) -> Result<(Vec<u16>, Vec<u16>)> {
    let width = heads * ATTN_WIDTH;
    let row_width = if with_gate { 2 * width } else { width };
    let mut input = vec![0; positions.len() * row_width];
    for (r, row) in input.chunks_exact_mut(row_width).enumerate() {
        for head in 0..heads {
            row[head * ATTN_WIDTH] = if (r + head) % 2 == 0 { 0x3f80 } else { 0xbf80 };
        }
        if with_gate {
            row[width..].fill(if r % 2 == 0 { 0xbf80 } else { 0x3f80 });
        }
    }
    let shape = prepare::Shape {
        rows: positions.len(),
        heads,
        width: ATTN_WIDTH,
        rotary_dim: ROTARY,
        with_gate,
    };
    let norm = prepare::normalize(&input, &[0; ATTN_WIDTH], &shape, 1e-6)?;
    let (cos, sin) = prepare::text_rope_tables(positions, ROTARY, 10_000_000.0)?;
    let rounded: Vec<_> = norm.unrounded.into_iter().map(round_bf16).collect();
    let rotated = prepare::rotate(&rounded, &cos, &sin, &shape)?;
    ensure!(
        rotated
            .as_chunks::<ATTN_WIDTH>()
            .0
            .iter()
            .all(|head| head[0] != 0
                && head
                    .iter()
                    .enumerate()
                    .all(|(i, w)| i == 0 || i == ROTARY / 2 || w & 0x7fff == 0)),
        "Q/K prep changed the synthetic two-channel support"
    );
    Ok((rotated, norm.gate))
}

pub(super) fn check_synthetic(total: usize, capacity: NonZeroUsize) -> Result<()> {
    let past = total - 1;
    let plan = Plan::step(past, capacity)?;
    let shape = causal::Shape {
        rows: 1,
        query_heads: QUERY_HEADS,
        kv_heads: KV_HEADS,
        width: ATTN_WIDTH,
        past,
        capacity: capacity.get(),
        scale: 0.0625,
    };
    let positions: Vec<_> = (0..u32::try_from(total)?).collect();
    let (q, raw_gate) = prepared(&positions[past..], QUERY_HEADS, true)?;
    let (k, _) = prepared(&positions, KV_HEADS, false)?;
    let kv_width = KV_HEADS * ATTN_WIDTH;
    let mut v = vec![0; total * kv_width];
    for (index, head) in v.as_chunks_mut::<ATTN_WIDTH>().0.iter_mut().enumerate() {
        head[0] = round_bf16(((index % 17) as f32 - 8.0) / 8.0);
        head[ATTN_WIDTH - 1] = round_bf16((index % 13) as f32 / 16.0);
    }
    let prefix = past * kv_width;
    let cache = |source: &[u16]| {
        let mut cache = vec![POISON; capacity.get() * kv_width];
        cache[..prefix].copy_from_slice(&source[..prefix]);
        cache
    };
    let (mut keys, mut values) = (cache(&k), cache(&v));
    causal::append(&k[prefix..], &v[prefix..], &mut keys, &mut values, &shape)?;
    ensure!(
        keys[k.len()..]
            .iter()
            .chain(&values[v.len()..])
            .all(|&w| w == POISON),
        "append overwrote the poisoned cache tail"
    );
    let exact = causal::run(&q, &keys, &values, &shape)?;
    let expected_gate = gate::run(&exact.output, &raw_gate)?;
    let tile = layout::DECODE_TILE;
    let tiles = total.div_ceil(tile);
    let slots = plan.slots as usize;
    let active = layout::active_splits(total, slots, tile);
    let mut partials = vec![f32::NAN; plan.bytes()? / size_of::<f32>()];
    for (query, q) in q.as_chunks::<ATTN_WIDTH>().0.iter().enumerate() {
        let kv_head = query / (QUERY_HEADS / KV_HEADS);
        for split in 0..slots {
            let offset = layout::offset(query, slots, split);
            let record = &mut partials[offset..offset + layout::RECORD];
            for (i, value) in record.iter_mut().enumerate() {
                *value = layout::neutral(i);
            }
            if split < active {
                let range = layout::tiles_for_split(tiles, active, split);
                let start = range.start * tile;
                let end = (range.end * tile).min(total);
                let scores = (start..end).map(|p| {
                    let base = p * kv_width + kv_head * ATTN_WIDTH;
                    let score: f32 = [0, ROTARY / 2]
                        .into_iter()
                        .map(|ch| bf16_to_f32(q[ch]) * bf16_to_f32(keys[base + ch]))
                        .sum();
                    (score * shape.scale, base)
                });
                record[0] = scores
                    .clone()
                    .map(|(s, _)| s)
                    .fold(f32::NEG_INFINITY, f32::max);
                for (score, base) in scores {
                    let weight = (score - record[0]).exp();
                    record[1] += weight;
                    for ch in CHANNELS {
                        record[2 + ch] += weight * bf16_to_f32(values[base + ch]);
                    }
                }
            }
        }
    }
    check_output(
        &partials,
        slots,
        active,
        &exact.unrounded,
        &raw_gate,
        &expected_gate.output,
    )
}

/// Combines the split records of one output channel in order, rescaling to the running
/// maximum.
struct Merge {
    maximum: f32,
    sum: f32,
    accumulator: f32,
}

impl Merge {
    fn new() -> Self {
        Self {
            maximum: f32::NEG_INFINITY,
            sum: 0.0,
            accumulator: 0.0,
        }
    }

    fn push(&mut self, maximum: f32, denominator: f32, value: f32) {
        if denominator == 0.0 {
            return;
        }
        let next = self.maximum.max(maximum);
        let kept = if self.sum == 0.0 {
            0.0
        } else {
            (self.maximum - next).exp()
        };
        let added = (maximum - next).exp();
        self.accumulator = self.accumulator * kept + value * added;
        self.sum = self.sum * kept + denominator * added;
        self.maximum = next;
    }
}

fn check_output(
    partials: &[f32],
    slots: usize,
    active: usize,
    exact: &[f32],
    raw_gate: &[u16],
    expected_gate: &[u16],
) -> Result<()> {
    for (query, records) in partials.chunks_exact(slots * layout::RECORD).enumerate() {
        let base = query * ATTN_WIDTH;
        for ch in CHANNELS {
            let mut merge = Merge::new();
            for (split, record) in records
                .as_chunks::<{ layout::RECORD }>()
                .0
                .iter()
                .enumerate()
            {
                if split >= active {
                    ensure!(
                        record[0].to_bits() == f32::NEG_INFINITY.to_bits()
                            && record[1..].iter().all(|x| x.to_bits() == 0),
                        "inactive record is not neutral"
                    );
                }
                merge.push(record[0], record[1], record[2 + ch]);
            }
            let value = merge.accumulator / merge.sum;
            ensure!(
                (value - exact[base + ch]).abs() <= 2e-6,
                "merged value disagrees with FP64 causal oracle at query {query}, channel {ch}"
            );
            let got = gate::run(&[round_bf16(value)], &raw_gate[base + ch..=base + ch])?;
            ensure!(
                (bf16_to_f32(got.output[0]) - bf16_to_f32(expected_gate[base + ch])).abs() <= 0.004,
                "gated BF16 output disagrees with causal oracle"
            );
        }
    }
    Ok(())
}
