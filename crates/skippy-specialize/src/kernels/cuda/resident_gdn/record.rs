//! The recurrent layers' state before a verify, and what its rows did to it.
//!
//! A verify may commit only some of its rows. Its launches save every layer's
//! convolution history and recurrent state from before the rows, and for each row the
//! projected QKV, the keys, the decay and the update delta. One launch then rebuilds
//! every layer's state from them with the recurrence's own rounded update, so the
//! restored state is the one that decoding exactly the kept rows would leave.
use super::super::{
    driver::{Buffer, Context},
    resident::launch::Enqueue,
};
use crate::kernels::{
    entry::Entry,
    resident::{
        Region,
        draft::DRAFT_ROWS,
        layout::{KEY_HEADS, LAYERS, Layer, Layout, QKV, VALUE_HEADS, WIDTH},
        state::{HISTORY_WORDS, ModelStateLayout, STATE_WORDS},
    },
};
use anyhow::{Context as _, Result, ensure};
use std::cell::Cell;

/// `u64` words in one layer's entry of the restore table; `FOLD_TABLE_FIELDS` in
/// `kernels/nvptx/gdn_fold.rs`.
const TABLE_FIELDS: usize = 8;

/// The FP32 keys and decays of each row.
pub(super) struct RowPlanes {
    pub(super) keys: u64,
    pub(super) decay: u64,
}

/// One recurrent layer's planes: its state before the rows, then one plane per row value.
struct LayerRecord {
    history: Region,
    state: Region,
    qkv: Region,
    keys: Region,
    decay: Region,
    delta: Region,
}

impl LayerRecord {
    fn place(layout: &mut Layout) -> Result<Self> {
        let mut rows = |row_bytes: usize| layout.place(row_bytes * DRAFT_ROWS);
        Ok(Self {
            qkv: rows(2 * QKV)?,
            keys: rows(4 * KEY_HEADS * WIDTH)?,
            decay: rows(4 * VALUE_HEADS)?,
            delta: rows(4 * VALUE_HEADS * WIDTH)?,
            history: layout.place(2 * HISTORY_WORDS)?,
            state: layout.place(4 * STATE_WORDS)?,
        })
    }
}

pub(in crate::kernels::cuda) struct GdnRecord<'ctx> {
    buffer: Buffer<'ctx>,
    /// `None` for attention layers.
    layers: Vec<Option<LayerRecord>>,
    table: Buffer<'ctx>,
    /// Base address and extent of the session state the table was built for.
    table_state: Cell<Option<(u64, usize)>>,
}

fn gdn_layers() -> usize {
    (0..LAYERS)
        .filter(|&index| matches!(Layer::at(index), Layer::Gdn))
        .count()
}

fn layout() -> Result<(Layout, Vec<Option<LayerRecord>>)> {
    let mut layout = Layout::default();
    let layers = (0..LAYERS)
        .map(|index| match Layer::at(index) {
            Layer::Attention => Ok(None),
            Layer::Gdn => LayerRecord::place(&mut layout).map(Some),
        })
        .collect::<Result<_>>()?;
    Ok((layout, layers))
}

fn table_extent() -> usize {
    gdn_layers() * TABLE_FIELDS * size_of::<u64>()
}

impl<'ctx> GdnRecord<'ctx> {
    pub(in crate::kernels::cuda) fn allocation_bytes() -> Result<usize> {
        Ok(layout()?.0.bytes() + table_extent())
    }

    pub(in crate::kernels::cuda) fn new(context: &'ctx Context) -> Result<Self> {
        let (layout, layers) = layout()?;
        Ok(Self {
            buffer: Buffer::new(context, layout.bytes())?,
            layers,
            table: Buffer::new(context, table_extent())?,
            table_state: Cell::new(None),
        })
    }

    pub(in crate::kernels::cuda) fn bytes(&self) -> usize {
        self.buffer.bytes() + self.table.bytes()
    }

    fn layer(&self, index: usize) -> Result<&LayerRecord> {
        self.layers[index]
            .as_ref()
            .context("layer has no GDN record")
    }

    pub(super) fn row_planes(&self, layer: usize) -> Result<RowPlanes> {
        let record = self.layer(layer)?;
        Ok(RowPlanes {
            keys: self.buffer.address(record.keys)?,
            decay: self.buffer.address(record.decay)?,
        })
    }

    /// Where the recurrence saves the state before the rows and each row's delta.
    pub(super) fn recurrence_outputs(&self, layer: usize) -> Result<[u64; 2]> {
        let record = self.layer(layer)?;
        Ok([
            self.buffer.address(record.state)?,
            self.buffer.address(record.delta)?,
        ])
    }

    /// Where the convolution saves the history before the rows and each row's QKV.
    pub(super) fn convolution_outputs(&self, layer: usize) -> Result<[u64; 2]> {
        let record = self.layer(layer)?;
        Ok([
            self.buffer.address(record.history)?,
            self.buffer.address(record.qkv)?,
        ])
    }

    /// Restore every layer's state to the one after the first `e.rows` recorded rows.
    pub(in crate::kernels::cuda) fn restore(
        &self,
        e: &Enqueue<'_, '_, '_>,
        state: &Buffer<'_>,
        plan: &ModelStateLayout,
    ) -> Result<()> {
        ensure!(
            (1..DRAFT_ROWS).contains(&e.rows),
            "restore keeps 1..{DRAFT_ROWS} rows"
        );
        let key = (state.pointer(), state.bytes());
        if self.table_state.get() != Some(key) {
            let bytes = table_bytes(&self.entries(state, plan)?);
            self.table_state.set(None);
            // An earlier restore may still read the table; the upload itself is synchronous.
            e.stream.synchronize()?;
            self.table.upload_at(0, &bytes)?;
            self.table_state.set(Some(key));
        }
        let layers = gdn_layers();
        e.run_grid(
            Entry::FoldBatchedFma,
            [VALUE_HEADS, layers],
            &[self.table.pointer()],
            &[
                u32::try_from(layers)?,
                u32::try_from(e.rows)?,
                KEY_HEADS as u32,
                VALUE_HEADS as u32,
                WIDTH as u32,
            ],
        )
    }

    fn entries(
        &self,
        state: &Buffer<'_>,
        plan: &ModelStateLayout,
    ) -> Result<Vec<[u64; TABLE_FIELDS]>> {
        let at = |plane: Region| self.buffer.address(plane);
        plan.layers
            .iter()
            .zip(&self.layers)
            .filter_map(|(&regions, record)| Some((regions, record.as_ref()?)))
            .map(|([history, recurrent], record)| {
                Ok([
                    at(record.keys)?,
                    at(record.decay)?,
                    at(record.delta)?,
                    at(record.state)?,
                    state.address(recurrent)?,
                    at(record.history)?,
                    at(record.qkv)?,
                    state.address(history)?,
                ])
            })
            .collect()
    }
}

/// Layer-major little-endian table in the kernel's field order:
/// `k`, `decay`, `delta`, `pre_state`, `state`, `pre_history`, `qkv`, `history`.
fn table_bytes(entries: &[[u64; TABLE_FIELDS]]) -> Vec<u8> {
    entries
        .iter()
        .flatten()
        .flat_map(|word| word.to_le_bytes())
        .collect()
}

/// The kernel's history map: rebuilt row `destination` after `rows` kept rows is
/// row `rows + destination` of `[pre_history(3), qkv(rows)]`; `true` selects QKV.
#[cfg(test)]
fn history_source(rows: usize, destination: usize) -> (bool, usize) {
    let combined = rows + destination;
    if combined < 3 {
        (false, combined)
    } else {
        (true, combined - 3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_layer_major_little_endian_in_kernel_field_order() {
        let entry = |base: u64| std::array::from_fn(|field| base + field as u64);
        let words: Vec<u64> = table_bytes(&[entry(0x1000), entry(0x2000)])
            .as_chunks::<8>()
            .0
            .iter()
            .map(|chunk| u64::from_le_bytes(*chunk))
            .collect();
        let expected: Vec<u64> = (0..8)
            .map(|i| 0x1000 + i)
            .chain((0..8).map(|i| 0x2000 + i))
            .collect();
        assert_eq!(words, expected);
        assert_eq!(gdn_layers(), 48);
        assert_eq!(gdn_layers() * TABLE_FIELDS * 8, 3_072);
    }

    #[test]
    fn planes_are_disjoint_and_aligned_for_vector_loads() {
        let (layout, layers) = layout().unwrap();
        let mut end = 0;
        for record in layers.iter().flatten() {
            let LayerRecord {
                history,
                state,
                qkv,
                keys,
                decay,
                delta,
            } = record;
            for plane in [qkv, keys, decay, delta, history, state] {
                assert!(plane.offset() >= end && plane.offset().is_multiple_of(16));
                end = plane.offset() + plane.bytes();
            }
            assert_eq!(keys.bytes(), 5 * 16 * 128 * 4);
            assert_eq!(decay.bytes(), 5 * 48 * 4);
        }
        assert!(end <= layout.bytes());
    }

    /// CPU reference: the conv history after `rows` rows is the last three rows of
    /// `[history, inputs]`, which is what the causal conv leaves.
    #[test]
    fn kernel_history_map_keeps_the_last_three_rows() {
        for rows in 1..DRAFT_ROWS {
            let combined: Vec<(bool, usize)> = (0..3)
                .map(|row| (false, row))
                .chain((0..rows).map(|row| (true, row)))
                .collect();
            let tail = &combined[combined.len() - 3..];
            let mapped: Vec<_> = (0..3).map(|row| history_source(rows, row)).collect();
            assert_eq!(mapped, tail, "rows {rows}");
        }
    }

    /// CPU reference of the fold's state update: replaying recorded deltas with
    /// `add(mul(state, decay), mul(k, delta))` reproduces the full recurrence's state.
    #[test]
    fn delta_replay_matches_the_full_recurrence_bit_for_bit() {
        let width = 8;
        let mut seed = 0x9e37_79b9_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed % 2001) as f32 / 1000.0 - 1.0
        };
        let pre: Vec<f32> = (0..width).map(|_| next()).collect();
        let rows: Vec<(f32, f32, f32, Vec<f32>)> = (0..4)
            .map(|_| {
                (
                    next(),
                    next().abs(),
                    next().abs(),
                    (0..width).map(|_| next()).collect(),
                )
            })
            .collect();
        let mut live = pre.clone();
        let mut deltas = Vec::new();
        for (value, beta, decay, k) in &rows {
            let mut prediction = 0.0_f32;
            for (state, key) in live.iter_mut().zip(k) {
                *state *= decay;
                prediction += *state * key;
            }
            let delta = (value - prediction) * beta;
            deltas.push(delta);
            for (state, key) in live.iter_mut().zip(k) {
                *state += key * delta;
            }
        }
        let mut replayed = pre;
        for ((_, _, decay, k), delta) in rows.iter().zip(&deltas) {
            for (state, key) in replayed.iter_mut().zip(k) {
                *state = *state * decay + key * delta;
            }
        }
        assert_eq!(
            replayed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            live.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}
