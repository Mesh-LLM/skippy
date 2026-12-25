//! Per-layer encoding and decoding of the TurboQuant streams.
//!
//! One layer's keys and values are independent of every other layer's, so the
//! archive codec converts a layer at a time and hands layers out to the
//! available cores. The functions here convert exactly one layer.

use skippy_protocol::binary::{f16_bits_to_f32, f32_to_f16_bits};

use super::{samples, value};
use crate::cachegen::archive::ValueType;

pub(super) const Q8_0_BLOCK_VALUES: usize = 32;
pub(super) const Q8_0_BLOCK_BYTES: usize = 34;

/// The shape of one component's three streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Geometry {
    /// Offset of the component inside the page.
    pub(super) base: usize,
    pub(super) token_count: usize,
    pub(super) layer_count: usize,
    /// Bytes of one token's key row.
    pub(super) k_row: usize,
    pub(super) k_channels: usize,
    /// Size of the key stream: layers x tokens x row.
    pub(super) k_bytes: usize,
    /// Size of the verbatim key-index stream after the value stream.
    pub(super) k_idx_bytes: usize,
    /// Size of one layer's value stream; zero when the page has no values.
    pub(super) v_layer_bytes: usize,
    /// Value channels of one token.
    pub(super) v_channels: usize,
    pub(super) v_transposed: bool,
}

impl Geometry {
    pub(super) fn has_values(&self) -> bool {
        self.v_layer_bytes != 0
    }

    pub(super) fn encoded_bytes(&self) -> usize {
        self.key_bytes() + self.value_bytes() + self.k_idx_bytes
    }

    pub(super) fn key_bytes(&self) -> usize {
        self.layer_count * self.encoded_layer_key_bytes()
    }

    pub(super) fn value_bytes(&self) -> usize {
        self.layer_count * self.encoded_layer_value_bytes()
    }

    /// Encoded size of one layer's key stream.
    pub(super) fn encoded_layer_key_bytes(&self) -> usize {
        self.token_count * self.encoded_key_row_bytes()
    }

    /// Encoded size of one layer's value stream.
    pub(super) fn encoded_layer_value_bytes(&self) -> usize {
        self.token_count * self.encoded_value_row_bytes()
    }

    /// Encoded bytes of one token's key row.
    pub(super) fn encoded_key_row_bytes(&self) -> usize {
        quantized_key_row_bytes(self.k_channels)
    }

    /// Encoded bytes of one token's value row.
    pub(super) fn encoded_value_row_bytes(&self) -> usize {
        value::quantized_row_bytes(self.v_channels)
    }

    /// Byte range of one layer's key rows inside the page.
    pub(super) fn page_key_range(&self, layer: usize) -> std::ops::Range<usize> {
        let bytes = self.token_count * self.k_row;
        let start = self.base + layer * bytes;
        start..start + bytes
    }

    /// Byte range of one layer's value rows inside the page; `None` when the
    /// component has no values.
    pub(super) fn page_value_range(&self, layer: usize) -> Option<std::ops::Range<usize>> {
        if !self.has_values() {
            return None;
        }
        let start = self.base + self.k_bytes + layer * self.v_layer_bytes;
        Some(start..start + self.v_layer_bytes)
    }
}

/// Encoded bytes of a key row with `channels` values.
pub(super) fn quantized_key_row_bytes(channels: usize) -> usize {
    channels / Q8_0_BLOCK_VALUES * Q8_0_BLOCK_BYTES
}

/// Encodes one layer's key rows as unrotated Q8_0 blocks and its value rows
/// as Turbo4 blocks. `page` is the component's whole region of the source
/// page; the layer is read from it in place and written to the two encoded
/// output streams.
pub(super) fn encode_layer(
    geometry: &Geometry,
    k_type: ValueType,
    v_type: ValueType,
    layer: usize,
    page: &[u8],
    out_keys: &mut [u8],
    out_values: &mut [u8],
) {
    let mut row = Vec::with_capacity(geometry.k_channels.max(geometry.v_channels));
    let packed_key = geometry.encoded_key_row_bytes();
    let keys = &page[geometry.page_key_range(layer)];
    for (raw_row, encoded) in keys
        .chunks_exact(geometry.k_row)
        .zip(out_keys.chunks_exact_mut(packed_key))
    {
        samples::read_row(raw_row, k_type, &mut row);
        quantize_key_row(&row, encoded);
    }
    if !geometry.has_values() {
        debug_assert!(out_values.is_empty());
        return;
    }
    let packed_value = geometry.encoded_value_row_bytes();
    let values = &page[geometry
        .page_value_range(layer)
        .expect("component has values")];
    if geometry.v_transposed {
        // A transposed layer stores `channel x tokens` samples, so a token's
        // row is gathered from a stride across the whole layer.
        for (token, encoded) in out_values.chunks_exact_mut(packed_value).enumerate() {
            samples::read_transposed_row(values, geometry.token_count, token, v_type, &mut row);
            value::quantize_row(&row, encoded);
        }
        return;
    }
    let row_bytes = geometry.v_channels * samples::element_bytes(v_type);
    for (raw_row, encoded) in values
        .chunks_exact(row_bytes)
        .zip(out_values.chunks_exact_mut(packed_value))
    {
        samples::read_row(raw_row, v_type, &mut row);
        value::quantize_row(&row, encoded);
    }
}

/// Appends Q8_0 blocks: a half-float scale and one signed byte per value.
fn quantize_key_row(row: &[f32], output: &mut [u8]) {
    let mut cursor = 0;
    for block in row.as_chunks::<Q8_0_BLOCK_VALUES>().0 {
        let amax = block
            .iter()
            .fold(0.0_f32, |largest, value| largest.max(value.abs()));
        let scale = amax / 127.0;
        let inverse = if scale == 0.0 { 0.0 } else { scale.recip() };
        output[cursor..cursor + 2].copy_from_slice(&f32_to_f16_bits(scale).to_le_bytes());
        for (slot, value) in output[cursor + 2..cursor + Q8_0_BLOCK_BYTES]
            .iter_mut()
            .zip(block)
        {
            *slot = (value * inverse).round().clamp(-127.0, 127.0) as i8 as u8;
        }
        cursor += Q8_0_BLOCK_BYTES;
    }
}

/// Decodes one layer's Q8_0 key blocks and Turbo4 value blocks back into page
/// samples. `encoded_values` and `out_values` are empty for a component
/// without values.
pub(super) fn decode_layer(
    geometry: &Geometry,
    k_type: ValueType,
    v_type: ValueType,
    encoded_keys: &[u8],
    encoded_values: &[u8],
    out_keys: &mut [u8],
    out_values: &mut [u8],
) {
    let mut row = Vec::with_capacity(geometry.k_channels.max(geometry.v_channels));
    let packed_key = geometry.encoded_key_row_bytes();
    for (encoded, raw) in encoded_keys
        .chunks_exact(packed_key)
        .zip(out_keys.chunks_exact_mut(geometry.k_row))
    {
        decode_key_row(encoded, &mut row);
        samples::write_row(raw, k_type, &row);
    }
    if !geometry.has_values() {
        return;
    }
    let packed_value = geometry.encoded_value_row_bytes();
    if geometry.v_transposed {
        // A transposed layer stores `channel x tokens` samples, so a token's
        // row is scattered across a stride over the whole layer.
        for (token, encoded) in encoded_values.chunks_exact(packed_value).enumerate() {
            row.clear();
            value::dequantize_row_rotated(encoded, geometry.v_channels, &mut row);
            value::inverse_wht_row(&mut row);
            samples::write_transposed_row(out_values, geometry.token_count, token, v_type, &row);
        }
        return;
    }
    let row_bytes = geometry.v_channels * samples::element_bytes(v_type);
    for (encoded, raw) in encoded_values
        .chunks_exact(packed_value)
        .zip(out_values.chunks_exact_mut(row_bytes))
    {
        row.clear();
        value::dequantize_row_rotated(encoded, geometry.v_channels, &mut row);
        value::inverse_wht_row(&mut row);
        samples::write_row(raw, v_type, &row);
    }
}

/// Appends the `f32` values of one Q8_0 key row.
fn decode_key_row(encoded_row: &[u8], row: &mut Vec<f32>) {
    row.clear();
    for block in encoded_row.as_chunks::<Q8_0_BLOCK_BYTES>().0 {
        let scale = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        row.extend(
            block[2..]
                .iter()
                .map(|value| f32::from(*value as i8) * scale),
        );
    }
}
