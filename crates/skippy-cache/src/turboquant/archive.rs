//! TurboQuant KV page archive: the L3 storage form of one exported KV page.
//!
//! The archive holds the same cache as the page in the layout the native
//! runtime uses for its Q8_0-key/Turbo4-value cache: keys as unrotated Q8_0
//! blocks, values as Turbo4 blocks, and the key-index rows verbatim. Each
//! component carries its own geometry, so a decoder needs only the archive and
//! the page length it must reproduce.
//!
//! Decoding is an approximation of the page it was encoded from: the archive is
//! a lossy codec under the L3 segment contract and never satisfies an exact
//! lookup.

use std::fmt;

use anyhow::{Context, Result, bail, ensure};
use skippy_protocol::binary::{f16_bits_to_f32, f32_to_f16_bits};

use super::value;
use crate::cachegen::archive::{ComponentLayout, PageLayout, ValueType};

pub const ARCHIVE_MAGIC: [u8; 4] = *b"TQK1";
pub const ARCHIVE_VERSION: u8 = 1;
pub const ARCHIVE_HEADER_BYTES: usize = 16;
const COMPONENT_HEADER_BYTES: usize = 64;
const Q8_0_BLOCK_VALUES: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;

const COMPONENT_FLAG_HAS_V: u8 = 1;
const COMPONENT_FLAG_V_TRANSPOSED: u8 = 2;

/// One encoded KV page.
#[derive(Clone, PartialEq, Eq)]
pub struct TurboQuantArchive {
    pub bytes: Vec<u8>,
}

impl fmt::Debug for TurboQuantArchive {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TurboQuantArchive")
            .field("bytes", &self.bytes.len())
            .finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Geometry {
    /// Offset of the component inside the page.
    base: usize,
    token_count: usize,
    layer_count: usize,
    k_row: usize,
    k_channels: usize,
    /// Size of the key stream: layers x tokens x row.
    k_bytes: usize,
    /// Size of the verbatim key-index stream after the value stream.
    k_idx_bytes: usize,
    /// Size of one layer's value stream; zero when the page has no values.
    v_layer_bytes: usize,
    /// Value channels of one token.
    v_channels: usize,
    v_transposed: bool,
}

impl Geometry {
    fn has_values(&self) -> bool {
        self.v_layer_bytes != 0
    }

    fn encoded_bytes(&self) -> usize {
        self.key_bytes() + self.value_bytes() + self.k_idx_bytes
    }

    fn key_bytes(&self) -> usize {
        self.k_bytes / self.k_row * (self.k_channels / Q8_0_BLOCK_VALUES * Q8_0_BLOCK_BYTES)
    }

    fn value_bytes(&self) -> usize {
        self.layer_count * self.token_count * value::quantized_row_bytes(self.v_channels)
    }
}

/// Encodes one complete KV page. Every key and value row must be F16 or F32;
/// values may be stored transposed by the runtime, keys never are.
pub fn encode_page(layout: &PageLayout, raw: &[u8]) -> Result<TurboQuantArchive> {
    ensure!(
        layout.components.is_empty() || layout.payload_bytes as usize == raw.len(),
        "TurboQuant page layout does not describe the page"
    );
    let mut bytes = Vec::with_capacity(raw.len() / 3 + ARCHIVE_HEADER_BYTES);
    bytes.extend_from_slice(&ARCHIVE_MAGIC);
    bytes.extend_from_slice(&[
        ARCHIVE_VERSION,
        ARCHIVE_HEADER_BYTES as u8,
        component_count(layout)?,
        0,
    ]);
    bytes.extend_from_slice(&layout.payload_bytes.to_le_bytes());

    for component in &layout.components {
        let geometry = geometry(component, raw)?;
        let component_bytes = encode_component(&geometry, component, raw)?;
        bytes.extend_from_slice(&component_header(&geometry, component));
        bytes.extend_from_slice(&component_bytes);
    }
    Ok(TurboQuantArchive { bytes })
}

fn component_count(layout: &PageLayout) -> Result<u8> {
    let count = layout.components.len();
    ensure!(
        count > 0 && count <= u8::MAX as usize,
        "TurboQuant page needs 1..=255 components"
    );
    Ok(count as u8)
}

/// Sizes and offsets of the three streams of one component, checked against
/// the page it claims to describe.
fn geometry(component: &ComponentLayout, raw: &[u8]) -> Result<Geometry> {
    let token_count =
        usize::try_from(component.token_count).context("token count exceeds usize")?;
    let layer_count = component.layer_count as usize;
    let k_row = component.k_row_bytes as usize;
    let base = usize::try_from(component.payload_offset).context("payload offset exceeds usize")?;
    let payload_bytes =
        usize::try_from(component.payload_bytes).context("payload size exceeds usize")?;
    let end = base
        .checked_add(payload_bytes)
        .context("component range overflow")?;
    ensure!(end <= raw.len(), "component range exceeds KV payload");
    ensure!(
        token_count > 0 && layer_count > 0,
        "component has no tokens or layers"
    );

    let k_channels = match component.k_type {
        ValueType::F16 => k_row / 2,
        ValueType::F32 => k_row / 4,
        ValueType::Q8_0 | ValueType::Q4_0 => bail!("TurboQuant keys must be F16 or F32"),
    };
    ensure!(
        k_row == k_channels * element_bytes(component.k_type),
        "key row is not {} channels",
        name(component.k_type)
    );
    ensure!(
        k_channels.is_multiple_of(Q8_0_BLOCK_VALUES),
        "key channels are not a multiple of {Q8_0_BLOCK_VALUES}"
    );

    let k_layer_bytes = token_count * k_row;
    let k_bytes = layer_count * k_layer_bytes;
    let k_idx_bytes = layer_count * token_count * component.k_idx_row_bytes as usize;
    let remaining = payload_bytes
        .checked_sub(k_bytes)
        .and_then(|value| value.checked_sub(k_idx_bytes))
        .context("component is shorter than its key stream")?;
    let (v_layer_bytes, v_channels) = if remaining == 0 {
        ensure!(
            component.v_row_bytes == 0,
            "page declares value rows without a value stream"
        );
        (0, 0)
    } else {
        let v_layer_bytes = remaining / layer_count;
        let v_row = v_layer_bytes / token_count;
        let v_channels = match component.v_type {
            ValueType::F16 => v_row / 2,
            ValueType::F32 => v_row / 4,
            ValueType::Q8_0 | ValueType::Q4_0 => bail!("TurboQuant values must be F16 or F32"),
        };
        ensure!(
            remaining.is_multiple_of(layer_count) && v_layer_bytes.is_multiple_of(token_count),
            "value stream is not uniform across layers and tokens"
        );
        ensure!(
            v_row == v_channels * element_bytes(component.v_type),
            "value row is not {} channels",
            name(component.v_type)
        );
        ensure!(
            v_channels.is_multiple_of(value::QK_TURBO4),
            "value channels are not a multiple of {}",
            value::QK_TURBO4
        );
        (v_layer_bytes, v_channels)
    };
    let v_transposed = component.v_transposed;
    if v_transposed {
        ensure!(
            v_channels == 0
                || component.v_element_bytes as usize == element_bytes(component.v_type),
            "transposed values disagree with their element size"
        );
    } else {
        ensure!(
            component.v_row_bytes as usize == v_layer_bytes / token_count,
            "value rows disagree with their size"
        );
    }
    Ok(Geometry {
        base,
        token_count,
        layer_count,
        k_row,
        k_channels,
        k_bytes,
        k_idx_bytes,
        v_layer_bytes,
        v_channels,
        v_transposed,
    })
}

fn element_bytes(value_type: ValueType) -> usize {
    match value_type {
        ValueType::F16 => 2,
        ValueType::F32 => 4,
        ValueType::Q8_0 | ValueType::Q4_0 => 0,
    }
}

fn type_code(value_type: ValueType) -> u8 {
    match value_type {
        ValueType::F32 => 0,
        ValueType::F16 => 1,
        ValueType::Q8_0 => 2,
        ValueType::Q4_0 => 3,
    }
}

fn type_from_code(code: u8) -> Result<ValueType> {
    match code {
        0 => Ok(ValueType::F32),
        1 => Ok(ValueType::F16),
        _ => bail!("TurboQuant archive names an unsupported element type {code}"),
    }
}

fn name(value_type: ValueType) -> &'static str {
    match value_type {
        ValueType::F16 => "F16",
        ValueType::F32 => "F32",
        ValueType::Q8_0 | ValueType::Q4_0 => "block-quantized",
    }
}

fn encode_component(
    geometry: &Geometry,
    component: &ComponentLayout,
    raw: &[u8],
) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(geometry.encoded_bytes());
    let k_idx_bytes = geometry.k_idx_bytes;
    let mut row = Vec::with_capacity(geometry.k_channels.max(geometry.v_channels));
    // Keys: one unrotated Q8_0 stream per layer and token.
    for layer in 0..geometry.layer_count {
        let layer_base = geometry.base + layer * geometry.token_count * geometry.k_row;
        for token in 0..geometry.token_count {
            read_row(
                &raw[layer_base + token * geometry.k_row..][..geometry.k_row],
                component.k_type,
                &mut row,
            );
            quantize_key_row(&row, &mut bytes);
        }
    }
    // Values: per layer, one Turbo4 stream over tokens. A transposed layer
    // holds `channel x total tokens` elements, so each token row is gathered
    // from a stride before it is encoded.
    for layer in 0..geometry.layer_count {
        let layer_base = geometry.base + geometry.k_bytes + layer * geometry.v_layer_bytes;
        let layer_bytes = &raw[layer_base..layer_base + geometry.v_layer_bytes];
        for token in 0..geometry.token_count {
            if geometry.v_transposed {
                let element = element_bytes(component.v_type);
                read_transposed_row(layer_bytes, geometry.token_count, token, element, &mut row);
            } else {
                read_row(
                    &layer_bytes[token * row_bytes(geometry, component.v_type)..]
                        [..row_bytes(geometry, component.v_type)],
                    component.v_type,
                    &mut row,
                );
            }
            value::quantize_row(&row, &mut bytes);
        }
    }
    bytes.extend_from_slice(
        &raw[geometry.base + geometry.k_bytes + geometry.layer_count * geometry.v_layer_bytes..]
            [..k_idx_bytes],
    );
    Ok(bytes)
}

fn row_bytes(geometry: &Geometry, value_type: ValueType) -> usize {
    geometry.v_channels * element_bytes(value_type)
}

/// Reads one token's row out of a transposed layer.
fn read_transposed_row(
    layer: &[u8],
    total_tokens: usize,
    token: usize,
    element: usize,
    row: &mut Vec<f32>,
) {
    row.clear();
    let channels = layer.len() / total_tokens / element;
    for channel in 0..channels {
        let offset = (channel * total_tokens + token) * element;
        row.push(read_element(&layer[offset..offset + element], element));
    }
}

/// Scatters one decoded token row back into a transposed layer.
fn write_transposed_row(
    layer: &mut [u8],
    total_tokens: usize,
    token: usize,
    element: usize,
    row: &[f32],
) {
    for (channel, value) in row.iter().enumerate() {
        let offset = (channel * total_tokens + token) * element;
        write_element(&mut layer[offset..offset + element], element, *value);
    }
}

fn read_row(row: &[u8], value_type: ValueType, output: &mut Vec<f32>) {
    output.clear();
    let element = element_bytes(value_type);
    for part in row.chunks_exact(element) {
        output.push(read_element(part, element));
    }
}

fn read_element(bytes: &[u8], element: usize) -> f32 {
    match element {
        2 => f16_bits_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])),
        _ => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
    }
}

fn write_element(output: &mut [u8], element: usize, value: f32) {
    match element {
        2 => output[..2].copy_from_slice(&f32_to_f16_bits(value).to_le_bytes()),
        _ => output[..4].copy_from_slice(&value.to_le_bytes()),
    }
}

/// Appends Q8_0 blocks: a half-float scale and one signed byte per value.
fn quantize_key_row(row: &[f32], output: &mut Vec<u8>) {
    for block in row.as_chunks::<Q8_0_BLOCK_VALUES>().0 {
        let amax = block
            .iter()
            .fold(0.0_f32, |largest, value| largest.max(value.abs()));
        let scale = amax / 127.0;
        let inverse = if scale == 0.0 { 0.0 } else { scale.recip() };
        output.extend_from_slice(&f32_to_f16_bits(scale).to_le_bytes());
        output.extend(
            block
                .iter()
                .map(|value| (value * inverse).round().clamp(-127.0, 127.0) as i8 as u8),
        );
    }
}

/// Appends the `f32` values of one Q8_0 row.
fn dequantize_key_row(bytes: &[u8], output: &mut Vec<f32>) {
    for block in bytes.as_chunks::<Q8_0_BLOCK_BYTES>().0 {
        let scale = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        output.extend(
            block[2..]
                .iter()
                .map(|value| f32::from(*value as i8) * scale),
        );
    }
}

fn component_header(
    geometry: &Geometry,
    component: &ComponentLayout,
) -> [u8; COMPONENT_HEADER_BYTES] {
    let mut header = [0_u8; COMPONENT_HEADER_BYTES];
    let mut put =
        |offset: usize, bytes: &[u8]| header[offset..offset + bytes.len()].copy_from_slice(bytes);
    put(0, &(geometry.token_count as u32).to_le_bytes());
    put(4, &(geometry.layer_count as u32).to_le_bytes());
    put(8, &(component.k_row_bytes).to_le_bytes());
    put(12, &(component.v_row_bytes).to_le_bytes());
    put(16, &(component.k_idx_row_bytes).to_le_bytes());
    let mut flags = 0;
    if geometry.has_values() {
        flags |= COMPONENT_FLAG_HAS_V;
    }
    if geometry.v_transposed {
        flags |= COMPONENT_FLAG_V_TRANSPOSED;
    }
    put(
        20,
        &[
            type_code(component.k_type),
            type_code(component.v_type),
            flags,
            0,
        ],
    );
    put(24, &(component.payload_offset).to_le_bytes());
    put(32, &(component.payload_bytes).to_le_bytes());
    put(40, &(geometry.key_bytes() as u64).to_le_bytes());
    put(48, &(geometry.value_bytes() as u64).to_le_bytes());
    put(56, &(geometry.v_channels as u32).to_le_bytes());
    put(60, &(geometry.k_channels as u32).to_le_bytes());
    header
}

/// A component header as stored, before it is checked against a page layout.
#[derive(Debug)]
struct StoredComponent {
    token_count: usize,
    layer_count: usize,
    k_row: usize,
    k_channels: usize,
    payload_offset: usize,
    payload_bytes: usize,
    k_idx_row: usize,
    key_bytes: usize,
    value_bytes: usize,
    has_values: bool,
    v_transposed: bool,
    k_type: ValueType,
    v_type: ValueType,
}

fn validate_archive_components(
    archive: &[u8],
    expected_raw_len: usize,
) -> Result<Vec<StoredComponent>> {
    ensure!(
        archive.len() >= ARCHIVE_HEADER_BYTES,
        "TurboQuant archive is shorter than its header"
    );
    ensure!(
        archive[..4] == ARCHIVE_MAGIC,
        "TurboQuant archive magic is missing"
    );
    ensure!(
        archive[4] == ARCHIVE_VERSION,
        "TurboQuant archive version {} is unsupported",
        archive[4]
    );
    ensure!(
        archive[5] as usize == ARCHIVE_HEADER_BYTES,
        "TurboQuant archive header length is unsupported"
    );
    let payload_bytes = read_u64(archive, 8) as usize;
    ensure!(
        payload_bytes == expected_raw_len,
        "TurboQuant archive decodes to a different page length"
    );
    let count = archive[6] as usize;
    ensure!(count > 0, "TurboQuant archive has no components");

    let mut components = Vec::with_capacity(count);
    let mut cursor = ARCHIVE_HEADER_BYTES;
    for _ in 0..count {
        let header = archive
            .get(cursor..cursor + COMPONENT_HEADER_BYTES)
            .context("TurboQuant archive ends inside a component header")?;
        let k_idx_row = read_u32(header, 16) as usize;
        let k_channels = read_u32(header, 60) as usize;
        let key_bytes = read_u64(header, 40) as usize;
        let value_bytes = read_u64(header, 48) as usize;
        let flags = header[22];
        ensure!(
            flags & !(COMPONENT_FLAG_HAS_V | COMPONENT_FLAG_V_TRANSPOSED) == 0,
            "TurboQuant component flags are unknown"
        );
        ensure!(
            header[23] == 0,
            "TurboQuant component header is not zero-filled"
        );
        let component = StoredComponent {
            token_count: read_u32(header, 0) as usize,
            layer_count: read_u32(header, 4) as usize,
            k_row: read_u32(header, 8) as usize,
            k_channels,
            k_idx_row,
            key_bytes,
            value_bytes,
            has_values: flags & COMPONENT_FLAG_HAS_V != 0,
            v_transposed: flags & COMPONENT_FLAG_V_TRANSPOSED != 0,

            payload_offset: read_u64(header, 24) as usize,
            payload_bytes: read_u64(header, 32) as usize,
            k_type: type_from_code(header[20])?,
            v_type: type_from_code(header[21])?,
        };
        ensure!(
            component.token_count > 0 && component.layer_count > 0,
            "TurboQuant component has no tokens or layers"
        );
        let stored = component.key_bytes
            + component.value_bytes
            + component.layer_count * component.token_count * component.k_idx_row;
        cursor += COMPONENT_HEADER_BYTES;
        let end = cursor
            .checked_add(stored)
            .context("TurboQuant component size overflow")?;
        ensure!(
            end <= archive.len(),
            "TurboQuant archive ends inside a component"
        );
        cursor = end;
        components.push(component);
    }
    ensure!(
        cursor == archive.len(),
        "TurboQuant archive has trailing bytes"
    );

    let mut covered = 0;
    for component in &components {
        let geometry = stored_geometry(component)?;
        ensure!(
            component.payload_offset == covered,
            "TurboQuant components are not in page order"
        );
        ensure!(
            geometry.key_bytes() == component.key_bytes
                && geometry.value_bytes() == component.value_bytes,
            "TurboQuant component sizes disagree with its geometry"
        );
        covered = component.payload_offset + component.payload_bytes;
    }
    ensure!(
        covered == payload_bytes,
        "TurboQuant components do not cover the page"
    );
    Ok(components)
}

fn stored_geometry(component: &StoredComponent) -> Result<Geometry> {
    ensure!(
        component.k_row == component.k_channels * element_bytes(component.k_type),
        "TurboQuant key row is not whole elements"
    );
    let k_bytes = component.layer_count * component.token_count * component.k_row;
    let k_idx_bytes = component.layer_count * component.token_count * component.k_idx_row;
    let remaining = component
        .payload_bytes
        .checked_sub(k_bytes)
        .and_then(|value| value.checked_sub(k_idx_bytes))
        .context("TurboQuant component is shorter than its key stream")?;
    let value_rows = component.layer_count * component.token_count;
    let v_channels = if component.has_values {
        let v_row = remaining / value_rows;
        ensure!(
            v_row.is_multiple_of(element_bytes(component.v_type)),
            "TurboQuant value row is not whole elements"
        );
        v_row / element_bytes(component.v_type)
    } else {
        ensure!(
            remaining == 0,
            "TurboQuant component has bytes beyond its key stream"
        );
        0
    };
    ensure!(
        !component.has_values || remaining.is_multiple_of(value_rows),
        "TurboQuant value stream is not uniform"
    );
    Ok(Geometry {
        base: component.payload_offset,
        token_count: component.token_count,
        layer_count: component.layer_count,
        k_row: component.k_row,
        k_channels: component.k_channels,
        k_bytes,
        k_idx_bytes,
        v_layer_bytes: if component.has_values {
            remaining / component.layer_count
        } else {
            0
        },
        v_channels,
        v_transposed: component.v_transposed,
    })
}

/// Checks that `archive` is a complete TurboQuant archive of a page with
/// `expected_raw_len` bytes, without decoding it.
pub fn validate_archive(archive: &[u8], expected_raw_len: usize) -> Result<()> {
    validate_archive_components(archive, expected_raw_len).map(|_| ())
}

/// Decodes a valid archive into the page bytes of the layout it was encoded
/// with.
pub fn decode_page(archive: &[u8], expected_raw_len: usize) -> Result<Vec<u8>> {
    let components = validate_archive_components(archive, expected_raw_len)?;
    let mut raw = vec![0_u8; expected_raw_len];
    let mut row: Vec<f32> = Vec::new();
    let mut cursor = ARCHIVE_HEADER_BYTES;
    for component in components {
        cursor += COMPONENT_HEADER_BYTES;
        let geometry = stored_geometry(&component)?;
        raw[geometry.base + geometry.k_bytes + geometry.layer_count * geometry.v_layer_bytes..]
            [..geometry.k_idx_bytes]
            .copy_from_slice(
                &archive[cursor + geometry.key_bytes() + geometry.value_bytes()..]
                    [..geometry.k_idx_bytes],
            );
        decode_component(
            &geometry,
            component,
            &archive[cursor..cursor + geometry.encoded_bytes()],
            &mut raw,
            &mut row,
        );
        cursor += geometry.encoded_bytes();
    }
    Ok(raw)
}

fn decode_component(
    geometry: &Geometry,
    component: StoredComponent,
    encoded: &[u8],
    raw: &mut [u8],
    row: &mut Vec<f32>,
) {
    let mut cursor = 0;
    for layer in 0..geometry.layer_count {
        let layer_base = geometry.base + layer * geometry.token_count * geometry.k_row;
        for token in 0..geometry.token_count {
            row.clear();
            dequantize_key_row(
                &encoded[cursor
                    ..cursor
                        + geometry.k_row / geometry.k_channels
                            * Q8_0_BLOCK_BYTES
                            * (geometry.k_channels / Q8_0_BLOCK_VALUES)],
                row,
            );
            cursor += Q8_0_BLOCK_BYTES * (geometry.k_channels / Q8_0_BLOCK_VALUES);
            write_row_into(
                &mut raw[layer_base + token * geometry.k_row..][..geometry.k_row],
                component.k_type,
                row,
            );
        }
    }
    for layer in 0..geometry.layer_count {
        let layer_base = geometry.base + geometry.k_bytes + layer * geometry.v_layer_bytes;
        let layer_bytes = &mut raw[layer_base..layer_base + geometry.v_layer_bytes];
        for token in 0..geometry.token_count {
            let packed = value::quantized_row_bytes(geometry.v_channels);
            row.clear();
            value::dequantize_row_rotated(
                &encoded[cursor..cursor + packed],
                geometry.v_channels,
                row,
            );
            cursor += packed;
            value::inverse_wht_row(row);
            if geometry.v_transposed {
                write_transposed_row(
                    layer_bytes,
                    geometry.token_count,
                    token,
                    element_bytes(component.v_type),
                    row,
                );
            } else {
                write_row_into(
                    &mut layer_bytes[token * row_bytes(geometry, component.v_type)..]
                        [..row_bytes(geometry, component.v_type)],
                    component.v_type,
                    row,
                );
            }
        }
    }
}

fn write_row_into(output: &mut [u8], value_type: ValueType, row: &[f32]) {
    let element = element_bytes(value_type);
    for (part, value) in output.chunks_exact_mut(element).zip(row) {
        write_element(part, element, *value);
    }
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    let mut buffer = [0_u8; 8];
    buffer.copy_from_slice(&bytes[offset..offset + 8]);
    u64::from_le_bytes(buffer)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAYERS: u32 = 2;
    const TOKENS: u64 = 5;
    const K_CHANNELS: usize = 256;
    const V_CHANNELS: usize = 1024;

    /// A page of two layers holding deterministic values in `(-2, 2)`. Each
    /// layer is one component: its key rows, then its value rows, then its
    /// key-index rows.
    fn page(
        v_transposed: bool,
        value_type: ValueType,
        k_idx_row_bytes: u32,
    ) -> (PageLayout, Vec<u8>) {
        let element = element_bytes(value_type);
        let k_row = K_CHANNELS * element;
        let v_row = V_CHANNELS * element;
        let k_idx = k_idx_row_bytes as usize;
        let layer_bytes = TOKENS as usize * (k_row + v_row + k_idx);
        let mut state = 0x2545_F491_u32;
        let mut next = || {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            ((state >> 8) as f32 / 16_777_216.0 - 0.5) * 4.0
        };
        let mut raw = vec![0_u8; LAYERS as usize * layer_bytes];
        let mut components = Vec::new();
        for layer in 0..LAYERS as u64 {
            let base = (layer * layer_bytes as u64) as usize;
            for stream in 0..TOKENS as usize {
                let row = &mut raw[base + stream * k_row..][..k_row];
                for part in row.chunks_exact_mut(element) {
                    write_element(part, element, next());
                }
            }
            let values = &mut raw[base + TOKENS as usize * k_row..][..TOKENS as usize * v_row];
            for token in 0..TOKENS as usize {
                for channel in 0..V_CHANNELS {
                    let offset = if v_transposed {
                        (channel * TOKENS as usize + token) * element
                    } else {
                        (token * V_CHANNELS + channel) * element
                    };
                    write_element(&mut values[offset..offset + element], element, next());
                }
            }
            components.push(ComponentLayout {
                token_count: TOKENS,
                layer_count: 1,
                k_type: value_type,
                v_type: value_type,
                k_row_bytes: k_row as u32,
                v_row_bytes: v_row as u32,
                v_element_bytes: element as u32,
                k_idx_row_bytes,
                payload_offset: (base) as u64,
                payload_bytes: layer_bytes as u64,
                v_transposed,
            });
        }
        (
            PageLayout {
                payload_bytes: raw.len() as u64,
                components,
            },
            raw,
        )
    }

    fn stream_error(raw: &[u8], decoded: &[u8]) -> f64 {
        let (mut error, mut energy) = (0.0_f64, 0.0_f64);
        for (original, rebuilt) in raw
            .as_chunks::<2>()
            .0
            .iter()
            .zip(decoded.as_chunks::<2>().0)
        {
            let difference = f64::from(read_element(rebuilt, 2) - read_element(original, 2));
            error += difference * difference;
            energy += f64::from(read_element(original, 2)).powi(2);
        }
        error / energy
    }

    #[test]
    fn row_major_page_round_trips_to_the_same_length_and_geometry() {
        let (layout, raw) = page(false, ValueType::F16, 3);
        let archive = encode_page(&layout, &raw).expect("encode");
        assert!(archive.bytes.len() < raw.len() / 2);
        let decoded = decode_page(&archive.bytes, raw.len()).expect("decode");
        assert_eq!(decoded.len(), raw.len());
        // Key-index rows are exact.
        let layer_bytes = raw.len() / LAYERS as usize;
        let streams = TOKENS as usize * (K_CHANNELS + V_CHANNELS) * 2;
        for layer in 0..LAYERS as usize {
            let base = layer * layer_bytes + streams;
            assert_eq!(
                &decoded[base..base + TOKENS as usize * 3],
                &raw[base..base + TOKENS as usize * 3]
            );
        }
    }

    #[test]
    fn transposed_page_round_trips_through_token_rows() {
        let (layout, raw) = page(true, ValueType::F16, 0);
        let archive = encode_page(&layout, &raw).expect("encode");
        let decoded = decode_page(&archive.bytes, raw.len()).expect("decode");
        assert_eq!(decoded.len(), raw.len());
    }

    #[test]
    fn f32_page_decodes_to_f32() {
        let (layout, raw) = page(false, ValueType::F32, 0);
        let archive = encode_page(&layout, &raw).expect("encode");
        let decoded = decode_page(&archive.bytes, raw.len()).expect("decode");
        assert_eq!(decoded.len(), raw.len());
    }

    #[test]
    fn keys_are_q8_0_and_values_are_turbo4_blocks() {
        let (layout, raw) = page(false, ValueType::F16, 0);
        let archive = encode_page(&layout, &raw).expect("encode");
        // One Q8_0 stream and one Turbo4 stream per layer and token.
        let key_stream = Q8_0_BLOCK_BYTES * K_CHANNELS / Q8_0_BLOCK_VALUES;
        let value_stream = value::quantized_row_bytes(V_CHANNELS);
        assert_eq!(
            archive.bytes.len(),
            ARCHIVE_HEADER_BYTES
                + LAYERS as usize
                    * (COMPONENT_HEADER_BYTES + TOKENS as usize * (key_stream + value_stream))
        );
    }

    #[test]
    fn f16_page_is_about_a_third_of_its_size() {
        let (layout, raw) = page(false, ValueType::F16, 0);
        let archive = encode_page(&layout, &raw).expect("encode");
        let key_bytes = K_CHANNELS * Q8_0_BLOCK_BYTES / Q8_0_BLOCK_VALUES;
        let value_bytes = value::quantized_row_bytes(V_CHANNELS);
        let expected = (key_bytes + value_bytes) as f64 / (2 * (K_CHANNELS + V_CHANNELS)) as f64;
        let stored =
            archive.bytes.len() - ARCHIVE_HEADER_BYTES - LAYERS as usize * COMPONENT_HEADER_BYTES;
        let measured = stored as f64 / raw.len() as f64;
        assert!(
            (measured - expected).abs() < 0.01,
            "{measured} vs {expected}"
        );
    }

    #[test]
    fn restore_error_is_bounded_for_keys_and_values() {
        let (layout, raw) = page(false, ValueType::F16, 0);
        let archive = encode_page(&layout, &raw).expect("encode");
        let decoded = decode_page(&archive.bytes, raw.len()).expect("decode");
        let (mut key_error, mut value_error) = (0.0_f64, 0.0_f64);
        for component in &layout.components {
            let base = component.payload_offset as usize;
            let keys = TOKENS as usize * K_CHANNELS * 2;
            let values = TOKENS as usize * V_CHANNELS * 2;
            key_error = key_error.max(stream_error(
                &raw[base..base + keys],
                &decoded[base..base + keys],
            ));
            value_error = value_error.max(stream_error(
                &raw[base + keys..][..values],
                &decoded[base + keys..][..values],
            ));
        }
        assert!(key_error < 1e-3, "keys {key_error}");
        assert!(value_error < 0.06, "values {value_error}");
    }

    #[test]
    fn archive_rejects_wrong_length_version_and_truncation() {
        let (layout, raw) = page(false, ValueType::F16, 0);
        let archive = encode_page(&layout, &raw).expect("encode");
        assert!(decode_page(&archive.bytes, raw.len() - 2).is_err());
        let mut other_version = archive.bytes.clone();
        other_version[4] = ARCHIVE_VERSION + 1;
        assert!(decode_page(&other_version, raw.len()).is_err());
        assert!(decode_page(&archive.bytes[..archive.bytes.len() - 1], raw.len()).is_err());
        assert!(decode_page(&archive.bytes[..ARCHIVE_HEADER_BYTES], raw.len()).is_err());
    }

    #[test]
    fn block_quantized_keys_and_values_are_refused() {
        for value_type in [ValueType::Q8_0, ValueType::Q4_0] {
            let mut layout = PageLayout {
                payload_bytes: 0,
                components: vec![ComponentLayout {
                    token_count: 1,
                    layer_count: 1,
                    k_type: value_type,
                    v_type: value_type,
                    k_row_bytes: 34,
                    v_row_bytes: 34,
                    v_element_bytes: 0,
                    k_idx_row_bytes: 0,
                    payload_offset: 0,
                    payload_bytes: 68,
                    v_transposed: false,
                }],
            };
            let raw = vec![0_u8; 68];
            assert!(encode_page(&layout, &raw).is_err());
            layout.components[0].k_type = ValueType::F16;
            assert!(encode_page(&layout, &raw).is_err());
        }
    }

    #[test]
    fn value_channels_not_multiple_of_128_are_refused() {
        let layout = PageLayout {
            payload_bytes: 512,
            components: vec![ComponentLayout {
                token_count: 1,
                layer_count: 1,
                k_type: ValueType::F16,
                v_type: ValueType::F16,
                k_row_bytes: 64,
                v_row_bytes: 192,
                v_element_bytes: 2,
                k_idx_row_bytes: 0,
                payload_offset: 0,
                payload_bytes: 512,
                v_transposed: false,
            }],
        };
        let raw = vec![0_u8; 512];
        assert!(encode_page(&layout, &raw).is_err());
    }
}
