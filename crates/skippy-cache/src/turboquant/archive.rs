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

use super::layers::Geometry;
use super::layers::Q8_0_BLOCK_VALUES;
use super::value;
use super::{layers, parallel, samples::element_bytes};
use crate::cachegen::archive::{ComponentLayout, PageLayout, ValueType};

pub const ARCHIVE_MAGIC: [u8; 4] = *b"TQK1";
pub const ARCHIVE_VERSION: u8 = 1;
pub const ARCHIVE_HEADER_BYTES: usize = 16;
const COMPONENT_HEADER_BYTES: usize = 64;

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

/// Encodes one complete KV page. Every key and value row must be F16 or F32;
/// values may be stored transposed by the runtime, keys never is. The layers
/// of every component are converted in parallel; the archive does not depend
/// on how the work is divided.
pub fn encode_page(layout: &PageLayout, raw: &[u8]) -> Result<TurboQuantArchive> {
    ensure!(
        layout.components.is_empty() || layout.payload_bytes as usize == raw.len(),
        "TurboQuant page layout does not describe the page"
    );
    let geometries: Vec<Geometry> = layout
        .components
        .iter()
        .map(|component| geometry(component, raw))
        .collect::<Result<_>>()?;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&ARCHIVE_MAGIC);
    bytes.extend_from_slice(&[
        ARCHIVE_VERSION,
        ARCHIVE_HEADER_BYTES as u8,
        component_count(layout)?,
        0,
    ]);
    bytes.extend_from_slice(&layout.payload_bytes.to_le_bytes());

    // Every component header is followed by its body: the key streams of all
    // layers, then the value streams, then the key-index rows verbatim.
    let mut bodies = Vec::with_capacity(geometries.len());
    for (component, geometry) in layout.components.iter().zip(&geometries) {
        bodies.push(bytes.len() + COMPONENT_HEADER_BYTES);
        bytes.extend_from_slice(&component_header(geometry, component));
        bytes.resize(bytes.len() + geometry.encoded_bytes(), 0);
    }
    for (body, geometry) in bodies.iter().zip(&geometries) {
        let source =
            geometry.base + geometry.k_bytes + geometry.layer_count * geometry.v_layer_bytes;
        let target = body + geometry.key_bytes() + geometry.value_bytes();
        bytes[target..target + geometry.k_idx_bytes]
            .copy_from_slice(&raw[source..source + geometry.k_idx_bytes]);
    }

    // Layers are independent, so each is encoded by whichever worker takes it.
    // Key ranges are listed before value ranges so the parts stay in order.
    let mut plans = Vec::new();
    let mut ranges = Vec::new();
    for (component, (body, geometry)) in bodies.iter().zip(&geometries).enumerate() {
        for layer in 0..geometry.layer_count {
            let start = body + layer * geometry.encoded_layer_key_bytes();
            ranges.push(start..start + geometry.encoded_layer_key_bytes());
            plans.push(EncodeLayer {
                geometry: *geometry,
                k_type: layout.components[component].k_type,
                v_type: layout.components[component].v_type,
                layer,
                body: *body,
            });
        }
    }
    let value_parts_at = ranges.len();
    for plan in &plans {
        let body = plan.body;
        if plan.geometry.has_values() {
            let start = body
                + plan.geometry.key_bytes()
                + plan.layer * plan.geometry.encoded_layer_value_bytes();
            ranges.push(start..start + plan.geometry.encoded_layer_value_bytes());
        }
    }
    let mut parts = parallel::split_disjoint(&mut bytes, &ranges);
    let (parts, value_range_parts) = parts.split_at_mut(value_parts_at);
    let mut value_parts = value_range_parts.iter_mut();
    let mut plans = plans.into_iter();
    let mut jobs = Vec::with_capacity(plans.len());
    for out_keys in parts.iter_mut() {
        let plan = plans.next().expect("a plan per key part");
        let out_values = plan.geometry.has_values().then(|| {
            &mut **value_parts
                .next()
                .expect("an encoded part per layer with values")
        });
        jobs.push(EncodeJob {
            plan,
            out_keys,
            out_values,
        });
    }
    parallel::run(jobs, |job| {
        let out_values = job.out_values.unwrap_or(&mut []);
        layers::encode_layer(
            &job.plan.geometry,
            job.plan.k_type,
            job.plan.v_type,
            job.plan.layer,
            raw,
            job.out_keys,
            out_values,
        );
    });
    Ok(TurboQuantArchive { bytes })
}

/// One layer of a component queued for encoding.
struct EncodeLayer {
    geometry: Geometry,
    k_type: ValueType,
    v_type: ValueType,
    layer: usize,
    /// Offset of the component's encoded body.
    body: usize,
}

/// A layer and the encoded parts it is written to.
struct EncodeJob<'parts> {
    plan: EncodeLayer,
    out_keys: &'parts mut [u8],
    /// `None` when the component has no value stream.
    out_values: Option<&'parts mut [u8]>,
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
    validate_key_channels(k_channels)?;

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
        validate_value_channels(v_channels)?;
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

fn validate_key_channels(channels: usize) -> Result<()> {
    ensure!(
        channels > 0 && channels.is_multiple_of(Q8_0_BLOCK_VALUES),
        "key channels must be a positive multiple of {Q8_0_BLOCK_VALUES}"
    );
    Ok(())
}

fn validate_value_channels(channels: usize) -> Result<()> {
    ensure!(
        channels > 0 && channels.is_multiple_of(value::QK_TURBO4),
        "value channels must be a positive multiple of {}",
        value::QK_TURBO4
    );
    Ok(())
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
    v_row: usize,
    k_channels: usize,
    v_channels: usize,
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
    ensure!(
        archive[7] == 0,
        "TurboQuant archive header is not zero-filled"
    );
    let payload_bytes = usize::try_from(read_u64(archive, 8))
        .context("TurboQuant archive payload length exceeds usize")?;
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
        let key_bytes = usize::try_from(read_u64(header, 40))
            .context("TurboQuant component key bytes exceed usize")?;
        let value_bytes = usize::try_from(read_u64(header, 48))
            .context("TurboQuant component value bytes exceed usize")?;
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
            v_row: read_u32(header, 12) as usize,
            k_channels,
            v_channels: read_u32(header, 56) as usize,
            k_idx_row,
            key_bytes,
            value_bytes,
            has_values: flags & COMPONENT_FLAG_HAS_V != 0,
            v_transposed: flags & COMPONENT_FLAG_V_TRANSPOSED != 0,

            payload_offset: usize::try_from(read_u64(header, 24))
                .context("TurboQuant component payload offset exceeds usize")?,
            payload_bytes: usize::try_from(read_u64(header, 32))
                .context("TurboQuant component payload bytes exceed usize")?,
            k_type: type_from_code(header[20])?,
            v_type: type_from_code(header[21])?,
        };
        ensure!(
            component.token_count > 0 && component.layer_count > 0,
            "TurboQuant component has no tokens or layers"
        );
        let geometry = stored_geometry(&component)?;
        ensure!(
            geometry.key_bytes() == component.key_bytes
                && geometry.value_bytes() == component.value_bytes,
            "TurboQuant component sizes disagree with its geometry"
        );
        let stored = geometry.encoded_bytes();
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
        ensure!(
            component.payload_offset == covered,
            "TurboQuant components are not in page order"
        );
        covered = covered
            .checked_add(component.payload_bytes)
            .context("TurboQuant page size overflow")?;
    }
    ensure!(
        covered == payload_bytes,
        "TurboQuant components do not cover the page"
    );
    Ok(components)
}

fn stored_geometry(component: &StoredComponent) -> Result<Geometry> {
    let expected_k_row = component
        .k_channels
        .checked_mul(element_bytes(component.k_type))
        .context("TurboQuant key row size overflow")?;
    ensure!(
        component.k_row == expected_k_row,
        "TurboQuant key row is not whole elements"
    );
    validate_key_channels(component.k_channels)?;
    let rows = component
        .layer_count
        .checked_mul(component.token_count)
        .context("TurboQuant row count overflow")?;
    let k_bytes = rows
        .checked_mul(component.k_row)
        .context("TurboQuant key stream size overflow")?;
    let k_idx_bytes = rows
        .checked_mul(component.k_idx_row)
        .context("TurboQuant key-index stream size overflow")?;
    let remaining = component
        .payload_bytes
        .checked_sub(k_bytes)
        .and_then(|value| value.checked_sub(k_idx_bytes))
        .context("TurboQuant component is shorter than its key stream")?;

    let v_channels = if component.has_values {
        ensure!(
            remaining.is_multiple_of(rows),
            "TurboQuant value stream is not whole rows"
        );
        let v_row = remaining / rows;
        ensure!(
            v_row.is_multiple_of(element_bytes(component.v_type)),
            "TurboQuant value row is not whole elements"
        );
        let channels = v_row / element_bytes(component.v_type);
        validate_value_channels(channels)?;
        ensure!(
            component.v_channels == channels,
            "TurboQuant component value channels disagree with its stream"
        );
        if !component.v_transposed {
            ensure!(
                component.v_row == v_row,
                "TurboQuant component value row disagrees with its stream"
            );
        }
        channels
    } else {
        ensure!(
            remaining == 0,
            "TurboQuant component has bytes beyond its key stream"
        );
        ensure!(
            component.v_row == 0 && component.v_channels == 0,
            "TurboQuant key-only component declares value geometry"
        );
        0
    };
    ensure!(
        !component.has_values || remaining.is_multiple_of(rows),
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

/// Validates a TurboQuant archive against both its internal framing and the
/// target runtime [`PageLayout`] (component counts, dimensions, dtypes, and
/// transpose flags) so a descriptor-mismatched archive with the same byte
/// length cannot import silently.
pub fn validate_archive_layout(archive: &[u8], layout: &PageLayout) -> Result<()> {
    let expected_raw_len =
        usize::try_from(layout.payload_bytes).context("TurboQuant page length exceeds usize")?;
    let components = validate_archive_components(archive, expected_raw_len)?;
    ensure!(
        components.len() == layout.components.len(),
        "TurboQuant archive component count {} disagrees with layout {}",
        components.len(),
        layout.components.len()
    );
    for (stored, expected) in components.iter().zip(&layout.components) {
        let expected_tokens =
            usize::try_from(expected.token_count).context("component token_count exceeds usize")?;
        let expected_offset = usize::try_from(expected.payload_offset)
            .context("component payload_offset exceeds usize")?;
        let expected_bytes = usize::try_from(expected.payload_bytes)
            .context("component payload_bytes exceeds usize")?;
        ensure!(
            stored.token_count == expected_tokens
                && stored.layer_count == expected.layer_count as usize
                && stored.k_row == expected.k_row_bytes as usize
                && stored.v_row == expected.v_row_bytes as usize
                && stored.k_idx_row == expected.k_idx_row_bytes as usize
                && stored.v_transposed == expected.v_transposed
                && stored.payload_offset == expected_offset
                && stored.payload_bytes == expected_bytes
                && stored.k_type == expected.k_type,
            "TurboQuant archive component disagrees with runtime KV page descriptor"
        );
        if stored.has_values {
            ensure!(
                stored.v_type == expected.v_type,
                "TurboQuant archive value dtype disagrees with runtime KV page descriptor"
            );
            if stored.v_transposed {
                ensure!(
                    expected.v_element_bytes as usize == element_bytes(expected.v_type),
                    "TurboQuant transposed value element size disagrees with descriptor"
                );
            }
        }
    }
    Ok(())
}

/// Decodes a valid archive into the page bytes of the layout it was encoded
/// with. The layers of every component are decoded in parallel; the result
/// does not depend on how the work is divided.
pub fn decode_page(archive: &[u8], expected_raw_len: usize) -> Result<Vec<u8>> {
    let components = validate_archive_components(archive, expected_raw_len)?;
    decode_window(archive, &components, 0, usize::MAX)
}

/// Decodes the rows of `token_count` tokens from `token_start` in every layer
/// into a page holding only those rows, laid out as a page of that token range.
pub fn decode_page_tokens(
    archive: &[u8],
    expected_raw_len: usize,
    token_start: usize,
    token_count: usize,
) -> Result<Vec<u8>> {
    let components = validate_archive_components(archive, expected_raw_len)?;
    ensure!(token_count > 0, "TurboQuant decode needs a token");
    decode_window(archive, &components, token_start, token_count)
}

/// Decodes the rows of `token_count` tokens after `token_start`, capped at the
/// stored tokens; `usize::MAX` decodes every row of the page.
fn decode_window(
    archive: &[u8],
    components: &[StoredComponent],
    token_start: usize,
    token_count: usize,
) -> Result<Vec<u8>> {
    // Geometry of the rows written to the output page, per component.
    let mut pages = Vec::with_capacity(components.len());
    let mut stored: Vec<Geometry> = Vec::with_capacity(components.len());
    let mut raw_len = 0;
    for component in components {
        ensure!(
            token_start < component.token_count,
            "TurboQuant decode starts past the last token"
        );
        let count = token_count.min(component.token_count - token_start);
        let geometry = stored_geometry(component)?;
        let value_bytes = geometry.v_layer_bytes / geometry.token_count * count;
        let k_idx_bytes = geometry.layer_count * count * component.k_idx_row;
        let page = Geometry {
            base: raw_len,
            token_count: count,
            k_bytes: geometry.layer_count * count * geometry.k_row,
            k_idx_bytes,
            v_layer_bytes: if component.has_values { value_bytes } else { 0 },
            ..geometry
        };
        raw_len += page.k_bytes + page.layer_count * page.v_layer_bytes + page.k_idx_bytes;
        stored.push(geometry);
        pages.push(page);
    }
    let mut raw = vec![0_u8; raw_len];

    let mut plans = Vec::new();
    let mut page_ranges = Vec::new();
    let mut cursor = ARCHIVE_HEADER_BYTES;
    for ((component, stored), page) in components.iter().zip(stored).zip(&pages) {
        let body = cursor + COMPONENT_HEADER_BYTES;
        let count = page.token_count;
        for layer in 0..page.layer_count {
            let keys_at = body + layer * stored.encoded_layer_key_bytes();
            let keys_at = keys_at + token_start * stored.encoded_key_row_bytes();
            let values_at = body + stored.key_bytes() + layer * stored.encoded_layer_value_bytes();
            let values_at = values_at + token_start * stored.encoded_value_row_bytes();
            plans.push(DecodeLayer {
                geometry: *page,
                k_type: component.k_type,
                v_type: component.v_type,
                encoded_keys: &archive[keys_at..keys_at + count * stored.encoded_key_row_bytes()],
                encoded_values: stored.has_values().then(|| {
                    &archive[values_at..values_at + count * stored.encoded_value_row_bytes()]
                }),
            });
            page_ranges.push(page.page_key_range(layer));
            if let Some(range) = page.page_value_range(layer) {
                page_ranges.push(range);
            }
        }
        // Key-index rows are stored verbatim after the value stream.
        if component.k_idx_row != 0 {
            let source = body + stored.key_bytes() + stored.value_bytes();
            let rows = count * component.k_idx_row;
            let target = page.base + page.k_bytes + page.layer_count * page.v_layer_bytes;
            for layer in 0..page.layer_count {
                let from = source
                    + layer * component.token_count * component.k_idx_row
                    + token_start * component.k_idx_row;
                raw[target + layer * rows..target + (layer + 1) * rows]
                    .copy_from_slice(&archive[from..from + rows]);
            }
        }
        cursor = body + stored.encoded_bytes();
    }
    let parts = parallel::split_disjoint(&mut raw, &page_ranges);
    // Each layer has a key range followed by an optional value range.
    let mut jobs = Vec::with_capacity(plans.len());
    let mut ranges = parts.into_iter();
    for plan in plans {
        let out_keys = ranges.next().expect("a page part per key range");
        let out_values = if plan.geometry.has_values() {
            Some(ranges.next().expect("a page part per value range"))
        } else {
            None
        };
        jobs.push(DecodeJob {
            plan,
            out_keys,
            out_values,
        });
    }
    debug_assert!(ranges.next().is_none());
    parallel::run(jobs, |job| {
        let (encoded_values, out_values) = match (job.plan.encoded_values, job.out_values) {
            (Some(encoded), Some(out)) => (encoded, out),
            // A component without values has neither stream.
            (None, _) | (_, None) => (&[][..], &mut [][..]),
        };
        layers::decode_layer(
            &job.plan.geometry,
            job.plan.k_type,
            job.plan.v_type,
            job.plan.encoded_keys,
            encoded_values,
            job.out_keys,
            out_values,
        );
    });
    Ok(raw)
}

/// One layer of a component, with the encoded streams it is decoded from.
struct DecodeLayer<'a> {
    geometry: Geometry,
    k_type: ValueType,
    v_type: ValueType,
    encoded_keys: &'a [u8],
    /// `None` when the component has no value stream.
    encoded_values: Option<&'a [u8]>,
}

/// A layer's encoded streams and the page parts they decode into.
struct DecodeJob<'a, 'parts> {
    plan: DecodeLayer<'a>,
    out_keys: &'parts mut [u8],
    /// `None` when the component has no value stream.
    out_values: Option<&'parts mut [u8]>,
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
    use super::layers::Q8_0_BLOCK_BYTES;
    use super::*;
    use crate::turboquant::samples::read_element;
    use skippy_protocol::binary::f32_to_f16_bits;

    /// Writes one sample of a fixture page.
    fn write_element(output: &mut [u8], element: usize, value: f32) {
        match element {
            2 => output[..2].copy_from_slice(&f32_to_f16_bits(value).to_le_bytes()),
            _ => output[..4].copy_from_slice(&value.to_le_bytes()),
        }
    }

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
    fn token_window_decodes_to_the_rows_of_the_full_page() {
        const ROW: usize = K_CHANNELS * 2;
        const VALUE_ROW: usize = V_CHANNELS * 2;
        const K_IDX: usize = 3;
        for v_transposed in [false, true] {
            let (layout, raw) = page(v_transposed, ValueType::F16, K_IDX as u32);
            let archive = encode_page(&layout, &raw).expect("encode");
            let bytes = archive.bytes.as_slice();
            let full = decode_page(bytes, raw.len()).expect("decode");
            assert_eq!(
                decode_page_tokens(bytes, raw.len(), 0, usize::MAX).expect("whole range"),
                full,
                "v_transposed {v_transposed}"
            );
            let (start, count) = (2_usize, 3_usize);
            let window = decode_page_tokens(bytes, raw.len(), start, count).expect("token window");
            let tokens = TOKENS as usize;
            let layer = tokens * (ROW + VALUE_ROW + K_IDX);
            let window_layer = count * (ROW + VALUE_ROW + K_IDX);
            assert_eq!(window.len(), raw.len() / layer * window_layer);
            for base in (0..raw.len()).step_by(layer) {
                let rows = &full[base..base + layer];
                let window_rows = &window[base / layer * window_layer..][..window_layer];
                for i in 0..count {
                    let token = start + i;
                    assert_eq!(&window_rows[i * ROW..][..ROW], &rows[token * ROW..][..ROW]);
                    let keys_at = tokens * (ROW + VALUE_ROW) + token * K_IDX;
                    assert_eq!(
                        &window_rows[count * (ROW + VALUE_ROW) + i * K_IDX..][..K_IDX],
                        &rows[keys_at..][..K_IDX]
                    );
                }
                let values = &rows[tokens * ROW..][..tokens * VALUE_ROW];
                let window_values = &window_rows[count * ROW..][..count * VALUE_ROW];
                let columns = v_transposed.then_some((tokens, count));
                for (index, rebuilt) in window_values.as_chunks::<2>().0.iter().enumerate() {
                    let offset = match columns {
                        // channel x tokens: row `index / count`, token `index % count`.
                        Some((tokens, count)) => {
                            ((index / count) * tokens + start + index % count) * 2
                        }
                        None => start * VALUE_ROW + index * 2,
                    };
                    assert_eq!(
                        rebuilt,
                        &values[offset..][..2],
                        "v_transposed {v_transposed}"
                    );
                }
            }
        }
    }

    #[test]
    fn token_window_outside_the_page_is_refused() {
        let (layout, raw) = page(false, ValueType::F16, 0);
        let archive = encode_page(&layout, &raw).expect("encode");
        let bytes = archive.bytes.as_slice();
        assert!(decode_page_tokens(bytes, raw.len(), TOKENS as usize, 1).is_err());
        assert!(decode_page_tokens(bytes, raw.len(), 0, 0).is_err());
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
    fn key_only_page_round_trips_with_exact_indices() {
        let (mut layout, mut raw) = page(false, ValueType::F16, 0);
        layout.components.truncate(1);
        let component = &mut layout.components[0];
        let keys = TOKENS as usize * component.k_row_bytes as usize;
        raw.truncate(keys);
        raw.extend_from_slice(&[1, 2, 3, 4, 5]);
        component.v_row_bytes = 0;
        component.k_idx_row_bytes = 1;
        component.payload_bytes = raw.len() as u64;
        layout.payload_bytes = raw.len() as u64;

        let archive = encode_page(&layout, &raw).expect("encode");
        let decoded = decode_page(&archive.bytes, raw.len()).expect("decode");
        assert!(stream_error(&raw[..keys], &decoded[..keys]) < 1e-3);
        assert_eq!(decoded[keys..], raw[keys..]);
    }

    #[test]
    fn archive_rejects_partial_blocks_before_decoding() {
        let (layout, raw) = page(false, ValueType::F16, 0);
        let mut bytes = encode_page(&layout, &raw).expect("encode").bytes;
        let header = ARCHIVE_HEADER_BYTES;
        for (keys, values) in [(0_u32, 0_u32), (16, 0), (32, 64)] {
            let len = u64::from(keys + values) * 2;
            bytes.truncate(header + COMPONENT_HEADER_BYTES + (keys / 32 * 34) as usize);
            bytes[6] = 1;
            bytes[8..16].copy_from_slice(&len.to_le_bytes());
            let fields = &mut bytes[header..header + COMPONENT_HEADER_BYTES];
            fields[0..4].copy_from_slice(&1_u32.to_le_bytes());
            fields[8..12].copy_from_slice(&(keys * 2).to_le_bytes());
            fields[12..16].copy_from_slice(&(values * 2).to_le_bytes());
            fields[22] = if values == 0 { 0 } else { COMPONENT_FLAG_HAS_V };
            fields[32..40].copy_from_slice(&len.to_le_bytes());
            fields[40..48].copy_from_slice(&(u64::from(keys / 32) * 34).to_le_bytes());
            fields[48..56].fill(0);
            fields[60..64].copy_from_slice(&keys.to_le_bytes());
            assert!(validate_archive(&bytes, len as usize).is_err());
            assert!(decode_page(&bytes, len as usize).is_err());
        }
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
