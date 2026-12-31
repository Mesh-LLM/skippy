use crate::native_timing::native_call;
use std::ptr;

use anyhow::{Result, bail, ensure};
use skippy_cache::cachegen::archive::{
    CacheGenArchive, ComponentLayout, PageLayout, RecordKind, ValidatedArchive, ValueType,
    decode_page, encode_page, validate_archive,
};
use skippy_ffi::{CacheGenRecordV1, KvPageChunk, KvPageDesc as RawKvPageDesc};

use crate::error::{KvArchiveCodecKind, KvArchiveDecodeError, ensure_ok, free_error};
use crate::session::StageSession;
use crate::{
    CheckpointShape, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0,
    KV_PAGE_FLAG_V_TRANSPOSED,
};

/// Fewest tokens a TurboQuant restore imports at a time. Smaller ranges
/// overlap more of the decode with the import, at the cost of an import call
/// and its cell scan per range.
const TURBOQUANT_IMPORT_MIN_TOKENS: usize = 1024;

/// Most ranges a TurboQuant restore is divided into, so a long prefix does not
/// pay the per-import cost for every `TURBOQUANT_IMPORT_MIN_TOKENS`.
const TURBOQUANT_IMPORT_MAX_RANGES: usize = 32;

/// One stage checkpoint, built to the stage's [`CheckpointShape`]: a hybrid
/// checkpoint cannot be built without both its KV page and its recurrent state.
#[derive(Debug, Clone, Copy)]
pub enum CheckpointParts<'a> {
    Attention {
        desc: &'a RuntimeKvPageDesc,
        page: &'a [u8],
    },
    Recurrent {
        state: &'a [u8],
    },
    AttentionAndRecurrent {
        desc: &'a RuntimeKvPageDesc,
        page: &'a [u8],
        state: &'a [u8],
    },
}

impl<'a> CheckpointParts<'a> {
    /// Fit exported components to a shape. A part the shape needs and the
    /// export lacks, or one it does not need, is an error, not a quieter restore.
    pub fn fit(
        shape: CheckpointShape,
        page: Option<(&'a RuntimeKvPageDesc, &'a [u8])>,
        state: &'a [u8],
    ) -> Result<Self> {
        Ok(match (shape, page, state.is_empty()) {
            (CheckpointShape::Attention, Some((desc, page)), true) => {
                Self::Attention { desc, page }
            }
            (CheckpointShape::Recurrent, None, false) => Self::Recurrent { state },
            (CheckpointShape::AttentionAndRecurrent, Some((desc, page)), false) => {
                Self::AttentionAndRecurrent { desc, page, state }
            }
            (shape, page, no_state) => bail!(
                "a {shape:?} checkpoint cannot be built from {} and {}",
                if page.is_some() {
                    "a KV page"
                } else {
                    "no KV page"
                },
                if no_state {
                    "no recurrent state"
                } else {
                    "recurrent state"
                },
            ),
        })
    }

    fn page(&self) -> Option<(&'a RuntimeKvPageDesc, &'a [u8])> {
        match *self {
            Self::Attention { desc, page } | Self::AttentionAndRecurrent { desc, page, .. } => {
                Some((desc, page))
            }
            Self::Recurrent { .. } => None,
        }
    }

    fn state(&self) -> &'a [u8] {
        match *self {
            Self::Recurrent { state } | Self::AttentionAndRecurrent { state, .. } => state,
            Self::Attention { .. } => &[],
        }
    }
}

/// Encode one complete runtime KV page into the portable CacheGen archive
/// consumed directly by the native device import ABI.
pub fn encode_cachegen_kv_page(desc: &RuntimeKvPageDesc, raw: &[u8]) -> Result<CacheGenArchive> {
    desc.validate_payload(raw.len())?;
    encode_page(&archive_page_layout(desc, cachegen_value_type)?, raw)
}

fn kv_archive_decode_err(
    codec: KvArchiveCodecKind,
    error: impl Into<anyhow::Error>,
) -> anyhow::Error {
    anyhow::Error::new(KvArchiveDecodeError::new(codec, error.into()))
}

fn validate_archive_payload_len(
    desc: &RuntimeKvPageDesc,
    codec: KvArchiveCodecKind,
) -> Result<usize> {
    let raw_len =
        usize::try_from(desc.payload_bytes).map_err(|err| kv_archive_decode_err(codec, err))?;
    desc.validate_payload(raw_len)
        .map_err(|err| kv_archive_decode_err(codec, err))?;
    Ok(raw_len)
}

enum TurboQuantImportPlan {
    Composite {
        raw_len: usize,
    },
    Windowed {
        raw_len: usize,
        token_count: usize,
        range: usize,
    },
}

fn prepare_turboquant_import_plan(desc: &RuntimeKvPageDesc) -> Result<TurboQuantImportPlan> {
    let raw_len = validate_archive_payload_len(desc, KvArchiveCodecKind::TurboQuant)?;
    if desc.component_count != 0 {
        return Ok(TurboQuantImportPlan::Composite { raw_len });
    }
    if desc.token_count == 0 {
        return Err(kv_archive_decode_err(
            KvArchiveCodecKind::TurboQuant,
            anyhow::anyhow!("turboquant kv page descriptor has zero token_count"),
        ));
    }
    desc.token_start
        .checked_add(desc.token_count)
        .ok_or_else(|| {
            kv_archive_decode_err(
                KvArchiveCodecKind::TurboQuant,
                anyhow::anyhow!(
                    "turboquant kv page descriptor token_start + token_count overflows u64"
                ),
            )
        })?;
    let token_count = usize::try_from(desc.token_count)
        .map_err(|err| kv_archive_decode_err(KvArchiveCodecKind::TurboQuant, err))?;
    let range = token_count
        .div_ceil(TURBOQUANT_IMPORT_MAX_RANGES)
        .max(TURBOQUANT_IMPORT_MIN_TOKENS)
        .min(token_count);
    Ok(TurboQuantImportPlan::Windowed {
        raw_len,
        token_count,
        range,
    })
}

fn decode_turboquant_composite_page(archive: &[u8], raw_len: usize) -> Result<Vec<u8>> {
    skippy_cache::turboquant::decode_page(archive, raw_len)
        .map_err(|err| kv_archive_decode_err(KvArchiveCodecKind::TurboQuant, err))
}

fn decode_turboquant_import_window(
    desc: &RuntimeKvPageDesc,
    archive: &[u8],
    raw_len: usize,
    token_count: usize,
    range: usize,
    start: usize,
) -> Result<(RuntimeKvPageDesc, Vec<u8>)> {
    let count = range.min(token_count - start);
    let mut window = desc.clone();
    let start_u64 = u64::try_from(start)
        .map_err(|err| kv_archive_decode_err(KvArchiveCodecKind::TurboQuant, err))?;
    window.token_start = window.token_start.checked_add(start_u64).ok_or_else(|| {
        kv_archive_decode_err(
            KvArchiveCodecKind::TurboQuant,
            anyhow::anyhow!("turboquant import window token_start overflows u64"),
        )
    })?;
    window.token_count = count as u64;
    let page = skippy_cache::turboquant::decode_page_tokens(archive, raw_len, start, count)
        .map_err(|err| kv_archive_decode_err(KvArchiveCodecKind::TurboQuant, err))?;
    window.payload_bytes = u64::try_from(page.len())
        .map_err(|err| kv_archive_decode_err(KvArchiveCodecKind::TurboQuant, err))?;
    Ok((window, page))
}

fn prepare_cachegen_import_records<'a>(
    desc: &RuntimeKvPageDesc,
    archive: &'a [u8],
    session_token_count: u64,
) -> Result<(ValidatedArchive<'a>, Vec<CacheGenRecordV1>)> {
    let raw_len = validate_archive_payload_len(desc, KvArchiveCodecKind::CacheGen)?;
    if desc.codec == skippy_ffi::KV_PAGE_CODEC_ISWA_COMPOSITE_V1 && session_token_count != 0 {
        anyhow::bail!("composite ISWA CacheGen page import requires a fresh session");
    }
    let validated = validate_archive(archive, raw_len)
        .map_err(|err| kv_archive_decode_err(KvArchiveCodecKind::CacheGen, err))?;
    let records = cachegen_records(&validated)
        .map_err(|err| kv_archive_decode_err(KvArchiveCodecKind::CacheGen, err))?;
    Ok((validated, records))
}

/// Scalar oracle used by correctness tooling. Serving restores call the
/// native device importer and never materialize this decoded allocation.
pub fn decode_cachegen_kv_page(desc: &RuntimeKvPageDesc, archive: &[u8]) -> Result<Vec<u8>> {
    let raw_len = validate_archive_payload_len(desc, KvArchiveCodecKind::CacheGen)?;
    decode_page(archive, raw_len)
        .map_err(|err| kv_archive_decode_err(KvArchiveCodecKind::CacheGen, err))
}

/// Encode one complete F16 or F32 runtime KV page into the TurboQuant
/// archive: Q8_0 key rows and 4-bit rotated value rows.
pub fn encode_turboquant_kv_page(
    desc: &RuntimeKvPageDesc,
    raw: &[u8],
) -> Result<skippy_cache::turboquant::TurboQuantArchive> {
    desc.validate_payload(raw.len())?;
    skippy_cache::turboquant::encode_page(&turboquant_page_layout(desc)?, raw)
}

/// Validate a TurboQuant archive against the runtime page descriptor (both
/// framing and per-component geometry, dtypes, and transpose flags).
pub fn validate_turboquant_kv_page(desc: &RuntimeKvPageDesc, archive: &[u8]) -> Result<()> {
    let raw_len = validate_archive_payload_len(desc, KvArchiveCodecKind::TurboQuant)?;
    skippy_cache::turboquant::validate_archive(archive, raw_len)
        .map_err(|err| kv_archive_decode_err(KvArchiveCodecKind::TurboQuant, err))?;
    let layout = turboquant_page_layout(desc)
        .map_err(|err| kv_archive_decode_err(KvArchiveCodecKind::TurboQuant, err))?;
    skippy_cache::turboquant::validate_archive_layout(archive, &layout)
        .map_err(|err| kv_archive_decode_err(KvArchiveCodecKind::TurboQuant, err))
}

/// Restores the page bytes a TurboQuant archive approximates. Serving
/// imports the result through the ordinary native page importer.
pub fn decode_turboquant_kv_page(desc: &RuntimeKvPageDesc, archive: &[u8]) -> Result<Vec<u8>> {
    let raw_len = validate_archive_payload_len(desc, KvArchiveCodecKind::TurboQuant)?;
    validate_turboquant_kv_page(desc, archive)?;
    decode_turboquant_composite_page(archive, raw_len)
}

fn turboquant_page_layout(desc: &RuntimeKvPageDesc) -> Result<PageLayout> {
    archive_page_layout(desc, turboquant_value_type)
}

fn turboquant_value_type(value: u32) -> Result<ValueType> {
    match value {
        GGML_TYPE_F32 => Ok(ValueType::F32),
        GGML_TYPE_F16 => Ok(ValueType::F16),
        _ => anyhow::bail!(
            "TurboQuant stores only F16 or F32 KV pages, not runtime K/V type {value}"
        ),
    }
}

/// The archive page layout of a runtime page, restricted to the value types
/// `value_type` accepts.
fn archive_page_layout(
    desc: &RuntimeKvPageDesc,
    value_type: fn(u32) -> Result<ValueType>,
) -> Result<PageLayout> {
    let components = if desc.component_count == 0 {
        vec![kv_component_layout(
            value_type,
            desc.token_count,
            desc.layer_count,
            desc.k_type,
            desc.v_type,
            desc.k_row_bytes,
            desc.v_row_bytes,
            desc.v_element_bytes,
            desc.k_idx_row_bytes,
            0,
            desc.payload_bytes,
            desc.flags,
        )?]
    } else {
        desc.components
            .iter()
            .take(desc.component_count as usize)
            .map(|component| {
                kv_component_layout(
                    value_type,
                    component.token_count,
                    component.layer_count,
                    component.k_type,
                    component.v_type,
                    component.k_row_bytes,
                    component.v_row_bytes,
                    component.v_element_bytes,
                    component.k_idx_row_bytes,
                    component.payload_offset,
                    component.payload_bytes,
                    component.flags,
                )
            })
            .collect::<Result<Vec<_>>>()?
    };
    Ok(PageLayout {
        payload_bytes: desc.payload_bytes,
        components,
    })
}

#[allow(clippy::too_many_arguments)]
fn kv_component_layout(
    value_type: fn(u32) -> Result<ValueType>,
    token_count: u64,
    layer_count: u32,
    k_type: u32,
    v_type: u32,
    k_row_bytes: u32,
    v_row_bytes: u32,
    v_element_bytes: u32,
    k_idx_row_bytes: u32,
    payload_offset: u64,
    payload_bytes: u64,
    flags: u64,
) -> Result<ComponentLayout> {
    let k_type = value_type(k_type)?;
    let v_type = if v_row_bytes == 0 && flags & KV_PAGE_FLAG_V_TRANSPOSED == 0 {
        k_type
    } else {
        value_type(v_type)?
    };
    Ok(ComponentLayout {
        token_count,
        layer_count,
        k_type,
        v_type,
        k_row_bytes,
        v_row_bytes,
        v_element_bytes,
        k_idx_row_bytes,
        payload_offset,
        payload_bytes,
        v_transposed: flags & KV_PAGE_FLAG_V_TRANSPOSED != 0,
    })
}

fn cachegen_value_type(value: u32) -> Result<ValueType> {
    match value {
        GGML_TYPE_F32 => Ok(ValueType::F32),
        GGML_TYPE_F16 => Ok(ValueType::F16),
        GGML_TYPE_Q8_0 => Ok(ValueType::Q8_0),
        GGML_TYPE_Q4_0 => Ok(ValueType::Q4_0),
        _ => anyhow::bail!("CacheGen does not support runtime K/V type {value}"),
    }
}

fn cachegen_records(validated: &ValidatedArchive<'_>) -> Result<Vec<CacheGenRecordV1>> {
    validated
        .records
        .iter()
        .map(|record| {
            Ok(CacheGenRecordV1 {
                abi_version: skippy_ffi::CACHEGEN_RECORD_V1_ABI_VERSION,
                kind: match record.kind {
                    RecordKind::CacheGen => skippy_ffi::CACHEGEN_RECORD_F16,
                    RecordKind::Exact => skippy_ffi::CACHEGEN_RECORD_EXACT,
                    RecordKind::CacheGenTransposed => skippy_ffi::CACHEGEN_RECORD_F16_TRANSPOSED,
                    RecordKind::CacheGenF32 => skippy_ffi::CACHEGEN_RECORD_F32,
                    RecordKind::CacheGenF32Transposed => skippy_ffi::CACHEGEN_RECORD_F32_TRANSPOSED,
                    RecordKind::CacheGenQ8_0 => skippy_ffi::CACHEGEN_RECORD_Q8_0,
                    RecordKind::CacheGenQ4_0 => skippy_ffi::CACHEGEN_RECORD_Q4_0,
                },
                element_bytes: record.element_bytes as u32,
                reserved0: 0,
                output_offset: record.output_offset as u64,
                decoded_bytes: record.decoded_len as u64,
                token_count: record.token_count as u64,
                token_start: record.token_start as u64,
                total_tokens: record.total_tokens as u64,
                payload: record.payload.as_ptr().cast(),
                payload_bytes: record.payload.len(),
            })
        })
        .collect()
}
use crate::{RuntimeKvPage, RuntimeKvPageDesc, Status};

/// A size query passes no output buffer, so the native call reports the
/// required byte count with either `Ok` or `BufferTooSmall`.
fn size_query_result(status: Status, error: *mut skippy_ffi::Error, bytes: usize) -> Result<u64> {
    if status != Status::BufferTooSmall && status != Status::Ok {
        ensure_ok(status, error)?;
    } else {
        free_error(error);
    }
    Ok(bytes as u64)
}

impl StageSession {
    /// Bytes [`Self::export_full_state`] would allocate, without copying state.
    pub fn full_state_size(&mut self, layer_start: i32, layer_end: i32) -> Result<u64> {
        let mut bytes = 0usize;
        let mut error = ptr::null_mut();
        let status = unsafe {
            skippy_ffi::skippy_export_full_state(
                self.raw,
                layer_start,
                layer_end,
                ptr::null_mut(),
                0,
                &mut bytes,
                &mut error,
            )
        };
        size_query_result(status, error, bytes)
    }

    /// Bytes [`Self::export_recurrent_state`] would allocate, without copying state.
    pub fn recurrent_state_size(&mut self) -> Result<u64> {
        let mut bytes = 0usize;
        let mut error = ptr::null_mut();
        let status = unsafe {
            skippy_ffi::skippy_export_recurrent_state(
                self.raw,
                ptr::null_mut(),
                0,
                &mut bytes,
                &mut error,
            )
        };
        size_query_result(status, error, bytes)
    }

    /// Bytes [`Self::export_kv_page`] would allocate, without copying state.
    pub fn kv_page_size(
        &mut self,
        layer_start: i32,
        layer_end: i32,
        token_start: u64,
        token_count: u64,
    ) -> Result<u64> {
        self.kv_page_size_query(layer_start, layer_end, token_start, token_count)
            .map(|(bytes, _)| bytes)
    }

    /// The layout [`Self::export_kv_page`] would describe, without copying
    /// state. A memory with a sliding-window cache reports
    /// [`skippy_ffi::KV_PAGE_CODEC_ISWA_COMPOSITE_V1`].
    pub fn kv_page_layout(
        &mut self,
        layer_start: i32,
        layer_end: i32,
        token_start: u64,
        token_count: u64,
    ) -> Result<RuntimeKvPageDesc> {
        self.kv_page_size_query(layer_start, layer_end, token_start, token_count)
            .map(|(_, desc)| desc.into())
    }

    fn kv_page_size_query(
        &mut self,
        layer_start: i32,
        layer_end: i32,
        token_start: u64,
        token_count: u64,
    ) -> Result<(u64, RawKvPageDesc)> {
        let mut desc = RawKvPageDesc::default();
        let mut bytes = 0usize;
        let mut error = ptr::null_mut();
        let status = unsafe {
            skippy_ffi::skippy_export_kv_page(
                self.raw,
                layer_start,
                layer_end,
                token_start,
                token_count,
                &mut desc,
                ptr::null_mut(),
                0,
                &mut bytes,
                &mut error,
            )
        };
        size_query_result(status, error, bytes).map(|bytes| (bytes, desc))
    }

    pub fn export_state(&mut self, layer_start: i32, layer_end: i32) -> Result<Vec<u8>> {
        let mut bytes = 0usize;
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_export_state(
                self.raw,
                layer_start,
                layer_end,
                ptr::null_mut(),
                0,
                &mut bytes,
                &mut error,
            ))
        };
        if status != Status::BufferTooSmall && status != Status::Ok {
            ensure_ok(status, error)?;
        } else {
            free_error(error);
        }

        let mut payload = vec![0_u8; bytes];
        let mut written = 0usize;
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_export_state(
                self.raw,
                layer_start,
                layer_end,
                payload.as_mut_ptr().cast(),
                payload.len(),
                &mut written,
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
        payload.truncate(written);
        Ok(payload)
    }

    pub fn import_state(&mut self, layer_start: i32, layer_end: i32, input: &[u8]) -> Result<()> {
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_import_state(
                self.raw,
                layer_start,
                layer_end,
                input.as_ptr().cast(),
                input.len(),
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
        // Imported target state has no matching draft features.
        self.dflash_after_replace();
        Ok(())
    }

    pub fn import_state_for_token_count(
        &mut self,
        layer_start: i32,
        layer_end: i32,
        input: &[u8],
        token_count: u64,
    ) -> Result<()> {
        self.import_state(layer_start, layer_end, input)?;
        self.set_position(token_count)?;
        self.dflash_on_prefix_restore(usize::try_from(token_count).unwrap_or(usize::MAX));
        Ok(())
    }

    pub fn export_full_state(&mut self, layer_start: i32, layer_end: i32) -> Result<Vec<u8>> {
        let mut bytes = 0usize;
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_export_full_state(
                self.raw,
                layer_start,
                layer_end,
                ptr::null_mut(),
                0,
                &mut bytes,
                &mut error,
            ))
        };
        if status != Status::BufferTooSmall && status != Status::Ok {
            ensure_ok(status, error)?;
        } else {
            free_error(error);
        }

        let mut payload = vec![0_u8; bytes];
        let mut written = 0usize;
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_export_full_state(
                self.raw,
                layer_start,
                layer_end,
                payload.as_mut_ptr().cast(),
                payload.len(),
                &mut written,
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
        payload.truncate(written);
        Ok(payload)
    }

    pub fn import_full_state(
        &mut self,
        layer_start: i32,
        layer_end: i32,
        input: &[u8],
    ) -> Result<()> {
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_import_full_state(
                self.raw,
                layer_start,
                layer_end,
                input.as_ptr().cast(),
                input.len(),
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
        // Imported target state has no matching draft features.
        self.dflash_after_replace();
        Ok(())
    }

    pub fn import_full_state_for_token_count(
        &mut self,
        layer_start: i32,
        layer_end: i32,
        input: &[u8],
        token_count: u64,
    ) -> Result<()> {
        self.import_full_state(layer_start, layer_end, input)?;
        let native_position = self.native_position()?;
        self.token_count = native_position;
        validate_imported_full_state_position(token_count, native_position)?;
        Ok(())
    }

    pub fn export_kv_page(
        &mut self,
        layer_start: i32,
        layer_end: i32,
        token_start: u64,
        token_count: u64,
    ) -> Result<RuntimeKvPage> {
        let mut desc = RawKvPageDesc::default();
        let mut bytes = 0usize;
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_export_kv_page(
                self.raw,
                layer_start,
                layer_end,
                token_start,
                token_count,
                &mut desc,
                ptr::null_mut(),
                0,
                &mut bytes,
                &mut error,
            ))
        };
        if status != Status::BufferTooSmall && status != Status::Ok {
            ensure_ok(status, error)?;
        } else {
            free_error(error);
        }

        let mut payload = vec![0_u8; bytes];
        let mut written = 0usize;
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_export_kv_page(
                self.raw,
                layer_start,
                layer_end,
                token_start,
                token_count,
                &mut desc,
                payload.as_mut_ptr().cast(),
                payload.len(),
                &mut written,
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
        payload.truncate(written);
        Ok(RuntimeKvPage {
            desc: desc.into(),
            payload,
        })
    }

    pub fn export_kv_page_into(
        &mut self,
        layer_start: i32,
        layer_end: i32,
        token_start: u64,
        token_count: u64,
        output: &mut [u8],
    ) -> Result<RuntimeKvPageDesc> {
        let mut desc = RawKvPageDesc::default();
        let mut written = 0usize;
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_export_kv_page(
                self.raw,
                layer_start,
                layer_end,
                token_start,
                token_count,
                &mut desc,
                output.as_mut_ptr().cast(),
                output.len(),
                &mut written,
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
        if written != output.len() {
            anyhow::bail!(
                "KV page export wrote {written} bytes into {} byte output buffer",
                output.len()
            );
        }
        Ok(desc.into())
    }

    pub fn import_kv_page(&mut self, desc: &RuntimeKvPageDesc, payload: &[u8]) -> Result<()> {
        desc.validate_payload(payload.len())?;
        if desc.codec == skippy_ffi::KV_PAGE_CODEC_ISWA_COMPOSITE_V1 && self.token_count != 0 {
            anyhow::bail!("composite ISWA KV page import requires a fresh session");
        }
        let raw = desc.as_raw();
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_import_kv_page(
                self.raw,
                &raw,
                payload.as_ptr().cast(),
                payload.len(),
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
        self.finish_kv_page_import(desc);
        Ok(())
    }

    /// Imports a raw page from borrowed chunks. Returns false when this
    /// layout or backend needs the contiguous importer.
    pub fn try_import_kv_page_chunks<'a>(
        &mut self,
        desc: &RuntimeKvPageDesc,
        chunks: impl ExactSizeIterator<Item = &'a [u8]>,
    ) -> Result<bool> {
        if chunks.len() < 2 || desc.has_sliding_window_component() {
            return Ok(false);
        }
        let mut raw_chunks = Vec::with_capacity(chunks.len());
        let mut bytes = 0usize;
        for chunk in chunks.filter(|chunk| !chunk.is_empty()) {
            bytes = bytes
                .checked_add(chunk.len())
                .ok_or_else(|| anyhow::anyhow!("KV page chunk lengths overflow"))?;
            raw_chunks.push(KvPageChunk {
                data: chunk.as_ptr().cast(),
                bytes: chunk.len(),
            });
        }
        desc.validate_payload(bytes)?;
        if raw_chunks.len() < 2 {
            return Ok(false);
        }
        let raw = desc.as_raw();
        let mut error = ptr::null_mut();
        // SAFETY: the slices and descriptor array stay alive for the call.
        // The native importer synchronously copies the bytes into KV storage.
        let status = unsafe {
            native_call!(skippy_import_kv_page_chunks(
                self.raw,
                &raw,
                raw_chunks.as_ptr(),
                raw_chunks.len(),
                &mut error,
            ))
        };
        if status == crate::Status::Unsupported {
            free_error(error);
            return Ok(false);
        }
        ensure_ok(status, error)?;
        self.finish_kv_page_import(desc);
        Ok(true)
    }

    /// Restores a TurboQuant archive into the session one range of tokens at
    /// a time: while the runtime imports one range, the next is decoded on the
    /// other cores. Each range fills its own token positions, as successive
    /// decode steps do. A composite page is imported whole.
    pub fn import_turboquant_kv_page(
        &mut self,
        desc: &RuntimeKvPageDesc,
        archive: &[u8],
    ) -> Result<()> {
        validate_turboquant_kv_page(desc, archive)?;
        match prepare_turboquant_import_plan(desc)? {
            TurboQuantImportPlan::Composite { raw_len } => {
                if desc.codec == skippy_ffi::KV_PAGE_CODEC_ISWA_COMPOSITE_V1
                    && self.token_count != 0
                {
                    anyhow::bail!("composite ISWA KV page import requires a fresh session");
                }
                let page = decode_turboquant_composite_page(archive, raw_len)?;
                self.import_kv_page(desc, page.as_slice())
            }
            TurboQuantImportPlan::Windowed {
                raw_len,
                token_count,
                range,
            } => {
                let mut pending = Some(decode_turboquant_import_window(
                    desc,
                    archive,
                    raw_len,
                    token_count,
                    range,
                    0,
                )?);
                let mut start = range;
                while let Some((window, page)) = pending.take() {
                    if start < token_count {
                        // The next range decodes on the other cores while this range
                        // is imported.
                        let (imported, decoded) = std::thread::scope(|scope| {
                            let decoder = scope.spawn(|| {
                                decode_turboquant_import_window(
                                    desc,
                                    archive,
                                    raw_len,
                                    token_count,
                                    range,
                                    start,
                                )
                            });
                            (
                                self.import_kv_page(&window, page.as_slice()),
                                decoder.join(),
                            )
                        });
                        imported?;
                        pending = Some(
                            decoded
                                .map_err(|_| anyhow::Error::msg("TurboQuant decode panicked"))??,
                        );
                    } else {
                        self.import_kv_page(&window, page.as_slice())?;
                    }
                    start += range;
                }
                Ok(())
            }
        }
    }

    fn finish_kv_page_import(&mut self, desc: &RuntimeKvPageDesc) {
        self.token_count = self
            .token_count
            .max(desc.token_start.saturating_add(desc.token_count));
        // Imported target state has no matching draft features.
        self.dflash_after_replace();
    }

    pub fn import_cachegen_kv_page(
        &mut self,
        desc: &RuntimeKvPageDesc,
        archive: &[u8],
    ) -> Result<()> {
        let (_validated, records) =
            prepare_cachegen_import_records(desc, archive, self.token_count)?;
        let raw = desc.as_raw();
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_import_cachegen_kv_page_v1(
                self.raw,
                &raw,
                records.as_ptr(),
                records.len(),
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
        self.finish_kv_page_import(desc);
        Ok(())
    }

    pub fn export_recurrent_state(&mut self) -> Result<Vec<u8>> {
        let mut bytes = 0usize;
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_export_recurrent_state(
                self.raw,
                ptr::null_mut(),
                0,
                &mut bytes,
                &mut error,
            ))
        };
        if status != Status::BufferTooSmall && status != Status::Ok {
            ensure_ok(status, error)?;
        } else {
            free_error(error);
        }

        let mut payload = vec![0_u8; bytes];
        let mut written = 0usize;
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_export_recurrent_state(
                self.raw,
                payload.as_mut_ptr().cast(),
                payload.len(),
                &mut written,
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
        payload.truncate(written);
        Ok(payload)
    }

    pub fn import_recurrent_state(&mut self, input: &[u8]) -> Result<()> {
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_import_recurrent_state(
                self.raw,
                input.as_ptr().cast(),
                input.len(),
                &mut error,
            ))
        };
        if let Err(error) = ensure_ok(status, error) {
            if !self.raw.is_null() && apply_recurrent_import_error(status, &mut self.token_count) {
                self.dflash_after_replace();
            }
            return Err(error);
        }
        // Imported target state has no matching draft features.
        self.dflash_after_replace();
        Ok(())
    }

    /// Import a whole checkpoint into this fresh session. The native side
    /// checks the parts against the stage again, imports the page, the
    /// recurrent state, the position and the token history in that order, and
    /// leaves the session empty if any of them fails. Rejecting an already
    /// occupied session leaves its existing position untouched.
    pub fn import_checkpoint(
        &mut self,
        parts: &CheckpointParts<'_>,
        token_count: u64,
        tokens: &[i32],
    ) -> Result<()> {
        ensure!(
            self.token_count == 0,
            "a checkpoint is imported into a fresh session"
        );
        ensure!(
            tokens.is_empty() || tokens.len() as u64 == token_count,
            "checkpoint token history has {} tokens for position {token_count}",
            tokens.len()
        );
        let page = parts.page();
        if let Some((desc, payload)) = page {
            desc.validate_payload(payload.len())?;
        }
        let raw_desc = page.map(|(desc, _)| desc.as_raw());
        let state = parts.state();
        let view = skippy_ffi::CheckpointView {
            page: raw_desc.as_ref().map_or(ptr::null(), ptr::from_ref),
            page_payload: page.map_or(ptr::null(), |(_, payload)| payload.as_ptr().cast()),
            page_payload_bytes: page.map_or(0, |(_, payload)| payload.len()),
            recurrent: if state.is_empty() {
                ptr::null()
            } else {
                state.as_ptr().cast()
            },
            recurrent_bytes: state.len(),
            token_count,
            tokens: if tokens.is_empty() {
                ptr::null()
            } else {
                tokens.as_ptr()
            },
        };
        let mut error = ptr::null_mut();
        // SAFETY: every pointer in the view borrows from `parts`, `raw_desc`
        // or `tokens`, all of which outlive the call; native code copies them.
        let status = unsafe { native_call!(skippy_import_checkpoint(self.raw, &view, &mut error)) };
        if let Err(error) = ensure_ok(status, error) {
            if !self.raw.is_null() {
                let position = self.native_position();
                sync_token_count_after_checkpoint_error(&mut self.token_count, position);
            }
            return Err(error);
        }
        self.token_count = token_count;
        // Imported target state has no matching draft features.
        self.dflash_after_replace();
        Ok(())
    }

    pub fn import_recurrent_state_for_token_count(
        &mut self,
        input: &[u8],
        token_count: u64,
    ) -> Result<()> {
        self.import_recurrent_state(input)?;
        self.set_position(token_count)
    }
}

/// Native `skippy_import_recurrent_state` clears the sequence and resets
/// `n_past` to 0 on the attention/recurrent position mismatch branch, which is
/// the only `InvalidArgument` failure reachable with a live session and slice.
/// Other errors (`Unsupported`, `RuntimeError`) leave prior session state intact.
fn apply_recurrent_import_error(status: skippy_ffi::Status, token_count: &mut u64) -> bool {
    if status == skippy_ffi::Status::InvalidArgument {
        *token_count = 0;
        return true;
    }
    false
}

/// Synchronize Rust's cached `token_count` with the native position after a
/// failed `skippy_import_checkpoint` call: preserve an occupied session's
/// untouched position, and reset to 0 when native rollback emptied the session.
fn sync_token_count_after_checkpoint_error(token_count: &mut u64, native_position: Result<u64>) {
    if let Ok(position) = native_position {
        *token_count = position;
    }
}

fn validate_imported_full_state_position(expected: u64, actual: u64) -> Result<()> {
    ensure!(
        actual == expected,
        "full-state import restored native position {actual}, expected {expected}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use skippy_cache::cachegen::archive::{Record, RecordKind, ValidatedArchive};

    use super::{
        CheckpointParts, apply_recurrent_import_error, cachegen_records,
        sync_token_count_after_checkpoint_error, validate_imported_full_state_position,
    };
    use crate::{CheckpointShape, RuntimeKvPageDesc};
    use skippy_protocol::binary::{f16_bits_to_f32, f32_to_f16_bits};

    use super::{decode_turboquant_kv_page, encode_turboquant_kv_page};

    /// One F16 layer of four token rows with 128 key and 128 value channels.
    fn turboquant_page() -> (RuntimeKvPageDesc, Vec<u8>) {
        let desc = RuntimeKvPageDesc {
            version: 1,
            layer_start: 0,
            layer_end: 1,
            token_start: 0,
            token_count: 4,
            layer_count: 1,
            k_type: crate::GGML_TYPE_F16,
            v_type: crate::GGML_TYPE_F16,
            k_row_bytes: 256,
            v_row_bytes: 256,
            v_element_bytes: 2,
            k_idx_row_bytes: 0,
            payload_bytes: 4 * 512,
            flags: 0,
            codec: 0,
            component_count: 0,
            components: Default::default(),
        };
        let raw = (0..desc.payload_bytes / 2)
            .flat_map(|index| f32_to_f16_bits((index as f32 / 512.0) - 1.0).to_le_bytes())
            .collect();
        (desc, raw)
    }

    #[test]
    fn turboquant_page_round_trips_through_its_archive() {
        let (desc, raw) = turboquant_page();
        let archive = encode_turboquant_kv_page(&desc, &raw).expect("encode");
        assert!(archive.bytes.len() < raw.len() / 2);
        let decoded = decode_turboquant_kv_page(&desc, &archive.bytes).expect("decode");
        assert_eq!(decoded.len(), raw.len());
        for (restored, original) in key_values(&decoded).zip(key_values(&raw)) {
            assert!((restored - original).abs() < 0.01);
        }
    }

    #[test]
    fn turboquant_page_stores_only_unquantized_types() {
        let (mut desc, raw) = turboquant_page();
        desc.v_type = crate::GGML_TYPE_Q8_0;
        assert!(encode_turboquant_kv_page(&desc, &raw).is_err());
    }

    fn key_values(page: &[u8]) -> impl Iterator<Item = f32> + '_ {
        page[..4 * 256]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|bytes| f16_bits_to_f32(u16::from_le_bytes(*bytes)))
    }

    #[test]
    fn a_checkpoint_is_built_only_from_exactly_its_shapes_parts() {
        let desc = RuntimeKvPageDesc {
            version: 1,
            layer_start: 0,
            layer_end: 1,
            token_start: 0,
            token_count: 1,
            layer_count: 1,
            k_type: crate::GGML_TYPE_F16,
            v_type: crate::GGML_TYPE_F16,
            k_row_bytes: 1,
            v_row_bytes: 1,
            v_element_bytes: 1,
            k_idx_row_bytes: 0,
            payload_bytes: 1,
            flags: 0,
            codec: 0,
            component_count: 0,
            components: Box::new([Default::default(); 2]),
        };
        let page = Some((&desc, &[1_u8][..]));
        let state = [2_u8];
        let hybrid = CheckpointShape::AttentionAndRecurrent;
        assert!(CheckpointParts::fit(hybrid, page, &state).is_ok());
        assert!(CheckpointParts::fit(hybrid, None, &state).is_err());
        assert!(CheckpointParts::fit(hybrid, page, &[]).is_err());
        assert!(CheckpointParts::fit(CheckpointShape::Recurrent, None, &state).is_ok());
        assert!(CheckpointParts::fit(CheckpointShape::Recurrent, page, &state).is_err());
        assert!(CheckpointParts::fit(CheckpointShape::Attention, page, &[]).is_ok());
        assert!(CheckpointParts::fit(CheckpointShape::Attention, page, &state).is_err());
    }

    #[test]
    fn maps_validated_cachegen_records_to_the_native_abi() {
        let payload = [1_u8, 2, 3, 4];
        let validated = ValidatedArchive {
            raw_len: 16,
            records: vec![Record {
                kind: RecordKind::CacheGenTransposed,
                element_bytes: 2,
                output_offset: 8,
                decoded_len: 8,
                token_count: 2,
                token_start: 3,
                total_tokens: 5,
                payload: &payload,
            }],
        };

        let records = cachegen_records(&validated).expect("F16 records map to the native ABI");
        assert_eq!(records.len(), 1);
        let record = records[0];
        assert_eq!(record.abi_version, 1);
        assert_eq!(record.kind, skippy_ffi::CACHEGEN_RECORD_F16_TRANSPOSED);
        assert_eq!(record.element_bytes, 2);
        assert_eq!(record.reserved0, 0);
        assert_eq!(record.output_offset, 8);
        assert_eq!(record.decoded_bytes, 8);
        assert_eq!(record.token_count, 2);
        assert_eq!(record.token_start, 3);
        assert_eq!(record.total_tokens, 5);
        assert_eq!(record.payload, payload.as_ptr().cast());
        assert_eq!(record.payload_bytes, payload.len());
    }

    #[test]
    fn maps_quantized_records_to_the_native_abi() {
        let payload = [1_u8, 2, 3, 4];
        let validated = ValidatedArchive {
            raw_len: 16,
            records: vec![Record {
                kind: RecordKind::CacheGenQ8_0,
                element_bytes: 34,
                output_offset: 0,
                decoded_len: 16,
                token_count: 1,
                token_start: 0,
                total_tokens: 0,
                payload: &payload,
            }],
        };

        let records = cachegen_records(&validated).expect("Q8_0 records map to the native ABI");
        assert_eq!(records[0].kind, skippy_ffi::CACHEGEN_RECORD_Q8_0);
        assert_eq!(records[0].element_bytes, 34);

        let validated = ValidatedArchive {
            raw_len: 16,
            records: vec![Record {
                kind: RecordKind::CacheGenQ4_0,
                element_bytes: 18,
                output_offset: 0,
                decoded_len: 16,
                token_count: 1,
                token_start: 0,
                total_tokens: 0,
                payload: &payload,
            }],
        };
        let records = cachegen_records(&validated).expect("Q4_0 records map to the native ABI");
        assert_eq!(records[0].kind, skippy_ffi::CACHEGEN_RECORD_Q4_0);
        assert_eq!(records[0].element_bytes, 18);
    }

    #[test]
    fn maps_f32_records_to_the_native_abi() {
        let payload = [1_u8, 2, 3, 4];
        let validated = ValidatedArchive {
            raw_len: 16,
            records: vec![Record {
                kind: RecordKind::CacheGenF32Transposed,
                element_bytes: 4,
                output_offset: 8,
                decoded_len: 16,
                token_count: 2,
                token_start: 3,
                total_tokens: 5,
                payload: &payload,
            }],
        };

        let records = cachegen_records(&validated).expect("F32 records map to the native ABI");
        assert_eq!(records[0].kind, skippy_ffi::CACHEGEN_RECORD_F32_TRANSPOSED);
        assert_eq!(records[0].element_bytes, 4);
    }

    #[test]
    fn full_state_import_accepts_the_position_carried_by_native_state() {
        validate_imported_full_state_position(17, 17).unwrap();
    }

    #[test]
    fn full_state_import_rejects_lost_native_position() {
        let error = validate_imported_full_state_position(17, 0).unwrap_err();
        assert_eq!(
            error.to_string(),
            "full-state import restored native position 0, expected 17"
        );
    }

    #[test]
    fn import_checkpoint_into_occupied_session_preserves_token_count() {
        let mut session = crate::session::StageSession {
            raw: std::ptr::null_mut(),
            token_count: 11,
            terminal_stage: true,
            batched_activation_exports: true,
            dflash: None,
            dflash_split: None,
            _model_owner: None,
        };
        let parts = CheckpointParts::fit(CheckpointShape::Recurrent, None, b"state")
            .expect("valid recurrent checkpoint parts");
        let error = session
            .import_checkpoint(&parts, 4, &[1, 2, 3, 4])
            .expect_err("occupied session must reject checkpoint import");
        assert!(
            error.to_string().contains("fresh session"),
            "unexpected error: {error}"
        );
        assert_eq!(session.token_count(), 11);
    }

    #[test]
    fn checkpoint_error_sync_preserves_occupied_position_and_zeroes_on_rollback() {
        let mut token_count = 11;
        sync_token_count_after_checkpoint_error(&mut token_count, Ok(11));
        assert_eq!(token_count, 11);

        sync_token_count_after_checkpoint_error(&mut token_count, Ok(0));
        assert_eq!(token_count, 0);

        token_count = 7;
        sync_token_count_after_checkpoint_error(
            &mut token_count,
            Err(anyhow::anyhow!("unavailable")),
        );
        assert_eq!(token_count, 7);
    }

    #[test]
    fn recurrent_import_error_clears_state_only_on_mismatch_rollback() {
        let mut token_count = 64;
        assert!(!apply_recurrent_import_error(
            skippy_ffi::Status::Unsupported,
            &mut token_count
        ));
        assert_eq!(token_count, 64);

        assert!(!apply_recurrent_import_error(
            skippy_ffi::Status::RuntimeError,
            &mut token_count
        ));
        assert_eq!(token_count, 64);

        assert!(apply_recurrent_import_error(
            skippy_ffi::Status::InvalidArgument,
            &mut token_count
        ));
        assert_eq!(token_count, 0);
    }

    #[test]
    fn import_prepare_helpers_wrap_truncated_archives_in_kv_archive_decode_error() {
        use super::{
            TurboQuantImportPlan, decode_cachegen_kv_page, decode_turboquant_composite_page,
            decode_turboquant_import_window, prepare_cachegen_import_records,
            prepare_turboquant_import_plan,
        };
        use crate::{KvArchiveCodecKind, KvArchiveDecodeError};

        let (desc, _raw) = turboquant_page();
        desc.validate_payload(desc.payload_bytes as usize)
            .expect("test descriptor must pass validation");

        // CacheGen import helper + standalone decoder.
        let cg_import_err = prepare_cachegen_import_records(&desc, b"truncated", 0)
            .expect_err("truncated CacheGen archive must fail prepare");
        let cg_decode = KvArchiveDecodeError::find(&cg_import_err)
            .expect("prepare_cachegen_import_records must wrap in KvArchiveDecodeError");
        assert_eq!(cg_decode.codec, KvArchiveCodecKind::CacheGen);
        assert!(
            cg_decode
                .source
                .to_string()
                .contains("invalid CacheGen archive header"),
            "unexpected inner error: {}",
            cg_decode.source
        );
        let rendered = format!("{cg_import_err:#}");
        assert_eq!(
            rendered.matches("invalid CacheGen archive header").count(),
            1,
            "Display must not duplicate inner source in alternate format: {rendered}"
        );

        let cg_oracle_err = decode_cachegen_kv_page(&desc, b"truncated")
            .expect_err("truncated CacheGen oracle decode must fail");
        assert_eq!(
            KvArchiveDecodeError::find(&cg_oracle_err).map(|err| err.codec),
            Some(KvArchiveCodecKind::CacheGen)
        );

        // TurboQuant windowed import helper (component_count == 0).
        let TurboQuantImportPlan::Windowed {
            raw_len,
            token_count,
            range,
        } = prepare_turboquant_import_plan(&desc).expect("valid windowed TurboQuant plan")
        else {
            panic!("expected Windowed plan");
        };
        let tq_window_err =
            decode_turboquant_import_window(&desc, b"truncated", raw_len, token_count, range, 0)
                .expect_err("truncated TurboQuant window decode must fail");
        let tq_decode = KvArchiveDecodeError::find(&tq_window_err)
            .expect("decode_turboquant_import_window must wrap in KvArchiveDecodeError");
        assert_eq!(tq_decode.codec, KvArchiveCodecKind::TurboQuant);
        assert!(
            tq_decode
                .source
                .to_string()
                .contains("shorter than its header"),
            "unexpected inner error: {}",
            tq_decode.source
        );
        let rendered = format!("{tq_window_err:#}");
        assert_eq!(
            rendered.matches("shorter than its header").count(),
            1,
            "Display must not duplicate inner source in alternate format: {rendered}"
        );

        // TurboQuant composite import helper + standalone decoder.
        let tq_composite_err = decode_turboquant_composite_page(b"truncated", raw_len)
            .expect_err("truncated TurboQuant composite decode must fail");
        assert_eq!(
            KvArchiveDecodeError::find(&tq_composite_err).map(|err| err.codec),
            Some(KvArchiveCodecKind::TurboQuant)
        );
        let tq_oracle_err = decode_turboquant_kv_page(&desc, b"truncated")
            .expect_err("truncated TurboQuant oracle decode must fail");
        assert_eq!(
            KvArchiveDecodeError::find(&tq_oracle_err).map(|err| err.codec),
            Some(KvArchiveCodecKind::TurboQuant)
        );

        // Descriptor validation errors also wrap in KvArchiveDecodeError.
        let mut bad_desc = desc.clone();
        bad_desc.codec = 99;
        assert_eq!(
            KvArchiveDecodeError::find(
                &prepare_cachegen_import_records(&bad_desc, b"truncated", 0)
                    .expect_err("invalid CacheGen descriptor must fail")
            )
            .map(|err| err.codec),
            Some(KvArchiveCodecKind::CacheGen)
        );
        assert_eq!(
            KvArchiveDecodeError::find(
                &prepare_turboquant_import_plan(&bad_desc)
                    .err()
                    .expect("invalid TurboQuant descriptor must fail")
            )
            .map(|err| err.codec),
            Some(KvArchiveCodecKind::TurboQuant)
        );

        let mut overflow_desc = desc.clone();
        overflow_desc.token_start = u64::MAX - 2;
        overflow_desc.token_count = 8;
        assert_eq!(
            KvArchiveDecodeError::find(
                &prepare_turboquant_import_plan(&overflow_desc)
                    .err()
                    .expect("overflowing TurboQuant token range must fail")
            )
            .map(|err| err.codec),
            Some(KvArchiveCodecKind::TurboQuant)
        );

        let mut zero_desc = desc;
        zero_desc.token_count = 0;
        assert_eq!(
            KvArchiveDecodeError::find(
                &prepare_turboquant_import_plan(&zero_desc)
                    .err()
                    .expect("zero-token TurboQuant descriptor must fail")
            )
            .map(|err| err.codec),
            Some(KvArchiveCodecKind::TurboQuant)
        );
    }

    #[test]
    fn turboquant_validation_rejects_descriptor_mismatch_with_matching_raw_len() {
        use super::{
            GGML_TYPE_F32, KV_PAGE_FLAG_V_TRANSPOSED, KvArchiveCodecKind, KvArchiveDecodeError,
            validate_turboquant_kv_page,
        };
        let (desc, raw) = turboquant_page();
        let archive = encode_turboquant_kv_page(&desc, &raw).expect("encode turboquant page");
        validate_turboquant_kv_page(&desc, &archive.bytes).expect("matching descriptor validates");

        let mut wrong_dtype = desc.clone();
        wrong_dtype.k_type = GGML_TYPE_F32;
        wrong_dtype.v_type = GGML_TYPE_F32;
        assert_eq!(
            KvArchiveDecodeError::find(
                &validate_turboquant_kv_page(&wrong_dtype, &archive.bytes)
                    .expect_err("dtype mismatch must fail even when raw_len matches")
            )
            .map(|err| err.codec),
            Some(KvArchiveCodecKind::TurboQuant)
        );

        let mut transposed = desc;
        transposed.flags |= KV_PAGE_FLAG_V_TRANSPOSED;
        assert_eq!(
            KvArchiveDecodeError::find(
                &validate_turboquant_kv_page(&transposed, &archive.bytes)
                    .expect_err("transpose mismatch must fail")
            )
            .map(|err| err.codec),
            Some(KvArchiveCodecKind::TurboQuant)
        );
    }

    #[test]
    fn mla_key_only_page_ignores_unused_value_dtype() {
        use super::validate_turboquant_kv_page;
        let (mut desc, _) = turboquant_page();
        desc.v_row_bytes = 0;
        desc.v_element_bytes = 0;
        desc.v_type = 999;
        let k_bytes = desc.layer_count as u64 * desc.token_count * desc.k_row_bytes as u64;
        desc.payload_bytes = k_bytes;
        let raw = vec![0u8; k_bytes as usize];
        let archive = encode_turboquant_kv_page(&desc, &raw).expect("encode MLA K-only page");
        validate_turboquant_kv_page(&desc, &archive.bytes).expect("validate MLA K-only page");
    }
}
