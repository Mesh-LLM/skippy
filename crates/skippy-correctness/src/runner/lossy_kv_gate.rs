use std::{
    fs::{self, File},
    hint::black_box,
    io::Write,
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, bail};
use skippy_cache::KvArchiveCodec;
use skippy_runtime::{
    GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, RuntimeKvPageDesc, StageModel,
    StageSession, TokenSignal, decode_cachegen_kv_page, decode_turboquant_kv_page,
    encode_cachegen_kv_page, encode_turboquant_kv_page,
};

use crate::report::LossyKvGateReport;

use super::{
    stage_execution::{BinaryStateHandoffConfig, elapsed_ms},
    state_handoff::LocalStatePayload,
};

struct PersistedPayloads {
    native_kv: Vec<u8>,
    native_recurrent: Vec<u8>,
    archive_bytes: Vec<u8>,
    cachegen_recurrent: Vec<u8>,
    native_write_ms: f64,
    archive_write_ms: f64,
    native_read_ms: f64,
    archive_read_ms: f64,
}

/// The lossy arm's archive, before it is persisted.
struct EncodedArchive {
    bytes: Vec<u8>,
    /// CacheGen tiles; a TurboQuant archive is not tiled.
    tile_count: Option<usize>,
    /// CacheGen's estimated codec working set.
    estimated_peak_codec_working_bytes: Option<usize>,
}

pub(in crate::runner) fn run_lossy_kv_gate(
    codec: KvArchiveCodec,
    model: &StageModel,
    args: &BinaryStateHandoffConfig,
    payload: &LocalStatePayload,
    prefix: &[i32],
    continuation: i32,
) -> Result<LossyKvGateReport> {
    let LocalStatePayload::KvRecurrent {
        kv_desc: Some(kv_desc),
        kv,
        recurrent,
    } = payload
    else {
        bail!("lossy KV gate requires an exported KV page descriptor and bytes");
    };
    kv_desc.validate_payload(kv.len())?;

    let encode_started = Instant::now();
    let archive = encode_archive(codec, kv_desc, kv)?;
    let encode_ms = elapsed_ms(encode_started);
    let native_storage_bytes = kv.len().saturating_add(recurrent.len());
    let archive_storage_bytes = archive.bytes.len().saturating_add(recurrent.len());
    let codec_name = codec.as_str();
    let (archive_tile_count, archive_peak_working_bytes) = (
        archive.tile_count,
        archive.estimated_peak_codec_working_bytes,
    );

    let persisted = persist_and_read_payloads(kv, recurrent, &archive.bytes)?;
    // Decode on the host once, as an independently timed measurement of the
    // archive's numerical accuracy against the page it replaces. The measured
    // restore below reads the persisted archive again, exactly as serving does.
    let scalar_oracle_decode_started = Instant::now();
    let scalar_oracle = decode_archive(codec, kv_desc, &persisted.archive_bytes)?;
    let scalar_oracle_decode_ms = elapsed_ms(scalar_oracle_decode_started);
    black_box(&scalar_oracle);
    let decoded_page_key_nmse = stream_nmse(kv_desc, kv, &scalar_oracle, KeyOrValue::Key);
    let decoded_page_value_nmse = stream_nmse(kv_desc, kv, &scalar_oracle, KeyOrValue::Value);
    drop(scalar_oracle);

    let native_payload = LocalStatePayload::KvRecurrent {
        kv_desc: Some(kv_desc.clone()),
        kv: persisted.native_kv,
        recurrent: persisted.native_recurrent,
    };
    let native_import_started = Instant::now();
    let mut native = import_session(model, &native_payload, prefix)?;
    let native_import_ms = elapsed_ms(native_import_started);
    let native_continuation =
        run_native_continuation(&mut native, continuation, args.cachegen_continuation_steps)?;
    drop(native);

    let cachegen_import_started = Instant::now();
    let mut archive = import_archive_session(
        codec,
        model,
        kv_desc,
        &persisted.archive_bytes,
        &persisted.cachegen_recurrent,
        prefix,
    )?;
    let archive_import_ms = elapsed_ms(cachegen_import_started);
    let continuation =
        compare_archive_continuation(&mut archive, continuation, native_continuation)?;
    let native_p99_decode_ms = percentile_99(&continuation.native_decode_ms);
    let archive_p99_decode_ms = percentile_99(&continuation.archive_decode_ms);
    let p99_decode_regression = relative_regression(archive_p99_decode_ms, native_p99_decode_ms);
    let native_ttft_ms = restore_to_first_token_ms(
        persisted.native_read_ms,
        native_import_ms,
        &continuation.native_decode_ms,
    );
    let archive_ttft_ms = restore_to_first_token_ms(
        persisted.archive_read_ms,
        archive_import_ms,
        &continuation.archive_decode_ms,
    );
    let token_agreement =
        continuation.matching_tokens as f64 / args.cachegen_continuation_steps as f64;
    let compression_ratio = archive_storage_bytes as f64 / native_storage_bytes.max(1) as f64;

    let mut failure_reasons = Vec::new();
    if archive_storage_bytes >= native_storage_bytes {
        failure_reasons.push("encoded payload is not smaller than native".to_string());
    }
    if archive_ttft_ms >= native_ttft_ms {
        failure_reasons.push(format!(
            "restore-to-first-token did not beat native ({archive_ttft_ms:.3} ms >= {native_ttft_ms:.3} ms)"
        ));
    }
    if token_agreement < args.cachegen_min_token_agreement {
        failure_reasons.push(format!(
            "token agreement {token_agreement:.4} is below {:.4}",
            args.cachegen_min_token_agreement
        ));
    }
    if p99_decode_regression > args.cachegen_max_p99_decode_regression {
        failure_reasons.push(format!(
            "p99 decode regression {p99_decode_regression:.4} exceeds {:.4}",
            args.cachegen_max_p99_decode_regression
        ));
    }
    if let Some(peak_bytes) = archive_peak_working_bytes
        && let Some(limit) = args.cachegen_max_peak_working_bytes
        && peak_bytes > limit
    {
        failure_reasons.push(format!(
            "estimated codec working set {peak_bytes} bytes exceeds the {limit} byte limit"
        ));
    }

    Ok(LossyKvGateReport {
        codec: codec_name.to_string(),
        passed: failure_reasons.is_empty(),
        failure_reasons,
        restore_path: match codec {
            KvArchiveCodec::CacheGen => "native-device",
            KvArchiveCodec::TurboQuant => "host-decode+native-page-import",
        },
        cache_type_k: cache_type_name(kv_desc.k_type)?,
        cache_type_v: cache_type_name(kv_desc.v_type)?,
        continuation_steps: args.cachegen_continuation_steps,
        native_storage_bytes,
        archive_storage_bytes,
        compression_ratio,
        tile_count: archive_tile_count,
        encode_ms,
        scalar_oracle_decode_ms,
        decoded_page_key_nmse,
        decoded_page_value_nmse,
        native_write_ms: persisted.native_write_ms,
        archive_write_ms: persisted.archive_write_ms,
        native_persist_ms: persisted.native_write_ms,
        archive_persist_ms: encode_ms + persisted.archive_write_ms,
        native_read_ms: persisted.native_read_ms,
        archive_read_ms: persisted.archive_read_ms,
        native_import_ms,
        archive_import_ms,
        native_ttft_ms,
        archive_ttft_ms,
        native_decode_tokens_per_second: tokens_per_second(&continuation.native_decode_ms),
        archive_decode_tokens_per_second: tokens_per_second(&continuation.archive_decode_ms),
        native_p99_decode_ms,
        archive_p99_decode_ms,
        p99_decode_regression,
        matching_tokens: continuation.matching_tokens,
        token_agreement,
        first_token_mismatch_step: continuation.first_token_mismatch_step,
        mean_entropy_abs_drift: mean(&continuation.entropy_abs_drift),
        max_entropy_abs_drift: max_or_zero(&continuation.entropy_abs_drift),
        mean_top_logprob_abs_drift: mean(&continuation.top_logprob_abs_drift),
        max_top_logprob_abs_drift: max_or_zero(&continuation.top_logprob_abs_drift),
        estimated_peak_codec_working_bytes: archive_peak_working_bytes,
        min_token_agreement: args.cachegen_min_token_agreement,
        max_p99_decode_regression: args.cachegen_max_p99_decode_regression,
        max_peak_codec_working_bytes: args.cachegen_max_peak_working_bytes,
    })
}

fn encode_archive(
    codec: KvArchiveCodec,
    kv_desc: &RuntimeKvPageDesc,
    kv: &[u8],
) -> Result<EncodedArchive> {
    Ok(match codec {
        KvArchiveCodec::CacheGen => {
            let archive = encode_cachegen_kv_page(kv_desc, kv)?;
            EncodedArchive {
                bytes: archive.bytes,
                tile_count: Some(archive.tile_count),
                estimated_peak_codec_working_bytes: Some(
                    archive.estimated_peak_codec_working_bytes,
                ),
            }
        }
        KvArchiveCodec::TurboQuant => {
            let archive = encode_turboquant_kv_page(kv_desc, kv)?;
            EncodedArchive {
                bytes: archive.bytes,
                tile_count: None,
                estimated_peak_codec_working_bytes: None,
            }
        }
    })
}

#[derive(Clone, Copy)]
enum KeyOrValue {
    Key,
    Value,
}

/// Normalized mean squared error of a decoded page's key or value stream
/// against the page it replaces: error energy divided by signal energy over
/// every element of every layer. `None` for block-quantized streams, which
/// have no scalar elements to compare.
fn stream_nmse(
    kv_desc: &RuntimeKvPageDesc,
    native: &[u8],
    decoded: &[u8],
    stream: KeyOrValue,
) -> Option<f64> {
    let element = match (kv_desc.k_type, kv_desc.v_type) {
        (GGML_TYPE_F16, GGML_TYPE_F16) => 2,
        (GGML_TYPE_F32, GGML_TYPE_F32) => 4,
        _ => return None,
    };
    let (row_bytes, elements_per_row) = match stream {
        KeyOrValue::Key => (
            kv_desc.k_row_bytes as usize,
            kv_desc.k_row_bytes as usize / element,
        ),
        KeyOrValue::Value => {
            let row = kv_desc.v_row_bytes as usize;
            (row, row / element)
        }
    };
    if row_bytes == 0 || row_bytes % element != 0 || native.len() != decoded.len() {
        return None;
    }
    let tokens = kv_desc.token_count as usize;
    let layer_bytes =
        tokens * (kv_desc.k_row_bytes as usize + row_bytes_of(kv_desc, KeyOrValue::Value));
    let mut error = 0.0_f64;
    let mut energy = 0.0_f64;
    for layer in 0..kv_desc.layer_count as usize {
        let start = layer * layer_bytes
            + match stream {
                KeyOrValue::Key => 0,
                KeyOrValue::Value => tokens * kv_desc.k_row_bytes as usize,
            };
        for token in 0..tokens {
            let row = start + token * row_bytes;
            for element_index in 0..elements_per_row {
                let at = row + element_index * element;
                let original = read_scalar(&native[at..at + element]);
                let restored = read_scalar(&decoded[at..at + element]);
                error += (restored - original).powi(2);
                energy += original.powi(2);
            }
        }
    }
    (energy > 0.0).then(|| error / energy)
}

fn row_bytes_of(kv_desc: &RuntimeKvPageDesc, stream: KeyOrValue) -> usize {
    match stream {
        KeyOrValue::Key => kv_desc.k_row_bytes as usize,
        KeyOrValue::Value => kv_desc.v_row_bytes as usize,
    }
}

fn read_scalar(bytes: &[u8]) -> f64 {
    match bytes.len() {
        4 => f64::from(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
        _ => f64::from(skippy_protocol::binary::f16_bits_to_f32(
            u16::from_le_bytes([bytes[0], bytes[1]]),
        )),
    }
}

/// Decode an archive on the host, whichever codec wrote it.
fn decode_archive(
    codec: KvArchiveCodec,
    kv_desc: &RuntimeKvPageDesc,
    archive: &[u8],
) -> Result<Vec<u8>> {
    match codec {
        KvArchiveCodec::CacheGen => {
            decode_cachegen_kv_page(kv_desc, archive).context("decode CacheGen archive")
        }
        KvArchiveCodec::TurboQuant => {
            decode_turboquant_kv_page(kv_desc, archive).context("decode TurboQuant archive")
        }
    }
}

fn import_archive_session(
    codec: KvArchiveCodec,
    model: &StageModel,
    kv_desc: &RuntimeKvPageDesc,
    archive: &[u8],
    recurrent: &[u8],
    prefix: &[i32],
) -> Result<StageSession> {
    let mut session = model
        .create_session()
        .context("create lossy KV gate session")?;
    match codec {
        // CacheGen restores through the device importer, which decodes its own
        // archive format.
        KvArchiveCodec::CacheGen => {
            session
                .import_cachegen_kv_page(kv_desc, archive)
                .context("import CacheGen archive directly into resident KV")?;
        }
        // TurboQuant is decoded on the host into the page the runtime imports.
        KvArchiveCodec::TurboQuant => {
            let page = decode_archive(codec, kv_desc, archive)?;
            session
                .import_kv_page(kv_desc, page.as_slice())
                .context("import the decoded TurboQuant KV page")?;
        }
    }
    session
        .import_recurrent_state_for_token_count(recurrent, prefix.len() as u64)
        .context("import lossy KV gate recurrent state")?;
    Ok(session)
}

fn import_session(
    model: &StageModel,
    payload: &LocalStatePayload,
    prefix: &[i32],
) -> Result<StageSession> {
    let LocalStatePayload::KvRecurrent {
        kv_desc: Some(kv_desc),
        kv,
        recurrent,
    } = payload
    else {
        bail!("lossy KV gate internal payload is not KV-recurrent");
    };
    let mut session = model.create_session().context("create gate session")?;
    session
        .import_kv_page(kv_desc, kv)
        .context("import gate KV page")?;
    session
        .import_recurrent_state_for_token_count(recurrent, prefix.len() as u64)
        .context("import gate recurrent state")?;
    Ok(session)
}

struct ContinuationComparison {
    native_decode_ms: Vec<f64>,
    archive_decode_ms: Vec<f64>,
    matching_tokens: usize,
    first_token_mismatch_step: Option<usize>,
    entropy_abs_drift: Vec<f64>,
    top_logprob_abs_drift: Vec<f64>,
}

struct NativeContinuation {
    predicted_tokens: Vec<i32>,
    signals: Vec<TokenSignal>,
    decode_ms: Vec<f64>,
}

fn run_native_continuation(
    native: &mut StageSession,
    mut token: i32,
    steps: usize,
) -> Result<NativeContinuation> {
    let mut predicted_tokens = Vec::with_capacity(steps);
    let mut signals = Vec::with_capacity(steps);
    let mut decode_ms = Vec::with_capacity(steps);
    for _ in 0..steps {
        let started = Instant::now();
        let prediction = native.decode_step(token).context("native gate decode")?;
        decode_ms.push(elapsed_ms(started));
        signals.push(
            native
                .last_token_signal()
                .context("native gate token signal")?,
        );
        predicted_tokens.push(prediction);
        token = prediction;
    }
    Ok(NativeContinuation {
        predicted_tokens,
        signals,
        decode_ms,
    })
}

fn compare_archive_continuation(
    archive: &mut StageSession,
    first_token: i32,
    native: NativeContinuation,
) -> Result<ContinuationComparison> {
    let steps = native.predicted_tokens.len();
    let mut archive_decode_ms = Vec::with_capacity(steps);
    let mut matching_tokens = 0usize;
    let mut first_token_mismatch_step = None;
    let mut entropy_abs_drift = Vec::with_capacity(steps);
    let mut top_logprob_abs_drift = Vec::with_capacity(steps);
    for step in 0..steps {
        let token = if step == 0 {
            first_token
        } else {
            native.predicted_tokens[step - 1]
        };
        let started = Instant::now();
        let archive_prediction = archive.decode_step(token).context("lossy KV gate decode")?;
        archive_decode_ms.push(elapsed_ms(started));
        let archive_signal = archive
            .last_token_signal()
            .context("lossy KV gate token signal")?;
        let native_prediction = native.predicted_tokens[step];
        let native_signal = native.signals[step];
        if native_prediction == archive_prediction {
            matching_tokens += 1;
        } else if first_token_mismatch_step.is_none() {
            first_token_mismatch_step = Some(step);
        }
        entropy_abs_drift.push(f64::from(
            (native_signal.entropy - archive_signal.entropy).abs(),
        ));
        top_logprob_abs_drift.push(f64::from(
            (native_signal.top_logprob - archive_signal.top_logprob).abs(),
        ));
    }
    Ok(ContinuationComparison {
        native_decode_ms: native.decode_ms,
        archive_decode_ms,
        matching_tokens,
        first_token_mismatch_step,
        entropy_abs_drift,
        top_logprob_abs_drift,
    })
}

fn cache_type_name(value: u32) -> Result<&'static str> {
    match value {
        GGML_TYPE_F32 => Ok("f32"),
        GGML_TYPE_F16 => Ok("f16"),
        GGML_TYPE_Q8_0 => Ok("q8_0"),
        GGML_TYPE_Q4_0 => Ok("q4_0"),
        _ => bail!("lossy KV gate does not support runtime K/V type {value}"),
    }
}

fn persist_and_read_payloads(
    native_kv: &[u8],
    recurrent: &[u8],
    archive_bytes: &[u8],
) -> Result<PersistedPayloads> {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock precedes Unix epoch")?
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "skippy-lossy-kv-gate-{}-{nonce}",
        std::process::id()
    ));
    fs::create_dir(&root).with_context(|| format!("create {}", root.display()))?;
    let native_path = root.join("native.bin");
    let archive_path = root.join("archive.bin");
    let result = (|| {
        let native_write_ms = write_payload(&native_path, native_kv, recurrent)?;
        let archive_write_ms = write_payload(&archive_path, archive_bytes, recurrent)?;
        let (native_bytes, native_read_ms) = read_payload(&native_path)?;
        let (archive_file_bytes, archive_read_ms) = read_payload(&archive_path)?;
        let native_split = native_kv.len();
        let archive_split = archive_bytes.len();
        if native_bytes.len() != native_split + recurrent.len()
            || archive_file_bytes.len() != archive_split + recurrent.len()
        {
            bail!("persisted gate payload length mismatch");
        }
        Ok(PersistedPayloads {
            native_kv: native_bytes[..native_split].to_vec(),
            native_recurrent: native_bytes[native_split..].to_vec(),
            archive_bytes: archive_file_bytes[..archive_split].to_vec(),
            cachegen_recurrent: archive_file_bytes[archive_split..].to_vec(),
            native_write_ms,
            archive_write_ms,
            native_read_ms,
            archive_read_ms,
        })
    })();
    let _ = fs::remove_dir_all(root);
    result
}

fn write_payload(path: &Path, first: &[u8], second: &[u8]) -> Result<f64> {
    let started = Instant::now();
    let mut file = File::create(path).with_context(|| format!("create {}", path.display()))?;
    file.write_all(first)?;
    file.write_all(second)?;
    file.sync_all()?;
    Ok(elapsed_ms(started))
}

fn read_payload(path: &PathBuf) -> Result<(Vec<u8>, f64)> {
    let started = Instant::now();
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    black_box(&bytes);
    Ok((bytes, elapsed_ms(started)))
}

fn percentile_99(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let index = ((sorted.len() as f64 * 0.99).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len().saturating_sub(1));
    sorted.get(index).copied().unwrap_or(0.0)
}

fn relative_regression(candidate: f64, baseline: f64) -> f64 {
    if baseline <= f64::EPSILON {
        if candidate <= baseline {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        (candidate - baseline) / baseline
    }
}

fn tokens_per_second(samples: &[f64]) -> f64 {
    let total_ms: f64 = samples.iter().sum();
    if total_ms <= f64::EPSILON {
        0.0
    } else {
        samples.len() as f64 * 1000.0 / total_ms
    }
}

fn restore_to_first_token_ms(read_ms: f64, import_ms: f64, decode_ms: &[f64]) -> f64 {
    read_ms + import_ms + decode_ms.first().copied().unwrap_or(0.0)
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

fn max_or_zero(values: &[f64]) -> f64 {
    values.iter().copied().fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy_cache::cachegen::lmcache::MAX_TOKENS_PER_CHUNK;
    use skippy_runtime::KV_PAGE_FLAG_V_TRANSPOSED;

    fn f16_bytes(values: usize) -> Vec<u8> {
        (0..values)
            .flat_map(|index| {
                skippy_protocol::binary::f32_to_f16_bits(index as f32 / 17.0).to_le_bytes()
            })
            .collect()
    }

    fn descriptor(flags: u64) -> RuntimeKvPageDesc {
        descriptor_with_tokens(flags, 4)
    }

    fn descriptor_with_tokens(flags: u64, token_count: u64) -> RuntimeKvPageDesc {
        let payload_bytes = token_count * 2 * 2 * 6;
        RuntimeKvPageDesc {
            version: 1,
            layer_start: 0,
            layer_end: 2,
            token_start: 0,
            token_count,
            layer_count: 2,
            k_type: GGML_TYPE_F16,
            v_type: GGML_TYPE_F16,
            k_row_bytes: 6,
            v_row_bytes: 6,
            v_element_bytes: 2,
            k_idx_row_bytes: 0,
            payload_bytes,
            flags,
            codec: 1,
            component_count: 0,
            components: Default::default(),
        }
    }

    #[test]
    fn archive_roundtrip_preserves_geometry_and_length() {
        let desc = descriptor(0);
        let raw = f16_bytes(48);
        let archive = encode_cachegen_kv_page(&desc, &raw).expect("encode");
        let decoded = decode_cachegen_kv_page(&desc, &archive.bytes).expect("decode");
        assert_eq!(decoded.len(), raw.len());
        assert_eq!(archive.tile_count, 4);
        assert_ne!(decoded, raw, "fixture must exercise lossy quantization");
    }

    #[test]
    fn transposed_v_layout_is_restored_before_native_import() {
        let desc = descriptor(KV_PAGE_FLAG_V_TRANSPOSED);
        let raw = f16_bytes(48);
        let archive = encode_cachegen_kv_page(&desc, &raw).expect("encode");
        let decoded = decode_cachegen_kv_page(&desc, &archive.bytes).expect("decode");
        assert_eq!(decoded.len(), raw.len());
        assert_eq!(archive.tile_count, 4);
    }

    fn turboquant_descriptor() -> RuntimeKvPageDesc {
        RuntimeKvPageDesc {
            version: 1,
            layer_start: 0,
            layer_end: 1,
            token_start: 0,
            token_count: 4,
            layer_count: 1,
            k_type: GGML_TYPE_F16,
            v_type: GGML_TYPE_F16,
            k_row_bytes: 256,
            v_row_bytes: 1024,
            v_element_bytes: 2,
            k_idx_row_bytes: 0,
            payload_bytes: 4 * (256 + 1024),
            flags: 0,
            codec: 1,
            component_count: 0,
            components: Default::default(),
        }
    }

    #[test]
    fn turboquant_archive_decodes_and_measures_through_the_codec_dispatch() {
        let desc = turboquant_descriptor();
        let raw = f16_bytes(desc.payload_bytes as usize / 2);
        let archive = encode_turboquant_kv_page(&desc, &raw).expect("encode");
        let decoded =
            decode_archive(KvArchiveCodec::TurboQuant, &desc, &archive.bytes).expect("decode");
        assert_eq!(decoded.len(), raw.len());
        assert!(archive.bytes.len() < raw.len() / 2);
        let key_nmse = stream_nmse(&desc, &raw, &decoded, KeyOrValue::Key).expect("f16 keys");
        let value_nmse = stream_nmse(&desc, &raw, &decoded, KeyOrValue::Value).expect("f16 values");
        assert!(key_nmse > 0.0 && key_nmse < 1.0, "key NMSE {key_nmse}");
        assert!(
            value_nmse > 0.0 && value_nmse < 1.0,
            "value NMSE {value_nmse}"
        );
    }

    #[test]
    fn archive_rejects_uncovered_descriptor_bytes() {
        let mut desc = descriptor(0);
        desc.payload_bytes += 2;
        let raw = f16_bytes(49);
        assert!(encode_cachegen_kv_page(&desc, &raw).is_err());
    }

    #[test]
    fn archive_chunks_long_transposed_pages_at_the_reference_tile_size() {
        let token_count = MAX_TOKENS_PER_CHUNK as u64 + 4;
        let desc = descriptor_with_tokens(KV_PAGE_FLAG_V_TRANSPOSED, token_count);
        let raw = f16_bytes(desc.payload_bytes as usize / 2);
        let archive = encode_cachegen_kv_page(&desc, &raw).expect("encode");
        let decoded = decode_cachegen_kv_page(&desc, &archive.bytes).expect("decode");
        assert_eq!(decoded.len(), raw.len());
        assert_eq!(archive.tile_count, 8);
    }

    #[test]
    fn restore_timing_contains_only_persisted_read_native_import_and_first_decode() {
        let ttft_ms = restore_to_first_token_ms(12.0, 34.0, &[5.0, 999.0]);
        assert_eq!(ttft_ms, 51.0);
    }
}
