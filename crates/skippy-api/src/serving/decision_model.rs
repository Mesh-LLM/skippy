//! Open native decision models identified by their GGUF metadata.

use std::{path::Path, sync::Arc};

use anyhow::{Context, Result, ensure};
use skippy_inference_api::InferenceBackend;
use skippy_model_artifact::gguf::{GgufCompactMeta, scan_gguf_compact_meta};
use skippy_runtime::ClefModel;
use skippy_serving::DecisionModelBackend;

use super::ModelLoadRequest;

/// Default for a model whose decision graph reserves one batch for the entire input.
/// An explicit context size takes precedence over this default.
pub fn default_decision_context_tokens(meta: &GgufCompactMeta) -> Option<u32> {
    // Clef's joint read reserves compute that scales quadratically with the full
    // context. The ordinary KV-cache budget does not account for that buffer.
    is_clef(meta).then_some(2048)
}

fn is_clef(meta: &GgufCompactMeta) -> bool {
    meta.architecture == "clef"
}

pub(super) fn open(request: &ModelLoadRequest) -> Result<Option<Arc<dyn InferenceBackend>>> {
    let config = &request.runtime.config;
    let Some(path) = config.model_path.as_deref().map(Path::new) else {
        return Ok(None);
    };
    if !scan_gguf_compact_meta(path).as_ref().is_some_and(is_clef) {
        return Ok(None);
    }
    ensure!(
        config.stage_index == 0
            && config.layer_start == 0
            && config.upstream.is_none()
            && config.downstream.is_none()
            && config.resident_tensor_names.is_empty(),
        "Clef requires the complete model on a single worker"
    );
    ensure!(
        config.selected_device.is_none(),
        "Clef uses the runtime's default GPU placement; explicit device selection is unsupported"
    );
    let model_id = request
        .openai
        .model_id
        .as_deref()
        .unwrap_or(&config.model_id);
    let context = usize::try_from(config.ctx_size).context("convert the Clef context size")?;
    let threads = request
        .runtime
        .n_threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));
    let gpu_layers = usize::try_from(config.n_gpu_layers).ok();
    let model = Arc::new(ClefModel::open(path, context, threads, gpu_layers)?);
    let backend: Arc<dyn InferenceBackend> = Arc::new(DecisionModelBackend::new(model_id, model));
    let backend = match &request.guardrails {
        Some(guardrails) => guardrails.wrap_backend_with_telemetry(
            backend,
            Some(context),
            request.guardrail_telemetry.clone(),
        ),
        None => backend,
    };
    Ok(Some(backend))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clef_defaults_to_a_bounded_joint_batch() {
        let mut meta = GgufCompactMeta {
            architecture: "clef".into(),
            context_length: 131_072,
            ..Default::default()
        };
        assert_eq!(default_decision_context_tokens(&meta), Some(2048));
        meta.architecture = "qwen3".into();
        assert_eq!(default_decision_context_tokens(&meta), None);
    }
}
