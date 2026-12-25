//! The engine on its worker thread.
use super::{
    Config, MODEL_ID, Ready, WEIGHTS_ID,
    admission::{DeviceEvidence, admit, drafting, engine_threshold},
    qualification::Sink,
    request::{ContextWindow, Termination as ServingTermination},
    tokenizer::BundleTokenizer,
    worker::{Startup, State, Worker},
};
use anyhow::{Context, Result, ensure};
use skippy_inference_api::{FinishReason, InferenceError};
use skippy_specialize::{
    artifact::schema::ModelIdentity,
    kernels::{
        Cancelled, DeviceInfo, Finish, ResidentLaunch, ResidentMemory, Termination,
        with_qwen_resident,
    },
    packages::qwen3_8_27b::native_source::NativeModelSource,
};
use std::{
    ops::ControlFlow,
    sync::{Arc, mpsc::SyncSender},
};

const PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ninfer.ptx"));
const PTX_SHA256: &str = env!("SKIPPY_EMBEDDED_NINFER_PTX_SHA256");

/// Check the opened device before anything is compiled or uploaded, and describe it.
fn admit_device(
    ordinal: i32,
    selected_uuid: &str,
    device: &DeviceInfo,
    memory: &ResidentMemory,
) -> Result<Ready> {
    let evidence = DeviceEvidence {
        ordinal: device.ordinal,
        uuid: &device.uuid,
        compute: (device.major, device.minor),
        driver_api_version: device.driver_version.try_into()?,
        total_bytes: memory.total_bytes,
        free_bytes: memory.free_bytes,
    };
    let required_bytes = engine_threshold(
        selected_uuid,
        &device.name,
        &device.uuid,
        memory.floor_bytes,
    )?;
    let profile = skippy_hardware_profile::host_runtime_profile();
    admit(ordinal, &evidence, &profile.gpus, required_bytes)?;
    Ok(Ready {
        model_id: MODEL_ID,
        weights_id: WEIGHTS_ID,
        cuda_ordinal: evidence.ordinal,
        cuda_uuid: device.uuid.clone(),
        driver_api_version: evidence.driver_api_version,
        total_bytes: evidence.total_bytes,
        free_bytes: evidence.free_bytes,
        memory_floor_bytes: required_bytes,
        ptx_sha256: PTX_SHA256,
        device_name: device.name.clone(),
        architecture: format!("sm_{}{}", device.major, device.minor),
    })
}

pub(super) fn run(config: Config, worker: &Worker, publish: SyncSender<Startup>) -> Result<()> {
    // Opening a FIFO or a device node could block before the reader checks the open handle.
    let metadata = std::fs::metadata(&config.bundle).context("inspect NInfer bundle")?;
    ensure!(metadata.is_file(), "NInfer bundle must be a regular file");
    let identity = ModelIdentity {
        model_id: MODEL_ID.into(),
        weights_id: WEIGHTS_ID.into(),
    };
    let mut source = NativeModelSource::open_for_identity(&config.bundle, &identity)
        .with_context(|| format!("verify NInfer bundle {}", config.bundle.display()))?;
    let tokenizer = Arc::new(BundleTokenizer::new(
        &source.tokenizer_json()?,
        source.chat_template()?,
        source.eos_ids()?,
    )?);
    let qualification = config.qualification_directory.map(Sink::new).transpose()?;
    let ordinal = config.cuda_ordinal;
    let window = ContextWindow(config.capacity);

    with_qwen_resident(
        source,
        ResidentLaunch {
            ordinal,
            capacity: config.capacity,
            ptx: std::str::from_utf8(PTX).context("embedded NInfer PTX is not UTF-8")?,
            drafting: drafting(config.profile),
        },
        |device, memory| admit_device(ordinal, &config.cuda_uuid, device, &memory),
        |engine, ready| {
            skippy_engine::log_diagnostic(format_args!(
                "skippy-engine-ninfer: {} ready on CUDA device {} with image {}",
                ready.model_id, ready.cuda_ordinal, ready.ptx_sha256
            ));
            let eos = tokenizer.clone();
            worker.serve(
                publish,
                State {
                    ready,
                    tokenizer,
                    window,
                    qualification,
                },
                &mut |plan, cancelled, on_token, trace| {
                    let termination = match plan.termination {
                        ServingTermination::Normal(_) => Termination::StopTokens {
                            eos: &eos.eos,
                            stop: &[],
                        },
                        ServingTermination::FixedCount(_) => Termination::FixedCount,
                    };
                    let request = match engine.request(&plan.ids, plan.limit, termination) {
                        Ok(request) => request,
                        // The plan was checked against the same limits before admission.
                        Err(error) => {
                            return ControlFlow::Continue(Err(InferenceError::internal(format!(
                                "NInfer refused an admitted request: {error:#}"
                            ))));
                        }
                    };
                    let result = engine
                        .generate(
                            request,
                            cancelled,
                            &mut |id| on_token(id).map_err(anyhow::Error::new),
                            trace,
                        )
                        .map(|outcome| match outcome.finish {
                            Finish::Length => FinishReason::Length,
                            Finish::Eos | Finish::Stop => FinishReason::Stop,
                        })
                        .map_err(|error| {
                            if error.is::<Cancelled>() {
                                InferenceError::cancelled("NInfer request cancelled")
                            } else if let Some(inference) = error.downcast_ref::<InferenceError>() {
                                inference.clone()
                            } else {
                                InferenceError::backend(format!(
                                    "NInfer generation failed: {error:#}"
                                ))
                            }
                        });
                    if engine.available() {
                        ControlFlow::Continue(result)
                    } else {
                        ControlFlow::Break(result)
                    }
                },
            )?;
            ensure!(
                engine.available(),
                "NInfer worker stopped after failed CUDA retirement"
            );
            Ok(())
        },
    )
}
