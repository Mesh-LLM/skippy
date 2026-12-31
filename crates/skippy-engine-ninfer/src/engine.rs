//! The engine worker adapter: `--describe` prints [`DESCRIPTOR_JSON`] and a
//! `load` starts the resident engine.

use std::num::{NonZeroU32, NonZeroUsize};

use skippy_engine::{
    Adapter, Backend, BackendOwner, BackendState, Descriptor, DescriptorError, DeviceUuid,
    ErrorKind, Hardware, Load, LoadFailure, Loaded, ModelId, PROTOCOL_VERSION, Ready, ReadyDevice,
    Sha256Hex, ShutdownFailure, WeightsId,
};

use crate::ninfer::{self, Config, Profile, StartupError};

/// The descriptor printed for `--describe` and shipped as `engine.json`.
pub const DESCRIPTOR_JSON: &str = include_str!("../fixtures/descriptor.json");

pub struct NinferAdapter {
    descriptor: Descriptor,
}

#[derive(Debug, thiserror::Error)]
pub enum AdapterError {
    #[error(transparent)]
    Descriptor(#[from] DescriptorError),
    #[error("built-in descriptor differs from the NInfer engine constants")]
    Constants,
}

impl NinferAdapter {
    /// Parses the built-in descriptor and checks it against the engine
    /// constants. Touches no file, device or network.
    pub fn new() -> Result<Self, AdapterError> {
        let descriptor = Descriptor::from_json(DESCRIPTOR_JSON.trim_end().as_bytes())?;
        if !matches_constants(&descriptor) {
            return Err(AdapterError::Constants);
        }
        Ok(Self { descriptor })
    }
}

fn matches_constants(descriptor: &Descriptor) -> bool {
    let Hardware::Accelerator(gpu) = descriptor.hardware() else {
        return false;
    };
    let profiles = descriptor.profiles().iter().map(|profile| profile.as_str());
    let [model] = descriptor.models() else {
        return false;
    };
    gpu.backend() == Backend::Cuda
        && gpu.device_name() == ninfer::ENGINE_DEVICE_NAME
        && gpu.architecture() == "sm_120"
        && gpu.min_memory_bytes().get() == ninfer::ENGINE_MEMORY_FLOOR_BYTES
        && gpu.min_driver_api().map(NonZeroU32::get) == Some(ninfer::MIN_DRIVER_API_VERSION)
        && descriptor.max_context().get() == ninfer::MAX_CONTEXT
        && descriptor.max_output_tokens().get() == ninfer::MAX_OUTPUT_TOKENS
        && model.model_id.as_str() == ninfer::MODEL_ID
        && model.weights_id.as_str() == ninfer::WEIGHTS_ID
        && profiles.eq(Profile::ALL.map(Profile::id))
        && descriptor.default_profile().as_str() == Profile::Mtp4.id()
}

fn failure(kind: ErrorKind, message: &str) -> LoadFailure {
    LoadFailure::new(kind, message)
}

/// The configuration of a load that already fits the descriptor.
fn config(load: &Load) -> Result<Config, LoadFailure> {
    let invalid = |message: &'static str| failure(ErrorKind::InvalidRequest, message);
    let profile = Profile::parse(load.profile.as_str())
        .ok_or_else(|| invalid("profile is not offered by this engine"))?;
    let device = load
        .device
        .as_ref()
        .ok_or_else(|| invalid("a CUDA device is required"))?;
    if !device.uuid.is_cuda_stable() {
        return Err(invalid("device uuid is not a CUDA stable UUID"));
    }
    let cuda_ordinal =
        i32::try_from(device.ordinal).map_err(|_| invalid("device ordinal is out of range"))?;
    let capacity = usize::try_from(load.context.get())
        .ok()
        .and_then(NonZeroUsize::new)
        .ok_or_else(|| invalid("context is out of range"))?;
    Ok(Config {
        profile,
        bundle: load.model_path.as_path().to_path_buf(),
        model_id: load.model_id.to_string(),
        weights_id: load.weights_id.to_string(),
        cuda_ordinal,
        cuda_uuid: device.uuid.to_string(),
        capacity,
        qualification_directory: load
            .qualification_directory
            .as_ref()
            .map(|path| path.as_path().to_path_buf()),
    })
}

fn startup_failure(error: &StartupError) -> LoadFailure {
    match error {
        StartupError::Identity => failure(
            ErrorKind::InvalidRequest,
            "model identity is not served by this engine",
        ),
        StartupError::Unavailable => failure(
            ErrorKind::Unavailable,
            "this build cannot load NInfer on this platform",
        ),
        StartupError::Worker(_) => failure(ErrorKind::Unavailable, "NInfer startup failed"),
    }
}

/// The v1 ready reply from what the owner opened and measured.
fn ready(load: &Load, opened: &ninfer::Ready) -> Result<Ready, LoadFailure> {
    let internal = |message: &'static str| failure(ErrorKind::Internal, message);
    let model_id =
        ModelId::parse(opened.model_id).map_err(|_| internal("opened model ID is malformed"))?;
    let weights_id = WeightsId::parse(opened.weights_id)
        .map_err(|_| internal("opened weights digest is malformed"))?;
    let ordinal = u32::try_from(opened.cuda_ordinal)
        .map_err(|_| internal("opened CUDA ordinal is negative"))?;
    let uuid = DeviceUuid::parse(&opened.cuda_uuid)
        .map_err(|_| internal("opened CUDA UUID is malformed"))?;
    let image = Sha256Hex::parse(opened.ptx_sha256)
        .map_err(|_| internal("embedded image digest is malformed"))?;
    Ok(Ready {
        protocol_version: PROTOCOL_VERSION,
        engine_id: load.engine_id.clone(),
        profile: load.profile.clone(),
        model_id,
        weights_id,
        context: load.context,
        device: Some(ReadyDevice {
            ordinal,
            uuid,
            device_name: opened.device_name.clone(),
            architecture: opened.architecture.clone(),
            driver_api: NonZeroU32::new(opened.driver_api_version),
            total_bytes: opened.total_bytes,
            free_bytes: opened.free_bytes,
            required_bytes: opened.memory_floor_bytes,
        }),
        image_sha256: Some(image),
    })
}

fn close(running: ninfer::Running) -> Result<(), ShutdownFailure> {
    running.shutdown().map_err(|error| {
        skippy_engine::log_diagnostic(format_args!("skippy-engine-ninfer: {error:#}"));
        ShutdownFailure
    })
}

impl BackendOwner for ninfer::Running {
    fn state(&self) -> BackendState {
        self.owner_state()
    }

    fn close(self: Box<Self>) -> Result<(), ShutdownFailure> {
        close(*self)
    }
}

fn load_with(
    load: &Load,
    start: impl FnOnce(Config) -> Result<ninfer::Running, StartupError>,
) -> Result<Loaded, LoadFailure> {
    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return Err(failure(
            ErrorKind::Unsupported,
            "NInfer runs only on Linux x86_64",
        ));
    }
    let running = start(config(load)?).map_err(|error| {
        skippy_engine::log_diagnostic(format_args!("skippy-engine-ninfer: {error}"));
        startup_failure(&error)
    })?;
    match ready(load, running.ready()) {
        Ok(ready) => Ok(Loaded::new(ready, running.backend(), running)),
        Err(failure) => {
            let _logged = close(running);
            Err(failure)
        }
    }
}

impl Adapter for NinferAdapter {
    fn descriptor(&self) -> &Descriptor {
        &self.descriptor
    }

    fn load(&mut self, load: &Load) -> Result<Loaded, LoadFailure> {
        load_with(load, ninfer::start)
    }
}

#[cfg(test)]
mod tests;
