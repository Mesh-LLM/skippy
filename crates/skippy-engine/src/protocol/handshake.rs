//! Checks that a `load` fits a descriptor and that `ready` confirms that load.

use std::fmt;

use super::messages::{DeviceSelector, Load, Ready, ReadyDevice};
use crate::{AcceleratorRequirement, Backend, Descriptor, Hardware, PROTOCOL_VERSION};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HandshakeError {
    UnsupportedProtocolVersion(u32),
    Mismatch(&'static str),
    UnknownProfile,
    UnknownWeights,
    ModelIdMismatch,
    ContextExceedsMaximum {
        context: u32,
        max_context: u32,
    },
    DeviceForCpu,
    MissingDevice,
    CudaUuidNotStable,
    DriverApiMissing,
    DriverApiTooOld {
        required: u32,
        actual: u32,
    },
    RequiredBelowMinimum {
        required_bytes: u64,
        min_memory_bytes: u64,
    },
    FreeExceedsTotal {
        free_bytes: u64,
        total_bytes: u64,
    },
    InsufficientMemory {
        required_bytes: u64,
        total_bytes: u64,
        free_bytes: u64,
    },
}

impl fmt::Display for HandshakeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedProtocolVersion(v) => write!(f, "unsupported protocol_version {v}"),
            Self::Mismatch(field) => write!(f, "ready {field} does not match"),
            Self::UnknownProfile => f.write_str("profile is not offered by the engine"),
            Self::UnknownWeights => f.write_str("weights_id is not served by the engine"),
            Self::ModelIdMismatch => f.write_str("model_id is not canonical for weights_id"),
            Self::ContextExceedsMaximum {
                context,
                max_context,
            } => {
                write!(f, "context {context} exceeds max_context {max_context}")
            }
            Self::DeviceForCpu => f.write_str("a cpu engine takes no device"),
            Self::MissingDevice => f.write_str("an accelerator engine requires a device"),
            Self::CudaUuidNotStable => f.write_str("cuda device uuid is not a stable GPU- uuid"),
            Self::DriverApiMissing => f.write_str("driver_api is required by the descriptor"),
            Self::DriverApiTooOld { required, actual } => {
                write!(f, "driver_api {actual} is below the required {required}")
            }
            Self::RequiredBelowMinimum {
                required_bytes,
                min_memory_bytes,
            } => write!(
                f,
                "required_bytes {required_bytes} is below min_memory_bytes {min_memory_bytes}"
            ),
            Self::FreeExceedsTotal {
                free_bytes,
                total_bytes,
            } => {
                write!(
                    f,
                    "free_bytes {free_bytes} exceeds total_bytes {total_bytes}"
                )
            }
            Self::InsufficientMemory {
                required_bytes,
                total_bytes,
                free_bytes,
            } => write!(
                f,
                "required_bytes {required_bytes} exceeds total {total_bytes} or free {free_bytes}"
            ),
        }
    }
}

impl std::error::Error for HandshakeError {}

fn check_selector(
    hardware: &Hardware,
    device: Option<&DeviceSelector>,
) -> Result<(), HandshakeError> {
    match (hardware, device) {
        (Hardware::Cpu, None) => Ok(()),
        (Hardware::Cpu, Some(_)) => Err(HandshakeError::DeviceForCpu),
        (Hardware::Accelerator(_), None) => Err(HandshakeError::MissingDevice),
        (Hardware::Accelerator(gpu), Some(device)) => {
            if gpu.backend() == Backend::Cuda && !device.uuid.is_cuda_stable() {
                return Err(HandshakeError::CudaUuidNotStable);
            }
            Ok(())
        }
    }
}

impl Load {
    /// Checks this request against the engine's own descriptor.
    #[must_use = "a load that does not fit the descriptor must be refused"]
    pub fn check(&self, descriptor: &Descriptor) -> Result<(), HandshakeError> {
        if self.protocol_version != PROTOCOL_VERSION {
            return Err(HandshakeError::UnsupportedProtocolVersion(
                self.protocol_version,
            ));
        }
        if &self.engine_id != descriptor.id() {
            return Err(HandshakeError::Mismatch("engine_id"));
        }
        if descriptor.profile(self.profile.as_str()).is_none() {
            return Err(HandshakeError::UnknownProfile);
        }
        let model = descriptor
            .model_for_weights(&self.weights_id)
            .ok_or(HandshakeError::UnknownWeights)?;
        if model.model_id != self.model_id {
            return Err(HandshakeError::ModelIdMismatch);
        }
        if self.context > descriptor.max_context() {
            return Err(HandshakeError::ContextExceedsMaximum {
                context: self.context.get(),
                max_context: descriptor.max_context().get(),
            });
        }
        check_selector(descriptor.hardware(), self.device.as_ref())
    }
}

fn check_ready_device(
    gpu: &AcceleratorRequirement,
    selector: &DeviceSelector,
    device: &ReadyDevice,
) -> Result<(), HandshakeError> {
    if device.ordinal != selector.ordinal {
        return Err(HandshakeError::Mismatch("device.ordinal"));
    }
    if device.uuid != selector.uuid {
        return Err(HandshakeError::Mismatch("device.uuid"));
    }
    if device.device_name != gpu.device_name() {
        return Err(HandshakeError::Mismatch("device.device_name"));
    }
    if device.architecture != gpu.architecture() {
        return Err(HandshakeError::Mismatch("device.architecture"));
    }
    if let Some(required) = gpu.min_driver_api() {
        let actual = device.driver_api.ok_or(HandshakeError::DriverApiMissing)?;
        if actual < required {
            return Err(HandshakeError::DriverApiTooOld {
                required: required.get(),
                actual: actual.get(),
            });
        }
    }
    let min_memory_bytes = gpu.min_memory_bytes().get();
    if device.required_bytes < min_memory_bytes {
        return Err(HandshakeError::RequiredBelowMinimum {
            required_bytes: device.required_bytes,
            min_memory_bytes,
        });
    }
    if device.free_bytes > device.total_bytes {
        return Err(HandshakeError::FreeExceedsTotal {
            free_bytes: device.free_bytes,
            total_bytes: device.total_bytes,
        });
    }
    if device.total_bytes < device.required_bytes || device.free_bytes < device.required_bytes {
        return Err(HandshakeError::InsufficientMemory {
            required_bytes: device.required_bytes,
            total_bytes: device.total_bytes,
            free_bytes: device.free_bytes,
        });
    }
    Ok(())
}

impl Ready {
    /// Checks that `load` fits `descriptor` (as [`Load::check`] does) and that
    /// this reply confirms it.
    ///
    /// `image_sha256` is not checked here; it is bound by the package
    /// provenance, which the caller holds.
    #[must_use = "a ready that does not confirm the load must retire the worker"]
    pub fn check(&self, load: &Load, descriptor: &Descriptor) -> Result<(), HandshakeError> {
        load.check(descriptor)?;
        if self.protocol_version != load.protocol_version {
            return Err(HandshakeError::Mismatch("protocol_version"));
        }
        if self.engine_id != load.engine_id {
            return Err(HandshakeError::Mismatch("engine_id"));
        }
        if self.profile != load.profile {
            return Err(HandshakeError::Mismatch("profile"));
        }
        if self.model_id != load.model_id {
            return Err(HandshakeError::Mismatch("model_id"));
        }
        if self.weights_id != load.weights_id {
            return Err(HandshakeError::Mismatch("weights_id"));
        }
        if self.context != load.context {
            return Err(HandshakeError::Mismatch("context"));
        }
        match (
            descriptor.hardware(),
            load.device.as_ref(),
            self.device.as_ref(),
        ) {
            (Hardware::Cpu, None, None) => Ok(()),
            (Hardware::Accelerator(gpu), Some(selector), Some(device)) => {
                check_ready_device(gpu, selector, device)
            }
            _ => Err(HandshakeError::Mismatch("device")),
        }
    }
}
