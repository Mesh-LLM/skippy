use std::fmt;
use std::num::{NonZeroU32, NonZeroU64};

use serde::{Deserialize, Serialize};

use super::{Backend, DescriptorError, present};

const MAX_HARDWARE_TEXT_LEN: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardwareError {
    CpuFieldPresent(&'static str),
    CpuMinMemoryNotZero,
    MissingField(&'static str),
    InvalidText(&'static str),
    ZeroMinMemory,
    ZeroDriverApi,
    CudaRequiresDriverApi,
}

impl fmt::Display for HardwareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CpuFieldPresent(field) => write!(f, "cpu hardware must not set {field}"),
            Self::CpuMinMemoryNotZero => f.write_str("cpu hardware min_memory_bytes must be 0"),
            Self::MissingField(field) => write!(f, "accelerator hardware requires {field}"),
            Self::InvalidText(field) => write!(
                f,
                "{field} must be 1 to {MAX_HARDWARE_TEXT_LEN} printable ASCII characters, not all spaces"
            ),
            Self::ZeroMinMemory => f.write_str("accelerator min_memory_bytes must be positive"),
            Self::ZeroDriverApi => f.write_str("min_driver_api must be positive"),
            Self::CudaRequiresDriverApi => f.write_str("cuda hardware requires min_driver_api"),
        }
    }
}

impl From<HardwareError> for DescriptorError {
    fn from(error: HardwareError) -> Self {
        Self::Hardware(error)
    }
}

/// The device an engine needs. CPU engines carry no device requirement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "HardwareWire", into = "HardwareWire")]
pub enum Hardware {
    Cpu,
    Accelerator(AcceleratorRequirement),
}

/// A GPU or other accelerator an adapter must find and verify before launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcceleratorRequirement {
    backend: Backend,
    device_name: String,
    architecture: String,
    min_memory_bytes: NonZeroU64,
    min_driver_api: Option<NonZeroU32>,
}

impl AcceleratorRequirement {
    #[must_use]
    pub fn backend(&self) -> Backend {
        self.backend
    }

    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    #[must_use]
    pub fn architecture(&self) -> &str {
        &self.architecture
    }

    #[must_use]
    pub fn min_memory_bytes(&self) -> NonZeroU64 {
        self.min_memory_bytes
    }

    #[must_use]
    pub fn min_driver_api(&self) -> Option<NonZeroU32> {
        self.min_driver_api
    }
}

impl Hardware {
    #[must_use]
    pub fn backend(&self) -> Backend {
        match self {
            Self::Cpu => Backend::Cpu,
            Self::Accelerator(requirement) => requirement.backend,
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct HardwareWire {
    backend: Backend,
    #[serde(
        default,
        deserialize_with = "present",
        skip_serializing_if = "Option::is_none"
    )]
    device_name: Option<String>,
    #[serde(
        default,
        deserialize_with = "present",
        skip_serializing_if = "Option::is_none"
    )]
    architecture: Option<String>,
    #[serde(
        default,
        deserialize_with = "present",
        skip_serializing_if = "Option::is_none"
    )]
    min_driver_api: Option<u32>,
    min_memory_bytes: u64,
}

fn hardware_text(value: Option<String>, field: &'static str) -> Result<String, HardwareError> {
    let value = value.ok_or(HardwareError::MissingField(field))?;
    let printable = value.bytes().all(|b| (b' '..=b'~').contains(&b));
    let blank = value.bytes().all(|b| b == b' ');
    if blank || value.len() > MAX_HARDWARE_TEXT_LEN || !printable {
        return Err(HardwareError::InvalidText(field));
    }
    Ok(value)
}

fn cpu_hardware(wire: HardwareWire) -> Result<Hardware, HardwareError> {
    if wire.device_name.is_some() {
        return Err(HardwareError::CpuFieldPresent("device_name"));
    }
    if wire.architecture.is_some() {
        return Err(HardwareError::CpuFieldPresent("architecture"));
    }
    if wire.min_driver_api.is_some() {
        return Err(HardwareError::CpuFieldPresent("min_driver_api"));
    }
    if wire.min_memory_bytes != 0 {
        return Err(HardwareError::CpuMinMemoryNotZero);
    }
    Ok(Hardware::Cpu)
}

fn accelerator_hardware(wire: HardwareWire) -> Result<Hardware, HardwareError> {
    let device_name = hardware_text(wire.device_name, "device_name")?;
    let architecture = hardware_text(wire.architecture, "architecture")?;
    let min_memory_bytes =
        NonZeroU64::new(wire.min_memory_bytes).ok_or(HardwareError::ZeroMinMemory)?;
    let min_driver_api = wire
        .min_driver_api
        .map(|api| NonZeroU32::new(api).ok_or(HardwareError::ZeroDriverApi))
        .transpose()?;
    if wire.backend == Backend::Cuda && min_driver_api.is_none() {
        return Err(HardwareError::CudaRequiresDriverApi);
    }
    Ok(Hardware::Accelerator(AcceleratorRequirement {
        backend: wire.backend,
        device_name,
        architecture,
        min_memory_bytes,
        min_driver_api,
    }))
}

impl TryFrom<HardwareWire> for Hardware {
    type Error = DescriptorError;

    fn try_from(wire: HardwareWire) -> Result<Self, Self::Error> {
        let hardware = match wire.backend {
            Backend::Cpu => cpu_hardware(wire),
            _ => accelerator_hardware(wire),
        };
        hardware.map_err(DescriptorError::from)
    }
}

impl From<Hardware> for HardwareWire {
    fn from(hardware: Hardware) -> Self {
        match hardware {
            Hardware::Cpu => Self {
                backend: Backend::Cpu,
                device_name: None,
                architecture: None,
                min_driver_api: None,
                min_memory_bytes: 0,
            },
            Hardware::Accelerator(requirement) => Self {
                backend: requirement.backend,
                device_name: Some(requirement.device_name),
                architecture: Some(requirement.architecture),
                min_driver_api: requirement.min_driver_api.map(NonZeroU32::get),
                min_memory_bytes: requirement.min_memory_bytes.get(),
            },
        }
    }
}
