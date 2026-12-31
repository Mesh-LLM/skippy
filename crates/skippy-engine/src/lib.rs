//! Engine worker contract, version 1.

#![warn(clippy::print_stderr)]

mod descriptor;
mod protocol;
mod wire_shape;
mod worker;

pub use descriptor::{
    AcceleratorRequirement, Backend, Capability, Descriptor, DescriptorError, EngineId, Format,
    FormatId, Hardware, HardwareError, MAX_DESCRIPTOR_BYTES, MagicHex, Model, ModelId, ModelSource,
    PROTOCOL_VERSION, ProfileId, RESERVED_ENGINE_SELECTORS, SCHEMA_VERSION, SourceFile, SourceRepo,
    SourceRevision, WeightsId,
};
pub use protocol::{
    AbsolutePath, DeviceSelector, DeviceUuid, ErrorKind, ErrorReply, FinishReason, Finished,
    HandshakeError, Job, JobId, JobSequence, Load, MAX_MESSAGE_BYTES, ProtocolError, Ready,
    ReadyDevice, Reply, ReplyId, Request, RequestId, Sha256Hex, Usage,
};
pub use worker::{
    Adapter, BackendOwner, BackendState, LoadFailure, Loaded, ShutdownFailure, log_diagnostic, run,
};
