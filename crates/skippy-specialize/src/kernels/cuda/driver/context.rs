use super::*;
use anyhow::bail;
use serde::Serialize;
use std::{cell::Cell, marker::PhantomData, ptr, rc::Rc};

/// Selected CUDA device properties collected when creating a context.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct DeviceInfo {
    pub ordinal: c_int,
    pub uuid: String,
    pub name: String,
    pub major: c_int,
    pub minor: c_int,
    pub total_bytes: usize,
    pub driver_version: c_int,
}

fn query_device_info(
    api: &Api,
    device: CuDevice,
    ordinal: c_int,
    driver_version: c_int,
) -> Result<DeviceInfo> {
    let mut name_buffer = [0 as c_char; DEVICE_NAME_BUFFER_BYTES];
    // SAFETY: name_buffer provides the writable capacity passed to the driver.
    check_cuda(
        unsafe {
            (api.cu_device_get_name)(
                name_buffer.as_mut_ptr(),
                DEVICE_NAME_BUFFER_BYTES as c_int,
                device,
            )
        },
        "cuDeviceGetName",
    )?;
    let name = decode_c_string_buffer(&name_buffer);
    if name.is_empty() {
        bail!("cuDeviceGetName returned an empty name for CUDA device {ordinal}");
    }
    let mut uuid = CuUuid { bytes: [0; 16] };
    // SAFETY: uuid is a writable CUuuid output and device came from cuDeviceGet.
    check_cuda(
        unsafe { (api.cu_device_get_uuid_v2)(&mut uuid, device) },
        "cuDeviceGetUuid_v2",
    )?;
    let mut major = 0;
    let mut minor = 0;
    // SAFETY: Both integer outputs are writable and device came from cuDeviceGet.
    check_cuda(
        unsafe { (api.cu_device_compute_capability)(&mut major, &mut minor, device) },
        "cuDeviceComputeCapability",
    )?;
    let mut total_bytes = 0;
    // SAFETY: total_bytes is a valid writable size_t output location.
    check_cuda(
        unsafe { (api.cu_device_total_mem_v2)(&mut total_bytes, device) },
        "cuDeviceTotalMem_v2",
    )?;
    Ok(DeviceInfo {
        ordinal,
        uuid: format_uuid(&uuid.bytes),
        name,
        major,
        minor,
        total_bytes,
        driver_version,
    })
}

fn format_uuid(bytes: &[u8; 16]) -> String {
    format!(
        "GPU-{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15],
    )
}
/// An owned CUDA context and the API table used to create it.
pub struct Context {
    pub(super) api: Api,
    raw: CuContext,
    info: DeviceInfo,
    uncertain: Cell<bool>,
    // CUDA contexts are current-thread state; never move or share this wrapper across threads.
    _thread_bound: PhantomData<Rc<()>>,
}

impl Context {
    /// Load the Linux CUDA driver, select `device_ordinal`, and create its current context.
    pub fn new(device_ordinal: c_int) -> Result<Self> {
        if device_ordinal < 0 {
            bail!("CUDA device ordinal must be nonnegative, got {device_ordinal}");
        }
        let api = Api::load()?;
        // SAFETY: `cuInit` takes only a flags value and the resolved pointer has the declared ABI.
        check_cuda(unsafe { (api.cu_init)(0) }, "cuInit")?;
        let mut driver_version = 0;
        // SAFETY: `driver_version` is a valid writable output location for the driver call.
        check_cuda(
            unsafe { (api.cu_driver_get_version)(&mut driver_version) },
            "cuDriverGetVersion",
        )?;
        let mut device = -1;
        // SAFETY: `device` is writable and the ordinal was checked above.
        check_cuda(
            unsafe { (api.cu_device_get)(&mut device, device_ordinal) },
            "cuDeviceGet",
        )?;
        let info = query_device_info(&api, device, device_ordinal, driver_version)?;
        anyhow::ensure!(
            (info.major, info.minor) == (12, 0),
            "NInfer requires SM120, got {}.{}",
            info.major,
            info.minor
        );
        let mut raw = ptr::null_mut();
        // SAFETY: `raw` is writable; `device` is a valid driver device handle.
        check_cuda(
            unsafe { (api.cu_ctx_create_v2)(&mut raw, 0, device) },
            "cuCtxCreate_v2",
        )?;
        if raw.is_null() {
            bail!("cuCtxCreate_v2 succeeded but returned a null context");
        }
        let context = Self {
            api,
            raw,
            info,
            uncertain: Cell::new(false),
            _thread_bound: PhantomData,
        };
        context.pop()?;
        Ok(context)
    }
    /// Return the selected device's immutable properties.
    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }
    /// Return currently free and total bytes visible to the current CUDA context.
    pub fn memory(&self) -> Result<(usize, usize)> {
        let _current_context = self.activate()?;
        let mut free_bytes = 0;
        let mut total_bytes = 0;
        // SAFETY: Both outputs are valid writable size_t locations; this context is still alive.
        check_cuda(
            unsafe { (self.api.cu_mem_get_info_v2)(&mut free_bytes, &mut total_bytes) },
            "cuMemGetInfo_v2",
        )?;
        Ok((free_bytes, total_bytes))
    }
    /// Wait for work previously submitted to this context to finish.
    pub fn synchronize(&self) -> Result<()> {
        let _current_context = self.activate()?;
        // SAFETY: The API call has no pointer arguments and this context remains alive.
        check_cuda(
            unsafe { (self.api.cu_ctx_synchronize)() },
            "cuCtxSynchronize",
        )
    }

    /// A failed retirement leaves this context's allocations to context destruction.
    pub(in crate::kernels::cuda) fn retire(&self) -> Result<()> {
        let result = self.synchronize();
        if result.is_err() {
            self.abandon();
        }
        result
    }

    pub(in crate::kernels::cuda) fn abandon(&self) {
        self.uncertain.set(true);
    }

    pub(in crate::kernels::cuda) fn can_release_children(&self) -> bool {
        !self.uncertain.get()
    }
    pub fn activate(&self) -> Result<CurrentContextGuard<'_>> {
        // SAFETY: this thread-bound context is live for the lifetime of the guard.
        check_cuda(
            unsafe { (self.api.cu_ctx_push_current_v2)(self.raw) },
            "cuCtxPushCurrent_v2",
        )?;
        Ok(CurrentContextGuard(self))
    }

    fn pop(&self) -> Result<()> {
        let mut popped = ptr::null_mut();
        // SAFETY: popped is writable and the driver's context stack is thread-local.
        check_cuda(
            unsafe { (self.api.cu_ctx_pop_current_v2)(&mut popped) },
            "cuCtxPopCurrent_v2",
        )?;
        if popped != self.raw {
            if !popped.is_null() {
                // SAFETY: restore the live context the driver just removed from this thread.
                report_cleanup_error("restore unexpected CUDA context", unsafe {
                    (self.api.cu_ctx_push_current_v2)(popped)
                });
            }
            bail!("CUDA context stack changed while another context was active");
        }
        Ok(())
    }
}

/// Restores the previous current context. Guards drop in reverse order of creation.
#[must_use]
pub struct CurrentContextGuard<'ctx>(&'ctx Context);

impl Drop for CurrentContextGuard<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.0.pop() {
            tracing::warn!(%error, "failed to restore prior CUDA context");
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: this wrapper uniquely owns the context and the API retains libcuda.
        report_cleanup_error("cuCtxDestroy_v2", unsafe {
            (self.api.cu_ctx_destroy_v2)(self.raw)
        });
    }
}
