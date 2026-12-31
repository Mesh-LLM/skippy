//! Linux CUDA driver symbols and their lifetime owner.

mod buffer;
mod context;
mod graph;
mod module;
mod stream;
mod tensor_map;
pub(super) use graph::{GraphPart, GraphTemplate, NodeKind, TemplateApi};
pub(super) use stream::Stream;
pub(super) use tensor_map::{MapKind, TensorMaps};

pub use buffer::Buffer;
pub use context::{Context, DeviceInfo};
pub(super) use module::Function;
pub(super) use module::FunctionHandle;
pub(super) use module::Module;

use anyhow::{Result, anyhow};
use libloading::Library;
use std::ffi::{c_char, c_int, c_uint, c_void};

type CuResult = c_int;
type CuDevice = c_int;
type CuDevicePtr = u64;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuStream = *mut c_void;

const CUDA_SUCCESS: CuResult = 0;
const CUDA_ERROR_INVALID_VALUE: CuResult = 1;
const DEVICE_NAME_BUFFER_BYTES: usize = 256;
const JIT_LOG_BUFFER_BYTES: usize = 16 * 1024;
const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: c_int = 3;
const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;
const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
const CU_JIT_INFO_LOG_BUFFER: c_int = 3;
const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_int = 4;
const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;
const CU_JIT_LOG_VERBOSE: c_int = 12;

type CuInitFn = unsafe extern "C" fn(c_uint) -> CuResult;
type CuDriverGetVersionFn = unsafe extern "C" fn(*mut c_int) -> CuResult;
type CuDeviceGetFn = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
type CuDeviceGetNameFn = unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult;
#[repr(C)]
struct CuUuid {
    bytes: [u8; 16],
}
type CuDeviceGetUuidV2Fn = unsafe extern "C" fn(*mut CuUuid, CuDevice) -> CuResult;
type CuDeviceComputeCapabilityFn =
    unsafe extern "C" fn(*mut c_int, *mut c_int, CuDevice) -> CuResult;
type CuDeviceTotalMemV2Fn = unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult;
type CuCtxCreateV2Fn = unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult;
type CuCtxDestroyV2Fn = unsafe extern "C" fn(CuContext) -> CuResult;
type CuCtxPushCurrentV2Fn = unsafe extern "C" fn(CuContext) -> CuResult;
type CuCtxPopCurrentV2Fn = unsafe extern "C" fn(*mut CuContext) -> CuResult;
type CuCtxSynchronizeFn = unsafe extern "C" fn() -> CuResult;
type CuMemGetInfoV2Fn = unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult;
type CuMemAllocV2Fn = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
type CuMemFreeV2Fn = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
type CuMemcpyHtoDV2Fn = unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
type CuMemcpyDtoHV2Fn = unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
type CuMemcpyDtoDAsyncV2Fn =
    unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> CuResult;
type CuMemsetD8V2Fn = unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult;
type CuStreamCreateFn = unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult;
type CuStreamOperationFn = unsafe extern "C" fn(CuStream) -> CuResult;
type CuModuleLoadDataExFn = unsafe extern "C" fn(
    *mut CuModule,
    *const c_void,
    c_uint,
    *mut c_int,
    *mut *mut c_void,
) -> CuResult;
type CuModuleUnloadFn = unsafe extern "C" fn(CuModule) -> CuResult;
type CuModuleGetFunctionFn =
    unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type CuLaunchKernelFn = unsafe extern "C" fn(
    CuFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CuStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;
type CuFuncGetAttributeFn = unsafe extern "C" fn(*mut c_int, c_int, CuFunction) -> CuResult;
type CuFuncSetAttributeFn = unsafe extern "C" fn(CuFunction, c_int, c_int) -> CuResult;
type CuFuncGetParamInfoFn =
    unsafe extern "C" fn(CuFunction, usize, *mut usize, *mut usize) -> CuResult;
type CuFuncGetParamCountFn = unsafe extern "C" fn(CuFunction, *mut usize) -> CuResult;
type CuTensorMapEncodeTiledFn = unsafe extern "C" fn(
    *mut tensor_map::TensorMap,
    c_uint,
    c_uint,
    *mut c_void,
    *const u64,
    *const u64,
    *const c_uint,
    *const c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
) -> CuResult;
struct Api {
    cu_init: CuInitFn,
    cu_driver_get_version: CuDriverGetVersionFn,
    cu_device_get: CuDeviceGetFn,
    cu_device_get_name: CuDeviceGetNameFn,
    cu_device_get_uuid_v2: CuDeviceGetUuidV2Fn,
    cu_device_compute_capability: CuDeviceComputeCapabilityFn,
    cu_device_total_mem_v2: CuDeviceTotalMemV2Fn,
    cu_ctx_create_v2: CuCtxCreateV2Fn,
    cu_ctx_destroy_v2: CuCtxDestroyV2Fn,
    cu_ctx_push_current_v2: CuCtxPushCurrentV2Fn,
    cu_ctx_pop_current_v2: CuCtxPopCurrentV2Fn,
    cu_ctx_synchronize: CuCtxSynchronizeFn,
    cu_mem_get_info_v2: CuMemGetInfoV2Fn,
    cu_mem_alloc_v2: CuMemAllocV2Fn,
    cu_mem_free_v2: CuMemFreeV2Fn,
    cu_memcpy_htod_v2: CuMemcpyHtoDV2Fn,
    cu_memcpy_dtoh_v2: CuMemcpyDtoHV2Fn,
    cu_memcpy_dtod_async_v2: CuMemcpyDtoDAsyncV2Fn,
    cu_memset_d8_v2: CuMemsetD8V2Fn,
    cu_stream_create: CuStreamCreateFn,
    cu_stream_synchronize: CuStreamOperationFn,
    cu_stream_destroy_v2: CuStreamOperationFn,
    cu_module_load_data_ex: CuModuleLoadDataExFn,
    cu_module_unload: CuModuleUnloadFn,
    cu_module_get_function: CuModuleGetFunctionFn,
    cu_launch_kernel: CuLaunchKernelFn,
    cu_func_get_attribute: CuFuncGetAttributeFn,
    cu_func_set_attribute: CuFuncSetAttributeFn,
    cu_func_get_param_info: CuFuncGetParamInfoFn,
    cu_func_get_param_count: Option<CuFuncGetParamCountFn>,
    cu_tensor_map_encode_tiled: CuTensorMapEncodeTiledFn,
    /// Last, so it outlives the functions above.
    library: Library,
}

impl Api {
    fn load() -> Result<Self> {
        // SAFETY: The loaded library is retained in `Api`; each resolved symbol below is assigned
        // only to the CUDA Driver ABI function type declared for that symbol.
        let library = unsafe { Library::new("libcuda.so.1") }
            .map_err(|error| anyhow!("failed to load CUDA driver libcuda.so.1: {error}"))?;
        Ok(Self {
            cu_init: load_symbol(&library, b"cuInit\0")?,
            cu_driver_get_version: load_symbol(&library, b"cuDriverGetVersion\0")?,
            cu_device_get: load_symbol(&library, b"cuDeviceGet\0")?,
            cu_device_get_name: load_symbol(&library, b"cuDeviceGetName\0")?,
            cu_device_get_uuid_v2: load_symbol(&library, b"cuDeviceGetUuid_v2\0")?,
            cu_device_compute_capability: load_symbol(&library, b"cuDeviceComputeCapability\0")?,
            cu_device_total_mem_v2: load_symbol(&library, b"cuDeviceTotalMem_v2\0")?,
            cu_ctx_create_v2: load_symbol(&library, b"cuCtxCreate_v2\0")?,
            cu_ctx_destroy_v2: load_symbol(&library, b"cuCtxDestroy_v2\0")?,
            cu_ctx_push_current_v2: load_symbol(&library, b"cuCtxPushCurrent_v2\0")?,
            cu_ctx_pop_current_v2: load_symbol(&library, b"cuCtxPopCurrent_v2\0")?,
            cu_ctx_synchronize: load_symbol(&library, b"cuCtxSynchronize\0")?,
            cu_mem_get_info_v2: load_symbol(&library, b"cuMemGetInfo_v2\0")?,
            cu_mem_alloc_v2: load_symbol(&library, b"cuMemAlloc_v2\0")?,
            cu_mem_free_v2: load_symbol(&library, b"cuMemFree_v2\0")?,
            cu_memcpy_htod_v2: load_symbol(&library, b"cuMemcpyHtoD_v2\0")?,
            cu_memcpy_dtoh_v2: load_symbol(&library, b"cuMemcpyDtoH_v2\0")?,
            cu_memcpy_dtod_async_v2: load_symbol(&library, b"cuMemcpyDtoDAsync_v2\0")?,
            cu_memset_d8_v2: load_symbol(&library, b"cuMemsetD8_v2\0")?,
            cu_stream_create: load_symbol(&library, b"cuStreamCreate\0")?,
            cu_stream_synchronize: load_symbol(&library, b"cuStreamSynchronize\0")?,
            cu_stream_destroy_v2: load_symbol(&library, b"cuStreamDestroy_v2\0")?,
            cu_module_load_data_ex: load_symbol(&library, b"cuModuleLoadDataEx\0")?,
            cu_module_unload: load_symbol(&library, b"cuModuleUnload\0")?,
            cu_module_get_function: load_symbol(&library, b"cuModuleGetFunction\0")?,
            cu_launch_kernel: load_symbol(&library, b"cuLaunchKernel\0")?,
            cu_func_get_attribute: load_symbol(&library, b"cuFuncGetAttribute\0")?,
            cu_func_set_attribute: load_symbol(&library, b"cuFuncSetAttribute\0")?,
            cu_func_get_param_info: load_symbol(&library, b"cuFuncGetParamInfo\0")?,
            cu_func_get_param_count: load_symbol(&library, b"cuFuncGetParamCount\0").ok(),
            cu_tensor_map_encode_tiled: load_symbol(&library, b"cuTensorMapEncodeTiled\0")?,
            library,
        })
    }
}

fn load_symbol<T: Copy>(library: &Library, name: &'static [u8]) -> Result<T> {
    // SAFETY: Call sites use NUL-terminated CUDA symbol names and the matching ABI function type;
    // the returned pointer remains valid because `Api` retains `library`.
    let symbol = unsafe { library.get::<T>(name) }.map_err(|error| {
        let symbol_name = String::from_utf8_lossy(&name[..name.len().saturating_sub(1)]);
        anyhow!("failed to resolve CUDA driver symbol {symbol_name}: {error}")
    })?;
    Ok(*symbol)
}
fn check_cuda(result: CuResult, operation: &str) -> Result<()> {
    if result == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(anyhow!("{operation} failed with CUDA result code {result}"))
    }
}
fn report_cleanup_error(operation: &str, result: CuResult) {
    if result != CUDA_SUCCESS {
        tracing::warn!(
            operation,
            result_code = result,
            "CUDA cleanup operation failed"
        );
    }
}
fn decode_c_string_buffer(buffer: &[c_char]) -> String {
    let length = buffer
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(buffer.len());
    let bytes: Vec<u8> = buffer[..length]
        .iter()
        .map(|byte| byte.to_ne_bytes()[0])
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}
fn format_jit_logs(info_log: &str, error_log: &str) -> String {
    match (info_log.is_empty(), error_log.is_empty()) {
        (true, true) => String::new(),
        (false, true) => format!("info: {info_log}"),
        (true, false) => format!("error: {error_log}"),
        (false, false) => format!("info: {info_log}\nerror: {error_log}"),
    }
}
