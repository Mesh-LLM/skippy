use super::*;
use crate::kernels::{entry::Entry, ptx};
use anyhow::{bail, ensure};
use std::{ffi::CString, marker::PhantomData, ptr, rc::Rc};

/// A loaded PTX module that unloads before its borrowed context can be dropped.
pub(in crate::kernels::cuda) struct Module<'ctx> {
    context: &'ctx Context,
    raw: CuModule,
    _thread_bound: PhantomData<Rc<()>>,
}
impl<'ctx> Module<'ctx> {
    pub(in crate::kernels::cuda) const fn context(&self) -> &'ctx Context {
        self.context
    }
    /// Resolve a named entry and check its driver-reported block size before use.
    pub(in crate::kernels::cuda) fn function<'module>(
        &'module self,
        entry: Entry,
    ) -> Result<Function<'module, 'ctx>> {
        let name = CString::new(entry.name())?;
        let _current_context = self.context.activate()?;
        let mut raw = ptr::null_mut();
        // SAFETY: raw is writable, name is NUL-terminated, and the module is live.
        check_cuda(
            unsafe { (self.context.api.cu_module_get_function)(&mut raw, self.raw, name.as_ptr()) },
            "cuModuleGetFunction",
        )?;
        ensure!(
            !raw.is_null(),
            "CUDA returned a null function for {}",
            entry.name()
        );
        let function = Function {
            module: self,
            raw,
            entry,
        };
        let max_threads = function.attribute(
            CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
            "maximum threads per block",
        )?;
        ensure!(
            max_threads == i32::try_from(entry.threads())?,
            "unexpected driver launch limit for {}: {max_threads}",
            entry.name()
        );
        function.check_parameters()?;
        if entry == Entry::Nvfp4GateUpProductTable {
            // Its three groups of 128 threads share the block's 384 * 168 registers: the
            // issuing one shrinks to 40 and the two others grow to 232.
            let registers = function.attribute(CU_FUNC_ATTRIBUTE_NUM_REGS, "register count")?;
            let local =
                function.attribute(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, "local-memory size")?;
            ensure!(
                registers == 168 && local == 0,
                "unexpected allocation for {}: {registers} registers, {local} local bytes",
                entry.name()
            );
        }
        let shared = entry.dynamic_shared_bytes();
        if shared > 0 {
            // SAFETY: `raw` is a live function of this module and the context is current.
            check_cuda(
                unsafe {
                    (self.context.api.cu_func_set_attribute)(
                        raw,
                        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        c_int::try_from(shared)?,
                    )
                },
                "cuFuncSetAttribute (maximum dynamic shared size)",
            )?;
        }
        Ok(function)
    }
}

impl Drop for Module<'_> {
    fn drop(&mut self) {
        if !self.context.can_release_children() {
            return;
        }
        match self.context.activate() {
            Ok(_current_context) => {
                // SAFETY: This wrapper uniquely owns the module and its context is current.
                let result = unsafe { (self.context.api.cu_module_unload)(self.raw) };
                report_cleanup_error("cuModuleUnload", result);
            }
            Err(error) => {
                tracing::warn!(error = %error, "failed to activate CUDA context before unloading module");
            }
        }
    }
}
/// A function handle that cannot outlive the module from which it was resolved.
pub(in crate::kernels::cuda) struct Function<'module, 'ctx> {
    module: &'module Module<'ctx>,
    raw: CuFunction,
    entry: Entry,
}
/// The identity of a resolved function, comparable with the function of a
/// captured graph kernel node. It grants no access to the function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::kernels::cuda) struct FunctionHandle(usize);

impl FunctionHandle {
    pub(super) fn of(raw: CuFunction) -> Self {
        Self(raw.addr())
    }
}

impl Function<'_, '_> {
    pub(in crate::kernels::cuda) fn handle(&self) -> FunctionHandle {
        FunctionHandle::of(self.raw)
    }

    fn check_parameters(&self) -> Result<()> {
        let sizes: Vec<_> = self.entry.parameter_sizes().collect();
        let api = &self.module.context.api;
        if let Some(query_count) = api.cu_func_get_param_count {
            let mut count = 0;
            // SAFETY: The function is live, the context is current and count is writable.
            check_cuda(
                unsafe { query_count(self.raw, &mut count) },
                "cuFuncGetParamCount",
            )?;
            ensure!(
                count == sizes.len(),
                "unexpected parameter count for {}: {count}, expected {}",
                self.entry.name(),
                sizes.len()
            );
        }
        let query = api.cu_func_get_param_info;
        // Module::function keeps this context current for the whole check.
        for (index, &expected) in sizes.iter().enumerate() {
            let (mut offset, mut size) = (0, 0);
            // SAFETY: the function is live and both size_t outputs are writable.
            check_cuda(
                unsafe { query(self.raw, index, &mut offset, &mut size) },
                "cuFuncGetParamInfo",
            )?;
            ensure!(
                size == expected,
                "unexpected size for {} parameter {index}",
                self.entry.name()
            );
        }
        // A driver without the count query must at least reject one parameter more.
        if api.cu_func_get_param_count.is_none() {
            let (mut offset, mut size) = (0, 0);
            // SAFETY: As above. The first out-of-range parameter must be rejected.
            let status = unsafe { query(self.raw, sizes.len(), &mut offset, &mut size) };
            ensure!(
                status == CUDA_ERROR_INVALID_VALUE,
                "cannot confirm parameter count for {}: CUDA status {status}",
                self.entry.name()
            );
        }
        Ok(())
    }

    /// Launch this function on CUDA's default stream.
    ///
    /// # Safety
    /// Each element of `args` must point to live, correctly aligned host storage containing one
    /// argument value of the exact type and size expected by the kernel. Those host argument
    /// values are read during this call. Any device pointers encoded in them must remain allocated
    /// until the asynchronous kernel launch has completed. The grid must also be valid for this
    /// function and device.
    pub(in crate::kernels::cuda) unsafe fn launch(
        &self,
        grid: [u32; 3],
        args: &mut [*mut c_void],
    ) -> Result<()> {
        // SAFETY: forwarded unchanged under the caller's launch contract.
        unsafe { self.launch_raw(ptr::null_mut(), grid, args) }
    }

    /// # Safety
    /// Same as `launch`; device allocations and this function must outlive stream completion.
    pub(in crate::kernels::cuda) unsafe fn launch_eager(
        &self,
        stream: &Stream<'_>,
        grid: [u32; 3],
        args: &mut [*mut c_void],
    ) -> Result<()> {
        ensure!(
            ptr::eq(self.module.context, stream.context),
            "kernel and stream cross contexts"
        );
        // SAFETY: the caller upholds the launch contract and context equality was checked.
        unsafe { self.launch_raw(stream.raw, grid, args) }
    }

    unsafe fn launch_raw(
        &self,
        stream: CuStream,
        grid: [u32; 3],
        args: &mut [*mut c_void],
    ) -> Result<()> {
        ensure!(
            !grid.contains(&0),
            "CUDA launch grid dimensions must all be nonzero"
        );
        let [pointers, scalars, trailing] = self.entry.parameters();
        ensure!(
            args.len() == pointers + scalars + trailing,
            "unexpected argument count for {}",
            self.entry.name()
        );
        let block = self.entry.block();
        let _current_context = self.module.context.activate()?;
        let kernel_params = if args.is_empty() {
            ptr::null_mut()
        } else {
            args.as_mut_ptr()
        };
        // SAFETY: The caller upholds the documented kernel argument and lifetime contract; the
        // function's module and context remain borrowed and valid for this call.
        check_cuda(
            unsafe {
                (self.module.context.api.cu_launch_kernel)(
                    self.raw,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    self.entry.dynamic_shared_bytes(),
                    stream,
                    kernel_params,
                    ptr::null_mut(),
                )
            },
            "cuLaunchKernel",
        )
    }
    fn attribute(&self, attribute: c_int, label: &str) -> Result<c_int> {
        let _current_context = self.module.context.activate()?;
        let mut value = 0;
        let api = &self.module.context.api;
        // SAFETY: `value` is a writable output and `raw` is a live function from the borrowed module.
        match unsafe { (api.cu_func_get_attribute)(&mut value, attribute, self.raw) } {
            CUDA_SUCCESS => Ok(value),
            result => bail!("cuFuncGetAttribute ({label}) failed with CUDA result code {result}"),
        }
    }
}

impl<'ctx> Module<'ctx> {
    pub(in crate::kernels::cuda) fn load(context: &'ctx Context, raw_ptx: &str) -> Result<Self> {
        let ptx = ptx::prepare(raw_ptx)?;
        let mut info_buffer = vec![0; JIT_LOG_BUFFER_BYTES];
        let mut error_buffer = vec![0; JIT_LOG_BUFFER_BYTES];
        let mut options = [
            CU_JIT_INFO_LOG_BUFFER,
            CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_LOG_VERBOSE,
        ];
        let mut option_values = [
            info_buffer.as_mut_ptr().cast::<c_void>(),
            ptr::without_provenance_mut::<c_void>(JIT_LOG_BUFFER_BYTES),
            error_buffer.as_mut_ptr().cast::<c_void>(),
            ptr::without_provenance_mut::<c_void>(JIT_LOG_BUFFER_BYTES),
            ptr::without_provenance_mut::<c_void>(1),
        ];
        let mut raw = ptr::null_mut();
        let _current_context = context.activate()?;
        // SAFETY: PTX and the two log buffers stay live for this call. CUDA's JIT size and verbose
        // values are scalar integers encoded as pointer-sized option values; the context is alive.
        let result = unsafe {
            (context.api.cu_module_load_data_ex)(
                &mut raw,
                ptx.as_ptr().cast::<c_void>(),
                options.len() as c_uint,
                options.as_mut_ptr(),
                option_values.as_mut_ptr(),
            )
        };
        let info_log = decode_c_string_buffer(&info_buffer);
        let error_log = decode_c_string_buffer(&error_buffer);
        let jit_log = format_jit_logs(&info_log, &error_log);
        if result != CUDA_SUCCESS {
            bail!("cuModuleLoadDataEx failed with CUDA result code {result}; JIT logs: {jit_log}");
        }
        if raw.is_null() {
            bail!("cuModuleLoadDataEx succeeded but returned a null module; JIT logs: {jit_log}");
        }
        Ok(Self {
            context,
            raw,
            _thread_bound: PhantomData,
        })
    }
}
