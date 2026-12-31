use super::*;
use crate::kernels::resident::Region;
use anyhow::{Context as _, bail};
use std::{marker::PhantomData, rc::Rc};

/// A device allocation whose lifetime is bounded by its owning context.
pub struct Buffer<'ctx> {
    context: &'ctx Context,
    pointer: CuDevicePtr,
    bytes: usize,
    _thread_bound: PhantomData<Rc<()>>,
}
impl<'ctx> Buffer<'ctx> {
    /// Allocate `bytes` on the context's selected device.
    pub fn new(context: &'ctx Context, bytes: usize) -> Result<Self> {
        if bytes == 0 {
            bail!("CUDA buffer allocation size must be greater than zero");
        }
        let _current_context = context.activate()?;
        let mut pointer = 0;
        // SAFETY: `pointer` is writable and `bytes` is nonzero; the context remains alive.
        check_cuda(
            unsafe { (context.api.cu_mem_alloc_v2)(&mut pointer, bytes) },
            "cuMemAlloc_v2",
        )?;
        if pointer == 0 {
            bail!("cuMemAlloc_v2 succeeded but returned a null device pointer");
        }
        Ok(Self {
            context,
            pointer,
            bytes,
            _thread_bound: PhantomData,
        })
    }
    /// Return the CUDA device pointer as an integer for kernel argument construction.
    pub fn pointer(&self) -> CuDevicePtr {
        self.pointer
    }
    pub(in crate::kernels::cuda) fn bytes(&self) -> usize {
        self.bytes
    }
    /// Copy host bytes into the beginning of this device allocation.
    pub fn upload(&self, source: &[u8]) -> Result<()> {
        self.upload_at(0, source)
    }

    pub(in crate::kernels::cuda) fn upload_at(&self, offset: usize, source: &[u8]) -> Result<()> {
        let pointer = self.address(self.region(offset, source.len())?)?;
        if source.is_empty() {
            return Ok(());
        }

        let _current_context = self.context.activate()?;
        // SAFETY: The source is live through this synchronous copy, and the validated
        // range and checked device pointer cover every transferred byte.
        check_cuda(
            unsafe {
                (self.context.api.cu_memcpy_htod_v2)(
                    pointer,
                    source.as_ptr().cast::<c_void>(),
                    source.len(),
                )
            },
            "cuMemcpyHtoD_v2",
        )
    }

    pub(in crate::kernels::cuda) fn download_at(
        &self,
        offset: usize,
        destination: &mut [u8],
    ) -> Result<()> {
        let pointer = self.address(self.region(offset, destination.len())?)?;
        if destination.is_empty() {
            return Ok(());
        }

        let _current_context = self.context.activate()?;
        // SAFETY: The destination is writable through this synchronous copy, and
        // the validated range and checked device pointer cover every transferred byte.
        check_cuda(
            unsafe {
                (self.context.api.cu_memcpy_dtoh_v2)(
                    destination.as_mut_ptr().cast::<c_void>(),
                    pointer,
                    destination.len(),
                )
            },
            "cuMemcpyDtoH_v2",
        )
    }

    pub(in crate::kernels::cuda) fn address(&self, region: Region) -> Result<CuDevicePtr> {
        self.region(region.offset(), region.bytes())?;
        self.pointer
            .checked_add(u64::try_from(region.offset())?)
            .context("CUDA address overflow")
    }

    pub(super) fn region(&self, offset: usize, bytes: usize) -> Result<Region> {
        Region::new(offset, bytes, self.bytes)
    }

    pub(in crate::kernels::cuda) fn context(&self) -> &'ctx Context {
        self.context
    }

    pub(in crate::kernels::cuda) fn zero(&self) -> Result<()> {
        let _current_context = self.context.activate()?;
        // SAFETY: The extent is that of the live allocation, and the owning context is current.
        check_cuda(
            unsafe { (self.context.api.cu_memset_d8_v2)(self.pointer, 0, self.bytes) },
            "cuMemsetD8_v2",
        )?;
        self.context.retire()
    }
}
impl Drop for Buffer<'_> {
    fn drop(&mut self) {
        if !self.context.can_release_children() {
            return;
        }
        match self.context.activate() {
            Ok(_current_context) => {
                // SAFETY: This wrapper uniquely owns the allocation and its context is current.
                let result = unsafe { (self.context.api.cu_mem_free_v2)(self.pointer) };
                report_cleanup_error("cuMemFree_v2", result);
            }
            Err(error) => {
                tracing::warn!(error = %error, "failed to activate CUDA context before freeing buffer");
            }
        }
    }
}
