use super::*;
use anyhow::ensure;
use std::ptr;

/// Ordinary, nonblocking eager stream; no launch attributes or capture.
pub(in crate::kernels::cuda) struct Stream<'ctx> {
    pub(super) context: &'ctx Context,
    pub(super) raw: CuStream,
}

impl<'ctx> Stream<'ctx> {
    pub(in crate::kernels::cuda) fn new(context: &'ctx Context) -> Result<Self> {
        const NON_BLOCKING: u32 = 1;
        let _current = context.activate()?;
        let mut raw = ptr::null_mut();
        // SAFETY: raw is writable and its owning context is current.
        check_cuda(
            unsafe { (context.api.cu_stream_create)(&mut raw, NON_BLOCKING) },
            "cuStreamCreate",
        )?;
        ensure!(!raw.is_null(), "CUDA returned a null eager stream");
        Ok(Self { context, raw })
    }

    pub(in crate::kernels::cuda) fn synchronize(&self) -> Result<()> {
        let _current = self.context.activate()?;
        // SAFETY: the stream is live and its context is current.
        check_cuda(
            unsafe { (self.context.api.cu_stream_synchronize)(self.raw) },
            "cuStreamSynchronize",
        )
    }

    /// # Safety
    /// Both allocations must remain alive through stream completion.
    pub(in crate::kernels::cuda) unsafe fn copy(
        &self,
        source: (&Buffer<'_>, usize),
        destination: (&Buffer<'_>, usize),
        bytes: usize,
    ) -> Result<()> {
        let (src, src_offset) = source;
        let (dst, dst_offset) = destination;
        ensure!(
            ptr::eq(src.context(), self.context) && ptr::eq(dst.context(), self.context),
            "CUDA stream copy crosses contexts"
        );
        let src_range = src.region(src_offset, bytes)?;
        let dst_range = dst.region(dst_offset, bytes)?;
        if src.pointer() == dst.pointer() {
            src_range.disjoint(dst_range)?;
        }
        if bytes == 0 {
            return Ok(());
        }
        let (src, dst) = (src.address(src_range)?, dst.address(dst_range)?);
        let _current = self.context.activate()?;
        // SAFETY: ranges and context are checked; caller keeps allocations live.
        check_cuda(
            unsafe { (self.context.api.cu_memcpy_dtod_async_v2)(dst, src, bytes, self.raw) },
            "cuMemcpyDtoDAsync_v2",
        )
    }
}

impl Drop for Stream<'_> {
    fn drop(&mut self) {
        if !self.context.can_release_children() {
            return;
        }
        match self.context.activate() {
            Ok(_current) => {
                // SAFETY: this wrapper owns the stream and its context is current.
                let result = unsafe { (self.context.api.cu_stream_destroy_v2)(self.raw) };
                report_cleanup_error("cuStreamDestroy_v2", result);
            }
            Err(error) => {
                tracing::warn!(error = %error, "failed to activate CUDA context before destroying stream")
            }
        }
    }
}
