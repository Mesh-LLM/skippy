//! CUDA graphs captured from a stream. Streams and contexts own everything else.
use super::*;
use std::{
    ffi::c_ulonglong,
    ptr::{self, NonNull},
};

mod template;

pub(in crate::kernels::cuda) use template::{GraphPart, GraphTemplate, NodeKind, TemplateApi};

type Destroy = unsafe extern "C" fn(*mut c_void) -> CuResult;

/// The driver functions that capture, instantiate and launch a graph.
#[derive(Clone, Copy)]
struct GraphApi {
    begin: unsafe extern "C" fn(CuStream, c_int) -> CuResult,
    end: unsafe extern "C" fn(CuStream, *mut *mut c_void) -> CuResult,
    instantiate: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, c_ulonglong) -> CuResult,
    launch: unsafe extern "C" fn(*mut c_void, CuStream) -> CuResult,
    destroy: Destroy,
    destroy_exec: Destroy,
}

impl GraphApi {
    fn load(library: &Library) -> Result<Self> {
        Ok(Self {
            begin: load_symbol(library, b"cuStreamBeginCapture\0")?,
            end: load_symbol(library, b"cuStreamEndCapture\0")?,
            instantiate: load_symbol(library, b"cuGraphInstantiateWithFlags\0")?,
            launch: load_symbol(library, b"cuGraphLaunch\0")?,
            destroy: load_symbol(library, b"cuGraphDestroy\0")?,
            destroy_exec: load_symbol(library, b"cuGraphExecDestroy\0")?,
        })
    }
}

struct Capture<'ctx> {
    api: GraphApi,
    raw: CuStream,
    context: &'ctx Context,
    active: bool,
}

impl<'ctx> Capture<'ctx> {
    fn end(&mut self) -> Result<Handle<'ctx>> {
        self.active = false;
        let mut raw = ptr::null_mut();
        // SAFETY: Begun on this stream and thread; the outer guard keeps the context current.
        let result = unsafe { (self.api.end)(self.raw, &mut raw) };
        let context = self.context;
        let graph = Handle::from_raw(raw, context, self.api.destroy);
        check_cuda(result, "cuStreamEndCapture").inspect_err(|_| context.abandon())?;
        graph.ok_or_else(|| anyhow!("CUDA returned a null capture graph"))
    }
}

impl Drop for Capture<'_> {
    fn drop(&mut self) {
        if self.active
            && let Err(error) = self.end()
        {
            tracing::warn!(%error, "failed to end a CUDA graph capture during unwind");
        }
    }
}

struct Handle<'ctx> {
    raw: NonNull<c_void>,
    context: &'ctx Context,
    destroy: Destroy,
}

impl<'ctx> Handle<'ctx> {
    fn from_raw(raw: *mut c_void, context: &'ctx Context, destroy: Destroy) -> Option<Self> {
        NonNull::new(raw).map(|raw| Self {
            raw,
            context,
            destroy,
        })
    }
}

impl Drop for Handle<'_> {
    fn drop(&mut self) {
        if !self.context.can_release_children() {
            return;
        }
        let result = self.context.activate().and_then(|_current| {
            // SAFETY: This handle owns the object and its context is current.
            check_cuda(
                unsafe { (self.destroy)(self.raw.as_ptr()) },
                "CUDA graph destroy",
            )
        });
        if let Err(error) = result {
            self.context.abandon();
            tracing::warn!(%error, "failed to destroy a CUDA graph");
        }
    }
}

pub(in crate::kernels::cuda) struct GraphExec<'ctx> {
    handle: Handle<'ctx>,
    launch: unsafe extern "C" fn(*mut c_void, CuStream) -> CuResult,
}

impl GraphExec<'_> {
    /// # Safety
    /// Every captured module and allocation must stay in place until the stream completes.
    pub(in crate::kernels::cuda) unsafe fn launch(&self, stream: &Stream<'_>) -> Result<()> {
        let context = self.handle.context;
        anyhow::ensure!(
            ptr::eq(context, stream.context) && context.can_release_children(),
            "CUDA graph has an incompatible or uncertain context"
        );
        let _current = context.activate()?;
        // SAFETY: Both handles belong to the current context and the caller retains the owners.
        check_cuda(
            unsafe { (self.launch)(self.handle.raw.as_ptr(), stream.raw) },
            "cuGraphLaunch",
        )
    }
}
