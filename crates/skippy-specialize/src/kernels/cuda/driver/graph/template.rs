//! A captured graph kept as a template: walked in launch order, split into executable
//! parts, and with chosen kernel nodes of a part rewritten between launches.
use super::*;
use std::ops::Range;

/// `CU_GRAPH_NODE_TYPE_KERNEL` and `CU_GRAPH_NODE_TYPE_MEMCPY`.
const KERNEL: c_int = 0;
const MEMCPY: c_int = 1;

/// `CUDA_KERNEL_NODE_PARAMS_v2`.
#[repr(C)]
#[derive(Clone, Copy)]
struct KernelParams {
    function: CuFunction,
    grid: [c_uint; 3],
    block: [c_uint; 3],
    shared_bytes: c_uint,
    arguments: *mut *mut c_void,
    extra: *mut *mut c_void,
    kernel: *mut c_void,
    context: CuContext,
}

impl KernelParams {
    const EMPTY: Self = Self {
        function: ptr::null_mut(),
        grid: [0; 3],
        block: [0; 3],
        shared_bytes: 0,
        arguments: ptr::null_mut(),
        extra: ptr::null_mut(),
        kernel: ptr::null_mut(),
        context: ptr::null_mut(),
    };
}

type NodeList = unsafe extern "C" fn(*mut c_void, *mut *mut c_void, *mut usize) -> CuResult;
/// `cuGraphNodeGetDependentNodes_v2`: node, dependents, edge data, count.
type Dependents =
    unsafe extern "C" fn(*mut c_void, *mut *mut c_void, *mut c_void, *mut usize) -> CuResult;

#[derive(Clone, Copy)]
pub(in crate::kernels::cuda) struct TemplateApi {
    graph: GraphApi,
    nodes: NodeList,
    roots: NodeList,
    dependents: Dependents,
    node_type: unsafe extern "C" fn(*mut c_void, *mut c_int) -> CuResult,
    kernel_params: unsafe extern "C" fn(*mut c_void, *mut KernelParams) -> CuResult,
    set_kernel_params:
        unsafe extern "C" fn(*mut c_void, *mut c_void, *const KernelParams) -> CuResult,
    clone: unsafe extern "C" fn(*mut *mut c_void, *mut c_void) -> CuResult,
    find_in_clone: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *mut c_void) -> CuResult,
    destroy_node: unsafe extern "C" fn(*mut c_void) -> CuResult,
}

/// What one captured node does. A kernel carries its function when the
/// driver reports one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::kernels::cuda) enum NodeKind {
    Kernel(Option<FunctionHandle>),
    Memcpy,
    Other(c_int),
}

#[derive(Clone, Copy)]
struct Node {
    raw: *mut c_void,
    kind: NodeKind,
}

impl TemplateApi {
    pub(in crate::kernels::cuda) fn load(context: &Context) -> Result<Self> {
        let library = &context.api.library;
        Ok(Self {
            graph: GraphApi::load(library)?,
            nodes: load_symbol(library, b"cuGraphGetNodes\0")?,
            roots: load_symbol(library, b"cuGraphGetRootNodes\0")?,
            dependents: load_symbol(library, b"cuGraphNodeGetDependentNodes_v2\0")?,
            node_type: load_symbol(library, b"cuGraphNodeGetType\0")?,
            kernel_params: load_symbol(library, b"cuGraphKernelNodeGetParams_v2\0")?,
            set_kernel_params: load_symbol(library, b"cuGraphExecKernelNodeSetParams_v2\0")?,
            clone: load_symbol(library, b"cuGraphClone\0")?,
            find_in_clone: load_symbol(library, b"cuGraphNodeFindInClone\0")?,
            destroy_node: load_symbol(library, b"cuGraphDestroyNode\0")?,
        })
    }

    /// Capture `enqueue` on `stream` and keep the graph, walked in capture order.
    ///
    /// # Safety
    /// Enqueue only kernels and device copies on this stream, which must be idle, and keep
    /// every captured allocation and module in place while the template, its parts and
    /// their launches exist.
    pub(in crate::kernels::cuda) unsafe fn capture<'ctx>(
        self,
        stream: &Stream<'ctx>,
        enqueue: impl FnOnce() -> Result<()>,
    ) -> Result<GraphTemplate<'ctx>> {
        const THREAD_LOCAL: c_int = 1;
        let context = stream.context;
        let _current = context.activate()?;
        // SAFETY: The caller uses a drained, nonblocking stream in this context.
        check_cuda(
            unsafe { (self.graph.begin)(stream.raw, THREAD_LOCAL) },
            "cuStreamBeginCapture",
        )?;
        let mut capture = Capture {
            api: self.graph,
            raw: stream.raw,
            context,
            active: true,
        };
        let work = enqueue();
        let graph = capture.end()?;
        work?;
        let chain = self.chain(&graph)?;
        Ok(GraphTemplate {
            api: self,
            chain,
            graph,
        })
    }

    /// The nodes of a single-stream capture, root first. Each node must have
    /// at most one dependent and the walk must reach every node.
    fn chain(self, graph: &Handle<'_>) -> Result<Vec<Node>> {
        let owner = graph.raw.as_ptr();
        let total = list(self.nodes, owner, "cuGraphGetNodes")?.len();
        let roots = list(self.roots, owner, "cuGraphGetRootNodes")?;
        anyhow::ensure!(
            roots.len() == 1,
            "captured graph has {} roots; expected one chain",
            roots.len()
        );
        let mut chain = Vec::with_capacity(total);
        let mut next = roots.first().copied();
        while let Some(raw) = next {
            anyhow::ensure!(chain.len() < total, "captured graph is not a chain");
            chain.push(self.node(raw)?);
            let dependents = self.dependents(raw)?;
            anyhow::ensure!(dependents.len() <= 1, "captured graph branches");
            next = dependents.first().copied();
        }
        anyhow::ensure!(
            chain.len() == total,
            "captured chain covers {} of {total} nodes",
            chain.len()
        );
        Ok(chain)
    }

    /// The nodes that depend on `raw`. Null edge data: a single-stream
    /// capture has only default edges, and the driver refuses a lossy query.
    fn dependents(self, raw: *mut c_void) -> Result<Vec<*mut c_void>> {
        const LABEL: &str = "cuGraphNodeGetDependentNodes_v2";
        let edges = ptr::null_mut();
        let mut count = 0;
        // SAFETY: A null array asks only for the count, written to `count`.
        check_cuda(
            unsafe { (self.dependents)(raw, ptr::null_mut(), edges, &mut count) },
            LABEL,
        )?;
        let mut nodes = vec![ptr::null_mut(); count];
        if count > 0 {
            let mut written = count;
            // SAFETY: `nodes` holds `written` writable entries for the live node.
            check_cuda(
                unsafe { (self.dependents)(raw, nodes.as_mut_ptr(), edges, &mut written) },
                LABEL,
            )?;
            anyhow::ensure!(written == count, "{LABEL} changed its count");
        }
        Ok(nodes)
    }

    fn node(self, raw: *mut c_void) -> Result<Node> {
        let mut kind = -1;
        // SAFETY: The node belongs to a live graph and `kind` is writable.
        check_cuda(
            unsafe { (self.node_type)(raw, &mut kind) },
            "cuGraphNodeGetType",
        )?;
        let kind = match kind {
            KERNEL => {
                let function = self.params(raw)?.function;
                NodeKind::Kernel((!function.is_null()).then(|| FunctionHandle::of(function)))
            }
            MEMCPY => NodeKind::Memcpy,
            other => NodeKind::Other(other),
        };
        Ok(Node { raw, kind })
    }

    /// The kernel node's parameters; the argument array stays owned by the node.
    fn params(self, raw: *mut c_void) -> Result<KernelParams> {
        let mut params = KernelParams::EMPTY;
        // SAFETY: The kernel node belongs to a live graph and `params` is writable.
        check_cuda(
            unsafe { (self.kernel_params)(raw, &mut params) },
            "cuGraphKernelNodeGetParams_v2",
        )?;
        Ok(params)
    }
}

/// Every handle `list` reports for `owner`, sized by a first counting call.
fn list(function: NodeList, owner: *mut c_void, label: &str) -> Result<Vec<*mut c_void>> {
    let mut count = 0;
    // SAFETY: A null array asks only for the count, written to `count`.
    check_cuda(
        unsafe { function(owner, ptr::null_mut(), &mut count) },
        label,
    )?;
    let mut nodes = vec![ptr::null_mut(); count];
    if count > 0 {
        let mut written = count;
        // SAFETY: `nodes` holds `written` writable entries for the live owner.
        check_cuda(
            unsafe { function(owner, nodes.as_mut_ptr(), &mut written) },
            label,
        )?;
        anyhow::ensure!(written == count, "{label} changed its count");
    }
    Ok(nodes)
}

/// The executable of a live graph; the graph's context must be current.
fn instantiate<'ctx>(api: GraphApi, graph: &Handle<'ctx>) -> Result<GraphExec<'ctx>> {
    let mut raw = ptr::null_mut();
    // SAFETY: The graph is live in its current context and `raw` is writable.
    let result = unsafe { (api.instantiate)(&mut raw, graph.raw.as_ptr(), 0) };
    let handle = Handle::from_raw(raw, graph.context, api.destroy_exec);
    check_cuda(result, "cuGraphInstantiateWithFlags")?;
    let handle = handle.ok_or_else(|| anyhow!("CUDA returned a null graph executable"))?;
    Ok(GraphExec {
        handle,
        launch: api.launch,
    })
}

/// A captured graph that was never instantiated, with its nodes in capture order.
pub(in crate::kernels::cuda) struct GraphTemplate<'ctx> {
    api: TemplateApi,
    chain: Vec<Node>,
    graph: Handle<'ctx>,
}

impl<'ctx> GraphTemplate<'ctx> {
    pub(in crate::kernels::cuda) fn kinds(&self) -> Vec<NodeKind> {
        self.chain.iter().map(|node| node.kind).collect()
    }

    /// An executable of the nodes at `range` in capture order: a clone of the
    /// template without the other nodes, instantiated once.
    pub(in crate::kernels::cuda) fn part(&self, range: Range<usize>) -> Result<GraphPart<'ctx>> {
        anyhow::ensure!(
            !range.is_empty() && range.end <= self.chain.len(),
            "graph part outside the captured chain"
        );
        let context = self.graph.context;
        let _current = context.activate()?;
        let mut raw = ptr::null_mut();
        // SAFETY: The template is live in the current context and `raw` is writable.
        let result = unsafe { (self.api.clone)(&mut raw, self.graph.raw.as_ptr()) };
        let clone = Handle::from_raw(raw, context, self.api.graph.destroy);
        check_cuda(result, "cuGraphClone")?;
        let clone = clone.ok_or_else(|| anyhow!("CUDA returned a null graph clone"))?;
        let mut found = Vec::with_capacity(self.chain.len());
        for node in &self.chain {
            let mut copy = ptr::null_mut();
            // SAFETY: The node belongs to the template, the clone is live and `copy` is writable.
            check_cuda(
                unsafe { (self.api.find_in_clone)(&mut copy, node.raw, clone.raw.as_ptr()) },
                "cuGraphNodeFindInClone",
            )?;
            found.push(Node {
                raw: copy,
                kind: node.kind,
            });
        }
        let mut nodes = Vec::with_capacity(range.len());
        for (index, node) in found.into_iter().enumerate() {
            if range.contains(&index) {
                nodes.push(node);
            } else {
                // SAFETY: The node belongs to the uninstantiated clone, which owns it.
                check_cuda(
                    unsafe { (self.api.destroy_node)(node.raw) },
                    "cuGraphDestroyNode",
                )?;
            }
        }
        let total = list(self.api.nodes, clone.raw.as_ptr(), "cuGraphGetNodes")?.len();
        anyhow::ensure!(
            total == nodes.len(),
            "graph part kept {total} nodes, expected {}",
            nodes.len()
        );
        let exec = instantiate(self.api.graph, &clone)?;
        Ok(GraphPart {
            exec,
            updates: Vec::new(),
            nodes,
            api: self.api,
            graph: clone,
        })
    }
}

/// What a captured kernel node launches: its function, grid and the bytes of
/// each argument.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::kernels::cuda) struct CapturedKernel {
    pub(in crate::kernels::cuda) function: FunctionHandle,
    pub(in crate::kernels::cuda) grid: [usize; 3],
    pub(in crate::kernels::cuda) arguments: Vec<Vec<u8>>,
}

/// One executable part of a template, with the kernel nodes it re-sets.
pub(in crate::kernels::cuda) struct GraphPart<'ctx> {
    exec: GraphExec<'ctx>,
    /// Each node with parameters whose argument storage the clone owns.
    updates: Vec<(*mut c_void, KernelParams)>,
    nodes: Vec<Node>,
    api: TemplateApi,
    // Last, so the clone outlives the parameter storage `updates` points into.
    graph: Handle<'ctx>,
}

impl<'ctx> GraphPart<'ctx> {
    pub(in crate::kernels::cuda) const fn exec(&self) -> &GraphExec<'ctx> {
        &self.exec
    }

    pub(in crate::kernels::cuda) const fn updates(&self) -> usize {
        self.updates.len()
    }

    /// Choose the kernel nodes at `positions` of this part for `set_update`.
    pub(in crate::kernels::cuda) fn select_updates(&mut self, positions: &[usize]) -> Result<()> {
        let _current = self.graph.context.activate()?;
        let mut updates = Vec::with_capacity(positions.len());
        for &position in positions {
            let node = self
                .nodes
                .get(position)
                .ok_or_else(|| anyhow!("graph part has no node {position}"))?;
            anyhow::ensure!(
                matches!(node.kind, NodeKind::Kernel(_)),
                "graph part node {position} is not a kernel"
            );
            updates.push((node.raw, self.api.params(node.raw)?));
        }
        self.updates = updates;
        Ok(())
    }

    /// The captured function, grid and argument bytes of the `index`-th
    /// chosen node, whose arguments have these `sizes`.
    pub(in crate::kernels::cuda) fn captured(
        &self,
        index: usize,
        sizes: impl Iterator<Item = usize>,
    ) -> Result<CapturedKernel> {
        let (_, params) = self
            .updates
            .get(index)
            .ok_or_else(|| anyhow!("graph part has no selected node {index}"))?;
        anyhow::ensure!(
            !params.arguments.is_null(),
            "captured kernel node has no argument array"
        );
        let mut arguments = Vec::new();
        for (slot, size) in sizes.enumerate() {
            // SAFETY: The clone owns the argument array of each of its kernel
            // nodes, with one entry per kernel parameter, each pointing to at
            // least that parameter's size; the clone outlives this call.
            let bytes = unsafe {
                let value = (*params.arguments.add(slot)).cast::<u8>();
                anyhow::ensure!(!value.is_null(), "captured kernel argument {slot} is null");
                std::slice::from_raw_parts(value, size).to_vec()
            };
            arguments.push(bytes);
        }
        Ok(CapturedKernel {
            function: FunctionHandle::of(params.function),
            grid: params.grid.map(|d| d as usize),
            arguments,
        })
    }

    /// `cuGraphExecKernelNodeSetParams_v2` on the `index`-th chosen node
    /// with its captured function, block and shared memory, and with `grid`
    /// and `arguments`. Launches already submitted are unaffected.
    ///
    /// # Safety
    /// `arguments` must hold one pointer per kernel parameter, each to a live
    /// value of that parameter's type, read during this call; any device
    /// addresses among them must stay live through every later launch.
    pub(in crate::kernels::cuda) unsafe fn set_update(
        &self,
        index: usize,
        grid: [usize; 3],
        arguments: &mut [*mut c_void],
    ) -> Result<()> {
        let (node, captured) = self
            .updates
            .get(index)
            .ok_or_else(|| anyhow!("graph part has no selected node {index}"))?;
        let context = self.graph.context;
        anyhow::ensure!(
            context.can_release_children(),
            "graph part has an uncertain CUDA context"
        );
        anyhow::ensure!(!grid.contains(&0), "graph node grid must be nonzero");
        let mut params = *captured;
        params.grid = [
            c_uint::try_from(grid[0])?,
            c_uint::try_from(grid[1])?,
            c_uint::try_from(grid[2])?,
        ];
        params.arguments = if arguments.is_empty() {
            ptr::null_mut()
        } else {
            arguments.as_mut_ptr()
        };
        let _current = context.activate()?;
        // SAFETY: The node belongs to the graph the executable was instantiated
        // from; the function, block and shared bytes are the node's own, and the
        // caller supplies a live argument array of the function's shape.
        check_cuda(
            unsafe { (self.api.set_kernel_params)(self.exec.handle.raw.as_ptr(), *node, &params) },
            "cuGraphExecKernelNodeSetParams_v2",
        )
    }
}
