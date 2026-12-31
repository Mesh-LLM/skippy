#!/usr/bin/env python3
"""Add GI_SKIP_OP and GI_TRACE hooks to a prepared llama.cpp tree (kit copy only, never committed to patches).
GI_SKIP_OP=op1,op2 (ggml_op_name, so unary ops are UNARY) makes the CUDA backend skip those nodes
before fusion. Outputs are garbage; the timing bounds what removing or fusing the ops could save. Only the node
the dispatch loop is at is tested: with fusion on, a skipped op inside a fused group that another op leads still
runs, so the removal bound is the arm with GGML_CUDA_DISABLE_FUSION=1."""
import sys
p = sys.argv[1] + "/ggml/src/ggml-cuda/ggml-cuda.cu"
s = open(p).read()
anchor = "                int nodes_to_skip = ggml_cuda_fusion_disabled() ? 0 : ggml_cuda_try_fuse(cuda_ctx, cgraph, i);\n"
assert s.count(anchor) == 1, "skip hook anchor not found"
hook = '''                {
                    static const std::string gi_skip = [] {
                        const char * e = getenv("GI_SKIP_OP");
                        return e && *e ? std::string(",") + e + "," : std::string();
                    }();
                    if (!gi_skip.empty() && gi_skip.find(std::string(",") + ggml_op_name(node->op) + ",") != std::string::npos) {
                        continue;
                    }
                }
'''
s = s.replace(anchor, hook + anchor)
# GI_TRACE=1: print every dispatched node and fused group (op, name, shape) to stderr, for the
# per-token dispatch sequence. Run with GGML_CUDA_DISABLE_GRAPHS=1 so every step is evaluated.
after = "                if (nodes_to_skip != 0) {\n"
assert s.count(after) == 1, "trace anchor not found"
trace = '''                {
                    static const bool gi_trace = getenv("GI_TRACE") != nullptr;
                    if (gi_trace) {
                        const ggml_tensor * last = cgraph->nodes[i + nodes_to_skip];
                        fprintf(stderr, "GI_DISPATCH n=%d first=%s:%s last=%s:%s ne=[%lld,%lld,%lld]\\n", nodes_to_skip + 1,
                                ggml_op_desc(node), node->name, ggml_op_desc(last), last->name,
                                (long long) last->ne[0], (long long) last->ne[1], (long long) last->ne[2]);
                    }
                }
'''
s = s.replace(after, trace + after)
open(p, "w").write(s)
print("skip hook added")
