#!/usr/bin/env python3
"""Add a GI_SKIP_OP hook to a prepared llama.cpp tree (kit copy only, never committed to patches).
GI_SKIP_OP=op1,op2 (ggml_op_name, so unary ops are UNARY) makes the CUDA backend skip those nodes
before fusion. Outputs are garbage; the timing bounds what removing or fusing the ops could save."""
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
open(p, "w").write(s.replace(anchor, hook + anchor))
print("skip hook added")
