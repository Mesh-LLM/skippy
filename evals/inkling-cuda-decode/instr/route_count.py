#!/usr/bin/env python3
"""Count the distinct experts of each CUDA MUL_MAT_ID by batch size (kit-only instrumentation): with GI_ROUTE=1 each
MUL_MAT_ID of a 128-expert weight syncs, copies its ids to the host and adds to a per-token-count tally, printed to
stderr every GI_ROUTE_EVERY (default 1000) calls as `GI_ROUTE ntok=N calls=C pairs=P distinct=D` (means per call).
Run it with GGML_CUDA_DISABLE_GRAPHS=1: the sync can't be captured."""
import sys
p = sys.argv[1] + "/ggml/src/ggml-cuda/ggml-cuda.cu"
s = open(p).read()
old = '''        case GGML_OP_MUL_MAT_ID: {
                const bool scale_folded = ggml_cuda_mul_mat_id(ctx, dst);'''
assert s.count(old) == 1, "MUL_MAT_ID anchor not found"
s = s.replace(old, '''        case GGML_OP_MUL_MAT_ID: {
                gi_route_count(ctx, dst);
                const bool scale_folded = ggml_cuda_mul_mat_id(ctx, dst);''')
anchor = "static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {"
assert s.count(anchor) == 1
s = s.replace(anchor, r'''static void gi_route_count(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    static const bool on = getenv("GI_ROUTE") != nullptr;
    static const long every = getenv("GI_ROUTE_EVERY") ? atol(getenv("GI_ROUTE_EVERY")) : 1000;
    static long calls = 0;
    static bool any = false;
    if (!any) {
        any = true;
        fprintf(stderr, "GI_ROUTE seen src0=[%ld,%ld,%ld,%ld] ids=[%ld,%ld,%ld]\n", (long) dst->src[0]->ne[0], (long) dst->src[0]->ne[1],
                (long) dst->src[0]->ne[2], (long) dst->src[0]->ne[3], (long) dst->src[2]->ne[0], (long) dst->src[2]->ne[1], (long) dst->src[2]->ne[2]);
    }
    if (!on || dst->src[0]->ne[2] != 128) {
        return;
    }
    static long n_calls[65] = {0}, n_pairs[65] = {0}, n_distinct[65] = {0};
    const ggml_tensor * ids = dst->src[2];
    if (calls == 0) {
        fprintf(stderr, "GI_ROUTE hook on=%d\n", (int) on);
    }
    if (calls == 0) {
        fprintf(stderr, "GI_ROUTE first src0=[%ld,%ld,%ld,%ld] ids=[%ld,%ld]\n", (long) dst->src[0]->ne[0], (long) dst->src[0]->ne[1],
                (long) dst->src[0]->ne[2], (long) dst->src[0]->ne[3], (long) ids->ne[0], (long) ids->ne[1]);
    }
    const int64_t n_used = ids->ne[0], ntok = ids->ne[1];
    std::vector<int32_t> h(ggml_nbytes(ids)/sizeof(int32_t));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    CUDA_CHECK(cudaMemcpy(h.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost));
    bool seen[1024] = {false};
    long distinct = 0, pairs = 0;
    for (int64_t t = 0; t < ntok; ++t) {
        for (int64_t k = 0; k < std::min<int64_t>(n_used, dst->ne[1]); ++k) {
            const int32_t e = h[(t*ids->nb[1] + k*ids->nb[0])/sizeof(int32_t)];
            if (e < 0 || e >= 1024) continue;
            ++pairs;
            if (!seen[e]) { seen[e] = true; ++distinct; }
        }
    }
    const int b = (int) std::min<int64_t>(ntok, 64);
    n_calls[b]++; n_pairs[b] += pairs; n_distinct[b] += distinct;
    if (++calls % every == 0) {
        for (int i = 1; i <= 64; ++i) {
            if (n_calls[i]) {
                fprintf(stderr, "GI_ROUTE ntok=%d calls=%ld pairs=%.2f distinct=%.2f\n", i, n_calls[i],
                        double(n_pairs[i])/n_calls[i], double(n_distinct[i])/n_calls[i]);
            }
        }
    }
}

''' + anchor)
open(p, "w").write(s)
print("route count added")
