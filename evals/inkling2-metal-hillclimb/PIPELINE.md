# Inkling 2 Metal kernel-efficiency pipeline

Prepared candidates, in submit order, so each can go to the gate nodes the moment the
previous result lands. Every candidate carries: hypothesis, exact change, sizing, risk,
validation ladder, submit trigger and decision rule. No speculative decoding anywhere.

Gate nodes: macmini-g2hg9f / macmini-hk732f (M5 Pro). Campaign stack: 14 accepted
patches (core 0060-0068 + model_support 0025-0027), digest 54f39743, c1 32.06 in the A/B
structure (baseline ~24.3, ~+32% in-job). Honest ceiling ~+38-42%; the remaining headroom
is Phase 1's MoE GEMV gap.

## Sizing ledger (why these and not others)

Phase 0 profile (job_szj0jh11c51h8d2): matmul 60.6% of GPU, 17.79ms/step. The two MoE
MUL_MAT_ID IQ4_NL families (gate_up [ne00=2304, ne01=6720], down [ne00=3360, ne01=2304],
expert_used=8) run ~100GB/s against the lm_head's 298GB/s on the same node. Full closure
of that gap is worth 3.6ms/step on a 31.19ms step = +11.5% c1. Realistically half closes:
+5-6% c1, which is what turns ~+32% into the ~+38-40% ceiling. Everything else on this
list is worth <=1% and exists to close the campaign honestly, not to move the number.

Per-block instruction budget of the current kernel (one thread, one block-row):
4x `uint16` device loads for its 8-byte code half + 1x `uint16` device load for the
scale = 5 device loads, plus 4 float4 y loads. The 18-byte block stride makes every
code address only 2-byte aligned, so no vector load is possible in the current layout.
That is the structural fact the whole Phase 1 queue attacks.

## P16 - row blocking (nr0 = 4, 8)                                    RUNNING

Hypothesis: NR0=2 re-reads the y vector once per two rows; at ne01=6720 that is 3.5x
more y traffic than code traffic per dispatch. Wider row blocks amortise y and the
threadgroup launch. Kernel symbol per row count, so grid and kernel agree.
Change: patch 0069 (already shipped) - `_r4`/`_r8` instantiations + env knob.
Sizing: up to +2ms/step if launch/y-amplification bound; 0 if not.
Risk: none to the default path (knob only).
Ladder: (1) proof must NAME `base=kernel_mul_mv_id_iq4_nl_f32_r4` / `_r8`;
(2) 4-sample c1 per config in one job; (3) only same-job comparisons count.
Submit: done - job_zcfhd8hzn8tmprr.
Decision: if nr0=8 >= +3% c1 over the (2,2) control in the same job, formalise NR0=8 as
the default (drop the knob, keep the symbol) and re-run the digest gate. If flat, the
limiter is inside the block loop -> P18.

## P17 - register-table dequant (sel)                                 RUNNING

Hypothesis: the per-nibble threadgroup-memory table gather plus its startup barrier is
the inner-loop limiter. 16-way predicated select removes both; bit-exact by construction
(same constants, same order).
Change: patch 0069's `_sel` kernel (register-table clone).
Sizing: <=0.2ms/step.
Risk: none to the default path.
Ladder: proof must NAME `base=kernel_mul_mv_id_iq4_nl_f32_sel`; 4-sample c1; same-job only.
Submit: done - job_4ptnnnfc5jsg5fe.
Decision: if flat (expected, since Phase 1's earlier "flat" was vacuous), the table lookup
is eliminated as a suspect and P18 becomes the only remaining structural lever.

## P18 - SoA repack of the IQ4_NL experts (the big GEMV change)       READY

Hypothesis: the limiter is device load-issue count in the block loop. With the 18-byte
stride every code address is 2-byte aligned, so each thread issues 4x `uint16` for its
8-byte half plus 1x `uint16` for the scale. Repacking each expert row from
[18B interleaved] to [nb*16B codes][nb*2B scales] keeps the same 18 bytes per block and
the same strides, but makes the code 8-byte aligned and the scales a separate coalesced
stream. Inner loop drops from 5 device loads to 2 (1x `uint2` + 1x `f16`).
Prepared:
  - core `0070-metal-soa-read-path-for-repacked-iq4-nl-experts.patch`:
    `kernel_mul_mv_id_iq4_nl_f32_soa` (same thread mapping and arithmetic -> bit-exact),
    `GGML_TENSOR_FLAG_IQ4_NL_SOA`, pipeline selection on that flag (read from the view
    root, so views of a repacked tensor stay on the SoA path).
  - model_support `0028-models-repack-inkling2-iq4-nl-experts-for-the-soa-gemv.patch`:
    inkling2 repacks its IQ4_NL MoE expert tensors in place at the first graph build
    (32MB host staging chunks, same footprint, no extra resident memory), sets the flag,
    and prints `INKLING2_MOE_SOA tensors=N mb=M` to stderr. `INKLING2_MOE_SOA_DISABLE`
    keeps the interleaved layout for the same-binary A/B.
  - `job/run_ab_soa.sh` + `job/spec-ab-soa.json`: alternating ctl/cand/ctl/cand order,
    6 reps each, digest gate on the greedy sanity text (the repack is value-identical),
    and two firing proofs: the repack line with N > 0 and
    `MUL_MV_ID_TUNING base=kernel_mul_mv_id_iq4_nl_f32_soa`.
Sizing: if load-issue bound, up to 1.7x on the MoE GEMV, capped by the measured 3x gap
to lm_head: +5-6% c1 realistic, +11.5% absolute ceiling.
Risk: medium. The repack is a permutation inside the existing buffer and bit-exact by
construction; it must not touch a tensor the plain mul_mv path reads. Guarded by: only
inkling2's two MoE expert tensors, only 3D IQ4_NL with the exact 18-byte row stride.
Build verified locally: patched SHA 697fbb74638e, `kernel_mul_mv_id_iq4_nl_f32_soa` and
the `INKLING2_MOE_SOA tensors=` string each present once.
Submit trigger: the P16/P17 result lands. If nr0=8 already reached >=+3%, P18 is dropped
and P16 is formalised instead.
Decision: accept at >= +1.5% c1 with matching digest and spread <= +-0.3%; formalise as
default (the builder always repacks) and re-run the digest gate.

## P19 - Phase 2 stacking: closed by contract analysis                  CLOSED

The remaining same-input projection pairs are `wk`+`wv` (SWA layers without control
messages, 5 visits) and `wk`+`attn_k_conv_proj` / `wv`+`attn_v_conv_proj` (full layers,
7 visits). All of them feed `convolve()`, which starts with
`ggml_reshape_3d(cur, n_channels, n_seq_tokens, n_seqs)` and `ggml_reshape_3d` asserts
`ggml_is_contiguous(a)`. A row view of a combined mm is not contiguous, so each view needs
its own `ggml_cont`: 1 mm + 2 cont = 3 dispatches against 2 mms today. Batching here is a
net loss of one dispatch per visit (~3.5us), not a win. A strided `convolve` would need a
new ssm_conv kernel to accept strided input; that is far more risk than the ~0.2% ceiling
the whole of Phase 2 carries.
Conclusion: Phase 2 is closed with this arithmetic. No lab run is spent on it, and the
goal's "remaining bit-exact stacking candidates" are answered rather than assumed.

## P19b - the one remaining stacking candidate with real value        DESIGN ONLY

The attention bias path still emits 6 nodes per layer visit (42 visits/step):
`mm(pad(attn_rel_bias), Rcur)` -> `sub(table, sinks)` -> `cont(permute(table))` ->
`get_rows(table, rel_pos)` -> `reshape_4d` -> `cont(permute(kq_b))`. The mm must stay;
the other five are pure data movement and can collapse into one gather kernel that
writes kq_b directly in the final [tokens/stream, n_head, n_kv, stream] layout (the
`permute(kq_b, 2,0,1,3)` reorders axes to put tokens/stream first).
Sizing: 4 removed dispatches per visit = 168 nodes/step at ~2.4us = ~0.4ms = ~+1.3% c1.
Risk: medium - the gather index math must reproduce the two permutes exactly, and the
sink subtraction must keep its order (`s - t` then exp, per the builder comment).
Ladder would be: digest gate (pure movement -> bit-exact), same-binary toggle, 6 reps.
Not prepared as a patch: the index derivation needs a careful pass, and a wrong mapping
would produce plausible-looking garbage that only the digest gate would catch.

### Index derivation (done, 2026-12-02)

Shapes, read from `inkling2.cpp` attention block:
- `table = mm(pad(attn_rel_bias), Rcur)` has ne `[n_kv, n_head, n_tokens]`
- `sinks` is `[n_head]`, broadcast along ne0, so `sub` keeps `[n_kv, n_head, n_tokens]`
- `permute(table, 1,0,2,3)` -> ne `[n_head, n_kv, n_tokens]`; element `[h, k, t] = table[k, h, t] - sinks[h]`
- `rel_pos` is `[n_kv, n_tokens]` (I32); `ggml_get_rows` asserts `a->ne[2]==b->ne[1]`
  (n_tokens == n_tokens) and `a->ne[3]==b->ne[2]` (1 == 1), result ne
  `[a.ne0, b.ne0, b.ne1, b.ne2]` = `[n_head, n_kv, n_tokens, 1]`
- `reshape_4d(n_head, n_kv, n_tokens/n_stream, n_stream)`
- `cont(permute(kq_b, 2,0,1,3))` -> ne `[n_tokens/n_stream, n_head, n_kv, n_stream]`

So the single kernel writes the final layout directly:

```
dst[i_tok, h, i_kv, s] = table[rel_pos[i_kv, i_tok], h, i_tok] - sinks[h]
   where i_tok = i_tok_in_stream + s * (n_tokens / n_stream)
```

The subtraction order is preserved: `table - sinks` before exp, exactly as the builder
comment states (`exp(s - t)/(1 + sum(exp(s - t)))`). Only `mm` and this gather remain;
`sub`, both `permute`s, the `cont`s and `reshape_4d` all fold into the gather's index math.
The kernel needs `n_stream`, `n_kv`, `n_head`, and `n_tokens/n_stream` as scalars, plus the
`table` pointer, the `rel_pos` I32 buffer and the `sinks` F32 buffer. Still digest-gated
(pure movement, so bit-exact) before any timing.

## P20 - Q8_0 expert reference (measurement only, never shipped)


Purpose: establish the hardware bound for the same shapes on the same node, so the
Phase 1 claims have a ceiling that is not the lm_head's 298GB/s (different shape, F16
weights). Converts gate_up/down to Q8_0 in a scratch copy, runs one c1 profile, reports
bytes/s per family. Not a shipping candidate (changes the quantisation).
Submit: only if P18 lands and the remaining gap needs attribution.
Decision: no accept/reject; it calibrates the closing statement.

## P21 - megakernel revival (conditional, design only)

Only if P18 lands and still leaves a measurable per-dispatch floor. Candidate 15's
mix() megakernel measured -3.7% (ctl 32.06 / 31.19ms vs cand 30.88 / 32.39ms): at batch 1
pipelined small dispatches beat one latency-bound kernel. A revival needs 2D
(row, chunk) decomposition with simdgroup reductions, not the 1D cooperative form that
lost. Implementation survives in git history at b652ab27. Not prepared as a patch until
P18's data justifies it.

## Stop conditions

- Accept a candidate only with: in-job same-binary comparison, firing proof naming the
  selected artifact, digest gate where the change is meant to be value-identical, spread
  <= +-0.3%, and 6 reps.
- Close the campaign when P18 (or P16 formalised) has landed and no prepared candidate
  is expected to exceed +0.5%. Record the ceiling as measured, and record explicitly that
  +50% required an excluded lever (speculative decoding).
