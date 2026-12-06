# Inkling 2 Mini (IQ4_NL) on Apple M3 Ultra — ceilings and where the baseline sits

All numbers are from `job_jndv7xfsfm43ppk` on `macstudio-4f19n3` (`lab29B8C0006608`: Apple M3 Ultra,
32 CPU cores, 256 GB unified memory, macOS 26.7.1), branch commit `e93c56ff` with build inputs equal
to `main` `9c1528f3`. No throttling or CPU speed limit was recorded during the run (peak GPU
utilisation 100 %, peak GPU memory 31.8 GiB under c4). Ceilings are reproduced by
`python3 scripts/ceiling.py` on the collected `results/*.json` (saved as `results/ceiling_IQ4_NL_recomputed.json`; the job's own `ceiling_IQ4_NL.json` came from the old script without KV bytes); the kernel tables by
`python3 job/analyze_profile.py --step-ms 34.08`. GB = 10^9 bytes; n = samples.

## 1. Decode ceiling: bytes per token over measured bandwidth

Measured on the node by Skippy's Metal membench (512 MB buffer, 20 runs): **815.76 GB/s** p50
(99.7 % of the 819 GB/s rating; noise 0.09 %). That is the number every ceiling below divides by.

Inkling 2 Mini is 24 blocks with layers 6–17 executed three times per token (`loop.count = 3`), so a
decode step makes **48 layer visits** (12 single + 12 × 3). Every weight of a looped layer is read
once per visit; only the routed experts are sparse (8 of 128 per visit).

| Bytes read per token (IQ4_NL checkpoint) | GB | share | time at 815.76 GB/s |
|---|---:|---:|---:|
| routed experts, 8/128 per visit × 48 visits (gate_up 2304×2304 + down 1152×2304, 4.48 MB per expert; layers 20–23 use ffn 2176) | 1.847 | 42.6 % | 2.26 ms |
| attention projections (q, k, v, gate, output, rel, sink, conv proj) × 48 visits | 1.381 | 31.8 % | 1.69 ms |
| LM head `output.weight` (2304×201024, Q8_0) | 0.492 | 11.3 % | 0.60 ms |
| loop cross-pass gates (4 × rank-64 ctrl_down/forget/gain + msg_query) × 36 loop visits | 0.341 | 7.9 % | 0.42 ms |
| routers `ffn_gate_inp` (2304×128 F32) × 48 | 0.057 | 1.3 % | 0.07 ms |
| KV cache at the c1 working position 1532 (F16, 8 KV heads × 256 B per cell and visit; 20 SWA layers capped at 1024 cells, 4 full-attention layers) | 0.218 | 5.0 % | 0.27 ms |
| **total** | **4.339** | 100 % | **5.32 ms** |

```
decode ceiling [tok/s] = measured bandwidth / bytes per token
                     = 815.76 GB/s / 4.339 GB = 188.0 tok/s   (5.32 ms per step)
```

| Position | KV GB | bytes/token GB | ceiling tok/s |
|---:|---:|---:|---:|
| 512 | 0.101 | 4.222 | 193.2 |
| 1 532 (c1 mean) | 0.218 | 4.339 | 188.0 |
| 2 048 | 0.235 | 4.356 | 187.3 |
| 8 192 | 0.436 | 4.557 | 179.0 |
| 12 288 (serve ctx) | 0.570 | 4.691 | 173.9 |

**Baseline c1 (speculation off): 29.34 tok/s = 34.08 ms per step = 15.6 % of the bandwidth
ceiling** (n = 8, 29.31–29.40). Effective bandwidth while decoding: 4.339 GB / 34.08 ms =
127 GB/s. Per layer visit the step has 90 MB to move (111 µs at peak) and spends 710 µs.

Batching: with 4 streams a step reads the dense weights once, the union of the experts' choices
(1 − (1 − 8/128)^4 = 22.7 % of expert bytes instead of 6.25 %) and 4 KV streams: 9.87 GB per step
→ 330.6 tok/s aggregate (82.6 per stream). **Baseline c4: 66.6 tok/s aggregate (median of 4,
64.5–68.6; ≈17.1 per stream) = 20.1 % of that ceiling.**

Fixed versus scaling cost: a c4 step takes 62.0 ms for four tokens against 34.1 ms for one, so
per token ≈ 9.3 ms scales with the batch and **≈ 24.8 ms (73 % of the c1 step) does not**. The
bandwidth floor for the scaling part is 5.3 ms; the fixed part is launch latency, tiny kernels
and host dispatch — the graph makes 48 visits of ~50–64 command buffers each.

## 2. Speculative variant (DSpark): ceiling per accepted token

A verification step still streams all 4.339 GB of target weights; the drafter streams its own
D bytes for each of k drafted tokens and the target accepts `a` of them on average:

```
DSpark ceiling [tok/s] = (1 + a) / (4.339 GB / BW + k × D / BW)
                      = BW × (1 + a) / (4.339 GB + k × D)
```

Illustrative (D and a are model assumptions, not measurements): a 0.5 GB drafter, k = 4, a = 3 →
815.76 × 4 / (4.339 + 2.0) = 516 tok/s ceiling, 2.7× the dense ceiling. Because the drafter's
cost enters as k × D, a draft much above ~1 GB with k ≥ 4 eats its own gain at the bandwidth
limit. At the measured efficiency the target step is 34 ms and the drafter's own per-step latency
(24.8 ms of the step is batch-invariant, so a 4-token verification costs about as much as one
token) decides the outcome: a drafter that verifies in ~40 ms and accepts 2 of 4 would give
about 75 tok/s. Measured: section 5.

## 3. Prefill ceiling: 2 × active FLOPs at 50 % of peak

Active parameters per token, loop layers counted three times: **5.14 B** → 10.28 GFLOP per token
for the matrix products, plus attention (4 × 24 heads × 128 × mean span per visit): 0.35 GFLOP at
2k context, 0.65 GFLOP at 8k. The node's measured FMA rate is 21.32 TFLOPS (FP16 kernel; the FP32
kernel measures 19.97, so this is a shader-FMA peak, not a matrix-unit figure). At 50 %:

```
prefill ceiling [tok/s] = 0.5 × 21.32 TFLOPS / FLOPs per token
2k:  10.66 / 10.635 = 1002 tok/s      8k: 10.66 / 10.937 = 975 tok/s
```

| Context | FLOPs/token | ceiling tok/s | measured tok/s (n = 3) | share |
|---:|---:|---:|---:|---:|
| 512 | 10.43 GF | 1022 | 685.9 (pp_tg n = 8: 737.9) | 67–72 % |
| 2 048 | 10.64 GF | 1002 | 670.1 (pp_tg n = 8: 693.3) | 67–69 % |
| 4 096 | 10.74 GF | 993 | 586.6 | 59 % |
| 8 192 | 10.94 GF | 975 | 438.5 | 45 % |

These shares are upper bounds: if the GPU's true matrix-unit peak is higher than the FMA rate,
the 50 % ceiling rises and the share falls. Prefill loses 35 % of its throughput from 2k to 8k
while its FLOPs per token rise only 3 % — attention at long context (the four full-attention
layers, two of them looped three times) and the KV path take the extra time. Raw `llama-bench`
from the same llama.cpp build: pp512 851.5 tok/s (σ 0.3), tg512 29.10 tok/s (σ 0.07): Skippy's
serving decode is at parity with raw llama.cpp (+0.8 %) and its prefill reaches 81–87 % of it.

TTFT: 1 492 ms median for a 1 034-token prompt (n = 3; 693 tok/s effective), first chunk
3.4 ms. At the 50 % prefill ceiling the same prompt would take ≈ 1 030 ms.

## 4. Kernel profile (per decode step, speculation off, position ≈ 1 280)

Method: the profile server ran with `GGML_METAL_OP_PROFILE=1` (one command buffer per run of
same-class nodes) and `SKIPPY_TELEMETRY_STDERR=1`; `profile_from_spans.py` keeps the 66 decode
steps in the request window. Splitting serialises the graph (step 54.8 ms median against 34.1 ms
unprofiled) and the first steps contain 1–2.7 ms warm-up buffers, so the ranking below uses the
**two raw steady-state steps** kept in the file (37.5 ms of GPU time, 2 708 command buffers) and
shares, not absolute times, carry over. A layer visit is cut at its MoE down-projection buffer,
so it runs from the previous layer's post-MoE tail through attention, router and experts.

| # | kernel (command-buffer signature) | class | nodes | buffers/step | µs/buffer | ms/step | % of GPU time | µs per visit (×48) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | elementwise chain: 8 nodes, 0.12 MB (post-MoE combine, post-conv, norms) | other | 8 | 96 | 20.7 | 1.983 | 5.3 % | 41.3 |
| 2 | **MoE `ffn_gate_up_exps`** (MUL_MAT_ID IQ4_NL, top-8 of 128; 23.9 MB read) | matmul | 2 | 44 | 42.5 | 1.871 | 5.0 % | 39.0 |
| 3 | attention k/v projections (2.38 MB Q8_0, 2 per visit) | matmul | 3 | 96 | 18.7 | 1.798 | 4.8 % | 37.5 |
| 4 | elementwise chain: 10 nodes, 0.50 MB (SiLU·up, expert combine) | other | 10 | 48 | 26.7 | 1.283 | 3.4 % | 26.7 |
| 5 | elementwise chain: 3 nodes, 0.04 MB | other | 3 | 95 | 13.3 | 1.267 | 3.4 % | 26.4 |
| 6 | **MoE `ffn_down_exps`** (MUL_MAT_ID IQ4_NL; 11.9 MB read) | matmul | 1 | 44 | 28.1 | 1.235 | 3.3 % | 25.7 |
| 7 | attention core (flash KQ + V, 5.3 MB KV read) | attention | 2 | 48 | 22.8 | 1.093 | 2.9 % | 22.8 |
| 8 | elementwise chain: 11 nodes, 0.03 MB | other | 11 | 40 | 27.0 | 1.080 | 2.9 % | 22.5 |
| 9 | elementwise chain: 6 nodes, 0.32 MB | other | 6 | 48 | 21.8 | 1.048 | 2.8 % | 21.8 |
| 10 | elementwise chain: 5 nodes, 0.05 MB | other | 5 | 47 | 18.8 | 0.883 | 2.4 % | 18.4 |
| 11 | elementwise chain: 5 nodes, 0.01 MB | other | 5 | 48 | 18.0 | 0.863 | 2.3 % | 18.0 |
| 12 | attention q / gate / output projection (7.53 MB Q8_0, 465 GB/s) | matmul | 1–8 | 48 | 16.3 | 0.781 | 2.1 % | 16.3 |
| 13 | attention q / gate / output projection (second of three) | matmul | 1–2 | 48 | 16.2 | 0.776 | 2.1 % | 16.2 |
| 14 | short-conv state op (recurrent, l_cache 4), 1 node | recurrent | 1 | 96 | 7.8 | 0.748 | 2.0 % | 15.6 |
| 15 | elementwise chain: 10 nodes, 0.02 MB | other | 10 | 40 | 17.1 | 0.685 | 1.8 % | 14.3 |
| 16 | elementwise chain: 2 nodes, 0.04 MB | other | 2 | 96 | 6.6 | 0.634 | 1.7 % | 13.2 |
| 17 | **LM head** (2304×201024 Q8_0, 492 MB; 796 GB/s) | matmul | 1 | 1 | 618.4 | 0.618 | 1.6 % | 12.9 |
| 18 | elementwise chain: 4 nodes, 0.31 MB | other | 4 | 48 | 12.1 | 0.582 | 1.6 % | 12.1 |
| 19 | short-conv state op, 3 nodes | recurrent | 3 | 45 | 12.9 | 0.580 | 1.5 % | 12.1 |
| 20 | KV cache write | kv_write | 6 | 40 | 11.5 | 0.459 | 1.2 % | 9.6 |

By family (37.5 ms of profiled GPU time per step):

| family | ms/step | % | buffers/step | µs/buffer | µs/visit | input GB/step (telemetry) | µs at peak BW |
|---|---:|---:|---:|---:|---:|---:|---:|
| other: norms, clip chains, gates, router softmax, adds, conv im2col | 19.74 | 52.6 % | 1310 | 15.1 | 411 | 2.15 (intermediates re-read) | 2 640 |
| dense matmuls: attention projections 4.5 ms, rank-64 loop gates ≈ 2.2 ms, router 0.4 ms, small | 8.31 | 22.2 % | 765 | 10.9 | 173 | 1.78 | 2 180 |
| MoE expert GEMMs (gate_up + down) | 3.51 | 9.4 % | 96 | 36.6 | 73 | 1.85 | 2 265 |
| short-conv recurrent ops | 3.23 | 8.6 % | 384 | 8.4 | 67 | 0.06 | 77 |
| attention core (flash KQ + V) | 1.51 | 4.0 % | 96 | 15.7 | 32 | 0.35 KV | 431 |
| LM head | 0.62 | 1.6 % | 1 | 618 | 13 | 0.49 | 603 |
| KV write | 0.57 | 1.5 % | 56 | 10.1 | 12 | 0.01 | 8 |

Per layer visit (profiled GPU time):

| visit kind | count/step | ms | buffers | of which `other` |
|---|---:|---:|---:|---:|
| single layer, SWA, standard experts (L0–4, 18–19) | 8 | 0.606 | 47.0 | 0.313 |
| single layer, full attention (L5), dynamic k/v convs | 1 | 0.939 | 55.0 | 0.454 |
| loop layer, pass 1 (L6–17): no incoming message, no gate matmuls | 12 | 0.618 | 49.2 | 0.329 |
| loop layer, passes 2–3: **rank-64 cross-pass gates** | 24 | 0.883 | 63.6 | 0.482 |
| single layer, SWA, large experts (L20–22) | 3 | 0.658 | 48.0 | 0.341 |
| single layer, full attention, large experts (L23) | 1 | 0.965 | 55.0 | 0.437 |

What the numbers say:

- A standard visit moves 66 MB (81 µs at peak bandwidth) and takes 606 µs in 47 command
  buffers — 7.5× the bandwidth floor, in kernels that average 13 µs and mostly touch under 1 MB.
- Only three buffers per visit are bandwidth-bound: the two expert GEMMs (gate_up 562 GB/s,
  down 425 GB/s effective on the 8 experts' bytes) and the 7.5 MB projections (465 GB/s). The
  LM head reaches 796 GB/s. Everything else pays launch latency.
- The gated loop passes add 14.4 buffers and 0.265 ms per visit for 9.5 MB of rank-64 weights
  (12 µs at peak): **6.4 ms per step (17 %) in the 12 rank-64 GEMVs and their gate ops.**
- Full-attention layers add 7 buffers and 0.33 ms per visit over SWA layers, of which 0.17 ms
  is in the conv/recurrent path (dynamic k/v convolutions).
- The MoE path costs 114 µs per visit (router 8 + softmax/top-k 9 + gate_up 42 + SiLU·up and
  combine 27 + down 28): the two GEMMs are 62 % of it; the router GEMV runs at 146 GB/s.
- Dispatch/host: the profiled step has 15.7 ms of encode (5.8 µs per buffer) and `mtl.idle`
  totalling 45 ms per step; the c1/c4 split above puts 24.8 ms of the unprofiled step in
  batch-invariant cost.

## Top 3 kernel candidates (estimated against the 34.08 ms unprofiled step)

| # | candidate | evidence | change | estimated step gain |
|---|---|---|---|---|
| 1 | **Batch the rank-64 cross-pass gates** per loop visit | +14.4 buffers / +0.265 ms per gated visit for 9.5 MB; 24 gated visits | one GEMV `[4608→64]×4` for ctrl_down, one `[64→2304]×8` for forget/gain, one fused sigmoid/mul; 12 launches → 3 | −4.5 ms (−13 %) → c1 ≈ 33.7 tok/s (+15 %) |
| 2 | **Fuse the elementwise chains** around norms, clip chains and gates (1310 buffers/step, 27 per visit) | 15 µs per buffer for < 0.5 MB; the five largest chains alone are 6.7 ms/step | RMSNorm into the next matmul's prologue, clip→gate→mul into one kernel, post-MoE combine into the down GEMM's epilogue; target ≤ 14 `other` buffers per visit | −8 to −10 ms (−25 %) → c1 ≈ 39–41 tok/s (+33–40 %) |
| 3 | **MoE path epilogues + down-projection kernel** | down GEMM at 425 GB/s vs gate_up 562; SiLU·up + combine 27 µs; router GEMV 146 GB/s | SiLU·up in gate_up epilogue, weighted expert sum in down epilogue, tuned IQ4_NL mul_mv for 1152-row experts, router in F16 | −1.6 ms (−5 %) → c1 ≈ 30.9 tok/s (+5 %); larger for prefill |

Next in line: the full-attention conv path (−0.5 ms/step if fused to SWA cost), the Q8_0
projection GEMV (465 → 600 GB/s, −1.2 ms/step). All three candidates attack the 24.8 ms
batch-invariant part of the step, which is also what c4 and speculative verification pay per step.

## 5. Measured speculative variant

`--speculative-strategy native-mtp` was run on the same checkpoint: c1 27.34 tok/s
(n = 6, 27.31–28.49) against 29.34 with speculation off, and the server reported
`draft_n = 0`, `native_mtp_verifications = 0` on all 6 accept samples. The IQ4_NL checkpoint has
no draft tensors (`draft_like_tensor_count: 0`), so native-mtp produced nothing and cost 6.8 %.
**DSpark itself was not measured**: it needs a separate DSpark drafter GGUF (`dflash` strategy),
and only third-party Inkling 2 Mini drafters exist (e.g. `Ninnix96/Inkling-2-Mini-DSpark-GGUF`,
`cubiculum/Inkling-2-Mini-DSpark-hot31k-GGUF`); none was pinned or qualified for this baseline.

## Summary

| Metric | Baseline | Practical ceiling | % of ceiling | How measured |
|---|---:|---:|---:|---|
| decode c1 tok/s | 29.34 | 188.0 (bandwidth) | 15.6 % | server-timed, n = 8, ~1 030-token prompts × 1 000 tokens |
| decode c4 tok/s aggregate | 66.6 | 330.6 (bandwidth, batch 4) | 20.1 % | n = 4, 4 × 1 000 tokens |
| prefill pp512 tok/s | 685.9 / 737.9 | 1022 | 67–72 % | n = 3 / n = 8 |
| prefill pp2048 tok/s | 670.1 / 693.3 | 1002 | 67–69 % | n = 3 / n = 8 |
| prefill pp4096 tok/s | 586.6 | 993 | 59 % | n = 3 |
| prefill pp8192 tok/s | 438.5 | 975 | 45 % | n = 3 |
| TTFT ms (1 034 prompt tokens) | 1 492 | ≈ 1 030 | 69 % | n = 3, first chunk 3.4 ms |
| DSpark tok/s | not measured | see §2 | — | no qualified drafter |

Decode is the hill to climb: 73 % of a decode step is batch-invariant, and of each 710 µs
layer visit only the 73 µs in the two expert GEMMs is bandwidth-bound work. The three changes
above are worth an estimated 40–45 % of the step together, before any kernel gets faster; the
gains are extrapolated from the split-graph profile and the c1/c4 split, not yet measured.
