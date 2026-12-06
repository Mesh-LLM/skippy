# Qwen4-35B-A3B decode on Metal (M5 Pro)

Branch `perf/qwen4-metal-decode`, stacked on #340 (Qwen4 backport onto pin 918fe468).
Follows `.agents/skills/inference-hillclimb` (from #362).

## Goals (operator)

- Single-stream greedy decode tok/s for Qwen4-35B-A3B on macmini-hk732f / g2hg9f (M5 Pro, 48 GB), Skippy Metal.
- Correctness gate: test-backend-ops for every touched op; greedy token stream identical to the control
  for kernel changes; quantisation changes need a quality check and are disclosed.
- Numeric target: TBD with operator (see "Ceiling").

## Ceiling (from the UD-Q4_K_M header, rev baa46a43)

| Bytes read per token | GB |
|---|---|
| Dense per-layer weights (mostly Q8_0: attn, GDN, shared experts, hyper-connection up/down; F32 routers; BF16 indexer) | 2.020 |
| Routed experts, 8 of 256 active (Q4_K/Q5_K/IQ4_XS, down Q5_K/Q6_K) | 0.647 |
| Output head (Q8_0) | 0.540 |
| Total | 3.207 |

M5 Pro DRAM 307 GB/s: 96 tok/s at 100%, ~71 at 74% of peak (227 GB/s).
Measured upstream b12969 llama-bench tg128: 57.5 tok/s (~184 GB/s).
Dense weights are 63% of the bytes, so the byte budget, not kernel launches, is the first lever.

## Levers, in expected order of size

1. Speculation: RadixArk DFlash2 (converted with `convert_qwen4_dflash.py`, set_vocab workaround).
   Qwen3.6 + DFlash2 on Metal measured 1.98x (accept 0.56). Later: train a Qwen4 DSpine (SpecForge).
2. Bytes: requantise dense Q8_0 blocks (2.0 GB) to Q5_K/Q6_K, router F32 -> Q8_0, head Q8_0 -> Q6_K.
   Up to ~1.4x at the same efficiency. Quality-gated and disclosed.
3. Kernel efficiency to ~74% of peak bandwidth (~227 GB/s): packed-weight matvec with in-kernel dequant
   for Q8_0 dense and the MoE expert path, chip-tuned threadgroups. Qwen3.6 lessons: fusion of
   small ops was worth <=4% there; profile Qwen4's new ops (hyper-connection mixing, sparse
   indexer, PLE n-gram embeddings) before assuming the same.
4. Preplanned decode / cheap dispatch: graph reuse, no per-token allocation, fewer command buffers.
   Qwen3.6 showed host sync is not the gap; verify for Qwen4 with a trace before spending on it.
5. Prefill: separate path on M5 matrix units (does not move decode tok/s).

## First comparisons

1. Baseline: Skippy #340 vs upstream b12969 llama-bench tg128 and served greedy decode on hk732f,
   3 interleaved reps, plus an op-class profile (dense matvec / experts / attention+indexer /
   GDN / hyper-connections / norms+small ops).
2. DFlash2 attach in Skippy (draft acceptance, tok/s) vs no drafter.
3. Dense Q8_0 -> Q5_K requant: tok/s and a quality check vs the original.
