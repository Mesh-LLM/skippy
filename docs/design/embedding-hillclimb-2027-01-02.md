# Embedding hillclimb: Granite Q4_K_M

## Workload and control

- Skippy control: `8c927089b5f822ceeb142c0e9a1f26d9efca3fea`. The control native queue ends at `2399e5bba6f077ee8afd90d325df7a07f9ca2d17`.
- Candidate: the same Skippy revision and serving binary with only the stateless reset native patch; native queue ends at `8fada34d0965fe8b7fe0e0e9188f53f1b2fa259f`.
- Model: `granite-embedding-small-english-r2.Q4_K_M.gguf`, SHA-256 `9e77bd613a94f8ff76c489320eb617a1375853bda1880cebbfb618a9fc47d644`, ModernBert, 12 layers, 384 dimensions, mean pooling.
- Input: 16 passages sampled read-only from the EnterpriseRAG graph, fixed seed 31078. The local JSON sample SHA-256 is `c2af922b7f3b90dd5418e6d8f964e46c41dbca57586938f168a4b5e45be7fa1f`; the request token counts are `[410, 414, 158, 320, 471, 166, 169, 151, 169, 142, 384, 181, 162, 421, 159, 329]`, totaling 4206. The sample is kept outside the repository.
- Early measurement: M5 Max, CPU native backend, context 8192, four lanes, batch and microbatch 2048, concurrency one request at a time. The live EnterpriseRAG Metal import remained active, so these CPU figures are a paired local diagnostic, not a final GPU performance claim.

## Round 1: reuse a stateless embedding lane

Hypothesis: `skippy_session_reset` rejects a null runtime memory even when the pooled embedding context has no memory to clear. This discards one lane at each completed 16 input request. The candidate skips native sequence removal only for a model-derived pooled embedding context without memory, then clears the same logical session state as other resets.

Six alternating control/candidate pairs followed two warmup pairs, with the same serving binary and model. The packed request requires three native decode calls under the 2048 token budget. The benchmark captured latency and RSS for dedicated server processes; RSS is host process resident memory, not a GPU allocation meter.

| Measure | Control | Candidate |
| --- | ---: | ---: |
| Vectors/s | 32.28 | 32.10 |
| Tokens/s | 8485.56 | 8439.39 |
| Request p50 / p95 | 0.494 / 0.530 s | 0.492 / 0.551 s |
| Lane discards in 8 requests | 8 | 0 |
| RSS after run | 295088 KiB | 294688 KiB |
| Maximum vector difference | \- | 0.0 versus control |

**Decision: keep.** Throughput differs by 0.54%, within the observed request spread. The lane discard disappears and vector output is bitwise identical. Running the same Granite fixture against the control library fails the new lane reuse assertion with `runtime memory is unavailable`; the candidate passes repeated 16 input requests with ordered, normalized vectors. This does not establish a throughput gain from reset alone.

The paired Metal comparison ran on an otherwise idle Apple M3 Ultra with all 13 model layers offloaded to `MTL0`. The same six measured pairs and two warmup pairs gave 308.76 vectors/s and 81164 tokens/s for control, versus 308.40 vectors/s and 81072 tokens/s for candidate. Request p50/p95 were 0.0519/0.0523 s control and 0.0520/0.0521 s candidate. The 8 control requests discarded 8 lanes; candidate discarded none. Maximum vector delta was 0.0. Host RSS after the run was 311840 KiB control and 305920 KiB candidate. All three Metal server logs report a 448.13 MiB `MTL0` compute buffer; this is a native allocation report, not a device peak memory measurement. This confirms the keep decision on Metal without claiming a throughput improvement. Evidence: JY job `job_swm98945pdwm68z`, artifacts `reset.json` and server logs.

The final paired comparison ran on idle 64 GB Apple M5 Pro JY node `macmini-9mkpfg`, using the same verified model and passage hashes, context, batch limits, and six measured/two warmup pairs. All 13 layers were offloaded to `MTL0`. Control measured 276.32 vectors/s and 72636 tokens/s; candidate measured 279.09 vectors/s and 73367 tokens/s. Request p50/p95 were 0.0579/0.0585 s control and 0.0573/0.0577 s candidate. Lane discards again fell from 8 to 0, with maximum vector delta 0.0. Host RSS after the run was 320528 KiB control and 333344 KiB candidate; the native `MTL0` compute buffer report was 448.13 MiB for each. The 1.0% throughput difference is small, so the keep decision rests on eliminating reset failures with no observed regression. Evidence: JY job `job_657nc4c1tyr1gmg`, artifacts `reset.json` and server logs. This M5 Pro result replaces the planned local M5 Max comparison while that machine's import remains active.

## Round 2: native batching

The pinned control already contains the batch ABI, Rust calls, packing limits, and serving path from Skippy PR #439. No second batch ABI was added in this campaign. A diagnostic `SKIPPY_EMBEDDING_SERIAL_DIAGNOSTIC=1` selects individual native calls in the same serving binary so the existing packed path can be compared without changing its default.

On the same CPU backend and sample, six alternating pairs gave 22.23 vectors/s and 5844.06 tokens/s for serial, versus 32.07 vectors/s and 8430.13 tokens/s for packed. Request p50/p95 were 0.719/0.759 s serial and 0.513/0.518 s packed. Serial executes 16 native decodes per request; packed executes 3. Final RSS was 220352 KiB serial and 296272 KiB packed.

**Decision: do not promote a new Granite CPU batching change.** The maximum serial/packed component difference was `1.6857e-5` on the representative sample, above the existing `1e-5` fixture tolerance. A short 8 input pack differed by about `0.0184`; its total token count crosses the CPU BLAS 32 row threshold, while each short input decoded alone does not. The existing packed default is inherited from the pinned control; the diagnostic switch provides a serial control. The measured speed gain is a characterization, not a qualified improvement.

The Metal comparison on the M3 Ultra also failed the strict `1e-5` vector parity gate: maximum component delta was `2.9866e-4`. With a relaxed `0.03` threshold for characterization only, six paired measurements gave 203.44 vectors/s and 53479 tokens/s serial, versus 290.67 vectors/s and 76409 tokens/s packed. Request p50/p95 were 0.0785/0.0795 s serial and 0.0549/0.0576 s packed. Serial uses 16 native decodes per request and packed uses 3, derived from the request token counts and context packing limits. Host RSS after the run was 290208 KiB serial and 305600 KiB packed. **Decision: do not promote a new batching change on Metal.** Evidence: JY job `job_swm98945pdwm68z`, artifacts `batching.json`, `batching-parity-status.txt`, and server logs.

On the M5 Pro, strict serial/packed parity also failed: maximum component delta was `1.0723e-4`. The relaxed characterization measured 218.28 vectors/s and 57381 tokens/s serial, versus 272.64 vectors/s and 71671 tokens/s packed, with 16 versus 3 derived native decodes per request. Request p50/p95 were 0.0732/0.0744 s serial and 0.0585/0.0594 s packed. Host RSS after the run was 315472 KiB serial and 333376 KiB packed. The same **do not promote** decision holds on M5 Pro. Evidence: JY job `job_657nc4c1tyr1gmg`, artifacts `batching.json` and `batching-parity-status.txt`.

## Validation and remaining comparison

- The candidate native CPU build and runtime packaging completed. The source recipe hash was regenerated from the ordered patch queue and checked for reproducibility.
- Granite mean pooling and a copy with CLS pooling metadata passed the native serving fixture. The fixture checks three input serial parity, repeated 16 input order and normalization, lane reuse, and stale output isolation. The CLS copy is a synthetic pooling fixture, not model qualification.
- `just embedding-serving-check` and `just embedding-serving-clippy` passed. The latter uses `--no-deps -D warnings` so only the changed serving crate is linted. `just embedding-serving-test` passed 1669 tests, 52 ignored, 0 failed, plus doc tests on the final Rust source.
- `just embedding-api-check` and `just embedding-api-clippy` passed, the latter with `--no-deps -D warnings`. `just embedding-api-test` passed 193 tests, 1 ignored, 0 failed, including 2 documentation tests. `just embedding-consumer-check` passed its isolated production consumer fixture.
- The broad `just embedding-contract-check` stopped in an unchanged `skippy-ane` Clippy `needless_range_loop` warning at `crates/skippy-ane/src/dflash/conversion/graph.rs:191`; its preceding format and Cargo check stages passed. This is an unrelated existing lint failure, not a qualification skip.
- Metal control/candidate reset parity and the paired performance comparison passed on the M3 Ultra; serial/packed strict parity failed as recorded above. The lab job verified the model and passage SHA-256 hashes before running and its server log confirms `offloaded 13/13 layers to GPU`.
- `scripts/embedding-hillclimb-lab.sh` runs the pinned control/candidate/serial comparison on an idle lab Metal host with the same model and passage hashes. The first job failed while compiling because the lab runner's long scratch path exceeded `sccache`'s Unix socket path limit; the script disables that cache for the successful rerun.
- `bash -n` and `shellcheck` passed for the lab runner, `python3 -m py_compile` passed for the comparator, and `git diff --check` passed for the committed source.
- `just llama-check` began locally and passed bindgen/header checks and its first 65 selected native cases, then was stopped because the recipe selects Metal on macOS and the active EnterpriseRAG import owns the M5 Max GPU. The full gate subsequently passed on the M3 Ultra lab node as JY job `job_whjndhfnk2pqsae`: 345 CTest cases reported 100% passed in 1747.34 s, with `skippy_resident_checkpoint_gpu_long` explicitly skipped. Public header/bindgen and generated family/API documentation checks completed, and the ordered generated patch series was deterministic. The skip is not counted as model or hardware qualification; the separate Granite Metal serving comparison above supplies that evidence.
- The final M5 generation GPU comparison completed on the idle JY M5 Pro node. The local M5 Max stayed under the other agent's active EnterpriseRAG import; no benchmark or import change was made there.
