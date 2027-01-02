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

## Round 2: native batching

The pinned control already contains the batch ABI, Rust calls, packing limits, and serving path from Skippy PR #439. No second batch ABI was added in this campaign. A diagnostic `SKIPPY_EMBEDDING_SERIAL_DIAGNOSTIC=1` selects individual native calls in the same serving binary so the existing packed path can be compared without changing its default.

On the same CPU backend and sample, six alternating pairs gave 22.23 vectors/s and 5844.06 tokens/s for serial, versus 32.07 vectors/s and 8430.13 tokens/s for packed. Request p50/p95 were 0.719/0.759 s serial and 0.513/0.518 s packed. Serial executes 16 native decodes per request; packed executes 3. Final RSS was 220352 KiB serial and 296272 KiB packed.

**Decision: do not promote a new Granite CPU batching change.** The maximum serial/packed component difference was `1.6857e-5` on the representative sample, above the existing `1e-5` fixture tolerance. A short 8 input pack differed by about `0.0184`; its total token count crosses the CPU BLAS 32 row threshold, while each short input decoded alone does not. The existing packed default is inherited from the pinned control; the diagnostic switch provides a serial control. The measured speed gain is a characterization, not a qualified improvement.

## Validation and remaining comparison

- The candidate native CPU build and runtime packaging completed. The source recipe hash was regenerated from the ordered patch queue and checked for reproducibility.
- Granite mean pooling and a copy with CLS pooling metadata passed the native serving fixture. The fixture checks three input serial parity, repeated 16 input order and normalization, lane reuse, and stale output isolation. The CLS copy is a synthetic pooling fixture, not model qualification.
- `just embedding-serving-check` and `just embedding-serving-clippy` passed. The latter uses `--no-deps -D warnings` so only the changed serving crate is linted. `just embedding-serving-test` passed 1669 tests, 52 ignored, 0 failed, plus doc tests on the final Rust source.
- The broad `just embedding-contract-check` stopped in an unchanged `skippy-ane` Clippy `needless_range_loop` warning at `crates/skippy-ane/src/dflash/conversion/graph.rs:191`; its preceding format and Cargo check stages passed. This is an unrelated existing lint failure, not a qualification skip.
- Metal parity, native checks, and a final M5 Max comparison remain pending while the active EnterpriseRAG import uses that GPU. `scripts/embedding-hillclimb-lab.sh` runs the pinned control/candidate/serial comparison on an idle lab Metal host with the same model and passage hashes.
