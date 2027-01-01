# Inkling 2 Mini on Apple Metal

These experiments are **unqualified**. Standard builds use the repository's
normal patch queue. The files in this directory only change a new worktree
when you explicitly run `prepare.py`. The reference for quality is Splash
1.9.0 with the same UD-Q4_K_M target weights. The Skippy control detects
regressions that an aggregate comparison can hide.

## What we learned

- Wide prompt steps, shared input packing, fused normalization, tiled attention
  and batched KV copies address work before the first token. The **original**
  variant keeps the original weight formats, fuses reductions and convolution,
  and uses one list of 48-row expert tiles on full 8,192-row steps.
- The **calibrated** variant instead tries INT8 on prompt blocks of at least
  512 rows. It selects expert scales at load time and applies a compensated
  32-channel Hadamard transform to attention inputs and weights. It keeps
  the target GGUF intact. The panel budget is 23,313 MiB in addition to model
  weights, KV and temporary buffers. Keep this experiment off in production.
- Long prompt reuse exposed two independent problems. Restoring 1,024 live
  sliding-window rows at the start of the buffer preserved serialized bytes
  but changed predictions. Restoring the original positions in a vacant
  stream matched all 200,058 terminal logits in a same-schedule replay.
  Reusing a partial checkpoint also split a wide INT8 step into smaller
  steps with different arithmetic. On Weka request 3, using the 41,472-token
  checkpoint instead of 41,976 recomputed 504 tokens. Two fresh runs matched
  the cold 142-token response. Disabling aligned capture on that binary hit
  the 797-token cap. The earlier INT8 version returned no text. This checks
  consistency on one request, not task correctness.
- Prompt and response lookup proposes longer DFlash spans for repeated text.
  The target verifies them. Both lookups were disabled for these quality runs.
  Forced-length repetitive output can overstate useful decode throughput.
- Parallelizing the expert map reduced the largest isolated dispatch from
  22.6 to 9.5 microseconds. Historical dispatch counts imply only about
  3.6 ms across the trace. We excluded that prototype. Turbo4 was a separate
  cache-format experiment with different prefix reuse. These comparisons use
  Q8_0 keys and values in Skippy.

## Long prompts and timing

Both presets use `GI_TAIL45=1` and `GI_FINAL84=1`. On eligible single-sequence
prefills of 4,096, 6,144 or 8,192 tokens, the final attention block keeps the
last 16 query rows. At 6,144 and 8,192 tokens the second switch can restrict
the remaining final-block work to 512 rows. The model stores 24 blocks and
visits the 12-block core three times. Physical block 23 is visit 48, after
all core passes. The extra cache slots belong to the earlier passes.
These shortcuts depend on which outputs and convolution state are needed.
The short quality suites do not establish accuracy for these long inputs.
Unset both variables and restart to compare ordinary full-row execution.

The recorded AgentX runs included `GI_DEBUG*`, `GI_TRACE*` and
`GI_SUFFIX_TRACE` logging during encoding. The supplied presets now omit
these diagnostics. Use fresh processes and the same logging settings on
both sides of a timing comparison.

The research patches use private operation parameters for compact masks and
last-row selection. A production implementation needs explicit graph fields
with validation on both the builder and Metal sides. The target and draft
must also agree on the feature layers before enabling any shortcut.

## Historical results

All measurements below predate the rebase onto the Turbo4 queue. They describe the experiments on a 40-core GPU M5 Max.
The rebased branch still needs qualification. [Recorded results](results.json) include the per-request
timings, fixture hashes, answer disagreements and cache replay digests.

| Correct answers | Splash | Original | Calibrated |
| --- | ---: | ---: | ---: |
| Python standalone, 128 | 67 | 68 | incomplete |
| Python bundled, 64 | 25 | 25 | incomplete |
| Python listings, 96 | 40 | 42 | incomplete |
| Retrieval, 24 | 24 | 24 | incomplete |
| Math, 32 | 28 | 29 | incomplete |
| Original screen, 344 | 184 | 188 | incomplete |
| Holdout 1, 96 | 41 | 40 | 39 |
| Holdout 2, 96 | 51 | 52 | 52 |

The original variant matched the Skippy control on all 344 response texts.
Against Splash it gained nine and lost five. The earlier calibration without
the cache fixes scored 186/344 but failed the normal-stop Weka replay. The
repaired variant's 344-case rerun was interrupted. On the two completed
holdouts it scored **91/192** against Splash's **92/192**, gaining three
and losing four. Both Skippy variants fell below Splash on holdout 1.
Require at least Splash's count on every suite and category. Review individual
losses even if the totals tie. These custom regression screens reuse some
questions across contexts. Treat them as paired regression checks.

For quality, normal stopping and temperature zero were used. Splash received
only the five empty-thinking and answer-opening tokens emitted by Skippy,
deducted from the output limit. No answer was supplied. This uses Splash's
raw completion endpoint. In the original 344-case screen, ordinary Splash
chat with effort none scored 83 with 261 length stops. Zero budget scored
101 and exposed model tags in 201 responses. The matched opening avoids
treating those formatting and budget differences as a quality advantage.

| AgentX Weka, fixed output | Fresh tokens | Prefill tok/s | Decode tok/s | First uncached TTFT |
| --- | ---: | ---: | ---: | ---: |
| Original, two runs | 61,345 | 3,273.6 | 91.6 | 11.80 s |
| Splash, effort none | 62,457 | 4,060.5 | 150.2 | 10.02 s |
| Splash, zero budget | 62,457 | 4,095.0 | 227.0 | 10.13 s |

AgentX 1.0.12.post2, Weka trace `1493faffdc8942e99daa22277f44871a40b8`,
concurrency one, one warmup and six measured requests, 4,076 forced output
tokens. The seven rendered input sequences matched. Each engine reported
its own prompt time. Cache hits, drafts, generated text and clocks differed.
Splash's one-token warmup emitted no visible text. The effort-none run
generated 1,093 reasoning tokens. The zero-budget run repeated long stretches
of text. All six measured requests completed. Neither comparison establishes
a controlled speedup.

An earlier INT8 experiment reached 4,555 tok/s against a historical Skippy
run of 2,318 tok/s. It failed normal stopping. The double-speed target is
4,636 tok/s and at least twice a paired control with matched work. The wide
original runs also missed the 1,500 MHz minimum active prefill clock. Require
both run orders within 3% clocks, identical workloads and verified answers.
Charge recomputation to elapsed time without adding it to the baseline token
count. No candidate qualifies.

## Reproduce a variant

Use a clean checkout of this PR on an Apple GPU family 10 Mac with the pinned
native dependencies available. Run from the repository root. Use separate
worktrees, build directories and fresh servers for the two variants. The
script pins the base recipe, installs the common and selected native patches
in the model-support series, applies the serving changes, and refreshes the
API recipe. The generated worktree intentionally has local changes.

```sh
variant=calibrated  # or original
python3 scripts/experiments/inkling-metal/prepare.py "$variant" "../inkling-$variant"
cd "../inkling-$variant"
export LLAMA_STAGE_BACKEND=metal LLAMA_STAGE_LINK_MODE=static
just llama-build
just -f scripts/experiments/inkling-metal/bench.just cli
set -a
. "./scripts/experiments/inkling-metal/$variant.env"
set +a
target/ci-perf/skippy serve --bind-addr 127.0.0.1:19827 \
  --model "$TARGET_GGUF" --draft-model-path "$DRAFT_GGUF" --model-id inkling-2-mini \
  --ctx-size 65536 --generation-concurrency 1 --batch-size "$BATCH" --microbatch-size "$UBATCH" \
  --kv-cache-type-k q8_0 --kv-cache-type-v q8_0 --flash-attention enabled \
  --reasoning-format none --reasoning disabled --kv-cache-disk off \
  --prefix-cache-checkpoint-ram 8GiB --speculative-strategy dflash --dflash-max-tokens 7
```

Supply the local UD-Q4_K_M target and compatible Q8 DFlash draft via
`TARGET_GGUF` and `DRAFT_GGUF`. The settings include diagnostic switches
for the selected build. Never share the server or saved caches between
variants. To isolate checkpoint alignment use `unset GI_ALIGNED216` after
sourcing the calibrated environment and restart the server.

### Holdout checks

Provide the original 800-row `cruxeval.jsonl` matching the SHA-256 in
`results.json`. The grader constructs 12 shared listings with eight queries
each, checks Python types and values, and never executes the supplied code.
It rejects a mismatched source file or answer opening. Run each combination
with a fresh server on the same port and a new output file.

```sh
python3 scripts/experiments/inkling-metal/holdout.py "$CRUXEVAL" 1 skippy skippy-1.jsonl
```

Repeat with suite `2`. For the matched reference, stop Skippy, start Splash
and run the grader with `splash` as the engine in a second terminal.

```sh
splash serve --model unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M --offline \
  --host 127.0.0.1 --port 19827 --no-webui --max-context 65536 --max-cache-disk 0 \
  --reasoning-effort none --activations auto --weights original --kv-format int8 --state-format fp32
```

### Timing

From the variant root, supply only the pinned Weka trace as `weka-one/0000.json`
and use an unused output directory. Run `agentx profile --config
scripts/experiments/inkling-metal/agentx.json`. For the separate normal-stop
check, copy the config, set `ignore_eos` to false and choose a new artifact
directory. Keep the same sampling, warmup and inputs. Inspect each completion
and finish reason. AgentX does not grade task success. The model files, Weka
trace, dataset and raw generations are intentionally excluded.
