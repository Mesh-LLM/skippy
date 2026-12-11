# Round 31 port

Base: `r31-sync` at `4d81880ed06a4a56d4c6e01857d7880fa3a84a42`, tree `07e94090b239eec7285cff5b3bf5d3b8e97a3e1e`. The checkout originally pointed into sync-main for Git metadata. Its link now points to a workspace-local Git directory with read-only access to the original objects. All new refs, objects and indexes are local (`r31-local/.port/git`; its `objects/info/alternates` names sync-main's object store, used read-only).

## Correction by the reviewing pass (2026-12-10T21:08Z)

The port agent's dspark-series and dspark-devtokens steps resolved the fleet's initializer by its field comments. That is a behaviour change against the old binary, so the reviewing pass corrected it. Where this section differs from the per-patch notes below, this section is the authority.

- **Finding.** `init()` takes `dflash_options` by aggregate initialization, so the five values land in declaration order: `n_draft_max, backend_sampling, dev_features, nextn_masked, backend_greedy`. The fleet's round-13 patch (`original/dspark-devtokens.patch`) wrote `backend_greedy` second, one slot ahead. `init()` runs after the draft context is created and after `common_speculative_init_result` has set the draft unmasked, and nothing sets the mask again. So the old binary's FINAL state on the Inkling2 path (`has_rnn_context` true, `device_tokens` true by default) was: `dev_features = has_rnn_context && device_tokens`, `nextn_masked = true`, `backend_greedy = !has_rnn_context` (false). Every fleet number was measured with those flags.
- **Why it matters.** By the comments the Inkling2 path runs with `nextn_masked = false` (the draft's last layer over every row and a dense `h_nextn` buffer) and `backend_greedy = true`. The agent's port did exactly that: a different candidate from the stack that was measured.
- **Correction (port rules P1 and P5: a conflict resolution, no redesign).** The Inkling2 path keeps the old binary's effective flags; every other draft keeps upstream's values. `has_markov_context` is read only when `has_rnn_context` is false, so upstream's own line `nextn_masked = !has_markov_context` is `true` on the Inkling2 path: the dspark-series step no longer changes that line, and dspark-devtokens writes `dev_features = has_rnn_context ? device_tokens : true` and `backend_greedy = false` beside the fleet's field and chain selection (kept, never taken: the measured runs never ran the greedy chain and upstream has none). A four-line comment above the initializer in `common/speculative.cpp` tells a reader the same. One file differs from the agent's variant: ten lines of `common/speculative.cpp`.
- **Kept for a later round, not measured here.** The labelled variant (unmasked rows and the greedy chain on the Inkling2 path) is the agent's branch `r31-port-labelled` (`951fc6100`, tree `3ae4b68cc55bfc03ec31b2a4eb319cf6a5917d83`) with its files under `out-labelled/`. Measuring it needs a new registration.
- **Verified.** `r31-port` is seven commits (`6f79544ab`, `fedbeae11`, `e3c8b7ce3`, `e7d26b6e4`, `9f6ac3048`, `c50eeb5b5`, `ead6387c0`), final tree `7a8e2fde2a8942cda12ffd70e1fc1b190b41678b`. The Metal llama-server build at that head exited 0 (`.port/build-dspark-corrected.full`, `out/build-dspark-corrected.log`; 39 compiler warnings, all in files the port does not touch, the same set as the agent's step logs). From a fresh worktree at r31-sync every exported file passed plain `git apply --check` and `git apply`, and the staged tree matched its commit at every step. No file under `ggml/src/ggml-metal` is touched by the port. Every added line of the four small original patches is carried verbatim; the lines of the two large ones that differ are renames and signatures of the target pin. Runtime token parity, log emission and performance are untested here: the registered local gate and the lab jobs test them.

## dspark-series

Original hunk locations below refer to the old side of each patch.

- `common/speculative.cpp`, 3, 1116 and 1121. Kept the extension include and moved the ascending-layer check before feature-buffer setup.
- 1143 and 1247. Target already describes both users of the injection callback and calls it on device and host injection. Kept one callback per chunk.
- 1376 and 1388. Added the fleet context ring and device-anchor flag beside upstream's Markov state, per-request RNG and draw buffers. The fleet tensor predicate selects fleet validation and state handling. Other DSpark models retain upstream metadata-based selection.
- 1400. Kept fleet block sizing, host/device selection, first-maximum sampler and unmasked feature output. Both recurrent implementations require unmasked injection rows. Fleet storage handles its own device or host features. Upstream retains its state lookup and request reseeding.
- 1415 and 1429. Used the full noncausal block on the fleet path and kept the target pin's context-space check. Fleet rows carry device indices or host features and request only the output prefix for a single sequence. Upstream rows retain their per-token random draw and temperature.
- 1442, 1455, 1462, 1473 and 1490. Kept one batched decode, read up to the configured draft length, kept upstream's probability/distribution branch and the fleet greedy result and diagnostic.
- 3116 and 3144. Kept draft context setup and nextn extraction in the target constructor.
- `include/llama.h` and `src/llama-context.h`. Kept the model query and self-state API declarations in the public header and the original device-buffer comment in the private header.
- `src/llama-arch.{h,cpp}`, enum, tensor names and operation tables. Reused existing DFLASH context K/V, K norm, layer mix/norm and Markov mix/norm entries for the same serialized names. Added the missing fleet names and operation mappings.
- `src/llama-model.h`, layer and model declarations. Reused the target's layer context projections, mix and norm and its Markov output bias. Added the missing fleet output, fuse and norm fields.
- `src/llama-hparams.h`, 315. Added the fleet flag alongside upstream's softcap and Markov flags.
- `src/llama-batch.cpp`, 118, 135 and 930. Kept row-only placeholder handling and suppressed token input on feature-row microbatches. At 1222, used the fleet output width for fleet state and kept the upstream Markov state width.
- `src/llama-context.cpp`, 226, 272, 1579 and 1607. Kept nextn initialization and target-buffer availability checks. At 1775 and 1780, retained the fleet self-source, width and accessibility checks. At 2909, 2940, 3016 and 3020, retained allocation of missing device buffers and extraction of available layer inputs. At 3347 and 5167, kept reserve input and the public wrappers. At 3563, inserted the extra source pointer in the target aggregate's declared field order and retained its weight-scale pointer.
- `src/llama-graph.{cpp,h}`. Kept the two device-row input setters, output presence check, buffer pointer, reuse check and available-layer copy logic. `src/llama-model.cpp` retains the fleet skip of target-feature writes by the draft.
- `src/models/dflash.cpp`, variant recognition, parameters, tensors, input helper and graph dispatch. Kept the fleet tensor predicate and loader beside upstream variants. Applied the upstream Markov metadata consistency check to non-fleet models, so it does not reject older fleet exports. Kept the fleet decoder dispatch and the target-row source fallback.
- `src/models/inkling2-dspark.cpp` and `src/models/models.h`. Added the fleet loader, recurrent head and decoder with their declarations. Mapped layer projections to the target's DFLASH fields. Adapted attention and FFN calls to the target signatures and read the output scale from the target model's weight-scale table.
- `src/models/inkling2-loop.cpp`, 185, 207 and 218. Used upstream's running visit counter in the prelude, tail and core. The fleet capture guard tests each visit and the counter advances for every layer. `src/models/inkling2.cpp`, 608. Upstream already publishes the normalized final feature before selecting output rows. Kept its publication and target graph.
- `tools/server/server-context.cpp`, 4908. Kept the SPECROLL diagnostic after the server calculates the rollback count.

## dspark-widthlog

- `common/speculative.cpp`, 1405. Original hunk applied directly after the fleet target/draft dimension check. All fields and the `inkling2 widths:` marker are retained.

## dspark-slotorder

- `src/llama-graph.cpp`, 604. Added the host fill alongside the pin's replay and snapshot setters. Retained snapshot reuse and replay column generation.
- 1378, 1436, 1499 and 1582. Added the fill after the existing setters in each of the hybrid, hybrid-K, hybrid-iSWA and hybrid-iSWA-relative paths.
- 2200. Registered the slot-order input beside the pin's replay columns and counts.
- 4899, 4910 and 4922. The recurrent input builder already receives cparams. Derived K there and allocated the shared I32 input for K > 1. The standalone caller already passes cparams.
- 4984 and 5047. Both convolution stores view the tail of that shared reverse order. Kept the pin's other state-store paths.
- 5135, 5148, 5161 and 5199. Each hybrid builder already passes cparams to the recurrent builder.
- `src/llama-graph.h`, 399 and 408. Added the host fill declaration and slot-order tensor alongside the existing replay fields.

## dspark-devtokens

- `src/llama-graph.h` and `src/llama-graph.cpp`. Kept the per-row token vector, clearing and staged-graph retention, output-to-batch-row mapping and device-token outputs. `src/llama-context.cpp` clears host sampled IDs for this output range. `src/models/inkling2-dspark.cpp` publishes the recurrent first maximum for each drafted row of a single sequence.
- `common/speculative.cpp`, 1052, 1126, 1412 and 1598. Kept the backend-greedy option, sampler construction, knob and host fallback.
- 1458. The old initializer placed the value labeled backend_greedy in the dev_features slot, true in nextn_masked, and the intended nextn_masked value in backend_greedy. This also occurs in reference-old at bf6710c. The port agent resolved this by matching the field comments to the actual declaration (on the fleet path nextn_masked false and backend_greedy following device_tokens), which differs from the old binary. SUPERSEDED by the correction at the top of this file: the port keeps the old binary's effective slots on the Inkling2 path. On the upstream Markov path, the unmasked feature rows remain available.

## dspark-devtokens-default

- `common/speculative.cpp`. The original hunk applied directly. A bonus-anchor draft enables device tokens unless the value is 0. An anchor-first draft requires an explicit 1.

## dspark-nologits

- `src/llama-graph.cpp`. All three sampling hunks applied directly. The graph accepts token outputs with absent logits, omits the logits padding in that case, and expands only the selected token.
- `src/models/inkling2-dspark.cpp`. Both output hunks applied directly. The single-sequence graph skips the logits concatenation and export when the knob is 1.
- `common/speculative.cpp`. All three hunks applied directly. Kept the option, eligibility check and truncation when a requested device token is missing.

## dspark-nologits-default

- `common/speculative.cpp`. Direct application. Kept default-on behavior with device tokens and a bonus anchor, the explicit 0 override, environment propagation and the drafter diagnostic.
- `src/models/inkling2-dspark.cpp`. Both hunks applied directly. Kept the stdio include and the one-time graph diagnostic.

## LEFT OUT

No patch or functional hunk was left out. Tensor definitions, the injection callback and final normalized target-feature publication already present on the target are reused. The positional option discrepancy is documented under the correction at the top of this file and under dspark-devtokens.

## Build and replay

All seven steps, in the order listed above, built the Metal llama-server target with exit status 0. The matching build-*.log files contain the last lines of each build. The first build attempt hit an unavailable sccache service. Disabled the compiler cache for the successful builds. Disabled prebuilt UI downloads for offline operation.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_CCACHE=OFF
cmake --build build -j 8 --target llama-server
```

From a fresh r31-sync worktree, each exported file passed plain git apply --check and git apply. The staged tree at every step matched its port commit. Final replay and r31-port both produced `3ae4b68cc55bfc03ec31b2a4eb319cf6a5917d83` - that was the labelled variant, now kept as `out-labelled/` on branch `r31-port-labelled`. The corrected port was rebuilt and replayed the same way (the correction section at the top). The verification worktree was removed. The target pin retains its newer target graph and skips a whole draft block that would exceed the sequence context. Models matching the fleet tensor predicate use the fleet draft path even when they carry upstream Markov metadata. Runtime token parity, runtime log emission and performance were outside this build-and-replay check.

### SHA-256 (the corrected port; the labelled variant's list is `out-labelled/PORT-NOTES.md`)

```
c4524d8450b54bdd175f4abe6f30873c922126a336f6809f3acc9e7bea08d4ba  out/dspark-devtokens-default.patch
93beb7ab523a3ee14c58485f1f42a3b241254f5a0033482377a611fa678b24cb  out/dspark-devtokens.patch
6566ba900d3f81ede323ab7db542c1d908576a3e6f47684edc222c59662c6445  out/dspark-nologits-default.patch
59185315b8e98718e764a54f6ffafb11ed59981007f36fa8e3789250a9ee9d39  out/dspark-nologits.patch
3ad1fe0c959c5b2c554610dae76ed82546a597d3155c3fe7f407a9d973ef6dc2  out/dspark-series.patch
9a390b4af59c90eb043864708d49b8aaef659594272cdc3b779d15d508b68551  out/dspark-slotorder.patch
99cda218fa79c2d68b205ed286b89fb9930d733b2303530e82ff6c3b2b39f3a3  out/dspark-widthlog.patch
```
