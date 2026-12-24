# Model-specific Skippy engines

## Goal

Run an exact model artifact on the machine it was tuned for, from the same MeshLLM endpoint as other models. Adding another file layout or a faster loader for the same file should be a Skippy change. The operator should be able to explain a selection before loading weights and reproduce it from immutable inputs.

Follow the [authoring guide](SKIPPY_ENGINE_AUTHORING.md) to build a worker and the [v1 specification](SKIPPY_ENGINE_V1.md) to implement a host. The [CPU example](../../crates/skippy-engine-table/README.md) is executable without a GPU or model download.

## What gets selected

| Choice | Owner | Example |
| --- | --- | --- |
| Public model name | Mesh operator | A stable name used by clients and peers |
| Model bytes | Model distributor | One NInfer v3 Qwen 3.8 27B NVFP4 file with a known SHA-256 |
| Accelerator preference | Mesh operator | Automatic, CPU only or a pinned GPU |
| Engine package | Skippy publisher and local operator | A verified executable with a model list, supported hardware, limits and profiles |
| Profile | Adapter, subject to operator choice | BF16 K/V and target-verified MTP4 |
| Device admission | Engine at load time | Visible CUDA ordinal, UUID, product name, SM, driver and free memory |

Keep these choices separate. A format identifies bytes. A native runtime supplies the versioned Skippy ABI and the backend for general formats. A specialized engine knows how to open a set of particular artifacts and execute its own kernels. A profile selects a tested execution policy within that engine. A single format can have multiple engines, and one engine can implement multiple revisions of a model. Filenames, marketing names and extensions are never sufficient evidence of compatibility.

## Resolution sequence

1. Mesh resolves a local artifact and applicable settings. A native pin follows existing loading rules. Without an installed match, ordinary models use their existing path. Discovery reads package data. It cannot execute anything in a model directory.
2. Read only enough of the file to compare registered binary prefixes. If at least one matches, hash the complete file once and retain only exact matches. A dedicated format with the wrong bytes fails before allocating GPU memory.
3. Apply the operator's engine and hardware preferences, profile, context, lane and split requirements. Prefer a supported accelerator to CPU, then a higher declared priority, then a stable engine ID. An explicit pin has to work as requested. Include rejection reasons and deferred checks in the plan. A priority indicates preference. Measured speed belongs in qualification evidence.
4. Start a verified worker through private pipes with a restricted environment. Pass an absolute path to local data and the selected identity, never an arbitrary command. The adapter independently checks the file it opens. Its live hardware check is authoritative and happens before weight upload. Mesh compares the returned evidence with the plan and package before advertising a model.
5. Mesh owns API policy, name mapping, quotas, queueing, streaming and cancellation. One worker owns one model. Closing the model cancels active work and joins the owner. A failed or malformed response ends the request. Replaying an uncertain request could duplicate output.

## Trust and lifecycle

An engine is trusted native code with the operator's privileges. A child process isolates its library dependencies and owns GPU resources. It does not sandbox hostile code. Install only an archive whose digest came through a trusted channel. Keep the engine directory private and keep the model immutable while it is loaded. Installation never pulls dependencies from a model or a network request. Activation of an updated archive is atomic. Existing sessions retain their worker until unload.

The worker opens no service port. Remote clients select a public model through Mesh. They do not choose a local binary, a device, a path, or a qualification directory. Neither GPU libraries nor model weights are distributed inside the Mesh host. Private qualification receipts may include input and output tokens and belong in protected test storage.

## Where each part lives

| Part | Location |
| --- | --- |
| Worker SDK, protocol and descriptor rules | `crates/skippy-engine` |
| CPU example, the smallest complete engine | `crates/skippy-engine-table` |
| NInfer worker: profiles, tokenizer, requests and device admission | `crates/skippy-engine-ninfer` |
| CUDA kernels, model package and resident execution | `crates/skippy-specialize` |
| Engine registry and device qualifications | `ci/engines.json`, `ci/engine-qualifications.json` |
| Build, archive and release checks | `scripts/engine.py`, `scripts/lib/engine_*.py` |
| Engine store, selection and process supervision | MeshLLM |

CI builds each registered engine once from admitted source, with its device image inside the worker. Release assembly verifies those exact archives, their provenance, catalog and checksums. The Mesh host contains no CUDA-specific code.

## First scope

The first real engine is Linux x86-64 on an RTX 5090 with the exact qualified Qwen 3.8 27B weights. The v1 worker runs a single text request at a time. A larger model may still need Mesh's normal split path. A v1 worker cannot accept a partial file or act as a stage in a split. Supporting that requires an explicit state handoff protocol and parity evidence. A future packaging format with several files needs an authenticated inventory for the whole bundle. Neither capability can be inferred from a filename.

The CPU example exercises a second loader and the same packaging and selection contract on an ordinary development machine. It exists to teach the interface and provide deterministic tests. Only qualified production entries belong in a release.
