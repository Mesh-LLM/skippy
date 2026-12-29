# Build and qualify a Skippy engine

An engine is a versioned program for a known set of model files and
devices. Add one when a new format needs its own reader or a specific
device benefits from its own implementation. You can support additional
weight revisions, add another engine for the same bytes, or provide
several independently qualified profiles in a single package.

The [design](SPECIALIZED_ENGINES.md) covers selection and ownership.
The [v1 specification](SKIPPY_ENGINE_V1.md) defines the compatibility
contract. This guide walks through the implementation and its tests.

## Start with a runnable example

The CPU example uses the Rust toolchain from `rust-toolchain.toml`,
Just and Python 3.11 or later. It runs the real SDK on a tiny input
file. From the repository root, fetch the locked dependencies if they
are not cached. Then build the example and run its tests.

```sh
just with-lld cargo fetch --locked --target "$(rustc --print host-tuple)"
just with-lld cargo build --locked --offline -p skippy-engine-table
just with-lld cargo test --locked --offline -p skippy-engine -p skippy-engine-table
target/debug/skippy-engine-table --describe
```

The following standalone client sends one request. It uses the
checkout's own executable. Only launch a program you trust.

```sh
python3 - <<'PY'
import hashlib, json, subprocess, uuid
from pathlib import Path

program = Path("target/debug/skippy-engine-table").resolve(strict=True)
path = Path("crates/skippy-engine-table/fixtures/english.sktbl").resolve(strict=True)
descriptor = json.loads(subprocess.check_output([program, "--describe"]))
weights = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
model, = [m for m in descriptor["models"] if m["weights_id"] == weights]

with subprocess.Popen([program, "--stdio"], text=True, stdin=subprocess.PIPE,
                      stdout=subprocess.PIPE) as worker:
    def send(**message):
        print(json.dumps(message), file=worker.stdin, flush=True)

    def receive():
        event = json.loads(worker.stdout.readline())
        if event["type"] == "error":
            raise RuntimeError(event)
        return event

    send(type="load", protocol_version=1, engine_id=descriptor["id"],
         profile=descriptor["default_profile"], model_path=str(path),
         device=None, context=4096, **model)
    ready = receive()
    assert ready["type"] == "ready" and ready["weights_id"] == weights
    send(type="completion", id=1, request_id=str(uuid.uuid4()),
         request=dict(model=model["model_id"], prompt="hello", max_tokens=8))
    started = receive()
    assert started["type"] == "started"
    event = receive()
    while event["type"] == "delta":
        print(event["text"], end="", flush=True)
        event = receive()
    assert event["type"] == "finished"
    print("", event["finish_reason"], event["usage"]["total_tokens"])
    send(type="shutdown")
    stopped = receive()
    assert stopped["type"] == "stopped"
    if worker.wait(timeout=5):
        raise RuntimeError("worker did not retire cleanly")
PY
```

Expect `world stop 10`. The fixture uses one Unicode scalar per token,
so the five input tokens and five output tokens account for the total.
Change `max_tokens` to 3 and expect `wor length 8`. A production host
also needs bounded reads and deadlines, a full readiness comparison,
cancellation and cleanup on every error path. Use the protocol's
[compatibility tests](SKIPPY_ENGINE_V1.md#compatibility-tests) to check
the failure cases.

## Build an adapter for a new file format

Start with the small CPU example in `crates/skippy-engine-table`. Its
model consists of the header `SKTBL1` plus LF and UTF-8 rows containing
a prompt, one tab and an answer. The model is deliberately tiny. It
exercises discovery, parsing, token counts, generation, limits, finish
reasons and shutdown without a model download.

### Generate a working starting point

Use a clean checkout. The example below chooses `myformat` as its
engine ID. Choose a unique ID of at most 50 characters so the Cargo
package name fits the registry. Check the
[ID rules](SKIPPY_ENGINE_V1.md) before you start.

```sh
just engine-new myformat
just engine-check
just with-lld cargo check -p skippy-engine-myformat
just with-lld cargo fmt -p skippy-engine-myformat --check
just with-lld cargo clippy --locked -p skippy-engine-myformat --all-targets -- -D warnings
just with-lld cargo test --locked -p skippy-engine-myformat
just with-lld cargo run --quiet --locked -p skippy-engine-myformat -- --describe
```

The first command writes a private crate under
`crates/skippy-engine-myformat/` and one registration in
`ci/engines.json` with `release` set to `false`. It never installs the
worker. The first Cargo check adds the new package to `Cargo.lock`.
Review the diff and the new files. Keep all three changes together.
The fresh worker can already serve `hello` from
`fixtures/english.sktbl`. It still speaks the `sktbl1` format and
advertises the same model digest as the CPU example. If you install
both packages, pin `--engine myformat` to exercise this exact one.

The generator refuses an existing crate or ID. It checks that
`ci/engines.json` is unchanged before replacing it. If an interrupted
run leaves `ci/.engines.lock`, first confirm that no generator is
still running. Compare the new crate with the registration, save
any local edits and remove the stale lock. Keep a valid pair or
restore the originals before retrying.

Work through the replacements below before declaring support for your
own model. Replace the sample data, descriptor and tests together.
In particular, the sample loader tests assume one English fixture and
priority zero. Update those assertions for each new model, revision
and selection preference. Keep the process test that compares
`--describe` with the checked-in descriptor.

### Replace the example with your own reader

1. **Define the data.** Write a short format specification. Include a
   magic prefix and version, byte order, numeric ranges, tokenizer and
   template identity, allowed metadata, maximum sizes and alignment. Give
   each artifact revision a SHA-256 of the whole file. Keep the bytes in
   a separate model store. Do not derive a loader command from a file.
2. **Use a private crate.** Use the generated crate or start with the
   example's Cargo manifest.
   Give the crate and binary distinct names, inherit workspace policy,
   leave publication disabled and depend on the engine SDK. Store
   model-specific parsing and inference code in that crate. Add a small
   valid test fixture and a fixture with the same header but a bad body.
3. **Describe compatibility.** Give the engine a stable ID, the file
   format a versioned ID, and each digest a canonical model ID. List
   only hardware you can check, context and output limits you enforce,
   and profiles you have qualified. Report the descriptor without
   touching weights, loading a driver or writing files. Test explicit
   selection, a tie between loaders and at least one incompatible host.
4. **Admit the model.** Open a regular file once. Verify its size,
   prefix, digest and schema before allocating device memory. Read
   tensors from the same handle. Check all offset, stride, shape and
   byte calculations. For accelerators, check the visible ordinal and
   stable device ID, architecture, driver, total and available memory.
   Return evidence from that actual load. Reject unimplemented options.
5. **Serve the model.** Implement the backend's text, chat, counting and
   cancellation paths. Use the model's real tokenizer and template for
   counting and generation. Preserve partial UTF-8 across tokens. Emit a
   single finish reason with measured usage. Never report a truncated
   response as complete. Make shutdown join the owner even after failure.
6. **Register and qualify.** Register the binary, its supported targets
   and its build inputs. Exercise a clean offline build, archive
   verification and a fresh install. Compare output against the recorded
   reference on a supported host. Test failure recovery, an unsupported
   host and rollback. Keep the entry out of release assets until these
   checks pass.

### Map a file to a model

Choose a model ID that identifies the interpretation of the data,
including the tokenizer and prompt template. The model's file digest
is a separate lookup key. For example, suppose the same table reader
supports two revisions of a French lookup table. These are the complete
model bytes, including the trailing newline.

```sh
python3 - <<'PY'
import hashlib, json

models = []
for answer in ("monde", "terre"):
    data = f"SKTBL1\nhello\t{answer}\n".encode()
    models.append({
        "model_id": "lexicon-french",
        "weights_id": "sha256:" + hashlib.sha256(data).hexdigest(),
    })
print(json.dumps(models, indent=2))
PY
```

Set the descriptor's `models` array to the result. In both cases
`format.id` stays `sktbl1` and `magic_hex` stays `534b54424c310a`.
The same request for `hello` should return `monde` with the first file
and `terre` with the second. Supply the first file with the second
digest as a negative test. A correct worker refuses the load. A file
with the same name and prefix can still contain different weights.

If the file is published on Hugging Face, add its
[`source`](SKIPPY_ENGINE_V1.md#where-the-model-file-is-published) to the
model entry. Hosts can then offer the model by name and fetch it. Use
the full commit ID instead of a branch, so that the entry always means
the same bytes. Take the size and digest from the file that you tested.
Leave `source` out of private or local models, as the table example does.

```json
{
  "model_id": "lexicon-french",
  "weights_id": "sha256:<digest of the file>",
  "source": {
    "repo": "example/lexicon-tables",
    "revision": "<40-digit commit ID>",
    "file": "french.sktbl",
    "size_bytes": 19
  }
}
```

For large artifacts, hash the file incrementally with
`hashlib.file_digest(file, "sha256").hexdigest()` on an open binary
file. Add a new entry to an existing adapter only if the capabilities,
resource limits and profiles hold for that revision. A new format
needs a reader that enforces its own layout.

## Implement the worker

The reference SDK lives in the private workspace crate `skippy-engine`.
Its public Rust surface is for adapters built in that checkout. The
[versioned protocol](SKIPPY_ENGINE_V1.md) is the compatibility surface
for independently built hosts. The installed executable has one
responsibility, to run a single loaded model. Never start an HTTP server
or import a host's model routing policy into the adapter.

To start from an empty directory instead, create
`crates/skippy-engine-myformat` with `Cargo.toml`, `src/main.rs`,
a loader, a backend and offline tests. This is the minimal starting
manifest for a Rust adapter in the current workspace. Add only the
dependencies needed by the implementation.

```toml
[package]
name = "skippy-engine-myformat"
edition.workspace = true
version.workspace = true
license.workspace = true
repository.workspace = true
publish = false
description = "Run MyFormat text models with a Skippy engine"

[[bin]]
name = "skippy-engine-myformat"
path = "src/main.rs"

[lints]
workspace = true

[dependencies]
skippy-engine = { path = "../skippy-engine" }
skippy-inference-api = { path = "../skippy-inference-api", default-features = false }
async-trait = "0.1"
futures-util = "0.3"
sha2.workspace = true
```

Declare the binary explicitly so the registry check can find it.
The registry must name the exact package and binary. Update the workspace
lockfile with `just with-lld cargo check -p skippy-engine-myformat`,
inspect the dependency changes and use locked builds thereafter.
Use the same native source inputs and device toolchain as CI.

### Open the model once

In your entry point, parse the static descriptor with
`Descriptor::from_json` and return the `ExitCode` from
`skippy_engine::run(adapter)`. That function handles both CLI modes.
The adapter owns the descriptor and implements two methods.

| Method | Producer responsibility |
| --- | --- |
| `descriptor(&self)` | Borrow the validated, immutable compatibility data. No downloads, driver initialization, weight access or setup |
| `load(&mut self, load: &Load)` | Return a `Loaded` only after independent verification and backend startup. Use `LoadFailure` with a safe message on refusal |

The SDK validates the load against the descriptor. Your adapter must
still verify the file that it opens. Open the absolute model path,
check that it is a regular file and bound all reads and allocations.
Inspect the prefix and version. Hash the complete byte stream, including
any headers, offsets, alignment padding, tokenizer and template data.
Look up the resulting `WeightsId` in the descriptor. Use checked
arithmetic for offsets and lengths and validate all shapes and indexes.
Consume the same opened handle or an immutable mapping made from it.
Reject unsupported qualification requests. Keep models immutable for
the lifetime of a session.

For an accelerator, bind the selected visible ordinal to the requested
stable device identifier. Check product, architecture and driver on the
device. Compute the complete context-dependent memory requirement,
including state, scratch and speculative caches. Compare both available
and total memory with the larger of that requirement and the descriptor
floor. Check the image digest against the compiled device code before
uploading weights. Include the actual evidence in `Ready`. Returning
the requested device name and identifier without observing the device
defeats admission.

### Keep one owner

Construct `Loaded::new(ready, backend, owner)`. The backend is an
`Arc<dyn InferenceBackend>`. The owner implements `BackendOwner`, which
has two required methods.

| Method | Required behavior |
| --- | --- |
| `state(&self)` | Return `BackendState::Serving`, or `BackendState::Failed` once no later request can succeed. Read a flag and return at once |
| `close(self: Box<Self>)` | Stop admission, cancel outstanding work and join the owner. Return `Result<(), ShutdownFailure>` |

Record a permanent failure before ending the stream of the job that hit
it. The worker then exits and the host withdraws the model. See
[permanent backend failure](SKIPPY_ENGINE_V1.md#permanent-backend-failure)
for what counts as one.

`close` runs once after the SDK drops its handle on the backend. The
worker must exit within the 45 second
[shutdown limit](SKIPPY_ENGINE_V1.md#shutdown-limit), even when a driver
call is blocked. A model that needs a long-lived device context can own
it on a dedicated thread, as the NInfer adapter does. Avoid a shutdown
that waits for work on the same runtime thread. Always include an
explicit cancellation path for a blocked producer.

Treat a worker as a shared model, with a fresh inference session per
request. V1 does not carry a membership or session key. Never reuse a
previous request's KV state or history for a second caller. In the NInfer
implementation, `generate_with_options` selects `session::Storage::Fresh`.
Test two independent prompts in both orders and again after cancelling
the first generation.

The SDK calls the async backend methods below. It uses one bounded stream
for both streaming and aggregated responses.

| Method | Required behavior |
| --- | --- |
| `count_chat_tokens` | Apply the same template and tokenizer used for generation. Return the actual prompt count. Refuse a prompt that is too long to generate from |
| `chat_completion_stream` | Validate a text chat before returning the stream. Emit text events using the canonical model ID |
| `validate_completion` | Enforce any artifact-specific completion constraints before submission |
| `completion_stream` | Validate and admit one text prompt or a supported raw token array. Emit the actual completion chunks |

Honor `InferenceRequestContext` cancellation during submission and
generation. Keep the request UUID for correlation. Drop or cancel a
request when its downstream reader vanishes. Do not block the async
executor on GPU work. A backend operation that cannot yield or terminate
will force the host to stop the process.

Emit choice index zero, one finish reason (`stop` or `length`) and
measured prompt, completion and total usage. The SDK requests internal
stream usage even when the end user omits it. Validate the output limit
and remaining context before returning the stream. Return
`InferenceError::context_length_exceeded` when the prompt is too long or
leaves no room for the output, also when a limit of the engine's own is
below the context. The host uses that kind to shorten the prompt or try
another node. Preserve the distinction
between an explicit limit and the adapter's default. Honor any supported
stop string across token boundaries without emitting the matching suffix.
When an option cannot be honored, return a typed error before the
stream is admitted. After admission, report an error as a stream error.
Keep prompts, private state, credentials and generated text out of
diagnostics. Write them with `skippy_engine::log_diagnostic`, not `eprintln!`,
which panics when the host is gone and nobody reads stderr.

The host gets the kind of a failure and a fixed message. For a failure of the
engine itself (`internal`, `service_unavailable` or `timeout`) the SDK also
writes the message of your `InferenceError` to stderr with the job number, so
put the cause there, such as the driver's error, and no request content. The
SDK writes nothing for the other kinds, whose messages can quote the request.
For the same reason it reports a panic by its thread and source location only.

## Worked example on the RTX 5090

The NInfer package `ninfer-qwen38-27b-nvfp4-rtx5090` contains the Skippy
adapter and its optimized kernels. It runs without starting an NInfer
server. Distribution stays disabled until the packaged worker passes
[device qualification](#qualifying-a-new-engine) on an RTX 5090.

The package excludes model weights. The Linux build uses an
Ubuntu 24.04 environment. The x86-64 worker built there imports symbols
through `GLIBC_2.39`. For a different toolchain, check the actual
executable with `readelf --version-info` and record its requirements.

| Input | Exact requirement |
| --- | --- |
| File | NInfer v3, 23,719,715,844 bytes, prefix `4e494e4645520003` |
| File SHA-256 | `74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82` |
| Model ID | `qwen3.8-27b:text:ninfer-v3-control-v1` |
| Host | Linux x86-64 with glibc 2.39 or later for the Ubuntu 24.04 build |
| GPU | NVIDIA GeForce RTX 5090, SM 12.0, CUDA driver API at least 13050 |
| GPU memory | At least 27,013,878,752 bytes available and enough for the actual allocation plan |
| Device image | PTX for `sm_120a`, SHA-256 `57f94a34b6fc9cadee4b38f0cc34db1023a86c8d1349fdc67c1a1a572dc20078` |
| Request | One active text request, up to 40,960 context positions and 32,767 prompt tokens. Generation defaults to 64 tokens, up to 513 explicitly |

| Profile | Behavior |
| --- | --- |
| `mtp4` | Default. Use the four-token draft and verify it against the target |
| `ordinary` | Run only the target |
| `mtp4-early` | Send the first verified token before bootstrapping the draft |
| `mtp4-early-graph` | Also capture eligible verification rounds in CUDA graphs |

All four use BF16 K/V and greedy decoding. Stop strings and one raw
token array are supported in ordinary operation. Sampling, tool calls,
multiple choices, a split across machines and FP8 K/V are outside this
contract. No environment variable changes a profile.

### Trace the implementation

* `crates/skippy-engine-ninfer/fixtures/descriptor.json` maps the exact
  file to the device requirements and public profile names.
* `crates/skippy-engine-ninfer/src/engine.rs` adapts the private load,
  creates the backend and returns the owner's measurements.
* `crates/skippy-engine-ninfer/src/ninfer/admission.rs` maps the profile
  to its decoding schedule and checks the model and context limits.
* `crates/skippy-specialize/src/packages/qwen3_8_27b/native_source.rs`
  checks the source file and produces the canonical tensor views, while
  retaining the verified file handle.
* `crates/skippy-specialize/src/kernels/cuda/resident_stream/resident.rs`
  plans allocations, invokes admission before JIT or weight upload and
  lends the resident model to the owner thread.
* `scripts/specialize-ptx.sh` produces the image and a receipt
  bound to the source recipe. `crates/skippy-engine-ninfer/build.rs`
  validates them and embeds the image.

The GPU marketing name alone is insufficient. Match the stable device
ID and visible CUDA ordinal, then check the actual context, driver and
live free memory. An operator's visibility mask can reorder ordinals.
Do not infer device identity from the index printed by a separate
enumeration utility.

## Choose the build inputs

A new file format typically needs a new crate and one registry entry.
It does not need a shared parser switch. If an implementation can
honestly serve several weight revisions under the same hardware and
profile constraints, list them together. If those constraints differ,
use separate entries. A profile must be available for **every** model
and device the descriptor accepts.

Keep the source of truth in the checkout. A registration names a
workspace package and a binary, an exact set of features, a supported
build recipe, a target list and whether it belongs in the release.
Do not put shell commands, URLs, Python import paths, compiler arguments,
driver search paths or paths supplied by model metadata in a descriptor.
If the worker embeds separately compiled device code, select or add a
[device image recipe](#add-a-device-image-recipe).

### Register an engine

Edit the generated registration or add one object to `engines` in
[ci/engines.json](../../ci/engines.json).
The table example is a complete registration for a Rust-only worker.

```json
{
  "id": "table-example-cpu",
  "package": "skippy-engine-table",
  "bin": "skippy-engine-table",
  "features": [],
  "recipe": "cargo",
  "descriptor": "crates/skippy-engine-table/fixtures/descriptor.json",
  "image_sha256": null,
  "notice": null,
  "targets": ["linux-x86_64", "macos-aarch64"],
  "release": false
}
```

Start with `release` set to `false`. Replace the ID and the two Cargo
names. Point `descriptor` at a checked-in copy of your worker's
`--describe` output. This lets a release verifier compare compatibility
metadata without starting the executable. Add the package to the
workspace, update its lockfile and test the complete product on every
target you list. Declare the binary explicitly in a `[[bin]]` table in
`crates/<package>/Cargo.toml`. Every engine ID must be unique. Each
combination of package, binary and features selects one descriptor.
List all of its targets in the same registration.

Set `notice` when the program contains code from another project whose
license asks for credit. Point it at a checked-in text that names the
project, its license and what you changed. The builder appends it to the
package's `LICENSE`. `crates/skippy-engine-ninfer/NOTICE` is an example.
Use `null` when there is nothing to credit.

A host target here identifies the operating system
and CPU architecture of the process. GPU support is a separate test in
the descriptor and at load time.

For a real accelerator example, compare the entry for
`ninfer-qwen38-27b-nvfp4-rtx5090`. It opts in to a Cargo feature,
selects the `ninfer-ptx` recipe, pins the complete PTX image
by digest and targets Linux x86-64. A new layout with
a different loader can still use `cargo` when the worker needs no
extra device build step.

### Add a device image recipe

A recipe tells the build tools how to produce the device image a worker
embeds. Each one is an entry in
[scripts/lib/engine_recipes.py](../../scripts/lib/engine_recipes.py).
The build, products and release tools read the entry and contain no
accelerator names, so a second recipe needs no change there.

| Where | What to add |
| --- | --- |
| `scripts/lib/engine_recipes.py` | One `DeviceImage` in `RECIPES`: producer command, output path, input files, two environment names, toolchain and online preparation commands |
| A script under `scripts/` and its Just recipe | The producer. It runs offline from the source root without a device. It writes the image and `<output>.receipt`, which holds one line, `<image SHA-256> <source SHA-256>` |
| The worker's `build.rs` | Read the image path and digest from the two environment names, check the digest and embed the bytes uncompressed. The builder searches the executable for them |
| The adapter | Report the digest of the embedded image in `Ready` |
| `ci/engines.json` | Name the recipe and pin the image in `image_sha256` |
| `ci/engines.just` and the `engine_products` job | Nothing for a rustup toolchain. For another SDK, make sure the hosted runner may install it and that its license permits distributing the output |
| `scripts/tests/engine_recipe_contracts.py` | A check that the producer uses the toolchain the entry pins |

This illustrative entry would compile an AMD code object. Choose the
components your target links with.

```python
"myformat-hsaco": DeviceImage(
    producer=("just", "myformat-image"),
    output="target/myformat/kernels.hsaco",
    inputs=("ci/myformat.just", "scripts/myformat-image.sh"),
    path_env="SKIPPY_MYFORMAT_HSACO",
    sha_env="SKIPPY_MYFORMAT_HSACO_SHA256",
    toolchain=RustToolchain("nightly-2026-09-25", ("rust-src", "llvm-tools")),
),
```

The registration then selects it by name.

```json
{
  "id": "myformat-rx9070",
  "package": "skippy-engine-myformat",
  "bin": "skippy-engine-myformat",
  "features": ["rocm"],
  "recipe": "myformat-hsaco",
  "descriptor": "crates/skippy-engine-myformat/fixtures/descriptor.json",
  "image_sha256": "<SHA-256 of kernels.hsaco>",
  "notice": null,
  "targets": ["linux-x86_64"],
  "release": false
}
```

`inputs` join the recipe digest. List the files that define how the image
is made. The pinned image digest covers the kernel sources. `prepare`
lists commands that fill caches while the network is available.
`toolchain` can be any object with `install_command()` and
`check(run)`. `just engine-toolchains` runs the first. The builder runs
the second before the producer and stops with the name of any missing
component.

Building a package does not make it selectable. MeshLLM selects CPU
and CUDA engines today. CUDA is the only accelerator for which it
detects a complete hardware identity, so a ROCm, Metal or Vulkan
package can be built and verified but matches no device. In addition,
`HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` and `GPU_DEVICE_ORDINAL`
each rule out every ROCm device while set. The
[descriptor rules](SKIPPY_ENGINE_V1.md#discovery-and-model-matching)
list the identity values for each backend.

### Reproduce a build

Use the toolchain in `rust-toolchain.toml`, Python 3.11 or later and
the [normal build prerequisites](../../ci/README.md#build-prerequisites).
Run these commands in the checkout root. The first three are read-only.

```sh
just engine-check
just engine-list
just engine-host --release
```

The last command prints the IDs eligible for distribution on this
machine's OS and CPU. With both entries set to `release: false`, the
list is empty even on Linux. Omit `--release` to include development builds.
Run the build from a clean commit, including the registration, fixture
and lockfile changes. For the table example on Linux x86-64, use

```sh
just engine-build table-example-cpu
just engine-verify dist/engines/skippy-engine-table-example-cpu-linux-x86_64.tar.gz
```

On Apple silicon, change the final target to `macos-aarch64`.
The builder runs a locked release build with default features disabled.
On macOS the final link also strips debug paths with `-Wl,-S` before the
linker calculates the Mach-O UUID and ad hoc signature. This keeps
checkout paths out of both values. Keep the UUID in the executable.
You can check the packaged signature with `codesign --verify --strict`
on the extracted `engine`.

The builder selects the exact binary from Cargo's artifact report, runs it with
`--describe` in a temporary directory and requires a byte match with
the registered fixture. Generate the fixture with that binary, including
its final LF. The verifier checks the archive and its adjacent
`.sha256` file without executing the packaged binary.

For the current production engine, install the pinned device toolchain
on Linux x86-64. `just engine-toolchains` installs the workspace
toolchain and the one each registered recipe names, with its components.
The preparation step populates the workspace and device dependency
caches. Make them available to subsequent offline builds under the same
Cargo home.

The builder replaces the checkout, Cargo home and target directories
with neutral names in compiled diagnostics, and rejects an executable
that still contains one of them. The same source therefore gives the
same bytes under a different checkout path or Cargo home. The compiler,
the linker and system libraries still affect the output, so keep the
build image fixed. The workspace version is compiled in as well. A
version bump changes the executable even when no engine code changed.

```sh
just engine-toolchains
just engine-prepare
CARGO_NET_OFFLINE=true just engine-build-host
just engine-verify dist/engines/skippy-engine-ninfer-qwen38-27b-nvfp4-rtx5090-linux-x86_64.tar.gz
```

`engine-build-host` includes the CPU example. The device recipe uses
`just specialize-ptx`, which needs no GPU or model. To reuse a previously
produced image, set the two environment variables its recipe names. For
NInfer, `SKIPPY_NINFER_PTX` is the absolute path of the image and
`SKIPPY_NINFER_PTX_SHA256` is the registered digest.
Preserve the adjacent `.receipt` file and the exact kernel sources.
An invalid pair fails the build. Remove both variables to reproduce
the device image from its pinned inputs.

For an uncommitted qualification candidate, export the reviewed Git tree
to an empty directory with no `.git` marker. Keep a binary diff against
the base commit and its tree ID alongside the evidence, outside that
directory. Pass `--source-tree TREE_ID` to both the build and the
verification commands. The builder recomputes the Git tree from files
and modes, excluding only the top-level `target` and `dist` outputs.
Even ignored cache files count. Engine builds direct the linker probe
cache to `target`. If you run other Just tests in this same export,
first set `SKIPPY_LINKER_PROBE_CACHE_DIR="$PWD/target/linker-probes"`
in their environment and keep their logs outside the export.

After generating and checking `myformat` as above, use the following
Bash example to test a candidate before committing it. Run it from
the repository root. It creates a temporary Git index containing
`HEAD` and only the three named paths from the working directory,
including the new crate. The regular index and branch stay untouched.
Review the paths first. Adjust the list for a different change.

```sh
(
  set -euo pipefail
  umask 077
  trial=$(mktemp -d "${TMPDIR:-/tmp}/skippy-engine.XXXXXXXXXX")
  printf 'Candidate and records in %s\n' "$trial"
  mkdir "$trial/src"
  (
    export GIT_INDEX_FILE="$trial/index"
    git read-tree HEAD
    git add -- Cargo.lock ci/engines.json crates/skippy-engine-myformat
    git diff --cached --check
    git rev-parse HEAD > "$trial/base"
    git diff --cached --binary --full-index HEAD > "$trial/candidate.patch"
    git write-tree > "$trial/tree"
    git archive "$(cat "$trial/tree")" | tar -xf - -C "$trial/src"
  )
  cd "$trial/src"
  tree=$(cat ../tree)
  just engine-build myformat --source-tree "$tree"
  set -- dist/engines/skippy-engine-myformat-*.tar.gz
  test "$#" = 1
  just engine-verify "$1" --source-tree "$tree"
)
```

Keep the trial directory until you have compared the built package
with the accepted commit and saved the records. Run a real install
and request test with the candidate too. The example uses the
[table model](../../crates/skippy-engine-table/README.md).

This produces a local `tree` receipt. Release assembly requires
`commit` provenance. Rebuild from the accepted commit with the same
build image and workspace version, then compare the executable,
descriptor and device image with the qualified versions. The archive
checksum changes when the provenance changes.

Record the Git revision, workspace and device lockfiles, target triple,
Rust and device toolchain versions, linker, OS image and feature set.
Use a fixed build environment with a clean source tree, an isolated
target directory, no source patch and a prepopulated dependency cache.
For each independent build, start with an empty target directory. A
second packaging pass over a cached executable tests only the archive
writer.
The recipe digest identifies the registered build inputs. The executable
digest identifies the actual compiler output. Even when two build
environments have the same source revision, e.g. two patch levels of
a system linker, compare the output digests before substituting one
artifact for another.

### Verify the package

Check the emitted descriptor against the specification and the model
inventory. Keep the original archive, its checksum and the associated
build receipt together. Verify both with the publisher's check and an
independent installation test. A reliable release rehearsal should also
include the following checks.

1. Build twice from the same admitted tree and toolchains. Compare the
   archive checksums. Investigate non-deterministic metadata or compiler
   output before publishing.
2. Re-run discovery from a directory with no model and no accelerators.
   Check the linked libraries and runtime search paths in the installed
   executable. A worker must not rely on files left in the build directory.
3. Corrupt a header, a weight byte, an embedded image and an archive
   member independently. Try a different target architecture and a
   source from another release. Each check should fail at its own
   admission boundary.
4. Install a known-good package in a fresh operator store. Check automatic
   selection, an explicit pin, unsupported options, cancellation, worker
   death and unloading. Repeat after a version upgrade and after rollback.
5. Run hardware qualification for the actual weights and selected
   profiles. Save the successful archive hash and executable digest with
   every result. Publish the verified bytes without rebuilding them.

### Exercise the host boundary

Start with the table package from your own clean build. Set `SKIPPY`
to the absolute path to this checkout and `HOST` to a trusted MeshLLM
release executable with engine support. Run the following from the
matching MeshLLM source root on Linux x86-64. On Apple silicon use
`macos-aarch64` in the filename.

```sh
archive="$SKIPPY/dist/engines/skippy-engine-table-example-cpu-linux-x86_64.tar.gz"
digest=$(cut -d ' ' -f 1 "$archive.sha256")
just engine-host-smoke "$HOST" "$archive" "$digest" \
  "$SKIPPY/crates/skippy-engine-table/fixtures/english.sktbl"
```

The check uses an isolated store and a loopback server. It exercises
installation, automatic selection of a renamed model, an invalid pin,
completions, streaming chat, usage, shutdown and removal. The known
answer is `world` with five input and five output tokens. For a
downloaded package, obtain the digest from the trusted release catalog.
The local checksum file alone cannot establish who built the archive.

When adding another engine, keep this test as a control. Provide a
separate test with your own model identities, prompt, expected output,
limits and hardware requirements. The CPU fixture checks the shared
protocol. Only a test with the real model can qualify its reader.

## Model visibility and reloading

The install store is local to a node. A peer discovers a public model
name and can call it through the same Mesh API. It does not need the
weight file or the worker. Installing an engine does not load any
models. Removing an active selection prevents its use on the next
load. A running worker continues to serve the version it loaded.

Check the model inventory after loading, replacing or unloading a
model. A connected peer may take time to receive the update. Use a
unique public name when you need to address a particular revision of a
model. Two revisions with one public name are indistinguishable to a
client that selects only by that name.

## Build and distribute through CI

Run the producer from a clean commit on Linux x86-64. Leave toolchain,
target and compiler flags under the checkout's control. Install the
toolchains and fetch the locked dependencies once. This is the same
sequence a hosted CPU job can use. Choose an empty staging directory.

```sh
just engine-toolchains
just engine-prepare
just engine-contracts
CARGO_NET_OFFLINE=true just engine-products dist/release-engines
```

1. **Register a development build.** Add the workspace member,
   descriptor, tests and registry entry together. Use `release: false`.
   On a supported host, the producer checks the registry, builds and
   describes every applicable worker, exercises the SDK and adapters,
   and runs Clippy. Inspect `dist/engines` for the development archives.
2. **Qualify the product.** Save its digest and test the model on the
   supported device. Test a compatible host and an incompatible one.
   Capture the evidence below. A CPU runner can verify the packaged
   image without demonstrating that a GPU can execute it.
3. **Enable distribution.** Set `release` to `true` for qualified
   targets and [record the qualification](#record-a-device-qualification).
   Setting it back to `false` withdraws the engine from later releases.
   A release with no engines is valid and publishes an empty catalog.
   The initial CI producer covers Linux x86-64. For a new platform, add
   a matching producer and gate, extend the release target checks in
   `scripts/lib/engine_release.py`, and test that a missing or
   mismatched asset blocks the release. Local builds for other targets
   can remain development entries.
4. **Verify the candidate.** `dist/release-engines` contains only
   release archives, their SHA-256 files and `roster.json`, which lists
   them. The release job receives this directory as the
   `release-engines` artifact. It verifies the exact roster, checks the
   release commit, version, recipe, descriptor, image and license, then
   creates [`engines.json`](SKIPPY_ENGINE_V1.md#discover-a-release).
   It also compares each executable with the recorded qualification and
   states the result in the release notes.
5. **Distribute the verified files.** The existing
   [release workflow](../../RELEASE.md#specialized-engines) places the
   catalog, packages and checksums on the GitHub release. It verifies
   the downloaded assets against the same receipt. Keep model weights
   and operator credentials out of the build. The client chooses a
   package by descriptor and installs it using a trusted digest.

Changing a release flag, source revision or target changes provenance
and can change the archive digest. A previous archive remains useful
for rollback. Keep the corresponding checksum, model revision, tested
host version and hardware evidence with it.

### Record a device qualification

[ci/engine-qualifications.json](../../ci/engine-qualifications.json)
holds the last device qualification of each released engine and target.
`just engine-check` validates it. Changing a record does not change the
recipe digest. For example:

```json
{
  "id": "myformat-rtx5090",
  "target": "linux-x86_64",
  "source": "<40-character commit that was built>",
  "executable_sha256": "<executable_sha256 from provenance.json>",
  "image_sha256": "<image_sha256 from provenance.json, or null>",
  "profiles": ["fast"],
  "hardware": "NVIDIA GeForce RTX 5090",
  "date": "2026-12-22"
}
```

List only the profiles that ran. The release notes carry one line for
every packaged engine.

- **Device qualified:** the packaged executable has the recorded digest.
- **Device qualification pending for this build:** the digest differs or
  there is no record. The line names the last qualified commit and says
  whether the device image is unchanged since then.

A pending engine does not stop a release. The daily release bumps the
workspace version, so its engines are normally pending. An unchanged
device image shows that the kernels are the same, but it does not
qualify the new executable.

To publish a qualified build, run a
[release rehearsal](../../RELEASE.md#specialized-engines) for the
intended version and test the archive from its `release-engines`
artifact on the device. Commit the record, then release that same
version. A change to the engine, its dependencies or the build image in
between makes the line pending again.

## Qualifying a new engine

A build can demonstrate that the package is internally consistent. It
cannot tell you whether a different quantizer, tokenizer, target device
or CUDA driver actually works. Record these inputs with each result.

| Check | Save with the result |
| --- | --- |
| Source | Skippy revision, host revision, recipe, lockfiles and toolchain versions |
| Product | Archive, descriptor, executable and any embedded image digests |
| Model | Full file digest, schema, tokenizer, template, vocabulary and special tokens |
| Hardware | Device name, stable ID, architecture, driver, usable memory, masks and context |
| Reference | Named engine and profile, complete prompt IDs, decoding policy, permitted differences |
| Timing | Workload, warmups, repetitions, per-request clocks, percentiles and cancellations |
| Safety and teardown | Wrong inputs, unsupported controls, disconnected consumer, worker exit and free device |

Before timing, write down a prediction, an acceptance rule and what each
outcome would change. Hash this record. Exercise a short known answer and
the failure paths first. For deterministic optimizations, compare token
IDs, UTF-8 text, finish reasons and usage against recorded controls. Compare
speculative decoding with ordinary decoding on the same weights.
For a new quantization policy, define the quality corpus and thresholds
before measuring it. Keep the original result when a later test uses a
different corpus.

Separate model load, prefill, time to first nonempty text, decode and
request wall time. Interleave control and candidate in the same device
window. Report the slow requests. Do not add improvements measured in
different windows or claim a default speedup based on a single request.
Exercise a real installed package through Mesh, including cancellation,
a completed request immediately afterward and an explicit unload. Check
that no child process or GPU allocation survives.
