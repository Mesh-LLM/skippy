# Skippy engine protocol v1

This is the compatibility boundary between an engine publisher and a
host. The reference worker is in `crates/skippy-engine`. A host can
implement this contract without linking a GPU library or using a Skippy
source override. The [architecture](SPECIALIZED_ENGINES.md) explains
which component owns each decision.

A v1 engine serves one verified local model file, on one device, with
one active request. Each load starts a fresh process. It can serve more
than one request over its lifetime. V1 handles text generation and chat
token counting. Participating in a split would require an explicit
stage and state handoff contract.

## Compatibility

The package schema describes what to install. The protocol version
describes what happens after execution. Both must be the integer `1`.
The product version records the Skippy workspace version and may change
without a protocol change. Check compatibility before using the worker
and compare the worker's reply with the original selection.

Names are case sensitive. Lengths are UTF-8 bytes. Reject duplicate
keys at every depth, including inside a request body. Compare keys
after decoding JSON escapes. Require the specified JSON types. For
example, `usage` must be an object with named fields, and `"stop"`
is a string. Reject a positional array of counts or `{"stop":null}`.
All objects in the control protocol use a closed set of fields.
Reject unknown and missing required fields. A nullable field is
present even when its value is null. Unsigned integers contain only
decimal digits, without a sign, leading zeroes, fractional part or
exponent. Encode JSON as UTF-8 without a byte order mark. OpenAI
request bodies follow the request types and the supported subset of
the selected adapter.

Allow at most 64 nested arrays or objects, counting the outer object.
In the Rust SDK, parse incoming bytes with `Descriptor::from_json`,
`Request::decode` or `Reply::decode`. These functions check the byte
limit, object shapes and duplicate keys before constructing typed
values. Deserializing an already parsed map cannot detect keys that
were overwritten during parsing.

## Discovery and model matching

`engine --describe` prints a single descriptor on stdout and exits
successfully. It must work without weights, an accelerator, credentials
or a network. The build invokes it on its own executable. Hosts discover
installed engines by reading verified package metadata. They never need
to execute an archive member to learn what it supports.

The descriptor for the first production adapter is shown below.

```json
{
  "schema_version": 1,
  "protocol_version": 1,
  "id": "ninfer-qwen38-27b-nvfp4-rtx5090",
  "format": {
    "id": "ninfer-v3",
    "magic_hex": "4e494e4645520003"
  },
  "models": [
    {
      "model_id": "qwen3.8-27b:text:ninfer-v3-control-v1",
      "weights_id": "sha256:74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82",
      "source": {
        "repo": "neroued/Qwen3.8-27B-nvfp4-NInfer",
        "revision": "2d8d5ac9d0ef7bb94905f6dd5b2a7827be1e64de",
        "file": "qwen3_8_27b_nvfp4.ninfer",
        "size_bytes": 23719715844
      }
    }
  ],
  "hardware": {
    "backend": "cuda",
    "device_name": "NVIDIA GeForce RTX 5090",
    "architecture": "sm_120",
    "min_driver_api": 13050,
    "min_memory_bytes": 27013878752
  },
  "profiles": [
    "mtp4",
    "ordinary",
    "mtp4-early",
    "mtp4-early-graph"
  ],
  "default_profile": "mtp4",
  "max_context": 40960,
  "max_output_tokens": 513,
  "capabilities": [
    "chat",
    "completion",
    "count",
    "stream",
    "raw_tokens",
    "greedy",
    "stop"
  ],
  "priority": 100
}
```

| Field | Constraint |
| --- | --- |
| `schema_version`, `protocol_version` | Both equal 1 |
| `id` | Stable engine ID. Reserve `auto` and `native` for the operator |
| `format.id` | Versioned format ID |
| `format.magic_hex` | A 4 to 64 byte prefix at offset zero, two lowercase hexadecimal digits per byte |
| `models` | 1 to 256 model entries, each with a distinct weights ID |
| `hardware` | Exactly one CPU or accelerator requirement |
| `profiles` | 1 to 32 distinct profile IDs |
| `default_profile` | A member of `profiles` |
| `max_context` | Positive u32 tokens |
| `max_output_tokens` | Positive u32 tokens, at most `max_context` |
| `capabilities` | Distinct strings, including `chat`, `completion`, `count`, `stream` and `greedy`. Optional `raw_tokens`, `sampling` and `stop` |
| `priority` | u16. Higher takes precedence within one hardware tier |

Engine, profile and format IDs consist of 1 to 64 lowercase ASCII
letters and digits with optional single hyphens separating words. A
model entry contains `model_id`, `weights_id` and an optional `source`.
The first is 1 to 256 ASCII letters, digits or characters in `._:/+-`.
The second is `sha256:` and 64 lowercase hexadecimal digits, computed
over the entire model file. Multiple weight revisions may have the same
`model_id`. The operator controls the public name sent by clients.

### Where the model file is published

`source` names one file at one commit of a Hugging Face model
repository, so that a host can offer the model by name and fetch it.
Omit the field for a model whose file is not published. It is never
null. When present, it contains exactly these fields.

| Field | Constraint |
| --- | --- |
| `repo` | `owner/name`. Each part is 1 to 96 ASCII letters, digits or characters in `._-`, without `--` |
| `revision` | The full commit ID, 40 lowercase hexadecimal digits. A branch or tag can move, so neither is valid |
| `file` | Path inside the repository, at most 256 characters. Parts separated by `/` contain ASCII letters, digits or characters in `._+-` |
| `size_bytes` | Exact file length, a positive u64 |

No part of `repo` or `file` is empty, starts with `.` or `-`, ends with
`.` or contains `..`. The values therefore need no escaping in this URL.

```text
https://huggingface.co/<repo>/resolve/<revision>/<file>
```

A source is a location, not evidence. Fetch a model only when the
operator asks for it. Refuse a response whose length differs from
`size_bytes`, then compare the digest of the complete file with
`weights_id` before offering it to a worker. A file from anywhere else
with the same digest is equally valid. The worker never reads `source`.

CPU hardware is exactly `{"backend":"cpu","min_memory_bytes":0}`.
Accelerators require a backend of `cuda`, `rocm`, `metal` or
`vulkan`, a `device_name`, an `architecture` and a positive u64
`min_memory_bytes`. Both strings use 1 to 128 printable ASCII characters
and contain at least one non-space. A positive u32 `min_driver_api` is
required for CUDA and optional on the others. Omit it if inapplicable.

A host compares `device_name` and `architecture` with the detected
device character for character. The load then carries the stable ID of
that device as `uuid`. Use these forms.

| Backend | `architecture` | Stable device ID |
| --- | --- | --- |
| `cuda` | `sm_` and the compute capability digits, such as `sm_120` | `GPU-` and a lowercase hyphenated UUID |
| `rocm` | The bare gfx target, such as `gfx1201` or `gfx90a`, without feature suffixes such as `:xnack-` | The ID reported by the host, unchanged. 1 to 128 printable ASCII characters without spaces, including any prefix such as `uuid:` or `pci:`. Never an enumeration index |
| `metal`, `vulkan` | Not defined yet | As for `rocm` |

A valid descriptor does not mean that a host can select the engine.
MeshLLM currently detects a complete identity for CUDA devices only. Its
device probe reports no stable ID for ROCm devices and no architecture
for Metal or Vulkan devices. Packages for those backends pass validation
but match no device yet. A CPU engine needs no device identity.

Compare a bounded prefix before hashing large files. The header limits
the candidate set. The full digest decides which model revisions match.
The adapter verifies the bytes and schema from the same open file used
for loading. An operator may prefer a compatible accelerator, then order
equal hardware matches by descending priority and ascending engine ID.
An explicit selection must either run as requested or explain the
incompatibility.

## Archive and installation

A package contains executable code. Installation requires a digest
from a trusted distribution channel and a local operator action. Never
run code embedded in model metadata or accept a worker path in a
request. A worker runs with the privileges of the account that started
it. Private pipes separate process lifetimes and dependencies. They
do not confine a malicious executable.

The archive is a single gzip stream containing one USTAR archive.
Write regular files at the root in this order with uid, gid and mtime
zero and empty owner and group names. Use zero padding, no extension
headers, links, directories, trailing data or secondary gzip stream.
Set the gzip method to DEFLATE, flags and modification time to zero.
The compressor may supply its own extra flags and OS byte. No filename,
comment or optional fields are present.

For byte-level interoperability, use the regular-file header produced
by Python's `tarfile.TarInfo(name)` with `USTAR_FORMAT`, the mode below
and the exact byte size. All other fields retain their defaults. This
uses typeflag ASCII `0`, magic `ustar\0`, version `00` and zero-filled
unused fields. Each file ends at a 512-byte boundary after zero padding.
Write two zero blocks, then pad with zeroes to the next multiple of
10,240 bytes. If already aligned, append nothing. Validate raw headers
before any path interpretation or handling of extension records.

| Entry | Permissions | Maximum |
| --- | --- | ---: |
| `engine.json` | 0644 | 64 KiB |
| `provenance.json` | 0644 | 64 KiB |
| `engine` | 0755 | 512 MiB |
| `LICENSE` | 0644 | 1 MiB |

Bound both compressed and decompressed input to 520 MiB. Check the
compressed SHA-256 before extracting. Extract into an exclusive, private
staging directory with fixed destination filenames. Verify all entries
before choosing an active package. Re-verify the installed program before
launch. Do not replace an executable in place while another model owns it.

Match the platform to the host and check the native executable header.
The currently recognized targets are listed below. Supporting another
target requires implementing and testing its build, binary check and
installation path.

| Target | Required `engine` header |
| --- | --- |
| `linux-x86_64` | Little-endian ELF64, version 1, type EXEC or DYN, machine 62 |
| `linux-aarch64` | Little-endian ELF64, version 1, type EXEC or DYN, machine 183 |
| `macos-aarch64` | Thin little-endian Mach-O 64, CPU type `0x0100000c`, file type 2 |

These checks detect mismatched products. They cannot establish that
the publisher is trustworthy or that a dynamic dependency exists.

The provenance object binds the descriptor to the executable. All SHA-256
values in this record are 64 lowercase hex digits, without a prefix.

| Field | Meaning |
| --- | --- |
| `schema_version`, `id` | Schema 1 and the same ID as `engine.json` |
| `release_version` | Workspace release version in canonical SemVer, without a leading `v` |
| `source_kind`, `source` | `commit` and the 40-character Git revision in a release. `tree` and a verified Git tree ID are reserved for local testing |
| `os`, `arch` | Target operating system and architecture in Rust target notation, for example `linux` and `x86_64` |
| `descriptor_sha256` | Digest of the archived descriptor bytes |
| `executable_sha256` | Digest of the archived program |
| `license_sha256` | Digest of the archived `LICENSE`, which holds the source license and any third-party notice |
| `recipe_sha256` | Digest of the registration and packaging inputs |
| `image_sha256` | Embedded device image digest, or null if absent. Always null on CPU |

JSON object order and whitespace have no meaning during validation.
Compute digests over the actual file bytes, including whitespace and
any final LF. Validate the source, target, release version and recipe
against the trusted build record before publishing. Compare the
worker's actual image digest to the installed provenance on load.

### Activate a verified package

Save the operator-approved archive digest separately from the files
being installed. Select a complete, verified object with a single
atomic change to the active ID. A failed installation must leave the
previous selection usable. A second installation of identical bytes
must validate the existing object before activating it again.

A host can read a small set of installed metadata for planning. Before
launch, bind the actual program and metadata back to the approved
archive. For example, keep a private copy of the archive, verify its
digest and compare the installed descriptor and provenance to the
original members. Then verify the installed executable and license
against those digests. Checking an executable against a mutable
manifest alone would allow both files to change together.

Keep active selections and objects under the operator's control.
Deactivating an ID prevents new selections. It does not stop an
existing worker. To roll back, reinstall the previously approved
archive with its original checksum and reload the model.

## Private pipes

Start the verified executable with the single argument `--stdio`, with
dedicated stdin and stdout pipes and a minimal environment. No shell or
listening socket is involved. Bound diagnostics on stderr and never
log prompts or generated text.

Each frame is a UTF-8 JSON object followed by LF. The limit is 4 MiB
before LF. Enforce the limit as bytes arrive. An EOF inside a frame,
invalid JSON, version mismatch, out-of-order event, unexpected ID or
impossible device report ends the session. After submission, never
automatically retry an uncertain request.

### Loading

This example uses the CPU fixture from `crates/skippy-engine-table`.
Replace the absolute path with the location of those exact bytes. Send
each object as one line.

```json
{"type":"load","protocol_version":1,"engine_id":"table-example-cpu","profile":"greedy","model_path":"/models/english.sktbl","model_id":"table-example","weights_id":"sha256:438ea11227c50861c49eab247de5f1c95c98f2ab0f34b0faaf3022fd38f31377","context":4096,"device":null}
```

`context` is a positive u32 bounded by `max_context`. A CPU load must
use `device: null`. An accelerator load requires a device object with
a zero-based u32 `ordinal` in the worker's visible set and a stable
`uuid`. For CUDA this is `GPU-` followed by a lowercase hyphenated
UUID. Do not treat the physical board number as a process-visible
ordinal. A private acceptance test may include an absolute
`qualification_directory` in the load. Omit this field in production.
Never derive it from a client request. An adapter that cannot produce
qualification evidence must refuse such a load.

The successful reply is emitted after admission and startup.

```json
{"type":"ready","protocol_version":1,"engine_id":"table-example-cpu","profile":"greedy","model_id":"table-example","weights_id":"sha256:438ea11227c50861c49eab247de5f1c95c98f2ab0f34b0faaf3022fd38f31377","context":4096,"device":null,"image_sha256":null}
```

Compare the six identity and capacity fields with the load and
`image_sha256` with the installed provenance. An accelerator reply
includes the actual `ordinal`, `uuid`, `device_name`, `architecture`,
`driver_api`, `total_bytes`, `free_bytes` and `required_bytes`
inside `device`. Memory values are u64 bytes measured before upload.
Require the same device ID, ordinal, name and architecture, a sufficient
driver API, and
`min_memory_bytes ≤ required_bytes ≤ free_bytes ≤ total_bytes`.
Only a backend with no driver floor may set `driver_api` to null.

A load failure sends an error with ID zero and exits unsuccessfully.
Do not advertise a model until the complete ready reply passes.

### One request at a time

A request has a strictly increasing positive u64 `id` scoped to the
process, a canonical lowercase `request_id` UUID for correlation and
a `request` object. Use a chat body for `chat` and `count`, a
completion body for `completion`. Check the client's public model name
before substituting the canonical model ID. Do not pass internal session
identifiers, credentials, paths or trusted request metadata.

One worker may serve requests from different memberships. V1 has no
session or cache scope on the wire. Keep weights and immutable model
state resident, and use fresh logical request state on every call.
Do not reuse a previous prompt, generation history or KV prefix across
calls. The same rule holds after errors and cancellation.

```json
{"type":"count","id":1,"request_id":"16021093-c09c-4508-b2f5-554575b2d432","request":{"model":"table-example","messages":[{"role":"user","content":"hello"}]}}
```

V1 accepts one choice and one text prompt per generation, or a
nonempty array of nonnegative token IDs with `raw_tokens`. The `stop`
capability enables caller-supplied stop strings. The worker must check
their limits and exclude the matching suffix from the response, even
when it spans tokens. Other engines reject the control. Do not supply
sampling controls to a greedy engine except for neutral values. V1 does
not support tools, media, user metadata or arbitrary request extensions.

The descriptor's output maximum is a bound. Preserve an omitted
`max_tokens` or `max_completion_tokens` so the adapter can apply its
own default. The NInfer adapter uses 64 by default and permits up to
513 when specified. Private fixed-count qualification requires an
explicit limit and rejects stop strings. Ordinary requests still
observe end-of-sequence tokens.

A count returns a single reply.

```json
{"type":"counted","id":1,"tokens":5}
```

A generation request uses the same envelope.

```json
{"type":"completion","id":2,"request_id":"22ae0b9c-7cf6-4394-a476-22adabab92a1","request":{"model":"table-example","prompt":"hello","temperature":0,"max_tokens":8}}
```

For a successful generation the worker emits `started` once on
admission, zero or more `delta` frames with UTF-8 text, then one
`finished` with `finish_reason` equal to `stop` or `length`. The
terminal usage values are u32 counts. Check that prompt and completion
counts add up to the total without overflow. A host can aggregate these
frames for a non-streaming API or translate them into an SSE stream.

```jsonl
{"type":"started","id":2}
{"type":"delta","id":2,"text":"w"}
{"type":"delta","id":2,"text":"o"}
{"type":"delta","id":2,"text":"r"}
{"type":"delta","id":2,"text":"l"}
{"type":"delta","id":2,"text":"d"}
{"type":"finished","id":2,"finish_reason":"stop","usage":{"prompt_tokens":5,"completion_tokens":5,"total_tokens":10}}
```

### Failure, cancellation and shutdown

An `error` replaces a successful terminal event. Unsupported settings
must fail before `started`. If a backend fails after admission, report
the error to the existing stream. Never invent a finish reason or
token counts.

```json
{"type":"error","id":3,"kind":"unsupported","message":"This profile supports greedy decoding only"}
```

V1 error kinds are `invalid_request`, `unsupported`, `not_found`,
`too_large`, `context_length`, `busy`, `cancelled`, `timeout`,
`unavailable` and `internal`. The message must be safe for the
recipient.

A disconnect or deadline causes `{"type":"cancel","id":2}` for the
active job. Propagate cancellation to the backend and drain a single
terminal reply before reusing the worker. A cancellation that arrives
just after the last job has ended is harmless. Retire an unresponsive
worker. At idle send `{"type":"shutdown"}`. Join the model owner before
replying with `{"type":"stopped"}` and exiting. EOF also retires the
owner. The host must reap the child on normal and abnormal exits.

#### Permanent backend failure

A backend can fail for good while its process is still running, for
example when a device context is lost or the thread that owns it ends. A
host treats an `error` as the end of one job and keeps the model
advertised, so a worker in this state must not wait for more jobs. Send
the terminal reply of the job that hit the failure, accept no other job
and exit unsuccessfully. If no job is active, exit without a reply. V1
has no separate message for this. The end of stdout tells the host to
retire the worker and withdraw the model.

A refused request, a failed generation, a cancellation or a `busy` reply
is not a permanent failure. Keep serving after each of them.

In the Rust SDK, implement `BackendOwner::state` and return
`BackendState::Failed` once no later request can succeed. Record the
failure before ending the stream of the job that caused it. The SDK
checks the state after each terminal reply and about once a second while
idle. It then closes the owner and exits with status 1.

#### Shutdown limit

A worker must exit within 45 seconds of the end of its input or the start
of its retirement, whichever comes first. This includes the 10 seconds an
active job has to stop, the release of the model and process exit. The
limit holds even when the backend is blocked in a driver call. If the
host has crashed, nothing else ends the worker or frees its device memory.
The Rust SDK enforces the limit on a separate thread and ends the process
with status 3, without running exit handlers. A worker that finishes
sooner exits at once.

A host needs a shorter deadline of its own. MeshLLM kills a worker that
is still running 30 seconds after it sent `shutdown`. Keep the input open
for as long as the worker is needed, including while it loads. The limit
also ends a load that is still running 45 seconds after its input closed.

## Compatibility tests

An implementation can test the control plane with the CPU table
fixture on a machine without accelerator drivers. Replace the example
load path with the absolute path to the fixture. Wait for the expected
reply before sending the next job. The first prompt counts five Unicode
scalars. The second produces the five scalars in `world` and ten total
tokens. Repeat the same prompt with a three-token limit to check the
`length` finish. Send a late cancel, then shut down. Expect a single
`stopped` and exit status zero.

Test incompatible versions, mismatched device UUIDs, altered weights
with a matching header, duplicate envelope fields and an incomplete
frame on EOF. A host must also reject a stale response ID, text before
admission, a second admission, an impossible token total and a worker
that exits after sending only a partial response. Exercise every error
path with bounded deadlines. Check that the host reaps the process and
releases its reservation.

Repeat rapid requests without pauses, mixing counts, successful
generations and rejected controls. After a terminal reply the next
request must be able to start immediately. While a job is active,
check that a second caller receives a busy error. Stop reading from
an admitted stream until the queue fills, then request shutdown. The
host must still cancel the job and collect the child. Repeat with the
async runtime stopped before its worker.

Fail the backend permanently during a job and again while idle. Expect
the job's terminal reply first, then an unsuccessful exit without further
input. Block the owner's shutdown and close the input. Expect the process
to end with a failure within the shutdown limit.

A new model revision, profile or compatible hardware package can use
v1 without changing these messages. A new required control field,
different frame semantics or an additional kind of terminal event
requires a negotiated protocol revision. A new package layout needs
its own schema version. A host must refuse an unsupported version
before it executes a package.

## Discover a release

A release publishes one `engines.json` and a SHA-256 sidecar beside the
engine archives. This catalog is independent of the native ABI runtime
catalog. An operator can check a model and available devices against
the descriptors without downloading any executable or sharing a model
with the publisher. The descriptors also carry each published model's
[source](#where-the-model-file-is-published), so a host can list models
that a compatible engine could run before their files are present.

| Field | Value |
| --- | --- |
| `schema_version` | Integer 1 |
| `tag` | Release tag, including the leading `v` |
| `source` | The 40-character lowercase Git commit for this release |
| `engines` | Entries in ascending order of engine ID, operating system and architecture, with no duplicate tuple |

Each entry contains the complete `descriptor` and `provenance` objects,
the exact release asset `url`, its lowercase compressed archive `sha256`
and its positive `size_bytes`. The provenance source must be a commit
and match the catalog. Its version must correspond to the tag. The
descriptor and provenance IDs must agree. An example excluded from
release must never appear in this roster. Limit the catalog to 4 MiB
of UTF-8 JSON and each compressed archive to 520 MiB. Use the same
closed fields and duplicate-key checks as for individual descriptors.

The asset URL is exactly
`https://github.com/Mesh-LLM/skippy/releases/download/<tag>/skippy-engine-<id>-<os>-<arch>.tar.gz`.
Derive the expected path from the validated fields. Queries, fragments,
alternate origins and local paths are invalid. The descriptor inside
the catalog is JSON data. Its indentation can differ from the original
file. Verify `descriptor_sha256` against the exact `engine.json` member
of the downloaded archive.

Treat an available match as information for the operator. Only
installation of a specific archive, with a verified digest from a
trusted channel, can make a program eligible for execution. Loading
a model must not cause an executable download.

A digest detects a changed download when the expected value is
authentic. An attacker able to replace both a package and an unauthenticated
checksum can replace the executable. Use your release trust policy to
verify the catalog and retain the original package and receipt for
rollback.
