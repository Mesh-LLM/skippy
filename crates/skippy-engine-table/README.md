# skippy-engine-table

A complete, CPU-only Skippy engine worker built on the `skippy-engine` v1
SDK. Its model is a tiny lookup table, so the example shows the whole worker
contract without any inference code in the way. It is a teaching example and
is not published as an inference engine.

## The model format

`sktbl1` files start with the magic `SKTBL1` and LF. Each row after it is
`prompt<TAB>response<LF>` in UTF-8. Prompts are unique. Neither side may be
empty, and neither may hold another tab or a carriage return. Every row ends
with LF, and the whole file is at most 64 KiB. Completely empty lines are
skipped. Spaces count as data. A row with no separator or with only a
separator is malformed. The engine serves exactly one model, the file
`fixtures/english.sktbl`.

```text
SKTBL1
hello	world
bye	goodbye
test	small example
```

Each Unicode scalar value counts as one token. A prompt must match a row
exactly, and its response streams one token per delta. A prompt that is not
in the table is refused with an `invalid_request` error.

## What the engine serves

The descriptor declares the five capabilities every v1 engine needs. These
are `chat`, `completion`, `count`, `stream` and `greedy`, with the one
profile `greedy`, a context of at most 4096 tokens and at most 512 output
tokens.

- Chat and count take exactly one `user` message with plain string content.
- Completion takes one text prompt.
- Output stops at `max_tokens` or at the end of the context. The finish reason
  is then `length`, otherwise `stop`. A prompt that leaves no room for output
  fails with `context_length`, also when it is only counted.
- A cancelled job ends with a `cancelled` error.
- Sampling, seeds, stop sequences, tools, logprobs, token or batched prompts,
  several choices and unknown fields are refused before generation starts.

## Building and running

Build and test from the repository root after prefetching dependencies.

```sh
just with-lld cargo build --offline --locked -p skippy-engine-table
just with-lld cargo test --offline --locked -p skippy-engine -p skippy-engine-table
```

The build places the binary at `target/debug/skippy-engine-table`.

```sh
target/debug/skippy-engine-table --describe   # prints fixtures/descriptor.json
target/debug/skippy-engine-table --stdio      # serves the private worker protocol
```

A `load` names the absolute path of the table and its full SHA-256 digest. The
worker checks for a regular file before opening the path and again on
the open handle. It checks for growth past 64 KiB, digests every byte
and parses the same bytes. The `ready` reply reports that digest.
The example refuses requests for private qualification evidence.

## Where things live

| File | Role |
| --- | --- |
| `src/main.rs` | Builds the adapter and calls `skippy_engine::run` |
| `src/lib.rs` | `TableAdapter` with the descriptor and `load`, and the `TableOwner` that reports the backend state and closes it |
| `src/table.rs` | File reading, digest and the `sktbl1` parser |
| `src/request.rs` | Turns a chat or completion body into one prompt and refuses what the engine cannot do |
| `src/backend.rs` | `TableBackend`, the `InferenceBackend` that streams responses |
| `tests/process.rs` | Runs the built binary over stdio |

## Adapting it

1. Choose a new engine ID, a format ID and magic, and write the descriptor in
   `fixtures/descriptor.json`. List every model by its full file digest.
2. Replace `table.rs` with the loader for your format. Keep the read bounded,
   digest the bytes you parse, and refuse anything you do not understand.
3. Replace the lookup in `TableBackend::plan` with real generation. Check the
   cancellation token between tokens. Stop at the output limit or the
   context, and report `length` when you do.
4. Advertise only what works. The SDK refuses sampling, stop sequences and
   token prompts unless the descriptor declares them, and the backend checks
   requests again itself.
5. Replace `TableOwner` if your backend owns a thread or a device. Return
   `BackendState::Failed` from `state` once no later request can succeed,
   and join the owner in `close`. The table has neither, so it always
   reports `BackendState::Serving`.
6. Never return success for a request the backend did not serve. Errors
   carry fixed messages and never repeat prompt text.

## Tests

The unit tests cover the parser, request checks, limits and cancellation.
`tests/process.rs` launches the binary through `CARGO_BIN_EXE_skippy-engine-table`
and loads the fixture from `CARGO_MANIFEST_DIR`. The tests do not depend on
the current directory or the network.
