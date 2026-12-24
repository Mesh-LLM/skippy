# Skippy engine SDK

This private workspace crate turns one `InferenceBackend` into an engine
worker. The [protocol](../../docs/design/SKIPPY_ENGINE_V1.md) defines
the package, model identity, command line and messages that a host can
rely on across releases. See the
[design](../../docs/design/SPECIALIZED_ENGINES.md) for the division of
responsibilities between the publisher, operator and host.

Start with [the CPU example](../skippy-engine-table/README.md) for a
complete process test with a tiny model. For a resident GPU model, see
[the NInfer adapter](../skippy-engine-ninfer/README.md).

Implement `Adapter::descriptor` to return static compatibility data and
`Adapter::load` to verify the open file, check the device, start the
backend and return `Loaded`. Pass the adapter to `skippy_engine::run`
from `main`.

`Loaded::new` also takes a `BackendOwner`. Its `state` method reports a
permanent backend failure, after which the worker exits so that the host
withdraws the model. Its `close` method joins the owner. Both are
required, so every engine decides how it fails and how it stops. The
process is ended with status 3 if retirement takes longer than 45 seconds.

The SDK owns framing, request validation, streaming, cancellation and
retirement. The adapter owns parsing, tokenization, inference, limits
and measurement of actual usage. Keep stdout exclusively for protocol
messages. Report safe diagnostics on stderr with `log_diagnostic`. Do
not use `eprintln!`: it panics once the host has gone, which can cut
retirement short.

From the workspace root, exercise the SDK and example offline after
fetching the locked dependencies.

```sh
just with-lld cargo test --locked --offline -p skippy-engine -p skippy-engine-table
```
