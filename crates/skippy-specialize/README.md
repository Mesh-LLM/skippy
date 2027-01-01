# skippy-specialize

CUDA kernels, the Qwen 3.8 27B model package and device admission behind the
[`skippy-engine-ninfer`](../skippy-engine-ninfer/README.md) worker. The crate is
private to this workspace. Its host build and tests need no CUDA, GPU or model.

| Path | Contents |
| --- | --- |
| `kernels/nvptx/` | Device kernels, a separate `no_std` Cargo workspace built with a pinned nightly |
| `src/kernels/` | Entry table, launch geometry and resident execution. The `cuda` feature adds the driver on Linux |
| `src/artifact/` | NInfer v3 container framing and object layout |
| `src/packages/qwen3_8_27b/` | Tensor names, pinned identity and verified views of the model file |
| `src/admission.rs` | Whether an opened device meets an engine's requirements |
| `src/reference/` | CPU arithmetic used only by the tests |

```sh
just specialize-check   # format, check, Clippy and host tests
just specialize-ptx     # target/specialize/kernels.ptx and its receipt
```

## Device image

`specialize-ptx` needs `nightly-2026-09-25` with `rust-src`,
`llvm-bitcode-linker` and `llvm-tools`. `just engine-toolchains` installs them.
The script compiles `lib.rs` for `sm_120a` and appends the entries of the
separately compiled units it lists. A unit has its own compilation so that its
inlining and register use do not depend on the other kernels. To add an entry
from a new unit, declare the unit as an `[[example]]` in
`kernels/nvptx/Cargo.toml`, list it in the script and add the entry to
`src/kernels/entry.rs`.

The receipt binds the image digest to a digest of the kernel sources and the
script. The worker's build script checks both. Update `image_sha256` in
[`ci/engines.json`](../../ci/engines.json) whenever the image changes. A changed
image needs a new [device qualification](../../docs/design/SKIPPY_ENGINE_AUTHORING.md#qualifying-a-new-engine).

## Model file

`packages::qwen3_8_27b::native_source::NativeModelSource::open_for_identity(path, &identity)`
opens the pinned NInfer v3 file. It checks the file digest, target layout, draft
bindings, packed planes and the signed proposal token map before it returns the
source, and keeps the verified file open. Keep the file unchanged while it is
loaded. A failed copy may leave partial bytes in the destination; discard them.
`artifact::ninfer::NinferArtifact` validates framing and layout only and does not
authenticate the payload.

## License

Several kernels derive from [NInfer](https://github.com/Neroued/ninfer), licensed
under Apache-2.0. Each such file names the source revision, the original path and
what was modified. The engine package's `LICENSE` carries the credit from
`crates/skippy-engine-ninfer/NOTICE`.
