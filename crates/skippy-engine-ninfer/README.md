# skippy-engine-ninfer

The `ninfer-qwen38-27b-nvfp4-rtx5090` engine runs Qwen 3.8 27B NVFP4
from a verified NInfer v3 file on one RTX 5090. The distribution unit
is a [standalone engine package](../../docs/design/SKIPPY_ENGINE_V1.md).
The Rust crate stays private. It implements a `skippy-inference-api`
backend without depending on `skippy-serving`.

The model file is `qwen3_8_27b_nvfp4.ninfer` in
[neroued/Qwen3.8-27B-nvfp4-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer)
(23.7 GB, Apache-2.0). `fixtures/descriptor.json` pins its commit, size
and SHA-256. No other file loads. Download it by name:

```sh
skippy models download neroued/Qwen3.8-27B-nvfp4-NInfer@2d8d5ac9d0ef7bb94905f6dd5b2a7827be1e64de:qwen3_8_27b_nvfp4.ninfer
```

The [author guide](../../docs/design/SKIPPY_ENGINE_AUTHORING.md#worked-example-on-the-rtx-5090)
traces the format, model digest, device admission and profile choices.

- The `skippy-engine-ninfer` binary (`ninfer-cuda`) is the engine v1 worker.
  `--describe` prints `fixtures/descriptor.json` without a device. `--stdio`
  loads only on Linux x86_64.
- `skippy_engine_ninfer::ninfer::start` loads one model from a `Config` and
  returns its backend and shutdown handle.
- The `ninfer-cuda` feature enables the CUDA worker on Linux. Those builds
  embed a staged PTX image, so set `SKIPPY_NINFER_PTX` to its absolute path
  and `SKIPPY_NINFER_PTX_SHA256` to the producer's digest. The build checks
  both against the producer receipt next to the image. Other builds return
  `StartupError::Unavailable`.
- A load requires an NVIDIA GeForce RTX 5090 with the selected UUID at the
  selected visible ordinal, plus free memory of at least the higher of
  27,013,878,752 bytes and the context-dependent estimate.
- A prompt holds up to 32,767 tokens, and prompt plus output must fit the
  loaded context. Longer requests, and token counts for such prompts, fail
  with `context_length_exceeded` before the job is admitted.
- A failed CUDA drain or a panic on the owner thread is permanent. The
  worker delivers the terminal reply of that job and exits with a failure,
  so the host withdraws the model. Failed and cancelled requests do not
  stop it.

| Profile | Behavior |
| --- | --- |
| `mtp4` | Default. Verify up to four drafted tokens at a time |
| `ordinary` | Decode one token at a time |
| `mtp4-early` | `mtp4`, sending the first token before the draft reads the prompt |
| `mtp4-early-graph` | `mtp4-early`, replaying full verifies from captured CUDA graphs |

A host can set a private qualification directory for a device test. Raw
completion requests then record their exact token IDs and timings there and
ignore the end-of-sequence token. Leave it unset for ordinary serving.

```sh
just ninfer-serving-check
```
