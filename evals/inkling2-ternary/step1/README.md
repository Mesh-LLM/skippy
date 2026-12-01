# Inkling 2 Mini ternary experiment, Step 1

The four pinned model variants and their exact file digests are recorded in [manifest.json](manifest.json). The original checkpoint and both GSQ-RCO controls are in the shared James Lab Hugging Face cache. Skippy verified the IQ4_NL source identity as it loaded the file. [Original checkpoint cache run](https://pilot.jianyang.cloud/jobs/job_26ew2bbant36ds4) · [GSQ-RCO cache run](https://pilot.jianyang.cloud/jobs/job_2ds20gx08z01wws)

## Native reference

Upstream MLX-VLM at `d998a6207b7dc613b52618646dbea13a4799f7ca` loaded the official safetensors directly. It materialized weights on CPU and ran inference on Metal on the 256 GiB M3 Ultra on `macstudio-4f19n3`. The reference retained the released dense dtypes, 40 NVFP4 expert banks in layers 0–19, and eight MXFP8 banks in layers 20–23. It used three passes through the middle 12 physical layers, 48 total layer visits, BF16 KV, and disabled speculation. [Pinned MLX-VLM loader](https://github.com/Blaizzy/mlx-vlm/blob/d998a6207b7dc613b52618646dbea13a4799f7ca/mlx_vlm/models/inkling2/inkling2.py) · [Reference run and artifacts](https://pilot.jianyang.cloud/jobs/job_n7e8qad5db29ftx)

Two fresh processes produced identical full FP32 first-position logits and identical greedy token sequences on all 20 prompts. Each capture is a 20 × 200,058 matrix. The measured A/A maximum absolute logit delta was 0. Both compressed logit artifacts have SHA-256 `65972c99e5848ac9af2de73d1d7c8c102d2796eac8d2a6035fe2733e1d258ca3`. The original safetensors inventory contains 1,244 tensors.

A community MLX implementation timed out during GPU-side loading. The same implementation later loaded with CPU preparation and reproduced its results across processes, but several decoded responses repeated unrelated material. The selected upstream run generated coherent completions in the spot checks. [Earlier native capture](https://pilot.jianyang.cloud/jobs/job_wen09ekggthpywa)

## Matched GGUF controls

Skippy 0.80.0 was built using `just build backend=metal` at `752f879db105302d001f9c1a974aa63469f6be09`, using llama.cpp `5bacb7c868a2bc98682de15f447fc1ce17c9c49c`. All three controls used that same binary on the 128 GiB M1 Ultra on `macstudio-2l0352`, one generation lane, a 12,288-token context, F16 K/V, disabled prefix caching, and disabled speculation. The build hash and launch evidence are in the job logs. [GGUF controls and artifacts](https://pilot.jianyang.cloud/jobs/job_02g6qmp0f7fz859)

| GGUF | File size | Prompt IDs matched | Capped / stopped | Gate/up bank types | Down bank types |
| --- | ---: | ---: | ---: | --- | --- |
| IQ4_NL | 16.42 GiB | 20/20 | 17 / 3 | 20 IQ4_NL, 4 Q8_0 | 20 IQ4_NL, 4 Q8_0 |
| GSQ-RCO Q2_K_XL | 9.12 GiB | 20/20 | 17 / 3 | 8 IQ2_S, 5 IQ1_S, 5 IQ2_XXS, 3 IQ2_XS, 2 IQ1_M, 1 IQ3_XXS | 13 IQ4_NL, 11 Q2_0 |
| GSQ-RCO IQ3_S | 10.64 GiB | 20/20 | 17 / 3 | 6 IQ2_XXS, 6 IQ3_XXS, 4 IQ3_S, 3 IQ1_S, 3 IQ2_S, 2 IQ2_XS | 21 IQ4_NL, 3 Q2_0 |

All captures used the historical 20-prompt panel, the same official chat template with reasoning effort set to none, greedy decoding, and a 128-token output cap. The upstream reference reached that cap on 17 prompts. The public Skippy API records up to five alternatives at the first generated token. The reference picked the model-message delimiter at that position on all 20 prompts. These captures establish runtime and tokenization controls for future quality evaluation. The reference uses BF16 KV and the GGUF controls use F16 KV.

The official expert dimensions in logical `[expert, output, input]` order are `[128, 2304, 2304]` for gate/up and `[128, 2304, 1152]` for down. GGUF headers list the input dimension first. The James Lab artifacts include the full tensor inventory and server log for each GGUF, the native safetensors header, exact rendered prompts and tokens, greedy outputs, and both native logit matrices.

[Notion implementation plan](https://app.notion.com/p/42956176e57281ba912bc845886ddb19?pvs=204)
