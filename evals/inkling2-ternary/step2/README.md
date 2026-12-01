# Inkling 2 Mini two-layer ternary screen

The g64 core-only fit matched the native model on every task outcome and had the smallest content-NLL increase among the fitted variants. Adding the MXFP8 tail layer caused the same coding regression for g64 and g128. The two-layer candidates stayed at the screening stage.

## Fit

The run loaded the official Inkling 2 Mini target safetensors at `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` with upstream MLX-VLM at `d998a6207b7dc613b52618646dbea13a4799f7ca` and MLX 0.32.4. The selected banks were gate/up and down in layer 6, an NVFP4 layer visited on all three loop passes, and layer 20, an MXFP8 tail layer. All other weights stayed as released. The NVFP4 per-expert outer weight multiplier was folded into the effective float32 weights before fitting. [Native fit and scoring run](https://pilot.jianyang.cloud/jobs/job_4cgjhfrjb7t706j)

The fitter uses empirical within-group activation second moments for each expert. It evaluates four unrotated, symmetric ternary support patterns derived from RMS thresholds of 0.35, 0.60, 0.85, and 1.10. Each positive scale minimizes the group reconstruction objective for the proposed pattern and is rounded to FP16 before selection. Each covariance uses up to 256 sampled activations per expert and a prior equivalent to 16 pooled observations. Calibration samples carry the physical layer, loop pass, expert, and example index.

The calibration panel contains 36 text, coding, and mock-tool trajectories with written reference continuations, with up to 18 extra calibration examples for sparse experts. The code refits from the actual post-SiTU down input and captures the tail gate/up input after installing the fitted core. Retained files include the sampled activations, coverage and fit metadata, and the 64- and 128-wide `.trits.npy` and `.scales.npy` pairs. The gate/up rows are stored in converter order with all gate rows first. These are inputs to the Step 3 exporter.

All 128 core experts were routed. The gate/up tap saw at least one route per expert and the post-SiTU down tap saw at least two. Both tail runs reached 125 of 128 experts despite the supplemental calibration prompts. Experts 17, 33, and 59 had zero routes, so their fits used the pooled covariance. Across the four selected banks, g64 had a lower weighted block reconstruction error than g128. All eight bank payloads round-tripped through the stock packer with exact trits and FP16 scale bits. [Q2_0 payload verification](https://pilot.jianyang.cloud/jobs/job_whwwqyz3t708csj)

## Held-out screen

The 36 held-out examples were disjoint from calibration. They cover short factual and arithmetic answers, predicting Python literal outputs, and mock tool selection with JSON arguments. Each scored continuation starts after the fixed assistant text marker. Teacher-forced content NLL excludes that marker and is averaged over answer tokens. Greedy decoding is capped at 48 tokens. Text scoring uses exact matching after trimming and case-folding, coding scores AST-parsed literals, and tool scoring requires the expected JSON object. The native A/A teacher-forced comparison was exact across all 391 content tokens. The reconstructed float arm preserves the original effective weights in the same float operator path used for the fitted variants.

| Variant | Content NLL | Δ vs native | Text | Coding | Mock tool |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSQ Q2_K_XL | 0.0268 | -0.0184 | 11/12 | 9/12 | 12/12 |
| GSQ IQ3_S | 0.0201 | -0.0250 | 12/12 | 11/12 | 12/12 |
| native | 0.0452 | +0.0000 | 12/12 | 9/12 | 12/12 |
| exact-float | 0.0446 | -0.0005 | 12/12 | 9/12 | 12/12 |
| g64-core | 0.0464 | +0.0012 | 12/12 | 9/12 | 12/12 |
| g64-both | 0.0484 | +0.0032 | 12/12 | 8/12 | 12/12 |
| g128-core | 0.0524 | +0.0072 | 12/12 | 9/12 | 12/12 |
| g128-both | 0.0529 | +0.0077 | 12/12 | 8/12 | 12/12 |

The native and ternary arms ran on the M1 Ultra with MLX and BF16 KV. Both GSQ-RCO controls used the same M1 Ultra with Skippy's pinned llama.cpp Metal build and F16 KV. Matched prompt and answer token IDs make NLL useful for screening across these runtimes, with the backend difference included in the control comparison. [GSQ-RCO holdout run](https://pilot.jianyang.cloud/jobs/job_vy02z22pjpn7vt1)

Each primary category contains 12 cases. Even zero paired regressions gives a conservative one-sided 95% upper bound of 22.1 percentage points on the regression rate. The plan's two-point non-inferiority margin requires a larger held-out evaluation before promotion.

The selected source banks occupy 1,624,376,328 bytes including their native scales. Stock `Q2_0` would store both layers' fitted banks in 573,308,928 bytes. Both group widths use the same 18-byte blocks for 64 weights, with the g128 scale duplicated across its two blocks. Replacing just these banks reduces the native target tensor payload by about 0.98 GiB, yielding an estimated 17.21 GiB before GGUF conversion effects. The pinned whole-model GSQ-RCO controls are 9.12 GiB and 10.64 GiB, so the two-layer size estimate describes a different operating point.

[Notion implementation plan](https://app.notion.com/p/42956176e57281ba912bc845886ddb19?pvs=204) · [Evidence manifest](evidence.json)
