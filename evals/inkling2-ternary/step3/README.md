# Inkling 2 Mini ternary export and Metal qualification

The engineering fixture passes stock `Q2_0` export, indexed CPU and Metal parity, and monolithic serving on an M1 Ultra. The staged planner rejects both the fixture and its untouched GSQ-RCO source. A fitted Step 2 candidate is still needed to evaluate task quality.

## Export

`scripts/inkling-ternary-gguf.py` overlays selected banks after the pinned Inkling converter has put them into GGUF order. Provide the converted monolithic base and one pair of NumPy arrays per selected tensor. Use `<bank>.trits.npy` for int8 trits in expert, output, input order and `<bank>.scales.npy` for FP16 scales in expert, output, scale-group order. Gate rows precede up rows. Fitted scales include the effective outer expert multiplier. The exporter removes the corresponding per-bank GGUF outer scale when present and rejects a selected bank with activation scaling.

```bash
export PYTHONPATH="$PWD/.deps/llama.cpp/gguf-py"
python3 scripts/inkling-ternary-gguf.py "$BASE_GGUF" "$FITTED_BANKS" candidate.gguf
python3 scripts/inkling-ternary-gguf.py "$BASE_GGUF" "$FITTED_BANKS" reference.gguf --reference-f16
```

The exporter verifies trits and FP16 scale bits at both g64 and g128 and rejects code 3. It rereads the output and verifies tensor types, shapes, byte lengths, offsets, all untouched payloads, and metadata. A synthetic full-size down bank verified that removing an outer scale preserves the result of applying it exactly once. That check also exercised custom alignment and confirmed that existing outputs are protected.

## Metal evidence

The fixture used nearest scaled ternary from two layer-0 banks in the pinned GSQ-RCO Q2_K_XL GGUF. The gate/up bank uses g128 and the down bank uses g64. Both retain 128 experts. The test ran against `just build backend=metal` at Skippy `752f879d` and llama.cpp `5bacb7c8`. [James Lab export and inference run](https://pilot.jianyang.cloud/jobs/job_yc4fq8e4wbc2dw8)

| Check | Result |
| --- | --- |
| Packed expert dimensions in logical order | Gate/up `[128, 2304, 2304]`, down `[128, 2304, 1152]` |
| Indexed operators | Eight cases with 1, 8, 64, or 128 tokens, eight routes, repeated experts, and masked routes |
| Maximum absolute error against float32 oracle | CPU `4.77e-7`, Metal `3.94e-6`. Masked rows were zero |
| Observed Metal dispatch | `kernel_mul_mv_id_q2_0_f32` and `kernel_mul_mm_id_q2_0_f32` |
| Normal Skippy serving | 49/49 GPU layer slots. Three prompts of 29, 38, and 287 tokens |
| Packed A/A and expanded F16 comparison | Packed A/A exact. All 48 greedy tokens matched expanded F16. Maximum selected-token logprob delta was `0.05611` |
| Metal mapped model buffers | 8,499.73 MiB packed and 10,170.36 MiB expanded. The 1,670.63 MiB difference matches the two banks' byte difference at log precision |

The packed fixture SHA-256 is `0be4ee90ccc81e15cf00e06e3b04a5b6e37b387c1dc4a9df030208291d960191`. The full asset identity, per-bank offsets, probe outputs, and artifact hashes are in [evidence.json](evidence.json).

## Stage and state admission

Both `single-step` at split layer 6 and `state-handoff --state-payload-kind kv-recurrent` stopped during admission. The batched profile requires an exact graph and paired block boundaries. The same commands against the untouched GSQ-RCO source reproduced the rejection. At this pin, the generated Inkling annotations cover `inkling.cpp` and the Inkling 2 Loop builder does not publish the paired boundaries the staged planner requires. Split parity and staged recurrent/KV transfer remain blocked at that graph contract. [Fixture stage diagnostics](https://pilot.jianyang.cloud/jobs/job_fyhtzyqnt81w3ap) · [Untouched-source control](https://pilot.jianyang.cloud/jobs/job_4sc4qnwn9x1235g)

The native llama.cpp Metal sequence serializer transferred 6,982,348 bytes of combined attention and recurrent state into a fresh context. After a five-token suffix, all four checked greedy steps had identical logits. Skippy's public monolithic prefix-cache smoke reported zero cached tokens on the repeat and the diagnostic trace reported the prefix cache disabled. Native transfer and staged admission are separate paths. [Native sequence-state run](https://pilot.jianyang.cloud/jobs/job_psf7esrdk9bp0ah) · [Public prefix trace](https://pilot.jianyang.cloud/jobs/job_z4srx7czvbr6rv6)

[Notion implementation plan](https://app.notion.com/p/42956176e57281ba912bc845886ddb19?pvs=204)
