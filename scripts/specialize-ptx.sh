#!/usr/bin/env bash
# Produce the NVPTX kernel image and its digest/source-recipe receipt. Consumers
# do not run this script automatically.
set -euo pipefail
export LC_ALL=C
kernel=crates/skippy-specialize/kernels/nvptx
stage=target/specialize
toolchain=nightly-2026-09-25
target=nvptx64-nvidia-cuda
hash=(sha256sum)
command -v sha256sum >/dev/null || hash=(shasum -a 256)

# The library supplies the base image and the panic handler every entry shares.
# Each unit below is compiled on its own, so its inlining and register use do not
# depend on the other kernels, and contributes only the entries named after it.
units=(
  "attention_balanced_image attention_prompt_panel_balanced"
  "attention_merge_scan_image attention_split_reduce_scan"
  "attention_panel_image attention_kv_append_panel attention_prompt_panel"
  "attention_prompt_small_image attention_qk_prepare_prompt attention_gate_prompt"
  "attention_split_verify_image attention_split_verify_write_transpose"
  "attention_split_reuse_image attention_split_reuse"
  "causal_conv4_temporal_image causal_conv4_temporal8"
  "decode_grouped_image fp8_a16_decode_gate_up fp8_a16_decode_attention"
  "decode_norm_image width5120_step_norm"
  "fp8_a8_producer_image fp8_a8_tma_producer fp8_a8_tma_wave fp8_a8_tma_qkv"
  "fp8_a8_producer_packed_image fp8_a8_tma_packed_add_k6144"
  "fp8_a8_swiglu_producer_image fp8_a8_swiglu_producer"
  "fp8_corrected_image fp8_quantize_bf16_rows_corrected"
  "gdn_ab_tensor_image gdn_ab_tensor"
  "gdn_chunk16_image gdn_chunk16_prepare gdn_chunk16_recurrence"
  "gdn_conv_warp4_image warp4_fp8_a16_gdn_conv_decode_ninfer_silu_loads_first"
  "gdn_gated_rms_norm_prompt_image gdn_gated_rms_norm_prompt"
  "gdn_step_image gdn_transition_one gdn_transition_five"
  "native_mtp_q8_kv_image native_mtp_q8_kv_mma"
  "native_mtp_shortlist_image native_mtp_shortlist_a16"
  "norm_pairs_image layer_norm_prompt_pairs residual_norm_prompt_pairs"
  "nvfp4_down_packed_image nvfp4_a4_down_packed"
  "nvfp4_gate_up_lut_image nvfp4_a4_swiglu_prefill_tma_lut"
  "nvfp4_swiglu_table_image nvfp4_a4_swiglu_product_table"
  "silu_table_fill_image silu_table_fill"
  "verify_grouped_image fp8_warp4_rows5_gdn_z_lead fp8_interleaved_rows5_attention"
  "verify_projections_image fp8_a16_rows5 fp8_a16_add_rows5_k6144 fp8_a16_add_rows5_k17408 \
    nvfp4_swiglu_a16_rows5_k5120 nvfp4_a16_linear_add_rows5_k17408 \
    verify_fp8_a16_add_rows5_k6144_fixed verify_fp8_a16_add_rows5_k17408_fixed \
    verify_warp_scale_codes_rows5 verify_nvfp4_a16_linear_add_rows5_k17408_fixed \
    verify_swiglu_fp8_rows5_lut"
  "verify_selection_image verify_greedy_tiles verify_greedy_finish"
)

recipe_digest() {
  { printf '%s\n' scripts/specialize-ptx.sh; find "$kernel" -maxdepth 1 \
      \( -name Cargo.lock -o -name Cargo.toml -o -name '*.rs' \) -print; } |
    sort | xargs "${hash[@]}" | "${hash[@]}" | cut -d ' ' -f 1
}

recipe=$(recipe_digest)
examples=()
for unit in "${units[@]}"; do examples+=(--example "${unit%% *}"); done
unset CARGO_ENCODED_RUSTFLAGS
RUSTC="$(rustup which --toolchain "$toolchain" rustc)" RUSTC_WRAPPER='' RUSTC_WORKSPACE_WRAPPER='' \
  RUSTFLAGS='-Ctarget-cpu=sm_120a' rustup run "$toolchain" cargo build --offline --locked \
  --lib "${examples[@]}" --manifest-path "$kernel/Cargo.toml" --target "$target" \
  -Zbuild-std=core --release --target-dir "$stage/nvptx"
[[ $(recipe_digest) == "$recipe" ]] || { echo "PTX build inputs changed during production" >&2; exit 1; }

built="$stage/nvptx/$target/release"
base="$built/skippy_specialize_nvptx.ptx"
headers() { awk '/^\.(version|target|address_size) / { print }' "$1"; }
tmp=$(mktemp "$stage/kernels.ptx.XXXXXX")
trap 'rm -f "$tmp"' EXIT

# The BF16-input, FP32-accumulating FMA and the E4M3 to BF16 conversion need
# PTX ISA 9.2 (CUDA 13.2); the compiler labels its output with an older version.
awk '/^\.version / { if ($2 != "8.7" || count++) exit 1; $2 = "9.2" }
     { print }
     END { if (count != 1) exit 1 }' "$base" > "$tmp" ||
  { echo "unexpected PTX version in $base" >&2; exit 1; }

# Copy one entry. It must not call or reference module-level data: only the
# base image's shared-memory declarations are in scope.
append_entry() {
  local symbol=$1 image=$2
  awk -v symbol="$symbol" '
  # Without a minimum CTA count ptxas ignores setmaxnreg (C7508).
  BEGIN { grouped = symbol == "nvfp4_a4_swiglu_product_table" }
  index($0, ".visible .entry " symbol "(") == 1 { if (found++) exit 1; active=1 }
  active {
    code=$0
    sub(/\/\/.*/, "", code)
    if (code ~ /(^|[[:space:]])(call([.]uni)?|[.]global|[.]const)([[:space:]]|$)/) exit 1
    print
    if (grouped && !body && code ~ /^[)][[:space:]]*$/) {
      if (bounded++) exit 1
      print ".maxntid 384, 1, 1"
      print ".minnctapersm 1"
      print ""
    }
    depth += gsub(/[{]/, "&", code) - gsub(/[}]/, "&", code)
    if (depth > 0) body=1
    if (body && depth == 0) active=0
  }
  END { if (found != 1 || !body || active || (grouped && bounded != 1)) exit 1 }
  ' "$image" >> "$tmp" || { echo "invalid isolated entry $symbol" >&2; return 1; }
}
for unit in "${units[@]}"; do
  read -r -a names <<< "${unit//$'\n'/ }"
  image="$built/examples/${names[0]}.ptx"
  [[ $(headers "$base") == "$(headers "$image")" ]] ||
    { echo "incompatible ${names[0]} PTX header" >&2; exit 1; }
  for symbol in "${names[@]:1}"; do append_entry "$symbol" "$image"; done
done

output="$stage/kernels.ptx"
mv "$tmp" "$output"
digest=$("${hash[@]}" "$output" | cut -d ' ' -f 1)
printf '%s %s\n' "$digest" "$recipe" > "$output.receipt"
printf 'PTX path=%s sha256=%s recipe_sha256=%s\n' "$PWD/$output" "$digest" "$recipe"
