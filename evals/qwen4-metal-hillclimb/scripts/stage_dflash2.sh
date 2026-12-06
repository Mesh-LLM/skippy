#!/usr/bin/env bash
# Convert RadixArk's Qwen4-35B-A3B DFlash2 draft (SGLang safetensors) to GGUF for llama.cpp /
# Skippy, idempotently, into $QWEN4_MODEL_DIR. Uses upstream llama.cpp b12969's converter with
# convert_qwen4_dflash.py (Qwen4 target vocab via tokenizer-compat, mask token kept).
# Needs only the target's config and tokenizer, not its weights. Written for bash 3.2.
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS="${QWEN4_MODEL_DIR:-/Users/Shared/qwen4-hillclimb/models}"
W=/Users/Shared/qwen4-hillclimb/dflash2-convert
OUTF="$MODELS/Qwen4-35B-A3B-DFlash2-RadixArk-BF16.gguf"
[[ -f "$OUTF.ok" ]] && { echo "draft ready: $OUTF"; exit 0; }
mkdir -p "$W/radixark" "$W/qwen4-target/tokenizer-compat" "$MODELS"; cd "$W" || exit 1
get() { [[ -f "$2" ]] || { curl -fsSL --retry 5 "$1" -o "$2.partial" && mv "$2.partial" "$2"; } || return 1; [[ -z "${3:-}" ]] || echo "$3  $2" | shasum -a 256 -c - >/dev/null || return 1; }
get https://github.com/ggml-org/llama.cpp/archive/refs/tags/b12969.tar.gz llama-src.tgz 5a86c144dc62012b29a43b0a597bf003779a7dfb50931fbcd70f00c726d017d5 || exit 1
[[ -d llama.cpp-b12969 ]] || tar -xzf llama-src.tgz || exit 1
RA=https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
for f in config.json model.safetensors; do get "$RA/$f" "radixark/$f" || exit 1; done
QT=https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c06f0c19d9411aba77f8d5948f69ae825c7161cb
for f in config.json generation_config.json tokenizer_config.json tiktoken.model tokenization_qwen4.py encoding_qwen4.py preprocessor_config.json processor_config.json tokenizer-compat/tokenizer.json tokenizer-compat/tokenizer_config.json tokenizer-compat/vocab.json tokenizer-compat/merges.txt tokenizer-compat/chat_template.jinja; do
  get "$QT/$f" "qwen4-target/$f" || exit 1
done
if [[ ! -x venv/bin/python ]]; then (command -v uv >/dev/null && uv venv -q -p 3.12 venv) || python3 -m venv venv || exit 1; fi
venv/bin/python -c "import torch, gguf" 2>/dev/null || {
  (venv/bin/python -m pip --version >/dev/null 2>&1 && venv/bin/python -m pip install -q -r llama.cpp-b12969/requirements/requirements-convert_hf_to_gguf.txt) || \
  uv pip install -q -p venv/bin/python -r llama.cpp-b12969/requirements/requirements-convert_hf_to_gguf.txt || exit 1; }
LLAMA_CONVERT_SRC="$W/llama.cpp-b12969" venv/bin/python "$HERE/convert_qwen4_dflash.py" radixark --target-model-dir qwen4-target --outtype bf16 --outfile "$OUTF.partial" 2>&1 | grep -vE "^INFO:hf-to-gguf:blk\." | tail -n 5
[[ -s "$OUTF.partial" ]] && mv "$OUTF.partial" "$OUTF" && touch "$OUTF.ok" && echo "draft ready: $OUTF"
