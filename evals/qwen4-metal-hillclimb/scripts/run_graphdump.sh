#!/usr/bin/env bash
# Node order of one Qwen4 forward pass (llama-eval-callback), compressed to op/name/shape
# per node, printed for one recurrent layer and one full-attention layer, plus the
# Metal fusions that fired. Written for bash 3.2.
set +e
set -uo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
OUT="${JIANYANG_ARTIFACT_DIR:-$REPO/target/qwen4-hillclimb}"; mkdir -p "$OUT"
MODELS="${QWEN4_MODEL_DIR:-/Users/Shared/qwen4-hillclimb/models}"
M="$MODELS/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
QWEN4_MODEL_DIR="$MODELS" bash "$HERE/stage_model.sh" || exit 1
cd "$REPO" && just llama-prepare >"$OUT/prepare.log" 2>&1 || exit 1
W=.deps/llama.cpp
cmake -S "$W" -B "$W/build-dump" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF >"$OUT/cmake.log" 2>&1 || exit 1
cmake --build "$W/build-dump" --target llama-eval-callback llama-bench -j 8 >"$OUT/build.log" 2>&1 || { grep error "$OUT/build.log" | head; exit 1; }
"$W/build-dump/bin/llama-eval-callback" -m "$M" -ngl 999 -fa on -p "Hi" -n 1 --no-warmup >"$OUT/evalcb.log" 2>&1
python3 - "$OUT/evalcb.log" <<'PY'
import re,sys
rows=[]
for l in open(sys.argv[1], errors="replace"):
    m=re.match(r'ggml_debug:\s+(\S+)\s+=\s+\((\w+)\)\s+(\w+)\((.*?)\)\s+=\s+\{([^}]*)\}', l)
    if m: rows.append((m.group(1), m.group(3), m.group(5).replace(" ","")))
print("QWEN4_GRAPH nodes=%d" % len(rows))
def layer(il):
    out=[]; on=False
    for name,op,shape in rows:
        mm=re.search(r'-(\d+)$', name)
        if mm and int(mm.group(1))==il: on=True
        if on: out.append("%s:%s[%s]" % (op, name, shape))
        if mm and int(mm.group(1))==il+1: break
    return out
for il in (4,3):
    seq=layer(il)
    for i in range(0, len(seq), 12):
        print("QWEN4_GRAPH L%d %s" % (il, " | ".join(seq[i:i+12])))
PY
GGML_METAL_FUSION_DEBUG=1 "$W/build-dump/bin/llama-bench" -m "$M" -ngl 999 -fa 1 -p 0 -n 8 -r 1 >"$OUT/fusion.log" 2>&1
grep -iE "fusion|fused" "$OUT/fusion.log" | sort | uniq -c | sort -rn | head -n 30 | sed 's/^/QWEN4_FUSION /'
