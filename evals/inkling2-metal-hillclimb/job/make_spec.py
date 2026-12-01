#!/usr/bin/env python3
"""Assemble the jianyang job spec for the Inkling 2 Mini IQ4_NL Metal baseline.

The spec is self-contained: it pins the node, the commit, the build, stages the weights
visibly (every attempt and its error text goes to the job log), and carries the two
supplementary scripts (extra_bench.py, run_extra.sh) inside `command` as an xz-compressed
base64 tarball, because a job spec's command is capped at 16 KiB and nothing may be
committed for this run.

  python3 make_spec.py [--node macstudio-4f19n3] [--rev SHA] [--out spec.json]
"""
import argparse
import base64
import hashlib
import io
import json
import lzma
import os
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REV = "796aacb441398622619786d01f1f22807d64a518"  # branch head; build inputs == 9c1528f3 (only .gi/ + evals/ differ)
BUILD_EQUIV = "9c1528f3"

WRAPPER = r'''# The agent prepends `set -euo pipefail` to run.sh; phases record failures instead of aborting.
set +e
set -uo pipefail
cd "${JIANYANG_REPO_DIR:-skippy}" || exit 90
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH" PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1
S=evals/inkling2-metal-hillclimb/scripts
OUT="${JIANYANG_ARTIFACT_DIR:-$PWD/target/inkling2-hillclimb}"
mkdir -p "$OUT/extra" "$OUT/quality"
echo "=== build artefacts ==="; git rev-parse HEAD; ls -la target/debug/skippy 2>&1; ls target/debug/native-runtimes 2>&1 | head -n 8
python3 -c "import base64,io,lzma,sys,tarfile; tarfile.open(fileobj=io.BytesIO(lzma.decompress(base64.b64decode(sys.stdin.read())))).extractall(sys.argv[1])" "$S" <<'XEOF'
__BLOB__
XEOF
echo "INKLING2_NOTE scripts: $(shasum -a 256 "$S/extra_bench.py" "$S/run_extra.sh" | awk '{print substr($1,1,12), $2}' | tr '\n' ' ')"
# ---- stage the weights before the committed script's own (quiet) download; every attempt is visible here
RID=ggml-org/Inkling-2-Mini-GGUF; F=Inkling-2-Mini-IQ4_NL.gguf
REV=0bdc580634ceac4c4d921f452777bf44228de9af; SHA=cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4; BYTES=17627940768
W="$HOME/Library/Application Support/jianyang/work"
echo "=== earlier download attempts on this node ==="
for f in "$W"/run_*/artifacts/hf_download_IQ4_NL.log; do [[ -f "$f" ]] && { echo "== $f"; tail -n 12 "$f" | cut -c1-300; }; done
HUB="${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}}"
if ( mkdir -p "$HUB" 2>/dev/null && touch "$HUB/.inkling2_write_test" 2>/dev/null ); then rm -f "$HUB/.inkling2_write_test"
else echo "INKLING2_NOTE hub cache $HUB is not writable; using \$HOME/.cache/huggingface"; export HF_HOME="$HOME/.cache/huggingface"; unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE; HUB="$HF_HOME/hub"; fi
M="$HUB/models--ggml-org--Inkling-2-Mini-GGUF"; SNAP="$M/snapshots/$REV/$F"
echo "INKLING2_NOTE node=$(hostname) hf_home=${HF_HOME:-} hub=$HUB endpoint=${HF_ENDPOINT:-} token_set=$([[ -n "${HF_TOKEN:-}" ]] && echo yes || echo no)"
ls -la "$M/blobs" 2>&1 | tail -n 5 | cut -c1-200; df -h "$HUB" 2>&1 | tail -n 1
echo "=== connectivity: redirect chain for the file ==="
curl -sS -I -L -m 40 "https://huggingface.co/$RID/resolve/$REV/$F" 2>&1 | grep -i -E "^HTTP|^content-length|^x-linked-|^etag|^location" | cut -c1-200
try() { local label="$1"; shift; local t0 rc; t0=$(date +%s); echo "=== $label ==="; "$@" >"$OUT/extra/stage.out" 2>"$OUT/extra/stage.err"; rc=$?
  echo "$label rc=$rc after $(( $(date +%s) - t0 )) s; stderr tail:"; tail -n 6 "$OUT/extra/stage.err" | cut -c1-300; echo "stdout tail:"; tail -n 2 "$OUT/extra/stage.out" | cut -c1-300; return $rc; }
if [[ -s "$SNAP" && "$(stat -L -f %z "$SNAP")" == "$BYTES" ]]; then echo "already staged: $SNAP"
else
  try "hf download (default transport)" hf download "$RID" "$F" --revision "$REV" || \
  try "hf download (xet disabled)" env HF_HUB_DISABLE_XET=1 hf download "$RID" "$F" --revision "$REV" || {
    echo "=== curl fallback into the hub layout ==="
    mkdir -p "$M/blobs" "$M/snapshots/$REV" "$M/refs"; echo "$REV" > "$M/refs/main"; rc=1
    for k in $(seq 1 60); do
      curl -f -L -C - -sS -o "$M/blobs/$SHA.part" "https://huggingface.co/$RID/resolve/$REV/$F" 2>>"$OUT/extra/curl.err" && { rc=0; break; }
      rc=$?; echo "curl attempt $k rc=$rc size=$(stat -f %z "$M/blobs/$SHA.part" 2>/dev/null) $(tail -n 1 "$OUT/extra/curl.err" | cut -c1-160)"; sleep 3
    done
    if [[ "$rc" == 0 && "$(stat -f %z "$M/blobs/$SHA.part")" == "$BYTES" ]]; then mv "$M/blobs/$SHA.part" "$M/blobs/$SHA"; ln -sf "../../blobs/$SHA" "$SNAP"; echo "installed $SNAP -> blobs/$SHA"; else echo "curl fallback failed rc=$rc"; fi
  }
fi
if [[ -f "$SNAP" ]]; then
  got="$(shasum -a 256 "$SNAP" | awk '{print $1}')"
  echo "INKLING2_NOTE model path=$SNAP bytes=$(stat -L -f %z "$SNAP") sha256=$got expected=$SHA match=$([[ "$got" == "$SHA" ]] && echo yes || echo NO)"
  [[ "$got" == "$SHA" ]] && printf '%s\n' "$(cd "$(dirname "$SNAP")" && pwd)/$F" > "$OUT/model_IQ4_NL.path"
else echo "INKLING2_NOTE model staging FAILED"; fi
# ---- thermal pressure, free pages and GPU activity every 15 s; stopped by PID at the end
CLS=IOAccelerator
ioreg -r -c IOAccelerator -d 1 -w 0 2>/dev/null | grep -q PerformanceStatistics || CLS=AGXAccelerator
( while :; do
    printf 'T %s %s | %s | %s\n' "$(date +%s)" "$(vm_stat 2>/dev/null | awk '/Pages free/{gsub("\\.","",$3); print "free_pages=" $3}')" "$(pmset -g therm 2>/dev/null | grep -v '^Note' | tr -s ' \t' ' ' | tr '\n' ';')" "$(ioreg -r -c "$CLS" -d 1 -w 0 2>/dev/null | grep -o '"PerformanceStatistics" = {[^}]*}' | head -n 1 | grep -o -E '"(Device Utilization %|Renderer Utilization %|Tiler Utilization %|In use system memory)" ?= ?[0-9]+' | tr -s ' ' | tr '\n' ';')"
    sleep 15
  done ) > "$OUT/thermal_timeline.log" 2>&1 &
SAMPLER=$!
trap 'kill "$SAMPLER" 2>/dev/null' EXIT
sleep 3
bash "$S/run_baseline.sh"; RC=$?
echo "INKLING2_RESULT wrapper_baseline_rc $RC"
bash "$S/run_extra.sh"; RC2=$?
echo "INKLING2_RESULT wrapper_extra_rc $RC2"
kill "$SAMPLER" 2>/dev/null; wait "$SAMPLER" 2>/dev/null
echo "=== thermal timeline: first 3 samples, then every 10th ==="
awk 'NR<=3 || NR%10==0' "$OUT/thermal_timeline.log" 2>/dev/null | cut -c1-300
echo "=== samples with a CPU speed/scheduler limit or a thermal warning (empty = none) ==="
grep -E 'Speed_Limit|Scheduler_Limit|thermal' "$OUT/thermal_timeline.log" 2>/dev/null | head -n 20 | cut -c1-300
echo "=== peak GPU utilisation and in-use GPU memory seen by the sampler ==="
grep -o -E '"Device Utilization %" ?= ?[0-9]+' "$OUT/thermal_timeline.log" 2>/dev/null | grep -o -E '[0-9]+$' | sort -n | tail -n 1
grep -o -E '"In use system memory" ?= ?[0-9]+' "$OUT/thermal_timeline.log" 2>/dev/null | grep -o -E '[0-9]+$' | sort -n | tail -n 1 | awk '{printf "peak in-use GPU system memory: %.2f GiB\n", $1/1073741824}'
pmset -g therm 2>/dev/null | tr '\n' ' '; echo
echo "=== end ==="
exit $(( RC ? RC : RC2 ))
'''


def build_blob():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:  # raw tar; compressed below
        for name in ("extra_bench.py", "run_extra.sh"):
            data = open(os.path.join(HERE, name), "rb").read()
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(data), 0o755, 0
            tar.addfile(info, io.BytesIO(data))
    return base64.b64encode(lzma.compress(buf.getvalue(), preset=9)).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", default="macstudio-4f19n3")
    ap.add_argument("--rev", default=DEFAULT_REV)
    ap.add_argument("--out", default=os.path.join(HERE, "spec-iq4nl.json"))
    ap.add_argument("--max-duration-s", type=int, default=10800)
    ap.add_argument("--reps", type=int, default=4)
    args = ap.parse_args()

    blob = build_blob()
    command = WRAPPER.replace("__BLOB__", "\n".join(blob[i:i + 96] for i in range(0, len(blob), 96)))

    build = ('cd "${repo_dir:-skippy}" && bash evals/inkling2-metal-hillclimb/scripts/bootstrap_tools.sh '
             '&& just build backend="metal"')
    spec = {
        "name": "skippy-inkling2-metal-baseline-iq4nl-" + args.rev[:12],
        "priority": 50,
        "retries": 0,
        "target": {"executor": "lab", "nodes": [args.node], "num_nodes": 1, "spot": False},
        "runtime": {
            "model_package": {"egress": "lab_only", "ref": "none"},
            "workspace": {
                "repos": [{"url": "https://github.com/Mesh-LLM/skippy.git", "rev": args.rev, "submodules": False, "path": "skippy"}],
                "build": build,
                "retain": "never",
            },
            "flags": {"ref": "branch:inkling2-metal-hillclimb", "repo": "skippy", "build_inputs_equal": BUILD_EQUIV,
                      "experiment": "inkling2-metal-baseline", "quant": "IQ4_NL"},
            "env": {"JIANYANG_COMMIT": args.rev, "JIANYANG_REPO_DIR": "skippy",
                    "INKLING2_QUANTS": "IQ4_NL", "INKLING2_REPS": str(args.reps), "INKLING2_CTX": "12288"},
            "command": command,
            "volumes": [],
        },
        "harness": {"name": "custom", "version": "adhoc", "trace": {"kind": "synthetic", "ref": "none"}, "seed": 0,
                    "warmup_requests": 0, "concurrency": [1], "percentiles": [50, 90, 95, 99], "request_count": 1, "args": {}},
        "budget": {"max_usd": 0, "max_duration_s": args.max_duration_s, "grace_s": 300},
        "labels": {"commit": args.rev[:12], "repo": "skippy", "experiment": "inkling2-metal-baseline", "quant": "IQ4_NL"},
    }
    for key, text in (("command", command), ("build", build)):
        print("%s: %d chars (limit 16384)" % (key, len(text.encode())))
        assert len(text.encode()) <= 16384, key + " too long"
    with open(args.out, "w") as f:
        json.dump({"spec": spec}, f, indent=1)
        f.write("\n")
    print("wrote", args.out)
    print("command sha256", hashlib.sha256(command.encode()).hexdigest()[:16], "blob b64 chars", len(blob))


if __name__ == "__main__":
    main()
