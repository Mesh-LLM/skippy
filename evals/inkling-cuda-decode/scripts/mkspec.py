#!/usr/bin/env python3
"""Make a jy spec for an Inkling CUDA kit run on a DGX Spark.
  mkspec.py NAME NODE REV SCRIPT [ENV=VAL ...] > spec.json
Clones Skippy at REV plus its pinned llama.cpp and whisper.cpp, prepares the patched llama.cpp tree,
then runs the kit SCRIPT with ENV exported."""
import json, subprocess, sys
name, node, rev, script = sys.argv[1:5]
env = dict(a.split("=", 1) for a in sys.argv[5:])
def pin(path):
    return subprocess.check_output(["git", "show", f"{rev}:{path}"], text=True).strip()
cmd = f"""set +e
export PATH="/usr/local/cuda/bin:/opt/cuda/bin:$HOME/.cargo/bin:$PATH"
J="$PWD"; A="${{JIANYANG_ARTIFACT_DIR:-/tmp}}"
export LLAMA_WORKDIR="$J/llama" WHISPER_WORKDIR="$J/whisper" INKLING_WORK="$J/work"
# some lab machines lack patchelf, which `just build` needs: take it from PyPI into a job-local venv
if ! command -v patchelf >/dev/null 2>&1; then
  python3 -m venv "$J/pe" && "$J/pe/bin/pip" install -q patchelf && export PATH="$J/pe/bin:$PATH"
  command -v patchelf || echo "patchelf still missing"
fi
cd skippy || exit 1
git rev-parse HEAD
nvidia-smi
df -h "$J" /var/tmp | tail -n 2
scripts/prepare-llama.sh pinned > "$A/prepare.log" 2>&1 || {{ tail -n 30 "$A/prepare.log"; exit 1; }}
bash evals/inkling-cuda-decode/scripts/{script}
"""
spec = {"spec": {
    "name": name, "description": f"Inkling 2 Mini CUDA decode {script} at {rev[:8]}",
    "target": {"executor": "lab", "nodes": [node], "num_nodes": 1, "spot": False},
    "runtime": {"model_package": {"ref": "none", "egress": "lab_only"},
                "env": {"GIT_TERMINAL_PROMPT": "0", **env}, "command": cmd, "volumes": [],
                "flags": {"benchmark": False, "purpose": "inkling-cuda-decode"},
                "workspace": {"repos": [
                    {"url": "https://github.com/Mesh-LLM/skippy.git", "rev": rev, "path": "skippy", "submodules": False},
                    {"url": "https://github.com/ggml-org/llama.cpp.git", "rev": pin("llama_cpp/upstream.txt"), "path": "llama", "submodules": False},
                    {"url": "https://github.com/ggml-org/whisper.cpp.git", "rev": pin("llama_cpp/whisper-upstream.txt"), "path": "whisper", "submodules": False}],
                    "retain": "on_failure"}},
    "budget": {"max_usd": 0, "max_duration_s": 3 * 3600, "grace_s": 60},
    "priority": 5, "retries": 0, "labels": {"campaign": "inkling-cuda"},
    "harness": {"args": {}, "concurrency": [1], "name": "custom", "percentiles": [50, 90, 95, 99],
                "request_count": 1, "seed": 0, "trace": {"kind": "synthetic", "ref": "none"},
                "version": "adhoc", "warmup_requests": 0}}}
print(json.dumps(spec, indent=1))
