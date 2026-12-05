"""Build the JY spec for the IQ2_M + DSpark depth sweep.

The llama.cpp drafter work is uncommitted, so the spec carries it as a gzipped
patch plus the bench script and the archive prompt, base64-wrapped inside the
job command. Nothing is pushed and nothing needs to be.

    python3 evals/inkling2-metal-hillclimb/job/make_dspark_spec.py \
        --patch /tmp/dspark-series.patch \
        --prompt /tmp/atomic-engine-read.../docs/atomic-engine-qwen38-context.txt \
        --node macstudio-2l0352 --out job/spec-dspark-sweep.json
"""
import argparse
import base64
import hashlib
import io
import json
import os
import subprocess
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def git(*args):
    return subprocess.check_output(["git", "-C", REPO, *args], text=True).strip()


def bundle(patch, prompt, scripts):
    """tar + xz + base64. The control plane caps one string at 16384 chars, so the
    payload travels as numbered env chunks the command concatenates."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for path, arc in [(patch, "dspark-series.patch"), (prompt, "archive.txt")] + [
                (p, os.path.basename(p)) for p in scripts]:
            tar.add(path, arcname=arc)
    comp = subprocess.run(["xz", "-9e", "-c"], input=buf.getvalue(),
                          stdout=subprocess.PIPE, check=True).stdout
    return base64.b64encode(comp).decode()


CHUNK = 11000


def chunks(payload):
    return [payload[i:i + CHUNK] for i in range(0, len(payload), CHUNK)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--node", default="macstudio-2l0352")
    ap.add_argument("--reps", default="5")
    ap.add_argument("--depths", default="0 3 7")
    ap.add_argument("--ctx", default="4096")
    ap.add_argument("--dev-sweep", action="store_true",
                    help="also run the same depths with INKLING2_DEVICE_ANCHOR=1")
    ap.add_argument("--rev", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "spec-dspark-sweep.json"))
    a = ap.parse_args()

    rev = a.rev or git("rev-parse", "HEAD")
    payload = bundle(a.patch, a.prompt, [
        os.path.join(HERE, "bench_dspark.py"),
        os.path.join(HERE, "run_dspark_sweep.sh"),
    ])
    digest = hashlib.sha256(payload.encode()).hexdigest()[:12]
    parts = chunks(payload)
    env_parts = {f"BUNDLE_{i + 1}": part for i, part in enumerate(parts)}
    reassemble = " ".join(f'"${k}"' for k in env_parts)

    command = f"""set +e
set -uo pipefail
cd "${{JIANYANG_REPO_DIR:-skippy}}" || exit 90
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH" PYTHONUNBUFFERED=1
export INKLING2_CTX="${{INKLING2_CTX:-{a.ctx}}}"
export INKLING2_REPS="${{INKLING2_REPS:-{a.reps}}}"
export INKLING2_DEPTHS="${{INKLING2_DEPTHS:-{a.depths}}}"
export INKLING2_DEV_SWEEP="${{INKLING2_DEV_SWEEP:-{1 if a.dev_sweep else 0}}}"
WORK="${{JIANYANG_WORK_DIR:-$PWD/work}}"
mkdir -p "$WORK"
printf '%s' {reassemble} | base64 -d | xz -d | tar -xf - -C "$WORK"
bash evals/inkling2-metal-hillclimb/scripts/bootstrap_tools.sh || exit 91
bash "$WORK/run_dspark_sweep.sh"
rc=$?
echo "dspark_sweep rc=$rc"
exit $rc
"""

    spec = {
        "spec": {
            "name": f"skippy-inkling2-dspark-sweep-{digest}",
            "priority": 50,
            "retries": 0,
            "target": {"executor": "lab", "nodes": [a.node], "num_nodes": 1, "spot": False},
            "runtime": {
                "model_package": {"egress": "any", "ref": "none"},
                "workspace": {
                    "repos": [{
                        "url": "https://github.com/Mesh-LLM/skippy.git",
                        "rev": rev,
                        "submodules": False,
                        "path": "skippy",
                    }],
                    # the llama.cpp side is carried by the bundle, not by the repo
                    "build": "true",
                    "retain": "never",
                },
                "flags": {
                    "ref": "branch:inkling2-metal-hillclimb",
                    "repo": "skippy",
                    "experiment": "inkling2-iq2m-dspark",
                    "candidate": "draft-depth-sweep",
                    "quant": "IQ2_M",
                    "bundle_digest": digest,
                },
                "env": {
                    "JIANYANG_COMMIT": rev,
                    "JIANYANG_REPO_DIR": "skippy",
                    "INKLING2_CTX": a.ctx,
                    "INKLING2_REPS": a.reps,
                    "INKLING2_DEPTHS": a.depths,
                    "INKLING2_DEV_SWEEP": "1" if a.dev_sweep else "0",
                    **env_parts,
                },
                "command": command,
                "volumes": [],
            },
            "harness": {
                "name": "custom", "version": "adhoc",
                "trace": {"kind": "synthetic", "ref": "none"},
                "seed": 0, "warmup_requests": 0,
                "concurrency": [1], "percentiles": [50, 90, 95, 99],
                "request_count": 1, "args": {},
            },
            "budget": {"max_usd": 0, "max_duration_s": 10800, "grace_s": 300},
            "labels": {"repo": "skippy", "experiment": "inkling2-iq2m-dspark", "quant": "IQ2_M"},
            "max_duration_s": 10800,
        }
    }
    with open(a.out, "w") as f:
        json.dump(spec, f, indent=1)
    longest = max(len(v) for v in env_parts.values())
    print(f"{a.out}: rev={rev} bundle={digest} chunks={len(parts)} longest={longest}B command={len(command)}B")


if __name__ == "__main__":
    main()
