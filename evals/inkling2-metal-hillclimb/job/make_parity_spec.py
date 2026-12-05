"""Build the JY spec for the three-way fixture parity + timing job.

Bundles the llama.cpp patch series, the bench harness and the interleaved
driver, base64-wrapped inside the job command. The job builds all three engines
on the node (Skippy from the pinned tree + patch, Atomic from the bundled tree
at the fixture pin, stock llama.cpp from the Skippy upstream pin), verifies the
GGUFs, then runs interleaved reps: host-injection Skippy, Atomic at the
published budget, device-injection Skippy, a target-only anchor and a stock
anchor.

The Atomic fixture commit cf192cbf is orphaned upstream: the only branch that
carried it was deleted, so no ref resolves it and a fresh clone cannot check it
out. The reference tree therefore ships inside the bundle ($WORK/atomic-src)
and the job reverts the local diagnostic patch on top of it before building.

    python3 evals/inkling2-metal-hillclimb/job/make_parity_spec.py --out job/spec-parity.json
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
PROMPT = "/tmp/atomic-engine-read.i4OG2w/source/docs/atomic-engine-qwen38-context.txt"
# The reference tree is 10.8 MB packed and the spawn environment caps near
# 1 MB, so it rides on the campaign branch instead of the bundle. Pass
# --atomic-tgz only to override that for a local run.
ATOMIC_TGZ = os.environ.get("ATOMIC_TGZ", "")
ATOMIC_DIAG = os.environ.get("ATOMIC_DIAG", "")


def git(*args):
    return subprocess.check_output(["git", "-C", REPO, *args], text=True).strip()


def bundle(patch, prompt, scripts, atomic_tgz, atomic_diag):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for path, arc in [(patch, "dspark-series.patch"), (prompt, "archive.txt")] + [
                (p, os.path.basename(p)) for p in scripts]:
            tar.add(path, arcname=arc)
        if atomic_tgz and os.path.exists(atomic_tgz):
            tar.add(atomic_tgz, arcname="atomic-pin.tgz")
        if atomic_diag and os.path.exists(atomic_diag):
            tar.add(atomic_diag, arcname="atomic-diag.patch")
    comp = subprocess.run(["xz", "-9e", "-c"], input=buf.getvalue(),
                          stdout=subprocess.PIPE, check=True).stdout
    return base64.b64encode(comp).decode()


CHUNK = 11000


def chunks(payload):
    return [payload[i:i + CHUNK] for i in range(0, len(payload), CHUNK)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", default=os.path.join(HERE, "dspark-series.patch"))
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--atomic-tgz", default=ATOMIC_TGZ)
    ap.add_argument("--atomic-diag", default=ATOMIC_DIAG)
    ap.add_argument("--node", default="macstudio-4f19n3")
    ap.add_argument("--reps", default="3")
    ap.add_argument("--ctx", default="4096")
    ap.add_argument("--rev", default="")
    ap.add_argument("--driver", default=os.path.join(HERE, "run_parity_timing.sh"))
    ap.add_argument("--candidate", default="parity-timing")
    ap.add_argument("--budgets", default="8 10 12 14 16 18 20")
    ap.add_argument("--out", default=os.path.join(HERE, "spec-parity.json"))
    a = ap.parse_args()

    rev = a.rev or git("rev-parse", "HEAD")
    driver_name = os.path.basename(a.driver)
    payload = bundle(a.patch, a.prompt, [
        os.path.join(HERE, "bench_dspark.py"),
        a.driver,
    ], a.atomic_tgz, a.atomic_diag)
    digest = hashlib.sha256(payload.encode()).hexdigest()[:12]
    parts = chunks(payload)
    env_parts = {f"BUNDLE_{i + 1}": part for i, part in enumerate(parts)}

    # the control plane caps one string at 16384 characters and the spawn env
    # at roughly 256 KiB, so the bundle travels as numbered env chunks that a
    # committed reader concatenates; only the small scripts ride in $WORK
    command = f"""set +e
set -uo pipefail
cd "${{JIANYANG_REPO_DIR:-skippy}}" || exit 90
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH" PYTHONUNBUFFERED=1
export INKLING2_CTX="{a.ctx}"
export INKLING2_REPS="{a.reps}"
WORK="${{JIANYANG_WORK_DIR:-$PWD/work}}"
mkdir -p "$WORK"
bash evals/inkling2-metal-hillclimb/job/read_bundle.sh > "$WORK/bundle.b64" || exit 92
base64 -d < "$WORK/bundle.b64" | xz -d | tar -xf - -C "$WORK" || exit 93
bash evals/inkling2-metal-hillclimb/scripts/bootstrap_tools.sh || exit 91
bash "$WORK/{driver_name}"
rc=$?
echo "parity_timing rc=$rc"
exit $rc
"""

    nodes = [n for n in a.node.split(",") if n]
    spec = {
        "spec": {
            "name": f"skippy-inkling2-{a.candidate}-{digest}",
            "priority": 50,
            "retries": 0,
            "target": {"executor": "lab", "nodes": nodes, "num_nodes": 1, "spot": False},
            "runtime": {
                "model_package": {"egress": "any", "ref": "none"},
                "workspace": {
                    "repos": [{
                        "url": "https://github.com/Mesh-LLM/skippy.git",
                        "rev": rev,
                        "submodules": False,
                        "path": "skippy",
                    }],
                    "build": "true",
                    "retain": "never",
                },
                "flags": {
                    "ref": "branch:inkling2-dspark-parity",
                    "repo": "skippy",
                    "experiment": "inkling2-iq2m-dspark",
                    "candidate": a.candidate,
                    "quant": "IQ2_M",
                    "bundle_digest": digest,
                },
                "env": {
                    "JIANYANG_COMMIT": rev,
                    "JIANYANG_REPO_DIR": "skippy",
                    "INKLING2_CTX": a.ctx,
                    "INKLING2_REPS": a.reps,
                    "INKLING2_BUDGETS": a.budgets,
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
            "budget": {"max_usd": 0, "max_duration_s": 14400, "grace_s": 300},
            "labels": {"repo": "skippy", "experiment": "inkling2-iq2m-dspark", "quant": "IQ2_M"},
            "max_duration_s": 14400,
        }
    }
    with open(a.out, "w") as f:
        json.dump(spec, f, indent=1)
    longest = max(len(v) for v in env_parts.values())
    print(f"{a.out}: rev={rev} bundle={digest} chunks={len(parts)} longest={longest}B command={len(command)}B")


if __name__ == "__main__":
    main()