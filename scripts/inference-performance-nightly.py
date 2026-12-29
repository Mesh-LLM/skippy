#!/usr/bin/env python3
"""Plan the nightly performance comparison of main, report where Skippy regressed and settle its result."""

import argparse
import io
import json
import os
import subprocess
import sys
import traceback
import zipfile
from pathlib import Path

from lib import inference_noise_band
from lib.ci_artifacts import write_json
from lib.ci_process import command
from lib.performance_nightly import (WORKFLOW, compared, evidence, extract_nightly_history, lane_report, lanes,
                                     markdown, matrix, night, previous, prior_run_ids, verdict)

REPO = "Mesh-LLM/skippy"
ARTIFACT_PREFIX = "nightly-inference-performance-"
MAX_ARTIFACT_ZIP_BYTES = 16 * 1024 * 1024
MAX_NIGHTLY_JSON_BYTES = 16 * 1024 * 1024
WORKFLOW_RUNS_PAGE_SIZE = 50
MAX_PRIOR_RUNS = 30
HOW = {"commits": "the commit the last successful nightly measured",
       "noise": "the same commit: an A/A run that measures the spread of two equal builds",
       "unchanged": "the same commit: main has not moved since the last successful nightly"}


def github(path):
    return json.loads(command(["gh", "api", path], overrides={"GH_TOKEN": os.environ["GH_TOKEN"]},
                              capture_stdout=True))


def github_bytes(path):
    return command(["gh", "api", path], timeout=60, overrides={"GH_TOKEN": os.environ["GH_TOKEN"]},
                   capture_stdout=True, limit=MAX_ARTIFACT_ZIP_BYTES, raw=True)


def _read_nightly_json_from_zip(archive):
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        info = zf.getinfo("nightly.json")
        if info.file_size > MAX_NIGHTLY_JSON_BYTES:
            raise ValueError(f"nightly.json exceeds {MAX_NIGHTLY_JSON_BYTES} bytes ({info.file_size})")
        with zf.open(info) as stream:
            raw = stream.read(MAX_NIGHTLY_JSON_BYTES + 1)
    if len(raw) > MAX_NIGHTLY_JSON_BYTES:
        raise ValueError(f"nightly.json uncompressed payload exceeds {MAX_NIGHTLY_JSON_BYTES} bytes")
    return json.loads(raw.decode("utf-8"))


def _latest_nightly_artifact(artifacts, run_id):
    """Return the newest non-expired nightly.json artifact for `run_id`, or None."""
    prefix = f"{ARTIFACT_PREFIX}{run_id}-"
    best = None
    for artifact in artifacts or []:
        name = artifact.get("name") or ""
        if artifact.get("expired") or not name.startswith(prefix):
            continue
        attempt_text = name[len(prefix):]
        if not attempt_text.isdigit():
            continue
        attempt = int(attempt_text)
        if best is None or attempt > best[0]:
            best = (attempt, artifact)
    return None if best is None else best[1]


def _download_nightly_report(artifact):
    size = artifact.get("size_in_bytes")
    if isinstance(size, int) and size > MAX_ARTIFACT_ZIP_BYTES:
        raise ValueError(f"artifact zip exceeds {MAX_ARTIFACT_ZIP_BYTES} bytes ({size})")
    archive = github_bytes(f'repos/{REPO}/actions/artifacts/{artifact["id"]}/zip')
    payload = _read_nightly_json_from_zip(archive)
    if payload.get("schema_version") == 1 and isinstance(payload.get("lanes"), list):
        return payload
    return None


def fetch_run_report(run_id):
    """Fetch the latest non-expired nightly.json artifact for one workflow run, or None."""
    listing = github(f"repos/{REPO}/actions/runs/{run_id}/artifacts?per_page=100")
    artifact = _latest_nightly_artifact(listing.get("artifacts"), run_id)
    if artifact is None:
        return None
    return _download_nightly_report(artifact)


def parse_prior_runs(raw):
    """Parse JSON list of prior workflow run ids from `PRIOR_RUNS`, or None when unset."""
    if not raw or not raw.strip():
        return None
    parsed = json.loads(raw)
    if not isinstance(parsed, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) and item > 0 for item in parsed
    ):
        raise ValueError(f"invalid PRIOR_RUNS payload: {raw!r}")
    return parsed


def fetch_prior_reports(current_run_id, run_ids=None):
    """Fetch up to NOISE_RUNS recent nightly.json artifacts for this workflow's main runs (newest first).

    Uses `run_ids` from `plan` when supplied; otherwise lists this workflow's completed runs on
    `main`. Returns None when GH_TOKEN is absent or run listing fails, so offline or degraded
    runs never fail `report`. Returns a list (possibly empty) when GitHub history was queried.
    """
    if not os.environ.get("GH_TOKEN"):
        return None
    current_text = str(current_run_id)
    if run_ids is None:
        try:
            listing = github(
                f"repos/{REPO}/actions/workflows/{WORKFLOW}/runs"
                f"?branch=main&status=completed&per_page={WORKFLOW_RUNS_PAGE_SIZE}"
            )
            current_int = int(current_text) if current_text.isdigit() else None
            run_ids = prior_run_ids(listing.get("workflow_runs") or [], current_int, limit=MAX_PRIOR_RUNS)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            print(f"prior nightly history unavailable ({type(error).__name__}): {error}", file=sys.stderr)
            return None
    reports = []
    loaded = 0
    seen = set()
    for run_id in run_ids:
        if loaded >= inference_noise_band.NOISE_RUNS:
            break
        if isinstance(run_id, bool) or not isinstance(run_id, int) or run_id <= 0:
            continue
        if str(run_id) == current_text or run_id in seen:
            continue
        seen.add(run_id)
        try:
            payload = fetch_run_report(run_id)
            if payload is not None:
                reports.append(payload)
                loaded += 1
        except (OSError, ValueError, KeyError, zipfile.BadZipFile, subprocess.SubprocessError) as error:
            print(f"skipping prior run {run_id}: {error}", file=sys.stderr)
            reports.append(None)
    return reports


def plan():
    """Tonight's commit is the run's own head, so every lane and the next night's baseline agree on it."""
    candidate = os.environ["GITHUB_SHA"]
    if os.environ.get("GITHUB_REF") != "refs/heads/main":
        raise ValueError("the nightly measures main: run it from main")
    current_run_id = int(os.environ["GITHUB_RUN_ID"])
    rebaseline = os.environ.get("REBASELINE") == "true"
    runs = github(
        f"repos/{REPO}/actions/workflows/{WORKFLOW}/runs"
        f"?branch=main&status=completed&per_page={WORKFLOW_RUNS_PAGE_SIZE}"
    )
    workflow_runs = runs.get("workflow_runs") or []
    found = None if rebaseline else previous(workflow_runs, current_run_id, report_for=fetch_run_report)
    baseline, mode = compared(candidate, found, rebaseline)
    prior_runs = prior_run_ids(workflow_runs, current_run_id, limit=MAX_PRIOR_RUNS)
    lane_list = lanes()
    outputs = {"candidate": candidate, "baseline": baseline, "mode": mode,
               "matrix": json.dumps(matrix(lane_list), separators=(",", ":")),
               "prior_runs": json.dumps(prior_runs, separators=(",", ":"))}
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        stream.writelines(f"{name}={value}\n" for name, value in outputs.items())
    print(f"candidate {candidate}\nbaseline {baseline}: {HOW[mode]}")
    print(f'{len(lane_list)} lane(s): {", ".join(lane["id"] for lane in lane_list)}; nothing has run yet')


def summarized(text):
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
            stream.write(text)
    print(text, end="")


def report(root):
    """Check each lane's evidence and compare tonight's commit with the baseline, cell by cell.
    It writes the night's record and log under `root`/nightly and passes whatever it finds: the
    verdict job fails the night, so a regression is still kept with its evidence."""
    candidate, baseline, mode = (os.environ[name] for name in ("CANDIDATE", "BASELINE", "MODE"))
    if mode not in ("commits", "noise"):
        raise ValueError("a night that measured nothing has nothing to report")
    lane_list = lanes()
    run_id = os.environ["GITHUB_RUN_ID"]
    found = evidence(root, lane_list, run_id)
    try:
        prior_ids = parse_prior_runs(os.environ.get("PRIOR_RUNS"))
    except ValueError as error:
        print(f"invalid PRIOR_RUNS ({error}); falling back to workflow run listing", file=sys.stderr)
        prior_ids = None
    prior_reports = fetch_prior_reports(run_id, run_ids=prior_ids)
    series_changes, previous_regressions = (
        extract_nightly_history(prior_reports) if prior_reports is not None else (None, set())
    )
    result = night(candidate, baseline, mode, [
        lane_report(lane, found.get(lane["id"]), candidate, baseline, mode,
                    series_changes=series_changes, previous_regressions=previous_regressions)
        for lane in lane_list
    ])
    output = root / "nightly"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "nightly.json", result)
    text = markdown(result)
    (output / "nightly.md").write_text(text, encoding="utf-8")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
            stream.writelines(f'{name}={result["totals"][name]}\n' for name in ("regressions", "unverified"))
    summarized(text)


def counts():
    """The report's counts as the workflow hands them on, or None when the report wrote none."""
    values = {name: os.environ.get(name.upper(), "") for name in ("regressions", "unverified")}
    return {name: int(value) for name, value in values.items()} if all(
        value.isdigit() for value in values.values()) else None


def settle():
    results = {name: os.environ.get(name.upper()) for name in ("plan", "measure", "report", "record", "publish")}
    passed, sentence = verdict(os.environ.get("MODE"), results, counts())
    summarized(sentence + "\n")
    if not passed:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("plan")
    actions.add_parser("report").add_argument("evidence", type=Path)
    actions.add_parser("verdict")
    args = parser.parse_args()
    if args.action == "plan":
        plan()
    elif args.action == "report":
        report(args.evidence)
    else:
        settle()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        traceback.print_exc()
        sys.exit(str(error))
