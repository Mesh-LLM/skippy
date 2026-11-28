"""Bounded streamed native-timing/host diagnostic, never final qualification."""

import json
import math
import threading
import time
from pathlib import Path

from .ci_artifacts import read_json, write_json
from .ci_process import command
from .ci_smoke import curl
from .inference_checks import ENDPOINT
from .inference_client import ROOT, expected_body, prompts
from .inference_noise import diagnostics

REGISTRATION = ROOT / "ci/inference-client-noise.json"


def registration():
    return read_json(REGISTRATION)


def schedule(baseline, configuration):
    design = registration()
    if baseline != design["baseline_sha"] or configuration != design["configuration"]:
        raise ValueError("client noise diagnostic requires its registered main/configuration")
    return [{"experiment": "client-noise", "round": arm, "arm": "a", "source_sha": baseline}
            for arm in range(design["arms"])]


def parse(raw, request):
    text, finish, usage, timing, done = [], None, None, None, False
    for line in raw.splitlines():
        if not line.startswith("data: "):
            continue
        if line == "data: [DONE]":
            done = True
            continue
        item = json.loads(line[6:])
        if item.get("error") is not None:
            raise ValueError("diagnostic stream returned an error")
        if item.get("usage") is not None:
            usage, timing = item["usage"], item.get("timings")
        for choice in item.get("choices", []):
            content = choice.get("delta", {}).get("content")
            if isinstance(content, str):
                text.append(content)
            finish = choice.get("finish_reason") or finish
    if (not done or finish != "length" or not "".join(text).strip() or not usage or not timing
            or usage["completion_tokens"] != request["max_tokens"]
            or timing["predicted_n"] != request["max_tokens"]
            or usage["prompt_tokens_details"]["cached_tokens"] != 0
            or usage["prompt_tokens"] != timing["prompt_n"]):
        raise ValueError("diagnostic requires complete uncached stream and native timings")
    if not all(type(timing[k]) in (int, float) and math.isfinite(timing[k]) and timing[k] > 0
               for k in ("prompt_ms", "predicted_ms")):
        raise ValueError("diagnostic requires positive native phase timings")
    return {"text": "".join(text), "usage": usage, "timings": timing}


def host_record():
    def optional(path):
        try:
            return path.read_text().strip()
        except OSError as error:
            return {"unavailable": str(error)}
    rows = [r for r in command(["ps", "-eL", "-o", "pid=,tid=,psr=,pcpu=,comm="],
                              timeout=5, capture_stdout=True).splitlines() if r.strip()]
    pids = {r.split()[0] for r in rows if r.split()[-1] == "skippy"}
    group = optional(Path("/proc/self/cgroup"))
    root = Path("/sys/fs/cgroup")
    relative = next((line[3:] for line in group.splitlines() if line.startswith("0::")), "") if isinstance(group, str) else ""
    directory = root / relative.lstrip("/")
    groups = {}
    while directory.is_relative_to(root):
        if directory.is_dir():
            groups[str(directory)] = {name: optional(directory / name) for name in
                                      ("cpu.max", "cpu.stat", "cpu.pressure", "cpuset.cpus.effective")}
        if directory == root:
            break
        directory = directory.parent
    return {"monotonic_ns": time.perf_counter_ns(), "wall_time_ns": time.time_ns(),
            "server_threads": [r.strip() for r in rows if r.split()[0] in pids],
            "cpu_frequencies": {p.parent.parent.name: optional(p) for p in
                                Path("/sys/devices/system/cpu").glob("cpu*/cpufreq/scaling_cur_freq")},
            "cgroup_ancestors": groups, "process_cgroup": group}


def measure(model, output, *, registered=None, observer=None, sender=None):
    telemetry = output / "telemetry"
    telemetry.mkdir()
    evidence = {"registration": registered or registration(), "diagnostic_only": True, "status": "incomplete", "samples": []}
    done, errors = threading.Event(), []
    def sample():
        try:
            with (telemetry / "cpu.jsonl").open("w") as stream:
                while not done.is_set():
                    stream.write(json.dumps(host_record()) + "\n")
                    stream.flush()
                    done.wait(1)
        except BaseException as error:
            errors.append(str(error))
    counts = {}
    try:
        with diagnostics(telemetry):
            thread = threading.Thread(target=sample, daemon=True)
            thread.start()
            try:
                for prompt in prompts(model):
                    request = expected_body(model, prompt)
                    before = observer.before(prompt) if observer is not None else None
                    row = {"id": prompt["id"], "bucket": prompt["bucket"], "request": request,
                           "started_ns": time.perf_counter_ns(), "started_wall_ns": time.time_ns()}
                    if before is not None:
                        row["affinity_before"] = before
                    evidence["samples"].append(row)
                    if sender is None:
                        row["raw_sse"] = curl(["--no-buffer", "-H", "Content-Type: application/json", "--data-binary",
                                               json.dumps(request), ENDPOINT + "/v1/chat/completions"], 180)
                    else:
                        row.update(sender(request))
                    row["completed_ns"] = time.perf_counter_ns()
                    if row.get("event_parse_errors"):
                        raise ValueError("diagnostic content-event capture could not parse the stream")
                    if observer is not None:
                        row["affinity_after"] = observer.after()
                    row["parsed"] = parse(row["raw_sse"], request)
                    shape = prompt["bucket"].split("-")[-1]
                    count = row["parsed"]["usage"]["prompt_tokens"]
                    if count != counts.setdefault(shape, count):
                        raise ValueError("diagnostic prompt shape changed")
            finally:
                done.set()
                thread.join(timeout=10)
                if thread.is_alive():
                    raise RuntimeError("CPU diagnostic sampler did not stop")
        if errors:
            raise RuntimeError("CPU diagnostic capture failed: " + "; ".join(errors))
        evidence["status"] = "diagnostic-complete"
    except BaseException as error:
        evidence.update(status="failed", error=str(error))
        raise
    finally:
        write_json(output / "client-noise.json", evidence)
