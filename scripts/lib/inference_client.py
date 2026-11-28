"""Pinned streaming-client acquisition and independent raw-record validation.

InferenceKit's one-round intervals are not qualification intervals. Independent
fresh server pairs are the units for the enclosing registered experiment.
"""

import json
import math
import os
from pathlib import Path
from statistics import median

from .ci_artifacts import digest, read_json, write_json
from .ci_process import command
from .inference_checks import ENDPOINT
from .inference_probe import PARAGRAPHS, payload

ROOT = Path(__file__).resolve().parents[2]
LABEL = "qualification"
WORKLOAD = "DGX Spark client warm uncached v1"
REPETITIONS = 3


def prompts(model):
    result = []
    for repetition in range(REPETITIONS):
        for shape in range(len(PARAGRAPHS)):
            for phase in ("warm0", "warm1", "measured"):
                warm = phase != "measured"
                body = payload(model, shape, warm)
                text = body["messages"][0]["content"].split("\n", 1)[1]
                salt = len(result)
                body["messages"][0]["content"] = f'{"W" if warm else "M"}{salt:03d}\n{text}'
                result.append({"id": f"r{repetition}-s{shape}-{phase}",
                               "bucket": f'{"warm" if warm else "shape"}-{shape}',
                               "messages": body["messages"], "max_tokens": body["max_tokens"],
                               "chat_template_kwargs": body["chat_template_kwargs"]})
    return result


def expected_body(model, prompt):
    return {"model": model, "messages": prompt["messages"], "max_tokens": prompt["max_tokens"],
            "chat_template_kwargs": prompt["chat_template_kwargs"], "temperature": 0,
            "seed": 42, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True}}


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate_request(row, response, request, model, prompt):
    count = prompt["max_tokens"]
    if request != expected_body(model, prompt):
        raise ValueError("client request differs from registered workload")
    if (row["id"] != prompt["id"] or row["bucket"] != prompt["bucket"] or row["round"] != 0
            or row["salt"] is not None or row["ok"] is not True or row["status"] != 200
            or row["error"] is not None or row["count_mismatch"] is not None
            or row["n_tokens"] != count or row["n_usage"] != count
            or row["token_count_method"] != "usage"):
        raise ValueError("client requires successful full output counted by terminal usage")
    if any(type(row[k]) is not int for k in ("round", "n_tokens", "n_usage", "n_token_events",
                                            "t_send_ns", "t_end_ns")):
        raise ValueError("invalid client token counts or clock values")
    usage = response["usage"]
    if (response["id"] != row["id"] or response["bucket"] != row["bucket"]
            or response["round"] != 0 or response["salt"] is not None
            or response["error"] is not None or response["n_tokens"] != count
            or response["max_tokens"] != count or response["token_count_method"] != "usage"
            or response["finish_reason"] != "length" or row["finish_reason"] != "length"
            or not isinstance(response["text"], str) or not response["text"].strip()
            or response.get("reasoning") or response["token_ids"] is not None
            or type(usage["completion_tokens"]) is not int or usage["completion_tokens"] != count
            or type(usage["prompt_tokens"]) is not int or usage["prompt_tokens"] <= 0
            or type(usage["prompt_tokens_details"]["cached_tokens"]) is not int
            or usage["prompt_tokens_details"]["cached_tokens"] != 0):
        raise ValueError("client requires uncached prompts, complete text and length termination")
    timing = response["timings"]
    events = timing["event_ms"]
    ids = timing["event_token_ids"]
    if (not events or len(events) != row["n_token_events"] or len(ids) != len(events)
            or any(i is not None for i in ids) or not all(positive(t) for t in events)
            or events != sorted(events) or events[-1] <= events[0]
            or not positive(row["t_send_ns"]) or timing["t_send_ns"] != row["t_send_ns"]
            or not positive(row["t_end_ns"] - row["t_send_ns"])
            or not all(positive(row[k]) for k in ("ttft_ms", "tpot_ms", "e2e_ms"))):
        raise ValueError("invalid client event timeline")
    # InferenceKit timestamps content-bearing events, not role/usage chunks.
    # Without streamed IDs its TPOT assumes the first content event has one
    # token. Coalesced events are allowed, and event count never counts tokens.
    reconstructed = {"ttft_ms": events[0], "tpot_ms": (events[-1] - events[0]) / (count - 1)}
    if (any(abs(row[k] - v) > 0.0002 for k, v in reconstructed.items())
            or events[-1] > row["e2e_ms"] + 0.0002
            or row["e2e_ms"] > (row["t_end_ns"] - row["t_send_ns"]) / 1e6 + 0.0002):
        raise ValueError("client timings disagree with raw event timeline")
    return usage["prompt_tokens"]


def verify(output, model):
    records = list((output / "inferencekit").glob("ev_*/evidence.json"))
    if len(records) != 1:
        raise ValueError("client requires exactly one immutable InferenceKit record")
    record = read_json(records[0])
    if (record["kind"] != "serve_benchmark" or record["provenance"]["tool_version"] != "0.1.1"
            or record["data"]["extends"] is not None):
        raise ValueError("client tool identity or acquisition differs")
    root = records[0].parent
    if {a["role"] for a in record["artifacts"]} != {"requests", "outputs_index"}:
        raise ValueError("client requires request rows and hashed input/output index")
    for artifact in record["artifacts"]:
        path = root / artifact["path"]
        if not path.resolve().is_relative_to(root.resolve()) or digest(path) != artifact["sha256"]:
            raise ValueError("client artifact checksum mismatch")
    index = read_json(root / "outputs" / LABEL / "index.json")
    design = prompts(model)
    expected = {f'{p["bucket"]}/{p["id"]}.json' for p in design}
    if set(index["files"]) != expected or set(index["inputs"]) != expected:
        raise ValueError("client input/output roster incomplete")
    rows = [json.loads(line) for line in (root / "requests.jsonl").read_text().splitlines()]
    if len(rows) != len(design):
        raise ValueError("client request roster incomplete")
    counts, samples = {}, []
    previous_end = 0
    for prompt, row in zip(design, rows):
        relative = f'{prompt["bucket"]}/{prompt["id"]}.json'
        documents = []
        for kind, key in (("inputs", "inputs"), ("outputs", "files")):
            path = root / kind / LABEL / relative
            if digest(path) != index[key][relative]:
                raise ValueError("client input/output checksum mismatch")
            documents.append(read_json(path))
        request, response = documents
        shape = int(prompt["bucket"].split("-")[1])
        count = validate_request(row, response, request, model, prompt)
        if count != counts.setdefault(shape, count) or row["t_send_ns"] < previous_end:
            raise ValueError("client prompt shape changed or requests overlap")
        previous_end = row["t_end_ns"]
        if prompt["bucket"].startswith("shape-"):
            samples.append({"shape": shape, "id": row["id"], "ttft_ms": row["ttft_ms"],
                            "tpot_ms": row["tpot_ms"], "e2e_ms": row["e2e_ms"], "tokens": row["n_tokens"]})
    summaries = []
    for shape in range(len(PARAGRAPHS)):
        selected = [s for s in samples if s["shape"] == shape]
        summaries.append({"shape": shape, "ttft_ms": median(s["ttft_ms"] for s in selected),
                          "tpot_ms": median(s["tpot_ms"] for s in selected),
                          "request_tok_s": sum(s["tokens"] for s in selected) * 1000 /
                          sum(s["e2e_ms"] for s in selected)})
    return {"workload": WORKLOAD, "evidence_id": record["evidence_id"], "status": "passed",
            "samples": samples, "summaries": summaries,
            "limitations": ["One client process; each HTTP request opens a new socket; connection included",
                            "TPOT normalizes first content event as one token; not exact inter-token latency",
                            "Request throughput excludes warmups and other shapes; not loaded capacity",
                            "Server phase timings are separate diagnostics"],
            "tool_limitations": record["limitations"]}


def measure(model, output):
    design = prompts(model)
    prompt_file = output / "client-prompts.jsonl"
    prompt_file.write_text("".join(json.dumps(p) + "\n" for p in design))
    evidence = {"workload": WORKLOAD, "status": "incomplete"}
    try:
        stdout = command([str(ROOT / "scripts/inferencekit.sh"), "bench", "serve",
                          "--base-url", ENDPOINT, "--model", model, "--prompts", str(prompt_file),
                          "--api", "chat", "--engine-kind", "generic", "--mode", "single",
                          "--rounds", "1", "--warmup", "0", "--token-ids", "off",
                          "--extra-body", json.dumps({"temperature": 0, "seed": 42, "ignore_eos": True}),
                          "--timeout-s", "180", "--label", LABEL, "--run-dir", str(output / "client"),
                          "--gpu-name", "NVIDIA GB10", "--gpu-count",
                          "2" if os.environ.get("JIANYANG_PEERS") else "1",
                          "--engine-version", os.environ.get("JIANYANG_COMMIT", "offline-fixture"),
                          "--json"],
                         timeout=5400, capture_stdout=True,
                         overrides={"INFERENCEKIT_RUNS_DIR": str(output / "inferencekit")})
        (output / "client-tool.json").write_text(stdout)
        evidence = verify(output, model)
        evidence["prompts_sha256"] = digest(prompt_file)
    except BaseException as error:
        evidence.update(status="failed", error=str(error))
        raise
    finally:
        write_json(output / "client-probe.json", evidence)
