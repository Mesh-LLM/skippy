"""Main-only within-server affinity crossover, with verified restoration."""

import platform

from .ci_artifacts import read_json, write_json
from .inference_client import ROOT, expected_body, prompts
from .inference_client_noise import measure as noise_measure, parse
from .inference_stream_capture import capture_stream
from .inference_thread_affinity import Affinity, identify, snapshot

REGISTRATION = ROOT / "ci/inference-client-affinity.json"


def registration():
    return read_json(REGISTRATION)


def schedule(baseline, configuration):
    design = registration()
    if baseline != design["baseline_sha"] or configuration != design["configuration"]:
        raise ValueError("affinity crossover requires its registered main/configuration")
    return [{"experiment": "client-affinity", "round": arm, "arm": "a", "source_sha": baseline}
            for arm in range(len(design["arms"]))]


class Observer:
    def __init__(self, affinity, conditions, proof):
        self.affinity, self.conditions, self.proof = affinity, conditions, proof
        self.repetition = None
        self.previous = None

    def before(self, prompt):
        repetition = int(prompt["id"].split("-")[0][1:])
        if repetition != self.repetition:
            transition = self.affinity.switch(self.conditions[repetition])
            self.proof["transitions"].append({"repetition": repetition, **transition})
            self.repetition = repetition
        current = self.affinity.checked()
        self.previous = current[self.affinity.tid]
        return {"condition": self.affinity.condition, "thread_count": len(current), "target": self.previous}

    def after(self):
        current = self.affinity.checked()
        target = current[self.affinity.tid]
        delta = {key: target[key] - self.previous[key] if target[key] is not None and self.previous[key] is not None else None
                 for key in ("cpu_ticks", "runtime_ns", "runqueue_ns", "timeslices", "migrations")}
        return {"condition": self.affinity.condition, "thread_count": len(current), "target": target, "delta": delta}


def measure(model, output, server_pid, arm):
    design = registration()
    if platform.node() != design["hostname"]:
        raise ValueError("affinity crossover requires the original pilot host")
    proof = {"registration": design, "server_pid": server_pid, "arm": arm,
             "identification": [], "transitions": [], "restoration": "not modified"}
    windows, affinity = [], None
    try:
        for index in range(2):
            warmup = next(p for p in prompts(model) if p["bucket"] == "warm-2")
            request = expected_body(model, warmup)
            text = request["messages"][0]["content"].split("\n", 1)[1]
            request["messages"][0]["content"] = f"I{900 + index}\n{text}"
            before = snapshot(server_pid)
            response = capture_stream(request)
            parsed = parse(response["raw_sse"], request)
            after = snapshot(server_pid)
            windows.append((before, after))
            proof["identification"].append({"request": request, **response, "parsed": parsed,
                                             "before": before, "after": after})
        tid = identify(windows)
        affinity = Affinity(server_pid, tid, design["cpu"])
        proof.update(target_tid=tid, target_start_ticks=affinity.target["start_ticks"], original_threads=affinity.initial)
        observer = Observer(affinity, design["arms"][arm], proof)
        noise_measure(model, output, registered=design, observer=observer, sender=capture_stream)
        proof["status"] = "diagnostic-complete"
    except BaseException as error:
        proof.update(status="failed", error=str(error))
        raise
    finally:
        try:
            if affinity is not None:
                proof["restored_threads"] = affinity.restore()
                proof["restoration"] = "verified"
        finally:
            write_json(output / "affinity-proof.json", proof)
