"""Plan the nightly comparison: main against the commit the last successful nightly measured."""

import re

from .ci_artifacts import read_json
from .performance_backends import BACKENDS
from .performance_plan import MAX_ROUNDS, NODE, ROOT, SHA, count, models, scenario

NIGHTLY = ROOT / "ci/inference-performance-nightly.json"
WORKFLOW = "inference-performance-nightly.yml"
# A lane's id names its evidence artifact, so it is lower-case words joined by dashes.
LANE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
LANE_FIELDS = {"id", "backend", "node", "model"}
# What a night compares. `commits`: main against the last successful nightly's commit. `noise`: main
# against itself, the first night or when asked, which measures the spread of two equal builds.
# `unchanged`: main has not moved since the last successful nightly, so nothing is measured.
MODES = ("commits", "noise", "unchanged")


def lanes():
    """The checked lanes: each is one model on one pinned node, and no node is in two lanes. Two jobs
    on one node would queue behind each other inside a single controller's deadline, and a job of
    several models is recorded without its place in the results' history."""
    value = read_json(NIGHTLY)
    if (type(value) is not dict or set(value) != {"schema_version", "rounds", "lanes"}
            or value["schema_version"] != 1 or type(value["lanes"]) is not list or not value["lanes"]):
        raise ValueError("invalid nightly performance lanes")
    rounds = count(value["rounds"], "rounds")
    if rounds > MAX_ROUNDS:
        raise ValueError(f"at most {MAX_ROUNDS} rounds fit the job's time budget")
    ids, pinned, result = set(), set(), []
    for lane in value["lanes"]:
        if type(lane) is not dict or not LANE_FIELDS <= set(lane) <= LANE_FIELDS | {"servers", "trace"}:
            raise ValueError("a nightly lane names its id, backend, node and model")
        name, backend, node, model = (lane[field] for field in ("id", "backend", "node", "model"))
        if type(name) is not str or not LANE.fullmatch(name) or name in ids:
            raise ValueError(f"nightly lane ids are distinct lower-case words joined by dashes: {name!r}")
        if type(backend) is not str or backend not in BACKENDS:
            raise ValueError(f"{name}: unknown backend {backend!r}; the table holds {', '.join(sorted(BACKENDS))}")
        if type(node) is not str or not NODE.fullmatch(node) or node in pinned:
            raise ValueError(f"{name}: a lane pins one JY node that no other lane uses")
        if type(model) is not str:
            raise ValueError(f"{name}: a lane measures one pinned model")
        servers, trace = lane.get("servers"), lane.get("trace", False)
        if servers is not None:
            if type(servers) is not list or not all(type(server) is str for server in servers):
                raise ValueError(f"{name}: servers is a list of scenario server ids")
            scenario(servers)
        if type(trace) is not bool:
            raise ValueError(f"{name}: trace must be true or false")
        ids.add(name)
        pinned.add(node)
        result.append({"id": name, "backend": backend, "node": node, "model": models([model])[0],
                       "servers": servers, "trace": trace, "rounds": rounds})
    return result


def matrix(lane_list):
    """The lanes as the strategy matrix of the workflow's measuring job, one call of the
    performance workflow each."""
    return {"include": [{**lane, "servers": ",".join(lane["servers"] or [])} for lane in lane_list]}


def previous(runs, current):
    """The commit the last successful nightly measured: its head on main. `runs` is GitHub's list
    of this workflow's runs, newest first; `current` is the run asking."""
    for run in runs:
        if (run.get("id") != current and run.get("conclusion") == "success"
                and run.get("head_branch") == "main" and run.get("event") in {"schedule", "workflow_dispatch"}
                and SHA.fullmatch(run.get("head_sha") or "")):
            return run["head_sha"]
    return None


def compared(candidate, found, rebaseline):
    """(baseline, mode) for tonight's `candidate`, given the commit `found` by `previous`."""
    if not SHA.fullmatch(candidate):
        raise ValueError("the nightly measures an immutable 40-digit commit")
    if rebaseline or found is None:
        return candidate, "noise"
    return found, "unchanged" if found == candidate else "commits"


def verdict(mode, results):
    """(passed, sentence) for the night, from each workflow job's result by name. A night that
    measured nothing because main has not moved passes; any lane that did not finish fails it."""
    if results.get("plan") != "success" or mode not in MODES:
        return False, "The nightly plan did not succeed."
    if mode == "unchanged":
        return True, "main has not moved since the last successful nightly, so nothing was measured."
    if results.get("measure") != "success":
        return False, "A lane did not finish measuring."
    return True, "Every lane finished measuring."
