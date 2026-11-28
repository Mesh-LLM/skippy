"""Bind prospective final power evidence to its audited pilot and placement."""

import re

from .ci_artifacts import digest, read_json

POWER_METHOD = "balanced-order-minimum-df-t-simulation-v1"


def validate_simulation(plan):
    # The former fixed-width score omitted random realized interval widths.
    # Keep acquisition disabled until the actual registered interval procedure
    # has an independently checked simulation validator. No config flag bypass.
    raise ValueError("final t-interval power simulation validation is not implemented; acquisition prohibited")


def validate_power_evidence(root, configuration, baseline, config):
    plan = config["planning_evidence"]
    if (plan.get("method") != POWER_METHOD or plan.get("eligible_for_registration") is not True
            or plan.get("configuration") != configuration or plan.get("baseline_sha") != baseline):
        raise ValueError("final power evidence has wrong method, configuration or baseline")
    documents = {}
    for name, field in (("pilot", "pilot_receipt_sha256"), ("audit", "independent_audit_sha256")):
        ref = config["power_receipts"][name]
        path = (root / ref["path"]).resolve()
        if (not path.is_relative_to(root.resolve()) or not re.fullmatch(r"[0-9a-f]{64}", ref["sha256"])
                or ref["sha256"] != plan[field] or digest(path) != ref["sha256"]):
            raise ValueError("final power pilot/audit receipt digest mismatch")
        documents[name] = read_json(path)
    pilot, audit = documents["pilot"], documents["audit"]
    if (any(d.get("configuration") != configuration or d.get("baseline_sha") != baseline
            or d.get("source_sha") != plan.get("pilot_source_sha") for d in documents.values())
            or audit.get("all_raw_quality_identity_gates") != "verified"
            or audit.get("independent_pairs") != 8
            or pilot.get("placements") != config.get("placements")
            or plan.get("placements") != config.get("placements")
            or audit.get("reserved_nodes") != config.get("reserved_nodes")
            or plan.get("reserved_nodes") != config.get("reserved_nodes")):
        raise ValueError("final power pilot/audit identity or placement mismatch")
    endpoints = audit["summary"]["endpoints"]
    expected = {(s, m) for s in range(3) for m in ("ttft_ms", "tpot_ms", "request_tok_s")}
    if (len(endpoints) != 9 or {(e["shape"], e["metric"]) for e in endpoints} != expected
            or any(len(e["paired_log_ratios"]) != 8 for e in endpoints)):
        raise ValueError("final power pilot lacks nine distinct complete endpoint cells")
    validate_simulation(plan)


def validate_placement(placements, config):
    expected = {p["role"]: p for p in config["placements"]}
    for placement in placements:
        planned = expected.get(placement["role"], {})
        if any(placement.get(k) != planned.get(k) for k in ("role", "node", "hostname")):
            raise ValueError("final allocation differs from the registered power pilot placement")
