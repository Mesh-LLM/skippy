"""Analytic necessary-calibration screen; never positive power/admission evidence."""

import math
from statistics import NormalDist, variance

from .inference_client_decision import PLACEBO


def mean_in_band_upper(sd, pairs):
    """A/A passing requires its center in-band even with zero interval width."""
    if (type(sd) not in (int, float) or not math.isfinite(sd) or sd <= 0
            or type(pairs) is not int or pairs <= 0):
        raise ValueError("futility requires positive Gaussian SD and pair count")
    se = sd / math.sqrt(pairs)
    normal = NormalDist()
    probability = normal.cdf(math.log(PLACEBO[1]) / se) - normal.cdf(math.log(PLACEBO[0]) / se)
    return min(1., probability + 1e-12)  # outward floating-point reserve


def screen(evidence, proof):
    if (proof.get("all_raw_quality_identity_gates") != "verified" or proof.get("independent_pairs") != 8
            or any(proof.get(k) != evidence.get(k) for k in ("configuration", "source_sha", "baseline_sha"))):
        raise ValueError("futility requires an identity-matched independently audited eight-pair pilot")
    endpoints = proof["summary"]["endpoints"]
    expected = {(s, m) for s in range(3) for m in ("ttft_ms", "tpot_ms", "request_tok_s")}
    if len(endpoints) != 9 or {(e["shape"], e["metric"]) for e in endpoints} != expected:
        raise ValueError("futility requires all nine distinct pilot endpoints")
    models = []
    for endpoint in endpoints:
        logs = endpoint["paired_log_ratios"]
        if len(logs) != 8 or any(type(v) not in (int, float) or not math.isfinite(v) for v in logs):
            raise ValueError("futility requires eight finite independent log ratios per endpoint")
        # Historical equal-variance sensitivity only: pooled within-order df=6.
        # Constant signed order offsets are excluded from residual variability.
        sd = 3 * math.sqrt((variance(logs[::2]) + variance(logs[1::2])) / 2)
        models.append((sd, endpoint))
    sd, endpoint = max(models, key=lambda row: row[0])
    arm = max(r["arm_duration_s"] for r in evidence["runs"])
    phase = max(2 * sum(s["e2e_ms"] for s in r["samples"]["samples"]) / 1000 for r in evidence["runs"])
    if any(not math.isfinite(v) or v <= 0 for v in (arm, phase)):
        raise ValueError("futility requires observed positive arm and diagnostic durations")
    limit = int((14400 - 4200) / (4 * (arm + phase)))
    counts = [{"pairs": n, "necessary_aa_probability_upper": mean_in_band_upper(sd, n)}
              for n in range(16, limit + 1, 4)]
    excluded = bool(counts) and all(c["necessary_aa_probability_upper"] < .9 for c in counts)
    return {"method": "gaussian-aa-center-necessary-condition-v1", "eligible_for_registration": False,
            "status": "conditional_futility" if excluded else "not_excluded_by_necessary_screen",
            **{k: evidence[k] for k in ("source_sha", "baseline_sha", "configuration")},
            "necessary_endpoint": {k: endpoint[k] for k in ("shape", "metric")},
            "pooled_sensitivity_sd": sd, "pooled_residual_df": 6, "historical_sd_factor": 3,
            "lease_grid": counts, "arm_duration_upper_s": arm, "phase_allowance_s": phase,
            "lease_s": 14400, "setup_reserve_s": 4200, "joint_power_target": .9,
            "numeric_probability_reserve": 1e-12,
            "formula": "Phi(log(1.01)*sqrt(n)/sigma)-Phi(log(.99)*sqrt(n)/sigma)",
            "limitations": ["Conditional on independent Gaussian pairs with equal order variances at the stated SD",
                            "Historical duration allowance may omit final-cadence effects; not positive feasibility proof",
                            "Pooled sensitivity is not a simultaneous heterogeneous pilot variance envelope",
                            "A surviving count is not certified; a zero pilot SD cannot establish zero true variability",
                            "No Monte Carlo approximation; floating-point reserve is not an interval-arithmetic proof",
                            "No measured regression, changed threshold, final-run data or acquisition permission"]}
