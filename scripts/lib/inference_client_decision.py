"""Prospective client decisions; historical paired-probe v1 stays unchanged."""

import math
import random
from statistics import fmean

EFFECT = 0.02
PRECISION = 0.01
PLACEBO = (0.99, 1.01)
RESAMPLES = 100_000
SEED = 20261129


def paired_interval(log_ratios, resamples=RESAMPLES, seed=SEED, orders=None):
    """Resample pairs within fixed AB/BA strata, preserving balanced arm order."""
    if (len(log_ratios) < 4 or len(log_ratios) % 2 or type(resamples) is not int or resamples < 1000
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in log_ratios)):
        raise ValueError("client interval requires finite independent paired blocks")
    orders = orders if orders is not None else ["ab" if i % 2 == 0 else "ba" for i in range(len(log_ratios))]
    if len(orders) != len(log_ratios) or set(orders) != {"ab", "ba"} or orders.count("ab") != orders.count("ba"):
        raise ValueError("client interval requires equally represented AB and BA strata")
    groups = [[v for v, order in zip(log_ratios, orders) if order == name] for name in ("ab", "ba")]
    rng = random.Random(seed)
    size = len(groups[0])
    draws = sorted(fmean(v[min(int(rng.random() * size), size - 1)] for v in groups for _ in range(size))
                   for _ in range(resamples))
    low = draws[int(0.025 * (resamples - 1))]
    high = draws[math.ceil(0.975 * (resamples - 1))]
    return {"ratio": math.exp(fmean(log_ratios)), "ci95": [math.exp(low), math.exp(high)],
            "independent_pairs": len(log_ratios), "resamples": resamples, "seed": seed,
            "orders": orders, "resampling": "fixed balanced AB/BA strata",
            "estimator": "equally weighted AB/BA means of within-pair log ratios"}


def decide(interval, calibration, direction):
    if direction not in {"higher", "lower"}:
        raise ValueError("unknown client metric direction")
    low, high = interval["ci95"]
    aa_low, aa_high = calibration["ci95"]
    if (not all(type(v) in (int, float) and math.isfinite(v) and v > 0
                for v in (low, high, aa_low, aa_high)) or low > high or aa_low > aa_high):
        raise ValueError("invalid client ratio interval")
    half_width = (high - low) / 2
    calibrated = PLACEBO[0] <= aa_low <= aa_high <= PLACEBO[1]
    precise = half_width <= PRECISION or math.isclose(half_width, PRECISION, rel_tol=0, abs_tol=1e-12)
    regression = high < 1 - EFFECT if direction == "higher" else low > 1 + EFFECT
    improvement = low > 1 + EFFECT if direction == "higher" else high < 1 - EFFECT
    within = 1 - EFFECT < low <= high < 1 + EFFECT
    non_regression = low > 1 - EFFECT if direction == "higher" else high < 1 + EFFECT
    # A clear contradiction takes precedence over insufficient precision. An
    # invalid placebo never permits an A/B claim, including a regression claim.
    if not calibrated:
        verdict, comparison = "UNPROVEN", "invalid_calibration"
    elif regression:
        verdict, comparison = "FAIL", "material_regression"
    elif not precise:
        verdict, comparison = "UNPROVEN", "insufficient_precision"
    elif within:
        verdict, comparison = "PASS", "within_tolerance"
    elif improvement:
        verdict, comparison = "PASS", "material_improvement"
    elif non_regression:
        verdict, comparison = "PASS", "non_regression"
    else:
        verdict, comparison = "UNPROVEN", "margin_unresolved"
    return {"claim_verdict": verdict, "comparison": comparison, "calibrated": calibrated,
            "precision_met": precise, "ratio_half_width": half_width,
            "effect": EFFECT, "maximum_half_width": PRECISION, "placebo_band": list(PLACEBO)}


def all_endpoints(decisions):
    if len(decisions) != 9:
        raise ValueError("client claim requires every registered shape and endpoint")
    verdicts = {d["claim_verdict"] for d in decisions}
    return "FAIL" if "FAIL" in verdicts else "PASS" if verdicts == {"PASS"} else "UNPROVEN"
