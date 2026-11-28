"""Prospective client decisions; historical paired-probe v1 stays unchanged."""

import math
from functools import lru_cache
from statistics import fmean, variance

EFFECT = 0.02
PRECISION = 0.01
PLACEBO = (0.99, 1.01)
INTERVAL_METHOD = "balanced-order-minimum-df-t-v1"


@lru_cache(maxsize=128)
def critical_value(df):
    """Two-sided 95% t critical, integrating cos**(df-1) after substitution."""
    if type(df) is not int or not 1 <= df <= 50_000:
        raise ValueError("client t interval requires bounded positive integer degrees of freedom")
    constant = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(math.pi)
    low, high = 0., 16.
    for _ in range(64):
        value = (low + high) / 2
        theta = math.atan(value / math.sqrt(df))
        sine, cosine = math.sin(theta), math.cos(theta)
        integral = theta if df % 2 else sine
        for power in range(2 if df % 2 else 3, df, 2):
            integral = (sine * cosine ** (power - 1) + (power - 1) * integral) / power
        if .5 + constant * integral < .975:
            low = value
        else:
            high = value
    return high


def paired_interval(log_ratios, orders=None):
    """Equal order means; unpooled SE and conservative minimum-stratum df.

    Gaussian independent pairs are required; unequal order variances are allowed.
    See ci/inference-client-statistics.md for the coverage proof and limitations.
    """
    if (len(log_ratios) < 4 or len(log_ratios) % 2
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in log_ratios)):
        raise ValueError("client interval requires finite independent paired blocks")
    orders = orders if orders is not None else ["ab" if i % 2 == 0 else "ba" for i in range(len(log_ratios))]
    if len(orders) != len(log_ratios) or set(orders) != {"ab", "ba"} or orders.count("ab") != orders.count("ba"):
        raise ValueError("client interval requires equally represented AB and BA strata")
    groups = [[v for v, order in zip(log_ratios, orders) if order == name] for name in ("ab", "ba")]
    size = len(groups[0])
    center = fmean(fmean(group) for group in groups)
    variances = [variance(group) for group in groups]
    se = math.sqrt(sum(variances) / (4 * size))
    critical = critical_value(size - 1)
    width = critical * se
    return {"ratio": math.exp(center), "ci95": [math.exp(center - width), math.exp(center + width)],
            "independent_pairs": len(log_ratios), "orders": orders, "method": INTERVAL_METHOD,
            "degrees_of_freedom": size - 1, "critical_value": critical,
            "log_standard_error": se, "within_order_log_variances": variances,
            "assumptions": "independent Gaussian pairs within each order; arbitrary unequal order variances",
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
