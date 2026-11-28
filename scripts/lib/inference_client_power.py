"""Legacy fixed-width sizing heuristic; never admissible final power evidence."""

import math
from statistics import NormalDist, stdev

from .inference_client_decision import EFFECT, PLACEBO, PRECISION

SD_FACTOR = 3
CI_WIDTH_FACTOR = 2.5
AB_SD_FACTORS = (1, 1.5, 2)
MINIMUM_PAIRS = 16
TARGET = 0.90


def variance_miss_bound():
    # Eight independent Gaussian pilot ratios give df=7. With an upper SD of
    # 3*s, the miss probability is P(chi-square_7 < 7/9). This closed form is
    # the half-integer incomplete gamma recurrence. Union bound over 9 metrics.
    x = 7 / SD_FACTOR ** 2
    tail = (math.erf(math.sqrt(x / 2)) - math.exp(-x / 2) * math.sqrt(2 * x / math.pi)
            * (1 + x / 3 + x * x / 15))
    return 9 * tail


def endpoint_probabilities(sd, pairs, direction, loss, ab_sd_factor):
    se_aa = sd * SD_FACTOR / math.sqrt(pairs)
    se_ab = se_aa * ab_sd_factor
    width_aa, width_ab = CI_WIDTH_FACTOR * se_aa, CI_WIDTH_FACTOR * se_ab
    normal = NormalDist()
    lower = math.log(PLACEBO[0]) + width_aa
    upper = math.log(PLACEBO[1]) - width_aa
    aa = max(0, normal.cdf(upper / se_aa) - normal.cdf(lower / se_aa))
    mean = math.log(1 - loss if direction == "higher" else 1 + loss)
    # exp(mean_hat)*sinh(log half-width) is the ratio-scale half-width.
    precision_upper = math.log(PRECISION / math.sinh(width_ab)) if width_ab < 700 else -math.inf
    if direction == "higher":
        lo = math.log(1 - EFFECT) + width_ab
        hi = precision_upper
        ab = max(0, normal.cdf((hi - mean) / se_ab) - normal.cdf((lo - mean) / se_ab))
    else:
        hi = min(math.log(1 + EFFECT) - width_ab, precision_upper)
        ab = normal.cdf((hi - mean) / se_ab)
    return aa, ab


def joint_power(endpoints, pairs, loss, ab_sd_factor):
    # This union bound permits arbitrary endpoint and A/A–A/B dependence; it
    # does not estimate a fragile 9x9 covariance matrix from eight observations.
    failures = variance_miss_bound()
    for endpoint in endpoints:
        sd = max(stdev(endpoint["paired_log_ratios"]), 0.0001)
        direction = "higher" if endpoint["metric"] == "request_tok_s" else "lower"
        aa, ab = endpoint_probabilities(sd, pairs, direction, loss, ab_sd_factor)
        failures += (1 - aa) + (1 - ab)
    return max(0, 1 - failures)


def plan(evidence, proof):
    endpoints = proof["summary"]["endpoints"]
    if (proof.get("all_raw_quality_identity_gates") != "verified" or proof.get("independent_pairs") != 8
            or proof["source_sha"] != evidence["source_sha"]
            or proof["baseline_sha"] != evidence["baseline_sha"]
            or proof["configuration"] != evidence["configuration"]
            or len(endpoints) != 9 or any(len(e["paired_log_ratios"]) != 8 for e in endpoints)):
        raise ValueError("power planning requires a complete independently audited eight-pair pilot")
    scenarios = [(loss, factor) for loss in (0, .005) for factor in AB_SD_FACTORS]
    def powered(pairs):
        return min(joint_power(endpoints, pairs, *s) for s in scenarios) >= TARGET
    upper = MINIMUM_PAIRS
    while upper < 100_000 and not powered(upper):
        upper = min(upper * 2, 100_000)
    if not powered(upper):
        raise ValueError("power target exceeds the bounded planning range")
    lower = MINIMUM_PAIRS // 2
    upper //= 2
    while lower < upper:
        middle = (lower + upper) // 2
        if powered(middle * 2):
            upper = middle
        else:
            lower = middle + 1
    pairs = lower * 2
    runs = evidence["runs"]
    arm_seconds = max(r["arm_duration_s"] for r in runs)
    # Final-only phase diagnostics add 9 warmups and 9 measured responses.
    # Twice the measured client window allows a full-length warmup for each.
    phase_seconds = max(2 * sum(s["e2e_ms"] for s in r["samples"]["samples"]) / 1000 for r in runs)
    reserve_seconds = 3600 + 600  # both source builds, setup, upload and cleanup
    duration = reserve_seconds + 4 * pairs * (arm_seconds + phase_seconds)
    return {"status": "heuristic_only" if duration <= 14400 else "lease_shortfall",
            "method": "fixed-width-proxy-v1", "eligible_for_registration": False,
            "configuration": evidence["configuration"], "pilot_source_sha": evidence["source_sha"],
            "baseline_sha": evidence["baseline_sha"], "pairs_per_phase": pairs,
            "total_fresh_arms": pairs * 4, "estimated_duration_s": duration,
            "maximum_duration_s": 14400, "max_usd": 0,
            "arm_duration_upper_s": arm_seconds, "phase_diagnostic_allowance_s": phase_seconds,
            "setup_build_upload_reserve_s": reserve_seconds,
            "scenarios": [{"candidate_loss": loss, "ab_sd_factor": factor,
                           "fixed_width_proxy_score": joint_power(endpoints, pairs, loss, factor)}
                          for loss, factor in scenarios],
            "pilot_variance_miss_union_bound": variance_miss_bound(),
            "sd_upper_factor": SD_FACTOR, "ci_width_planning_factor": CI_WIDTH_FACTOR,
            "minimum_log_sd": 0.0001, "minimum_pairs": MINIMUM_PAIRS,
            "assumptions": ["Eight independent Gaussian pilot log ratios per endpoint",
                            "Fresh final pairs follow that normal model within the inflated SD envelopes",
                            "Final CI log half-width planning proxy is 2.5*SD/sqrt(pairs)",
                            "No endpoint dependence assumption: failures are added by union bound",
                            "A/A centered at parity; A/B parity and 0.5% loss both required",
                            "Normal model is an estimate, not proof of power under heavy tails or serial drift"],
            "sources": ["https://www.itl.nist.gov/div898/handbook/prc/section2/prc231.htm",
                        "InferenceKit benchmarking references/statistics.md round-sizing heuristic"],
            "independent_endpoint_vectors": endpoints,
            "acquisition_permission": "Freeze count/analysis/placement policy before fresh final acquisition; a lease shortfall forbids dispatch"}
