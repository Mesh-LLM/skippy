#!/usr/bin/env python3
"""Numerical audit of the prospective interval; never power/admission evidence."""

import argparse
import math
from pathlib import Path

import numpy as np

from lib.ci_artifacts import write_json
from lib.inference_client_decision import INTERVAL_METHOD, critical_value, paired_interval


def integrated_cdf(critical, df):
    # Independent from the production trigonometric recurrence.
    steps = 65_536
    dx = critical / steps
    constant = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    def density(x):
        return constant * (1 + x * x / df) ** (-(df + 1) / 2)
    integral = dx / 3 * (density(0) + density(critical)
                         + 4 * sum(density((2 * i + 1) * dx) for i in range(steps // 2))
                         + 2 * sum(density(2 * i * dx) for i in range(1, steps // 2)))
    return .5 + integral


def audit():
    if np.__version__ != "2.2.6":
        raise ValueError("interval audit requires pinned NumPy 2.2.6")
    trials = 200_000
    results = []
    for pairs in (16, 20, 24):
        size, df = pairs // 2, pairs // 2 - 1
        critical = critical_value(df)
        cdf = integrated_cdf(critical, df)
        if cdf < .975 - 1e-14 or integrated_cdf(critical - 1e-6, df) > .975 + 1e-14:
            raise ValueError("critical value disagrees with independent density integration")
        rng = np.random.Generator(np.random.PCG64(20261130 + pairs))
        values = rng.standard_normal((2, size, trials))
        means, variances = values.mean(axis=1), values.var(axis=1, ddof=1)
        scenarios = []
        max_error = 0
        for a, b in ((0, 1), (1, 0), (1, 1), (1, 2), (1, 4), (1, 10), (1, 100)):
            center = (a * means[0] + b * means[1]) / 2
            half = critical * np.sqrt((a * a * variances[0] + b * b * variances[1]) / (4 * size))
            # Cross-check the simulated decision against the scalar production
            # procedure, including the real AB/BA ordering and exponentiation.
            for i in range(16):
                logs = [float(value) for pair in zip(a * values[0, :, i], b * values[1, :, i]) for value in pair]
                scalar = paired_interval(logs)
                expected = [center[i] - half[i], center[i] + half[i]]
                error = max(abs(math.log(v) - want) for v, want in zip(scalar["ci95"], expected))
                max_error = max(max_error, error)
                if error > 1e-12:
                    raise ValueError("vector audit disagrees with scalar production interval")
            scenarios.append({"stratum_sd": [a, b], "covered": int(np.count_nonzero(np.abs(center) <= half)),
                              "upper_below_truth": int(np.count_nonzero(center + half < 0)),
                              "lower_above_truth": int(np.count_nonzero(center - half > 0))})
        results.append({"pairs": pairs, "df": df, "critical": critical, "independent_cdf": cdf,
                        "trials": trials, "scalar_log_bound_max_error": float(max_error), "scenarios": scenarios})
    return {"scope": "Numerical interval audit only; no performance/power/admission claim",
            "method": INTERVAL_METHOD, "numpy": np.__version__, "rng": "PCG64; seed=20261130+pairs",
            "assumptions": "Independent Gaussian order strata; unequal variances; no drift/heavy-tail claim",
            "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit()
    write_json(args.output, result)
    print(f'{result["method"]}: independent numerical checks completed; not qualification or admission evidence')


if __name__ == "__main__":
    main()
