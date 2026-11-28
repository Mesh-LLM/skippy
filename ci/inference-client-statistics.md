# Prospective client interval, v3

Final acquisition is disabled. This method replaces the unactivated v2
percentile interval prospectively. It does not change historical v1 results,
the 2% material margin, the 1% ratio half-width, or the A/A `[0.99, 1.01]` gate.
The v2 audit found undercoverage even for independent Gaussian pairs. Replaying
an interval exactly is insufficient if that interval has incorrect coverage.

## Estimator and interval

For each endpoint, retain independent candidate/main paired log ratios in the
two balanced arm-order strata AB and BA. Each stratum has `m` observations.
Nested requests contribute to one arm summary, never to the pair count.

Let `xAB`, `xBA` be the sample means and `sAB²`, `sBA²` the unbiased sample
variances. Define

```
mu = (xAB + xBA) / 2
SE = sqrt((sAB² + sBA²) / (4m))
df = m - 1
CI95 = exp(mu ± t(0.975, df) * SE)
```

This uses the minimum stratum degrees of freedom, not a pooled or approximate
Welch degrees of freedom. The t critical is deliberately conservative for
unequal unknown order variances. A constant signed order penalty cancels in
the equally weighted mean. Within-order sample variances exclude that constant.

## Coverage argument and assumptions

Assume mutually independent Gaussian paired log ratios with constant mean and
variance within each order. The two variances may differ arbitrarily. Gaussian
sample means are independent of sample variances. Write the standardized mean
error as `Z ~ Normal(0,1)`. For nonzero total variance,

```
estimated_SE² / true_SE² = w*V1 + (1-w)*V2
V1, V2 ~ chi-square(df)/df
w = sigmaAB² / (sigmaAB² + sigmaBA²)
```

For critical `c > 0`, `f(v) = 2*Phi(-c*sqrt(v))` is convex on positive `v`:
`f''(v) = c*phi(c*sqrt(v))*(1+c²*v)/(2*v**1.5) > 0`.
Jensen's inequality gives, pointwise and then in expectation,

```
E[f(w*V1 + (1-w)*V2)] <= w*E[f(V1)] + (1-w)*E[f(V2)] = 0.05
```

Thus two-sided coverage is at least 95% under those assumptions; each tail is
at most 2.5% by the same argument or symmetry. The zero-variance limit is exact.
Exponentiation preserves coverage. This is a pointwise endpoint interval;
the all-endpoint non-regression claim requires every endpoint to pass.

This proof does **not** cover serial dependence, changing arm-position effects,
common A/A bias, heavy tails, or an incorrectly modeled final acquisition cadence.
Eight historical sizing pairs do not establish those assumptions. Before any
positive admission, require fresh cadence-matched evidence, separate per-order
pilot variance envelopes, prospective drift sensitivities, modeled joint power
for the actual gate, and independently authenticated controller replay. Counts
remain unset and the power validator rejects all final acquisitions.

## Numerical verification

`just inference-client-coverage OUTPUT` uses pinned NumPy 2.2.6, 200,000 fixed-seed
Gaussian trials at each of 16, 20 and 24 pairs, and seven variance ratios including
one zero variance and 100:1 SD imbalance. It records coverage and both adverse
tail rates, cross-checks vector results against the scalar production interval,
and checks critical values using independent Simpson integration of the t density.
Simulation is a numerical audit of the implementation, not a substitute for the
coverage argument or evidence about real runtime noise. It cannot admit hardware
work or establish performance.

The [NIST t table](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3672.htm)
provides an independent rounded check of the 0.975 critical values. The production
implementation uses a trigonometric integral recurrence and bisection, requiring
only the Python standard library. The workload schedule still has its own fixed
random seed; interval inference no longer uses bootstrap randomness.
