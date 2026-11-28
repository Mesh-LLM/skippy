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
At an adverse non-regression boundary, a false pass requires the corresponding
one-sided error; its probability is at most 2.5% under the model. If any of the
nine endpoints violates its margin, a false all-endpoint claim must pass that
endpoint, so the all-pass rule inherits this bound regardless of endpoint
dependence. This does not give simultaneous 95% coverage to the displayed CIs.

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
implementation uses upward-rounded six-decimal constants: `2.364625`,
`2.262158`, `2.200986` for df 7, 9 and 11 respectively. The independent density
audit checks that the exact critical lies between each stored value minus one
micro-unit and the stored value. Small offline fixtures also have verified
criticals for df 1, 2 and 3. Unsupported counts fail before acquisition; a new
count requires an explicitly verified critical. The workload schedule still has
its own fixed random seed; interval inference no longer uses bootstrap randomness.

## Analytic futility screen

`just inference-client-futility PILOT OUTPUT` reconstructs the historical pooled
within-order SD from all nine endpoints of the audited eight-pair sizing pilot,
then applies the declared 3x equal-variance Gaussian sensitivity. It reconstructs
the complete four-hour lease count grid from observed arm durations and the
historical diagnostic allowance. It cannot authorize acquisition.

Because the v3 interval contains its estimate, A/A calibration necessarily
requires `log(.99) <= estimated_mu <= log(1.01)`, even granting a zero-width CI.
At common within-order model SD `sigma` and total count `n`, its probability is

```
Phi(log(1.01)*sqrt(n)/sigma) - Phi(log(.99)*sqrt(n)/sigma)
```

This is an upper bound on the complete A/A gate and hence on all-endpoint joint
power. The largest historical lease-feasible counts give bounds of about 30.31%
for standalone (24 pairs, model SD 0.125783) and 17.93% for split (16 pairs, model
SD 0.176514). Smaller counts give smaller necessary-event
probabilities, so none can meet 90% joint power under that sensitivity. These are
conditional analytic diagnostics, not a measured regression or a confidence
statement about the true runtime variance. A heterogeneous envelope containing
this parameter point cannot establish robust power. A count surviving this
screen would still need full joint-power validation and authenticated replay.
