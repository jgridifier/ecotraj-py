# How to judge a trajectory result

`ecotrajpy.diagnostics` and `ecotrajpy.null_test` return a **verdict**:
`pass`, `warn` or `fail`, with a reason per check. The verdict answers "can I
trust this analysis?", not "is the effect real?".

```python
from ecotrajpy import clr, diagnostics, null_test
C = clr(shares)                      # (T, p) clr coordinates; or pass shares with kind="composition"
print(diagnostics(C))                # PASS / WARN / FAIL with reasons
res = null_test(C, nsim=999, rng=1)  # sign-flip test of directionality
res.verdict, res.significant, res.p_value
```

## What the three levels mean

| level | meaning | what to do |
|---|---|---|
| `pass` | Inputs are sound, the sample size is inside the range the power study covered, and the p-value can be read at face value. | Report the result. |
| `warn` | The result is usable with a stated caveat (low power, borderline p, coarse resolution, zeros near the floor, collinear stretches, non-metric distances). | Report it with the reason quoted; do not call a non-significant result "no effect". |
| `fail` | The test cannot be trusted (too few points, NaN/inf, zeros in compositions, a path that does not move or is a straight line, too few sign draws). | Do not use the p-value. Fix the input or collect more data. |

`null_test` keeps **trust and significance apart**. `verdict` judges the test.
`significant` is `p_value <= 0.05`. A clean, adequately powered test that finds
nothing is `pass` with `significant=False`. A significant result with
`warn` diagnostics is `warn`. Worst-of aggregation: one failing check fails the verdict.
A non-significant result under a `warn` for low power also stays `warn`, because
it is weak evidence of absence.

## The checks

| check | pass | warn | fail |
|---|---|---|---|
| `power` | T >= 62 and D in 6-14 | 40 <= T < 62, or D outside 6-14 | T < 40 |
| `finite` | no NaN/inf | | any NaN/inf |
| `zeros` (compositions) | all parts > 0 | a part below 1e-4 of its row | any part <= 0 (log undefined) |
| `constant` | path moves | path length at rounding level | all points identical |
| `zero_steps` | none | up to 10% of steps have zero length | more than 10% |
| `revisits` | none | non-consecutive points coincide (angles there are NaN and are dropped) | |
| `collinear` | none | some consecutive triplets have angle ~0 or ~180 degrees | more than half do |
| `metric` | Euclidean coordinates, or distances satisfy the triangle inequality | non-metric distances (squared-Euclidean, Bray-Curtis) | |

`null_test` adds `resolution` (warn below 99 sign draws, fail below 19, where
p cannot reach 0.05), `null_finite` (warn up to 1% NaN null statistics, fail
above) and `p_value` (warn when 0.05 < p <= 0.10).

## Minimum data size (from the P2 power study)

Source: `research/results/P2_RESULTS.md` and `p2_summary.json`
(R = 1,000 replications per cell, B = 199 sign draws, pre-registered).

- **Size:** at D = 6 under the null the rejection rate is **0.051 at T = 40** and
  **0.042 at T = 62** (band 0.030-0.070): the test does not over-reject.
- **Minimum detectable swap** (smallest planted drift `a` with power >= 0.80) at
  **T = 62: 0.075 at D = 14, 0.10 at D = 6.** At T = 40 only D = 14 reaches 0.80
  (a = 0.10; power 0.924); at D = 6 power at a = 0.10 is 0.619.
- Between D = 6 and 14 `diagnostics` interpolates linearly and says so. Outside it
  uses the nearest D and warns. For T > 62 it quotes the T = 62 value (power
  should be no lower; it was not measured). T < 40 is a `fail`; 40 <= T < 62 is a `warn`.

![P1 power against planted swap a, by D and T](assets/judge-power.png)

Caveat: the study measured the Extension 2 sign-flip path test (P1), not the plain
directionality statistic. It is the nearest measured evidence for the same
sign-flip family; a swap smaller than the minimum detectable value can be present
and missed.

## Which null to read

Read `res.null` and `res.p_value`: the sign-flip null flips the sign of each step
independently. It keeps step lengths and destroys persistence of direction, so
it asks "is this path more directional than a random-direction path with the
same steps?". `p = (1 + #{null >= stat}) / (1 + nsim)`. It is a one-sided test
for persistence, not for drift size, level shifts or cycles. Plot the null with the
observed statistic before quoting a p-value (figures below are real output of
`python examples/make_figures.py`, synthetic data):

![Sign-flip null with the observed directionality](assets/judge-null.png)

## Failure modes

- **Zeros in compositions:** clr is undefined. Replace zeros before the transform;
  the choice of replacement changes near-zero parts a lot.
- **Duplicate or stationary points:** zero steps add nothing to the null and
  shrink the effective T. Remove repeated rows.
- **Collinear stretches / 1-D data:** angles are 0 or 180 and decided by rounding.
  ecotrajpy matches R here (fixtures in `tests/fixtures/collinear_cases.json`), but
  directionality carries little information.
- **Non-metric distances:** the local triangle correction can make triplets
  exactly collinear, and ecotraj's output there depends on floating-point operation
  order. The 20 documented deviations (`tests/known_deviations.json`,
  `docs/PARITY.md`) are of this kind. Do not expect bit-level agreement; use
  Euclidean (or clr) coordinates where you can.
- **Too few sign draws:** `nsim < 99` gives a coarse p.
- **Autocorrelated or irregularly spaced surveys:** not checked. The sign-flip
  null assumes steps are exchangeable in sign.

## When not to use it

- Fewer than 40 surveys per trajectory (verdict `fail`).
- Several trajectories at once: `null_test` takes one path; run it per trajectory
  and correct for multiple tests yourself.
- Strong seasonality or cycles in the steps (sign symmetry is then wrong).
- When you need a forecast or a learned model: this is classical trajectory
  analysis only.
- As proof of absence: a `pass` with `significant=False` below the minimum
  detectable swap says nothing about small effects.
