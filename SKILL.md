---
name: ecotrajpy
description: Run and judge Ecological Trajectory Analysis in Python (path length, angles, directionality, convergence, sign-flip null) with pass/warn/fail verdicts on whether the result can be trusted. Use for one ordered path of states (surveys) in coordinate, composition or distance form.
---

# ecotrajpy

Status: written in this repository for agents. It has **not** been promoted
into analysis-skills; no `APPROVAL.md` from Jared exists. Treat it as a local
skill only.

## When to use

You have one ordered sequence of states (T surveys x p variables, or a
distance matrix) and want its path metrics and a test of whether it is more
directional than random, with a statement of whether the test is reliable.
T >= 62 surveys is the range with a measured power curve.

## The call

```python
import numpy as np
from ecotrajpy import clr, diagnostics, null_test, define_trajectories, trajectory_lengths

C = clr(shares)                              # shares: (T, p) strictly positive; or kind="composition"
diag = diagnostics(C)                        # Verdict: pass / warn / fail + reasons
res = null_test(C, nsim=999, rng=1)          # stat, p_value, null, significant, verdict
x = define_trajectories.from_coords(C, ["s"] * len(C))
trajectory_lengths(x)                        # other metrics: trajectory_angles, trajectory_directionality, ...
```

## How to judge

- Read `res.verdict` first, then `res.significant`. `pass` means the p-value
  can be taken at face value; it does not mean significant.
- `warn`: quote the reason with the result. Low power means a non-significant
  result is weak evidence.
- `fail`: do not report the p-value; fix the input (zeros, NaN, T < 40, a path
  that does not move or is a straight line) or get more data.
- Minimum detectable swap at T = 62: 0.075 at D = 14, 0.10 at D = 6; size 0.051
  (T = 40) and 0.042 (T = 62). Details: `docs/HOW_TO_JUDGE.md`.

## When not to use

Fewer than 40 surveys; many trajectories in one test; cyclical or seasonal
steps; non-metric distances when exact agreement with R ecotraj is required
(20 documented floating-point deviations); forecasting. Do not add learned
models; this package is classical trajectory analysis. Only synthetic data
belongs in this repository.
