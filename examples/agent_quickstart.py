import numpy as np
from ecotrajpy import clr, diagnostics, null_test, define_trajectories, trajectory_lengths

rng = np.random.default_rng(0)  # synthetic: 62 surveys of a 6-part composition
shares = rng.dirichlet(np.ones(6) * 30, size=62)
C = clr(shares)
print("diagnostics:", diagnostics(C))
res = null_test(C, nsim=199, rng=1)
print("null_test:", res)
x = define_trajectories.from_coords(C, ["s"] * 62)
print("path length:", float(trajectory_lengths(x)["Path"].iloc[0]))
print("verdict:", res.verdict.verdict)
