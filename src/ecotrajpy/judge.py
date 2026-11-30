"""Judging layer: is this trajectory analysable, and can its null test be trusted?

``diagnostics`` runs cheap input checks and returns a :class:`Verdict`
(``pass`` / ``warn`` / ``fail`` with a reason per check). ``null_test`` wraps
:func:`ecotrajpy.signflip_test` and adds a verdict about whether the *test* can
be trusted, plus a separate ``significant`` flag. See ``docs/HOW_TO_JUDGE.md``.

The power constants below are copied from ``research/results/p2_summary.json``
(P2 study, Extension 2 sign-flip path test, R = 1,000 per cell); the package
does not read that file at run time. ``tests/test_judge.py`` asserts the copies
still match it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial.distance import pdist, squareform

from .core import Trajectories, angle_from_distances, is_metric
from .compositional import clr
from .nulls import signflip_test

PASS, WARN, FAIL = "pass", "warn", "fail"
_RANK = {PASS: 0, WARN: 1, FAIL: 2}

# --- constants copied from research/results/p2_summary.json (P2 study) -------
#: Smallest planted-swap drift ``a`` with P1 power >= 0.80 at T = 62, by D.
MIN_DETECTABLE_SWAP_T62 = {14: 0.075, 6: 0.10}
#: P1 rejection rate under the null (scenario i, D = 6) by T; band [0.030, 0.070].
SIZE_CHECK_D6 = {40: 0.051, 62: 0.042}
#: P1 power by D, T and swap a (scenario ii).
P1_POWER = {
    14: {40: {0.025: 0.095, 0.05: 0.303, 0.075: 0.671, 0.1: 0.924},
         62: {0.025: 0.147, 0.05: 0.495, 0.075: 0.9, 0.1: 0.997}},
    6: {40: {0.025: 0.085, 0.05: 0.187, 0.075: 0.423, 0.1: 0.619},
        62: {0.025: 0.088, 0.05: 0.281, 0.075: 0.614, 0.1: 0.879}},
}
T_MIN, T_FULL = 40, 62        # smallest T studied; T at which min detectable swap is defined
D_MIN, D_MAX = 6, 14          # range of D studied
TARGET_POWER = 0.80

# --- thresholds ---------------------------------------------------------------
ZERO_STEP_REL = 1e-12         # step <= this * longest step counts as zero-length
ZERO_STEP_WARN_FRAC = 0.10    # more than this share of zero steps -> fail
COLLINEAR_DEG = 1e-5          # angle within this of 0 or 180 degrees = collinear
COLLINEAR_FAIL_FRAC = 0.5     # more than this share of collinear triplets -> fail
NEAR_ZERO_SHARE = 1e-4        # composition part below this share of its row -> warn
NEAR_CONSTANT_REL = 1e-8      # path length below this * max(1, scale) -> warn
METRIC_TOL = 1e-9
NSIM_FAIL, NSIM_WARN = 19, 99  # fewer sign draws than this: cannot reach 0.05 / coarse


@dataclass(frozen=True)
class Check:
    """One named check: ``verdict`` in {"pass", "warn", "fail"}, a reason, and a number."""

    name: str
    verdict: str
    reason: str
    value: Any = None

    def to_dict(self) -> dict:
        return dict(name=self.name, verdict=self.verdict, reason=self.reason, value=self.value)


@dataclass(frozen=True)
class Verdict:
    """Worst-of aggregation of checks. ``verdict`` is "pass", "warn" or "fail"."""

    verdict: str
    reason: str
    checks: list = field(default_factory=list)

    @classmethod
    def from_checks(cls, checks) -> "Verdict":
        checks = list(checks)
        worst = max((c.verdict for c in checks), key=_RANK.__getitem__, default=PASS)
        if worst == PASS:
            reason = "all checks passed"
            power = next((c for c in checks if c.name == "power"), None)
            if power is not None:
                reason += f"; power: {power.reason}"
        else:
            reason = "; ".join(f"{c.name}: {c.reason}" for c in checks if c.verdict == worst)
        return cls(worst, reason, checks)

    @property
    def passed(self) -> bool:
        return self.verdict == PASS

    def check(self, name: str) -> Check:
        for c in self.checks:
            if c.name == name:
                return c
        raise KeyError(name)

    def to_dict(self) -> dict:
        return dict(verdict=self.verdict, reason=self.reason,
                    checks=[c.to_dict() for c in self.checks])

    def __str__(self) -> str:
        return f"{self.verdict.upper()}: {self.reason}"


# --- power --------------------------------------------------------------------
def _nearest_D(D):
    return min(P1_POWER, key=lambda k: abs(k - D))


def _grid_min_a(D, T):
    for a, power in sorted(P1_POWER[D][T].items()):
        if power >= TARGET_POWER:
            return a
    return None


def min_detectable_swap(T, D=None):
    """Minimum detectable swap ``a`` (P1 power >= 0.80) and how it was obtained.

    Defined for T >= 62: linear interpolation in D between D = 6 and D = 14
    (nearest D outside that range, or the larger of the two when D is None).
    Returns ``(a, note)``; ``a`` is None when T < 62 (not established).
    """
    if T < T_FULL:
        return None, "not established below T = 62"
    if D is None:
        return max(MIN_DETECTABLE_SWAP_T62.values()), "D unknown: the larger value (D = 6)"
    if D in MIN_DETECTABLE_SWAP_T62:
        return MIN_DETECTABLE_SWAP_T62[D], f"measured at D = {D}"
    if D_MIN < D < D_MAX:
        a = float(np.interp(D, [D_MIN, D_MAX], [MIN_DETECTABLE_SWAP_T62[D_MIN], MIN_DETECTABLE_SWAP_T62[D_MAX]]))
        return a, f"linearly interpolated in D between 6 and 14 for D = {D}"
    near = _nearest_D(D)
    return MIN_DETECTABLE_SWAP_T62[near], f"D = {D} is outside the studied 6-14; nearest D = {near} used"


def _check_power(T, D) -> Check:
    size = f"size {SIZE_CHECK_D6[T_FULL]:.3f} at T = 62, {SIZE_CHECK_D6[T_MIN]:.3f} at T = 40"
    if T < T_MIN:
        return Check("power", FAIL, f"T = {T} is below the smallest T studied ({T_MIN}); size and power are unverified", T)
    if T < T_FULL:
        if D is None:
            lo = {d: _grid_min_a(d, T_MIN) for d in P1_POWER}
        else:
            near = _nearest_D(D)
            lo = {near: _grid_min_a(near, T_MIN)}
        txt = ", ".join(f"D = {d}: " + (f"a = {a}" if a is not None else "none <= 0.10") for d, a in sorted(lo.items()))
        return Check("power", WARN,
                     f"T = {T} lies between the studied T = 40 and T = 62; the minimum detectable swap is only "
                     f"established at T = 62 (0.075 at D = 14, 0.10 at D = 6). At T = 40 the grid gives {txt} "
                     f"(power >= 0.80); {size}. A non-significant result is weak evidence", T)
    a, note = min_detectable_swap(T, D)
    reason = f"T = {T}: minimum detectable swap a = {a:.3g} ({note}); {size}"
    if D is not None and not (D_MIN <= D <= D_MAX):
        return Check("power", WARN, reason, a)
    return Check("power", PASS, reason, a)


# --- input handling -----------------------------------------------------------
def _resolve(C, kind, site):
    """Return (coords or None, composition or None, distance matrix, D)."""
    if isinstance(C, Trajectories):
        names = C.names
        if site is None:
            if len(names) != 1:
                raise ValueError("Trajectories with several sites: pass site=<name>")
            site = names[0]
        idx = C.index(site)
        return None, None, C.d[np.ix_(idx, idx)], None
    A = np.asarray(C, dtype=float)
    if kind == "distance":
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("kind='distance' needs a square (T, T) distance matrix")
        return None, None, A, None
    if kind not in ("coords", "composition"):
        raise ValueError("kind must be 'coords', 'composition' or 'distance'")
    if A.ndim != 2:
        raise ValueError("C must be a (T, p) array")
    comp = A if kind == "composition" else None
    return (None if comp is not None else A), comp, None, A.shape[1]


def diagnostics(C, kind="coords", D=None, site=None) -> Verdict:
    """Cheap checks on one trajectory; returns a :class:`Verdict` (worst-of).

    ``C`` is a ``(T, p)`` array of coordinates (``kind="coords"``, Euclidean), a
    ``(T, p)`` array of compositions (``kind="composition"``, rows are parts;
    clr is applied after the zero check), a square distance matrix
    (``kind="distance"``) or a :class:`Trajectories` (pass ``site`` when it holds
    several). ``D`` overrides the number of parts/dimensions used for the power
    check (unknown for distance input).

    Checks (names): ``shape``, ``finite``, ``zeros`` (compositions only),
    ``power`` (T and D against the P2 power study), ``constant``, ``zero_steps``,
    ``revisits``, ``collinear``, ``metric``. Full meaning: ``docs/HOW_TO_JUDGE.md``.
    """
    coords, comp, d, p = _resolve(C, kind, site)
    if D is None:
        D = p
    T = (comp if comp is not None else coords).shape[0] if d is None else d.shape[0]
    checks = []
    if T < 3:
        return Verdict.from_checks([Check("shape", FAIL, f"{T} points; at least 3 are needed for any angle", T)])

    raw = comp if comp is not None else (coords if d is None else d)
    bad = ~np.isfinite(raw)
    if bad.any():
        checks.append(Check("finite", FAIL, f"{int(bad.sum())} NaN/inf entries in the input", int(bad.sum())))
        return Verdict.from_checks(checks)
    checks.append(Check("finite", PASS, "no NaN/inf", 0))

    if comp is not None:
        nonpos = int((comp <= 0).sum())
        if nonpos:
            checks.append(Check("zeros", FAIL, f"{nonpos} zero or negative parts: log is undefined, clr is -inf/NaN; "
                                "replace zeros (e.g. a small pseudo-count) before the transform", nonpos))
            checks.append(_check_power(T, D))
            return Verdict.from_checks(checks)
        share = comp / comp.sum(axis=1, keepdims=True)
        small = int((share < NEAR_ZERO_SHARE).sum())
        if small:
            checks.append(Check("zeros", WARN, f"{small} parts below a {NEAR_ZERO_SHARE:g} share of their row: "
                                "clr is dominated by those near-zeros", small))
        else:
            checks.append(Check("zeros", PASS, "all parts strictly positive", 0))
        coords = clr(comp)
    if d is None:
        d = squareform(pdist(coords))
        scale = max(1.0, float(np.abs(coords).max()))
    else:
        scale = max(1.0, float(np.abs(d).max()))

    checks.append(_check_power(T, D))

    steps = np.array([d[t, t + 1] for t in range(T - 1)])
    path = float(steps.sum())
    longest = float(steps.max())
    if path == 0.0:
        checks.append(Check("constant", FAIL, "the trajectory never moves (all points identical)", 0.0))
        return Verdict.from_checks(checks)
    if path <= NEAR_CONSTANT_REL * scale:
        checks.append(Check("constant", WARN, f"path length {path:.3g} is at rounding level relative to scale {scale:.3g}", path))
    else:
        checks.append(Check("constant", PASS, f"path length {path:.3g}", path))

    zero = steps <= ZERO_STEP_REL * longest
    nz = int(zero.sum())
    frac = nz / len(steps)
    if nz == 0:
        checks.append(Check("zero_steps", PASS, "no zero-length steps", 0))
    elif frac <= ZERO_STEP_WARN_FRAC:
        checks.append(Check("zero_steps", WARN, f"{nz} of {len(steps)} steps have zero length (duplicate consecutive points)", nz))
    else:
        checks.append(Check("zero_steps", FAIL, f"{nz} of {len(steps)} steps have zero length "
                            f"(> {ZERO_STEP_WARN_FRAC:.0%}); the path is mostly stationary", nz))

    iu = np.triu_indices(T, k=2)
    revisit = int((d[iu] <= ZERO_STEP_REL * longest).sum())
    if revisit:
        checks.append(Check("revisits", WARN, f"{revisit} non-consecutive pairs of points coincide; angles on those "
                            "triplets are NaN and are dropped from directionality", revisit))
    else:
        checks.append(Check("revisits", PASS, "no repeated non-consecutive points", 0))

    a = d[np.arange(T - 2), np.arange(1, T - 1)]
    b = d[np.arange(1, T - 1), np.arange(2, T)]
    c = d[np.arange(T - 2), np.arange(2, T)]
    use = ~(zero[:-1] | zero[1:] | (c <= ZERO_STEP_REL * longest))
    if use.any():
        ang = np.asarray(angle_from_distances(a[use], b[use], c[use], True))
        coll = np.isnan(ang) | (ang <= COLLINEAR_DEG) | (ang >= 180 - COLLINEAR_DEG)
        nc, nt = int(coll.sum()), len(ang)
        if nc == 0:
            checks.append(Check("collinear", PASS, "no collinear consecutive triplets", 0.0))
        elif nc / nt <= COLLINEAR_FAIL_FRAC:
            checks.append(Check("collinear", WARN, f"{nc} of {nt} consecutive triplets are collinear (angle ~0 or ~180 "
                                "degrees): angle values there are decided by rounding", nc / nt))
        else:
            checks.append(Check("collinear", FAIL, f"{nc} of {nt} consecutive triplets are collinear: the path is "
                                "(almost) a straight line and directionality is decided by rounding", nc / nt))

    if kind_is_distance(C, kind):
        if is_metric(d, tol=METRIC_TOL):
            checks.append(Check("metric", PASS, "distances satisfy the triangle inequality", True))
        else:
            checks.append(Check("metric", WARN, "non-metric distances (e.g. squared-Euclidean, Bray-Curtis): after the "
                                "triangle correction some triplets become exactly collinear and ecotraj's output there "
                                "depends on floating-point operation order (the 20 documented deviations, "
                                "tests/known_deviations.json); do not expect bit-level agreement with R", False))
    else:
        checks.append(Check("metric", PASS, "Euclidean coordinates are metric", True))
    return Verdict.from_checks(checks)


def kind_is_distance(C, kind) -> bool:
    return isinstance(C, Trajectories) or kind == "distance"


# --- null test ----------------------------------------------------------------
@dataclass
class NullTestResult:
    """Sign-flip test result plus a verdict on whether the test can be trusted.

    ``verdict`` judges trustworthiness (pass = the p-value can be read at face
    value). ``significant`` (p <= alpha) is reported separately, so a clean
    non-significant test is a ``pass`` with ``significant=False``.
    """

    stat: float
    p_value: float
    null: np.ndarray
    significant: bool
    verdict: Verdict
    diagnostics: Verdict
    nsim: int
    alpha: float

    def __getitem__(self, key):  # dict-style access, like signflip_test
        return getattr(self, key)

    def to_dict(self) -> dict:
        return dict(stat=self.stat, p_value=self.p_value, null=self.null, significant=self.significant,
                    verdict=self.verdict.to_dict(), diagnostics=self.diagnostics.to_dict(),
                    nsim=self.nsim, alpha=self.alpha)

    def __str__(self) -> str:
        sig = "significant" if self.significant else "not significant"
        return f"{self.verdict}  [stat={self.stat:.4g}, p={self.p_value:.4g}, {sig} at {self.alpha}]"


def null_test(C, nsim=999, rng=None, kind="coords", D=None, site=None, alpha=0.05, fast=False) -> NullTestResult:
    """Sign-flip test of directionality with a trust verdict.

    Runs :func:`diagnostics` and :func:`ecotrajpy.signflip_test` (``fast=True``
    uses the Numba kernel). ``kind="composition"`` applies clr first.
    ``Trajectories`` / distance input is not supported (the null rebuilds paths
    from coordinates).

    ``verdict`` is the worst-of the diagnostics plus these checks:

    * ``resolution``: fail if ``nsim < 19`` (p cannot reach 0.05), warn if ``nsim < 99``.
    * ``null_finite``: warn if up to 1% of null statistics are NaN, fail above.
      NaNs never count as exceedances, which makes p too small.
    * ``p_value``: warn if ``alpha < p <= 0.10`` (borderline), else pass.

    ``pass`` = the result can be read at face value; ``warn`` = read with the
    stated caveat (low power, borderline p, coarse resolution, odd inputs);
    ``fail`` = do not use the p-value. Significance is the separate field
    ``significant`` (``p_value <= alpha``): "pass" does not mean "significant".
    If the diagnostics fail on non-finite input the test is not run
    (``stat`` and ``p_value`` are NaN).
    """
    if isinstance(C, Trajectories) or kind == "distance":
        raise ValueError("null_test needs coordinates or compositions (kind='coords' or 'composition')")
    diag = diagnostics(C, kind=kind, D=D)
    extra = []
    A = np.asarray(C, dtype=float)
    runnable = np.all(np.isfinite(A)) and (kind != "composition" or np.all(A > 0)) and A.shape[0] >= 3
    if not runnable:
        v = Verdict.from_checks(list(diag.checks))
        return NullTestResult(np.nan, np.nan, np.array([]), False, v, diag, 0, alpha)

    X = clr(A) if kind == "composition" else A
    if fast:
        from .fast import signflip_test_fast as _test
    else:
        _test = signflip_test
    res = _test(X, nsim=nsim, rng=rng)
    stat, p, null = float(res["stat"]), float(res["p_value"]), np.asarray(res["null"], dtype=float)
    nsim = len(null)

    if nsim < NSIM_FAIL:
        extra.append(Check("resolution", FAIL, f"nsim = {nsim}: the smallest attainable p is {1/(1+nsim):.3g} > 0.05", nsim))
    elif nsim < NSIM_WARN:
        extra.append(Check("resolution", WARN, f"nsim = {nsim} is coarse (smallest p {1/(1+nsim):.3g}); use >= 99, ideally 999", nsim))
    else:
        extra.append(Check("resolution", PASS, f"nsim = {nsim}", nsim))

    nan_frac = float(np.mean(~np.isfinite(null))) if nsim else 1.0
    if not np.isfinite(stat):
        extra.append(Check("null_finite", FAIL, "the observed statistic is not finite", nan_frac))
    elif nan_frac == 0:
        extra.append(Check("null_finite", PASS, "all null statistics finite", 0.0))
    elif nan_frac <= 0.01:
        extra.append(Check("null_finite", WARN, f"{nan_frac:.1%} of null statistics are NaN (never counted as exceedances)", nan_frac))
    else:
        extra.append(Check("null_finite", FAIL, f"{nan_frac:.1%} of null statistics are NaN: p is biased low", nan_frac))

    significant = bool(np.isfinite(p) and p <= alpha)
    if not np.isfinite(p):
        extra.append(Check("p_value", FAIL, "p-value is not finite", p))
    elif alpha < p <= 0.10:
        extra.append(Check("p_value", WARN, f"p = {p:.3g} is borderline (between {alpha} and 0.10)", p))
    else:
        extra.append(Check("p_value", PASS, f"p = {p:.3g}", p))
    return NullTestResult(stat, p, null, significant, Verdict.from_checks(list(diag.checks) + extra),
                          diag, nsim, alpha)
