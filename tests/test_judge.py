"""Judging layer: every check driven to pass, warn and fail on synthetic input."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import pdist, squareform

from ecotrajpy import Verdict, define_trajectories, diagnostics, null_test
from ecotrajpy import judge

ROOT = Path(__file__).resolve().parents[1]


def walk(T=62, p=6, seed=0):
    return np.cumsum(np.random.default_rng(seed).normal(size=(T, p)), axis=0)


def comp(T=62, p=6, seed=0):
    return np.random.default_rng(seed).dirichlet(np.ones(p) * 20, size=T)


def check(v, name):
    return v.check(name).verdict


def dup_steps(n):
    C = walk()
    for i in range(1, n + 1):
        C[i] = C[i - 1]
    return C


def collinear_some():
    C = walk()
    C[10:15] = C[10] + np.arange(5)[:, None] * (C[11] - C[10])
    return C


def line():
    t = np.arange(62.0)[:, None]
    return t * np.ones((1, 6)) + np.random.default_rng(0).normal(size=(62, 6)) * 1e-12


def revisit():
    C = walk()
    C[30] = C[5]
    return C


def nonmetric_d():
    return squareform(pdist(walk(20, 3, 1)) ** 2)


CASES = [
    # (check name, kwargs for diagnostics, expected verdict)
    ("power", dict(C=walk(62, 14)), "pass"),
    ("power", dict(C=walk(62, 10)), "pass"),          # interpolated D
    ("power", dict(C=walk(62, 3)), "warn"),           # D outside 6-14
    ("power", dict(C=walk(50, 6)), "warn"),           # 40 <= T < 62
    ("power", dict(C=walk(30, 6)), "fail"),           # T < 40
    ("finite", dict(C=walk()), "pass"),
    ("finite", dict(C=np.where(np.arange(62)[:, None] == 3, np.nan, walk())), "fail"),
    ("zeros", dict(C=comp(), kind="composition"), "pass"),
    ("zeros", dict(C=np.where(np.arange(6) == 0, 1e-9, comp()), kind="composition"), "warn"),
    ("zeros", dict(C=np.where(np.arange(6) == 0, 0.0, comp()), kind="composition"), "fail"),
    ("constant", dict(C=walk()), "pass"),
    ("constant", dict(C=walk() * 1e-12), "warn"),
    ("constant", dict(C=np.ones((62, 6))), "fail"),
    ("zero_steps", dict(C=walk()), "pass"),
    ("zero_steps", dict(C=dup_steps(2)), "warn"),
    ("zero_steps", dict(C=dup_steps(20)), "fail"),
    ("revisits", dict(C=walk()), "pass"),
    ("revisits", dict(C=revisit()), "warn"),
    ("collinear", dict(C=walk()), "pass"),
    ("collinear", dict(C=collinear_some()), "warn"),
    ("collinear", dict(C=line()), "fail"),
    ("metric", dict(C=walk()), "pass"),
    ("metric", dict(C=squareform(pdist(walk(62, 6))), kind="distance"), "pass"),
    ("metric", dict(C=nonmetric_d(), kind="distance", D=6), "warn"),
]


@pytest.mark.parametrize("name,kw,expected", CASES,
                         ids=[f"{n}-{e}-{i}" for i, (n, _, e) in enumerate(CASES)])
def test_check_levels(name, kw, expected):
    v = diagnostics(**kw)
    assert check(v, name) == expected
    # the overall verdict is never better than any single check
    rank = {"pass": 0, "warn": 1, "fail": 2}
    assert rank[v.verdict] == max(rank[c.verdict] for c in v.checks)


def test_metric_check_has_no_fail_level_and_nonmetric_names_deviations():
    v = diagnostics(nonmetric_d(), kind="distance", D=6)
    assert "known_deviations" in v.check("metric").reason


def test_pass_reason_quotes_min_detectable_swap():
    v = diagnostics(walk(62, 14))
    assert v.verdict == "pass" and "0.075" in v.reason
    assert "0.1" in diagnostics(walk(62, 6)).reason
    assert "interpolated" in diagnostics(walk(62, 10)).check("power").reason
    assert "nearest D" in diagnostics(walk(62, 3)).check("power").reason


def test_t_below_40_reason_and_t_between():
    assert "below the smallest T" in diagnostics(walk(30, 6)).check("power").reason
    assert "0.075 at D = 14" in diagnostics(walk(50, 6)).check("power").reason


def test_worst_of_and_str_dict():
    v = diagnostics(np.ones((62, 6)))
    assert v.verdict == "fail" and str(v).startswith("FAIL: ")
    d = v.to_dict()
    assert d["verdict"] == "fail" and {c["name"] for c in d["checks"]} >= {"constant", "power"}
    json.dumps(d, default=float)
    assert Verdict.from_checks([]).verdict == "pass"


def test_too_few_points_and_nonfinite_distance():
    assert diagnostics(walk(2, 3)).verdict == "fail"
    d = squareform(pdist(walk(62, 6)))
    d[0, 1] = d[1, 0] = np.inf
    assert check(diagnostics(d, kind="distance"), "finite") == "fail"


def test_trajectories_input():
    C = walk(62, 6)
    x = define_trajectories.from_coords(C, ["a"] * 62)
    assert diagnostics(x).verdict == diagnostics(C).verdict
    two = define_trajectories.from_coords(np.vstack([C, C + 1]), ["a"] * 62 + ["b"] * 62)
    with pytest.raises(ValueError):
        diagnostics(two)
    assert diagnostics(two, site="b").verdict == diagnostics(C).verdict


# --- null_test ----------------------------------------------------------------
def trending(T=62, p=6, seed=0, drift=0.8):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(size=(T, p)) * 0.3 + drift * np.ones(p) / np.sqrt(p), axis=0)


def test_null_test_pass_significant():
    r = null_test(trending(), nsim=199, rng=1)
    assert r.p_value <= 0.05 and r.significant and r.verdict.verdict == "pass"
    assert r["stat"] == r.stat and len(r.null) == 199
    assert "PASS" in str(r)


def test_null_test_pass_not_significant():
    # a random walk has no persistence beyond the null; verdict judges the test, not significance
    for seed in range(10):
        r = null_test(walk(62, 6, seed), nsim=199, rng=seed)
        if r.p_value > 0.10:
            assert not r.significant and r.verdict.verdict == "pass"
            return
    pytest.fail("no non-significant draw found")


def test_null_test_warn_borderline_p(monkeypatch):
    fake = lambda C, nsim, rng: dict(stat=0.5, p_value=0.07, null=np.linspace(0, 0.6, 199))
    monkeypatch.setattr(judge, "signflip_test", fake)
    r = null_test(walk(), nsim=199)
    assert r.verdict.verdict == "warn" and not r.significant
    assert "borderline" in r.verdict.reason


def test_null_test_warn_significant_but_diagnostics_warn():
    r = null_test(trending(T=50), nsim=199, rng=1)   # 40 <= T < 62: power warn
    assert r.significant and r.diagnostics.verdict == "warn" and r.verdict.verdict == "warn"


def test_null_test_warn_coarse_resolution():
    r = null_test(trending(), nsim=49, rng=1)
    assert r.verdict.verdict == "warn" and "coarse" in r.verdict.reason


def test_null_test_fail_resolution():
    r = null_test(trending(), nsim=9, rng=1)
    assert r.verdict.verdict == "fail" and "resolution" in r.verdict.reason


def test_null_test_fail_diagnostics():
    r = null_test(walk(30, 6), nsim=99, rng=1)       # T < 40
    assert r.diagnostics.verdict == "fail" and r.verdict.verdict == "fail"
    assert "power" in r.verdict.reason


def test_null_test_fail_composition_with_zero_not_run():
    X = comp()
    X[3, 2] = 0.0
    r = null_test(X, kind="composition", nsim=99)
    assert r.verdict.verdict == "fail" and np.isnan(r.p_value) and not r.significant


def test_null_test_composition_and_fast_match():
    X = comp(62, 6, 4)
    a = null_test(X, kind="composition", nsim=99, rng=3)
    assert a.verdict.verdict in ("pass", "warn")
    pytest.importorskip("numba")
    b = null_test(X, kind="composition", nsim=99, rng=3, fast=True)
    assert abs(a.stat - b.stat) < 1e-9


def test_null_test_null_finite_levels(monkeypatch):
    def run(nan_count):
        null = np.linspace(0, 0.6, 1000)
        null[:nan_count] = np.nan
        monkeypatch.setattr(judge, "signflip_test", lambda C, nsim, rng: dict(stat=0.9, p_value=0.001, null=null))
        return null_test(walk(), nsim=1000).verdict.check("null_finite").verdict
    assert run(0) == "pass" and run(5) == "warn" and run(50) == "fail"


def test_null_test_rejects_distance_input():
    with pytest.raises(ValueError):
        null_test(squareform(pdist(walk())), kind="distance")


# --- constants vs the P2 results ----------------------------------------------
def test_embedded_constants_match_p2_summary():
    s = json.loads((ROOT / "research/results/p2_summary.json").read_text())
    assert judge.MIN_DETECTABLE_SWAP_T62 == {int(k): v for k, v in s["min_detectable_a_T62"].items()}
    assert judge.MIN_DETECTABLE_SWAP_T62 == {14: 0.075, 6: 0.10}
    assert judge.SIZE_CHECK_D6 == {int(k): v for k, v in s["size_check_D6"].items()}
    assert judge.SIZE_CHECK_D6 == {40: 0.051, 62: 0.042}
    for c in s["cells"].values():
        if c["scenario"] == "ii":
            assert judge.P1_POWER[c["D"]][c["T"]][c["a"]] == c["P1"]["rate"]
    # the minimum detectable swap is the smallest grid a with power >= 0.80 at T = 62
    for D in (14, 6):
        assert judge._grid_min_a(D, 62) == judge.MIN_DETECTABLE_SWAP_T62[D]
