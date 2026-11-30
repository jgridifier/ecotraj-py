"""Write small PNGs of real output into docs/assets/ (needs matplotlib; not a package dependency).

    python examples/make_figures.py [out_dir]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ecotrajpy import clr, diagnostics, null_test

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, ACCENT, GREY = "#222222", "#666666", "#0f766e", "#b8bec4"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def null_figure(out):
    """Synthetic 62-survey, 6-part composition with a persistent drift; real null_test output."""
    rng = np.random.default_rng(7)
    logits = np.cumsum(rng.normal(0, 0.12, (62, 6)) + np.linspace(0.04, -0.04, 6), axis=0)
    X = np.exp(logits)
    X /= X.sum(axis=1, keepdims=True)
    res = null_test(clr(X), nsim=999, rng=1)
    fig, ax = plt.subplots(figsize=(5.2, 3.0), dpi=100)
    ax.hist(res.null, bins=30, color=GREY, edgecolor="white", linewidth=0.5)
    ax.axvline(res.stat, color=ACCENT, lw=2)
    ax.text(res.stat, ax.get_ylim()[1] * 0.95, f" observed {res.stat:.2f}\n p = {res.p_value:.3f}",
            color=INK, fontsize=8, va="top", ha="right" if res.stat > np.mean(res.null) else "left")
    ax.set_xlabel("directionality under the sign-flip null")
    ax.set_ylabel("draws")
    ax.set_title(f"verdict: {res.verdict.verdict}, significant: {res.significant}", fontsize=9, color=INK, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(out, diagnostics(clr(X)).verdict)


def power_figure(out):
    s = json.loads((ROOT / "research/results/p2_summary.json").read_text())
    fig, ax = plt.subplots(figsize=(5.2, 3.0), dpi=100)
    styles = {(14, 62): (ACCENT, "-"), (14, 40): (ACCENT, "--"), (6, 62): (MUTED, "-"), (6, 40): (MUTED, "--")}
    for (D, T), (col, ls) in styles.items():
        pts = sorted((c["a"], c["P1"]["rate"]) for c in s["cells"].values()
                     if c["scenario"] == "ii" and c["D"] == D and c["T"] == T)
        ax.plot(*zip(*pts), color=col, ls=ls, lw=2, marker="o", ms=4, label=f"D = {D}, T = {T}")
    ax.axhline(0.8, color=GREY, lw=1)
    ax.text(0.0255, 0.82, "power 0.80", fontsize=8, color=MUTED)
    ax.set_xlabel("planted swap a")
    ax.set_ylabel("power (P1)")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "assets"
    out.mkdir(parents=True, exist_ok=True)
    null_figure(out / "judge-null.png")
    power_figure(out / "judge-power.png")
