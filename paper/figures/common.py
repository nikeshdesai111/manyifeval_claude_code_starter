"""Shared paths, loaders and small helpers for the v2 paper figures. Visual tokens come from the scientific-figures
skill (FIGURE_DESIGN.md via figkit); data come only from saved tables (FIGURE_STATISTICS.md §5)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / ".claude/skills/scientific-figures/assets"))
import figkit as fk  # noqa: E402

fk.apply_style()
TT = REPO / "results/k10_paper/test/tables"      # frozen-pipeline test tables
TB = REPO / "pilots/results_page_v2/tables"       # review / completion tables
OUT = HERE / "outputs"
G = fk.MODELS
C = fk.C


def read(name, where="tb"):
    return pd.read_csv((TB if where == "tb" else TT) / name)


def assert_ci(df, e, lo, hi, what):
    bad = (df[e] < df[lo] - 1e-9) | (df[e] > df[hi] + 1e-9)
    assert not bad.any(), f"{what}: {int(bad.sum())} estimates outside their interval"


def mn(s):
    """True minus signs in annotation text."""
    return str(s).replace("-", "−")


def dodge(i, n=3, step=None):
    step = fk.T["spacing"]["model_offset"] if step is None else step
    return (i - (n - 1) / 2) * step


def type_rows(ax, df, value, lo, hi, sig=None, order=None, xlabel="", zero=True, labels=True):
    """Horizontal per-type dot plot in the fixed type order, models dodged, filled = significant (if sig given)."""
    order = order or fk.type_order(df.type_id)
    for gi, g in enumerate(G):
        d = df[df.generator == g].set_index("type_id").reindex(order)
        for yi, (_, r) in enumerate(d.iterrows()):
            if pd.isna(r[value]):
                continue
            filled = True if sig is None else bool(r[sig])
            fk.dot_ci(ax, r[value], r[lo], r[hi], yi + dodge(gi), model=g, filled=filled, ms=2.8)
    if zero:
        fk.ref_line(ax, 0, "v")
    n_fixed = sum(t in fk.FIXED_TYPES for t in order)
    ax.axhline(n_fixed - 0.5, color=C["grid"], lw=0.6)
    ax.set_yticks(range(len(order)), [fk.short_type(t) for t in order] if labels else [""] * len(order))
    ax.set_ylim(len(order) - 0.5, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel)
    return order


def stack_and_tall(height=3.0, extra_h_in=0.55, width_ratios=(1, 1.2)):
    """Two stacked panels on the left (A over B) and one tall per-type panel on the right (C), so a 15-type dot plot
    gets the full figure height instead of one short row."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(fk.WIDTH["full"], height + extra_h_in), layout="constrained")
    ax = fig.subplot_mosaic([["A", "C"], ["B", "C"]], width_ratios=list(width_ratios))
    return fig, ax["A"], ax["B"], ax["C"]


def type_summary(ax, df, value, sig):
    """Per-model median over types (thin model-coloured line) and a count of positive vs significant estimates, so open
    markers are not read as 'no effect'. Returns the counts."""
    for g in G:
        ax.axvline(df[df.generator == g][value].median(), color=fk.model_color(g), lw=0.8, alpha=0.55, zorder=0)
    pos, n, ns = int((df[value] > 0).sum()), len(df), int(df[sig].sum())
    nt = df.type_id.nunique()
    ax.set_ylim(nt + 0.75, -0.6)                       # one spare row below the last type for the count
    ax.text(0.98, nt + 0.25, f"{pos} of {n} estimates > 0;  {ns} significant after BH", transform=ax.get_yaxis_transform(),
            ha="right", va="center", fontsize=5.8, color=C["muted"], zorder=5,
            bbox=dict(fc="white", ec="none", pad=1.2))
    return pos, n, ns


def save(fig, name, width="full"):
    info = fk.save(fig, OUT / name)
    import subprocess
    r = subprocess.run([sys.executable, str(REPO / ".claude/skills/scientific-figures/scripts/check_figure.py"),
                        str(OUT / f"{name}.pdf"), "--width", width], capture_output=True, text=True)
    print(r.stdout.strip())
    return info
