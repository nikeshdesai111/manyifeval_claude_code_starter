"""Shared paths, loaders and small helpers for the v2 paper figures. Visual tokens come from the scientific-figures
skill (FIGURE_DESIGN.md via figkit); data come only from saved tables (FIGURE_STATISTICS.md §5)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / ".claude/skills/scientific-figures/assets"))
import figkit as fk  # noqa: E402

fk.apply_style()
TT = REPO / "results/k10_paper/test/tables"      # frozen-pipeline test tables
TB = HERE.parent / "tables"                       # review / completion tables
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


def save(fig, name, width="full"):
    info = fk.save(fig, OUT / name)
    import subprocess
    r = subprocess.run([sys.executable, str(REPO / ".claude/skills/scientific-figures/scripts/check_figure.py"),
                        str(OUT / f"{name}.pdf"), "--width", width], capture_output=True, text=True)
    print(r.stdout.strip())
    return info
