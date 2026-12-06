"""ACL figure sizes and type scale on top of the scientific-figures `figkit`.

The figure skill's tokens target NeurIPS (5.5 in single column, 7 pt text). ACL is A4 two-column: a figure is
either one column (7.7 cm) or the full text width (16.0 cm), and figure text must be readable on printed A4,
close to the body size where possible. Importing this module adjusts figkit's in-memory tokens only; it does
not edit the figure skill. Everything else (colours, identities, helpers, checks) is figkit's.

    import sys; sys.path.insert(0, ".claude/skills/acl-paper-authoring/scripts")
    import acl_figure as af
    fk = af.fk                      # the configured figkit
    fig, ax = af.new_figure("column", height="s")          # or "full", ncols=3
    ...
    af.save(fig, "paper_acl/latex/figures/fig_position")   # vector PDF + PNG, checks size and fonts
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

CM = 1 / 2.54
COLUMN_IN = 7.7 * CM          # 3.031 in
FULL_IN = 16.0 * CM           # 6.299 in
COLUMN_HEIGHT_IN = 24.7 * CM  # 9.724 in
TYPE = {"base_pt": 9.0, "tick_pt": 8.0, "small_pt": 7.0, "panel_label_pt": 10.0}   # floor: 7 pt
LINES = {"data_pt": 1.3, "thin_pt": 0.7, "axes_pt": 0.7, "marker_size_pt": 4.0}

_FIGKIT_DIR = Path(__file__).resolve().parents[2] / "scientific-figures" / "assets"
if not (_FIGKIT_DIR / "figkit.py").exists():
    raise ImportError(f"scientific-figures skill not found at {_FIGKIT_DIR}")
sys.path.insert(0, str(_FIGKIT_DIR))
import figkit as fk  # noqa: E402

fk.T["venue"].update(name="ACL", text_width_in=FULL_IN, half_width_in=COLUMN_IN,
                     three_quarter_width_in=FULL_IN, max_height_in=COLUMN_HEIGHT_IN)
fk.T["typography"].update(TYPE)
fk.T["lines"].update(LINES)
fk.WIDTH.clear()
fk.WIDTH.update({"column": COLUMN_IN, "full": FULL_IN, "half": COLUMN_IN})
fk.apply_style()


def new_figure(width="column", **kw):
    """`width` is "column" (7.7 cm) or "full" (16.0 cm). ACL has no intermediate float width."""
    if width not in ("column", "full"):
        raise ValueError('ACL figures are "column" or "full" width')
    return fk.new_figure(width, **kw)


def save(fig, stem, tight=False):
    """Export through figkit, then verify printed width, height and font embedding of the PDF."""
    w, h = fig.get_size_inches()
    if not any(abs(w - t) < 0.02 for t in (COLUMN_IN, FULL_IN)):
        raise ValueError(f"figure width {w:.2f} in is neither one column ({COLUMN_IN:.2f}) nor full ({FULL_IN:.2f})")
    if h > COLUMN_HEIGHT_IN:
        raise ValueError(f"figure height {h:.2f} in exceeds the column height {COLUMN_HEIGHT_IN:.2f} in")
    if h > COLUMN_HEIGHT_IN / 3:
        warnings.warn(f"figure is {h:.2f} in tall (more than a third of a column); justify the space in EXHIBIT_PLAN.md")
    out = fk.save(fig, stem, check=True, tight=tight)
    pdf = Path(stem).with_suffix(".pdf")
    if pdf.exists():
        raw = pdf.read_bytes()
        if b"/Type3" in raw.replace(b" ", b""):
            raise ValueError(f"{pdf} contains Type 3 fonts; keep pdf.fonttype 42")
    return out
