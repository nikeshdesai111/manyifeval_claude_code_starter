"""[Caption draft for the diagram.]

Specification (write before drawing; references/diagrams.md §1)
| Element | Exact text | Group | Position (col,row) | Connects to | Style |
|---|---|---|---|---|---|
| ... | ... | ... | ... | ... | ... |
"""
import sys
from pathlib import Path

from matplotlib.patches import FancyBboxPatch

SKILL = Path("<repo>/.claude/skills/scientific-figures")
sys.path.insert(0, str(SKILL / "assets"))
import figkit as fk  # noqa: E402

fk.apply_style()
C = fk.C
fig, ax = fk.new_figure("full", height=2.3, extra_h_in=0.0)
ax.set_xlim(0, 100)
ax.set_ylim(0, 42)
ax.axis("off")
PAD = 0.9  # data units ≈ 1 mm at 5.5 in / 100 units


def box(x, y, w, h, text="", fc="white", ec=None, lw=0.6, mono=False, size=None, bold=False, ha="left"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.2,rounding_size=0.8", fc=fc, ec=ec or C["muted"], lw=lw))
    if text:
        tx = x + PAD if ha == "left" else x + w / 2
        ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=size or fk.T["typography"]["base_pt"],
                family="DejaVu Sans Mono" if mono else None, fontweight="bold" if bold else "normal")


def arrow(x0, y0, x1, y1, **kw):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=0.7, color=C["muted"], **kw))


# draw from the specification table, one element per line
box(0, 30, 25, 6, "Task: ...")
arrow(26, 33, 30, 33)

problems = fk.check_figure(fig)   # catches overlapping/clipped text; still inspect the PNG at print size
print(problems)
fk.save(fig, Path("<out>") / "fig1_design", check=False)
