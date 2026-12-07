"""Figure 1: controlled design (schematic; no data plotted).

Three regions: the pool (three tasks x shared ordered lists), the four matched contrasts, the predictors and split.
X (teal) is the target instruction; the edited companion carries an ochre outline; everything else is grey.
Facts: research_master/METHODOLOGY.md 0.1 and 0.4 (72 pools, 3 tasks, 10 instruction types, k = 1-10, nested lists
in balanced orders, 5 responses, 50 training and 22 held-out pools).
"""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import v2
from v2 import FS_S, PAL, af, save

pass  # approved 2026-12-07: written to paper_acl/latex/figures      # proposal v3: edited companion tinted as in Figure 3; pool facts stated once

W_IN, H_IN = af.FULL_IN, 1.78
fig = plt.figure(figsize=(W_IN, H_IN))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 160); ax.set_ylim(0, 160 * H_IN / W_IN); ax.axis("off")
TOP = 160 * H_IN / W_IN
CH = 3.9                                                  # chip size in axis units (about 4.6 mm)


def txt(x, y, s, size=FS_S, **kw):
    kw.setdefault("va", "center"); kw.setdefault("color", PAL["ink"])
    ax.text(x, y, s, fontsize=size, **kw)


def chips(x, y, labels, edit=None):
    for i, lab in enumerate(labels):
        xi = x + i * (CH + 0.55)
        tgt = lab == "X"
        ax.add_patch(Rectangle((xi, y - CH / 2), CH, CH, fc=PAL["gen"] if tgt else ("#F3E3C3" if i == edit else "#E2E6EA"),
                               ec=PAL["incr"] if i == edit else "none", lw=1.3 if i == edit else 0))
        txt(xi + CH / 2, y, lab, 7.5, ha="center", color=PAL["on"] if tgt else PAL["ink"], fontweight="bold" if tgt else "normal")
    return x + len(labels) * (CH + 0.55)


def frame(x, y, w, h):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=PAL["guide"], lw=0.7))


# ---------------------------------------------------------------- left: pool
XL = 33.0
frame(0.5, 0.8, XL - 0.5, TOP - 1.6)
txt(2.3, 40, "Pool (×72)", 9, fontweight="bold")
txt(2.3, 34.6, "3 tasks × the same lists", color=PAL["mute"])
for r, t in enumerate(("Task 1", "Task 2", "Task 3")):
    y = 28.8 - r * 5.0
    txt(2.3, y, t, color=PAL["mute"]); chips(12.5, y, ["A", "X", "B", "C"])
txt(2.3, 8.0, "10 instruction types;\nlists of 1–10, nested,\nin balanced orders;\n5 responses per prompt", color=PAL["mute"], linespacing=1.25)

# ---------------------------------------------------------------- centre: four matched contrasts
X2, X3 = XL + 2.0, 130.0
frame(X2, 0.8, X3 - 2.0 - X2, TOP - 1.6)
txt(X2 + 2, 40, "Four matched contrasts: one thing changes", 9, fontweight="bold")
COLW = (X3 - 2.0 - X2 - 4) / 2
CON = [("Move X", "position", ["A", "X", "B", "C"], ["A", "B", "X", "C"], None),
       ("Append C", "appending", ["A", "X", "B"], ["A", "X", "B", "C"], 3),
       ("Replace companion", "companions", ["A", "X", "B", "C"], ["A", "X", "D", "C"], 2),
       ("Change task", "task", None, ["A", "X", "B", "C"], None)]
for i, (title, sub, before, after, edit) in enumerate(CON):
    x = X2 + 2 + (i % 2) * (COLW + 1.5)
    y = 32.6 - (i // 2) * 14.2
    txt(x, y, title, 8, fontweight="bold"); txt(x + COLW - 1.5, y, sub, color=PAL["mute"], ha="right")
    y2 = y - 6.0
    if before is None:                                   # task: the exact list is fixed, the task changes
        txt(x, y2, "Task 1 → Task 2", 8, color=PAL["spec"], fontweight="bold")
        chips(x + 23.5, y2, after)
    else:
        xe = chips(x, y2, before)
        txt(xe + 1.3, y2, "→", 9, color=PAL["text"], ha="center")
        chips(xe + 3.3, y2, after, edit=edit)
txt(X2 + 2, 4.0, "X: target instruction, scored in both prompts.  Gold: the edited companion.", color=PAL["mute"])

# ---------------------------------------------------------------- right: predictors
frame(X3, 0.8, 160 - X3 - 0.5, TOP - 1.6)
txt(X3 + 2, 40, "Predictors", 9, fontweight="bold")
txt(X3 + 2, 33.8, "B2", 8, fontweight="bold", color=PAL["text"]); txt(X3 + 7.5, 33.8, "text embedding")
txt(X3 + 2, 28.8, "H2", 8, fontweight="bold", color=PAL["probe"]); txt(X3 + 7.5, 28.8, "final-token state")
txt(X3 + 2, 17.6, "same auxiliary features\nand linear heads;\n+T: structure table,\ngiven to both", color=PAL["mute"], linespacing=1.25)
txt(X3 + 2, 5.6, "50 training pools\n22 held-out pools", linespacing=1.25)
save(fig, "fig1_design")
