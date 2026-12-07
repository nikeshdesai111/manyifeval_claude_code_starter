"""Figure 1: experimental design (schematic; no data plotted). Adapted from the earlier paper's design figure and
updated to the current methodology.

What it must make clear: (1) a pool is three tasks and ten instructions, and every instruction list is posed with
all three tasks (this is what later separates task-general from task-specific effects); (2) lists are nested
subsets in balanced orderings; (3) each prompt's five sampled responses give a violation probability per
instruction; (4) four matched contrasts change one thing; (5) the two predictors differ only in how they
represent the prompt, and both can be given the structure table T.
Facts: research_master/METHODOLOGY.md sections 0.1 and 0.4, pilots/results_page_v2/METHODS_EXPLAINED.md Part 2.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from common import COL, af, fk, save
C = fk.C

INK, MUT, LINE = C["ink"], C["muted"], "#9AA1AB"
TGT, CHIP = "#F2B56B", "#E6E8EC"
W_IN = af.FULL_IN
U = W_IN / 110.0                                       # 110 x 51 axis units
H_IN = 51 * U

fig = plt.figure(figsize=(W_IN, H_IN))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W_IN / U); ax.set_ylim(0, H_IN / U); ax.axis("off")


def box(x, y, w, h, fc="white", ec=LINE, lw=0.6, r=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def txt(x, y, s, size=5.6, **kw):
    kw.setdefault("va", "center")
    ax.text(x, y, s, fontsize=max(7.0, size * 1.27), color=kw.pop("color", INK), **kw)


def chips(x, y, labels, target=None, changed=(), w=2.3, gap=0.4, size=5.5):
    """Row of instruction chips; target drawn dark; changed = chips the contrast alters (heavy outline)."""
    for i, lab in enumerate(labels):
        xi = x + i * (w + gap)
        fc = TGT if i == target else CHIP
        heavy = i in changed
        box(xi, y - w / 2, w, w, fc=fc, ec=INK if heavy else fc, lw=1.0 if heavy else 0.4, r=0.4)
        txt(xi + w / 2, y, str(lab), size, ha="center", color=INK, fontweight="bold" if i == target else "normal")
    return x + len(labels) * (w + gap)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=MUT, mutation_scale=6))


TOP = 49 - 2.2                                   # header baseline
# ---------------------------------------------------------------- column 1: data
txt(0.6, TOP, "Data", 7, fontweight="bold")
box(0.6, 32.5, 29.5, 10.3, fc="#F6F7F9")
txt(1.7, 40.4, "Pool (× 72): 3 tasks, 10 instr.", 6, fontweight="bold")
txt(1.7, 37.6, "tasks", color=MUT); txt(9.4, 37.6, "story · email · poem", style="italic", fontweight="bold")
txt(1.7, 34.6, "instr.", color=MUT); chips(9.4, 34.6, range(1, 11), w=1.75, gap=0.28, size=5.0)
arrow(15.3, 32.2, 15.3, 30.3)
box(0.6, 18.4, 29.5, 11.6)
txt(1.7, 27.6, "Every list × all 3 tasks", 6, fontweight="bold")
txt(1.7, 24.8, "k = 1–10; nested, balanced orders", color=MUT)
chips(1.7, 21.4, [4, 7, 2, 9], target=2)
txt(13.4, 21.4, "← target", color=MUT)
arrow(15.3, 18.1, 15.3, 16.2)
box(0.6, 2.0, 29.5, 13.9)
txt(1.7, 13.5, "5 responses per prompt", 6, fontweight="bold")
for i in range(5):
    box(1.7 + i * 2.3, 7.4, 1.8, 3.6, fc=CHIP, ec=CHIP, r=0.3)
txt(13.6, 9.2, "→ every instruction\n    is checked", linespacing=1.4)
txt(1.7, 4.5, "target: violation probability", color=MUT)

# ---------------------------------------------------------------- column 2: contrasts
X2 = 33.4
txt(X2, TOP, "Four matched contrasts: one thing changes", 7, fontweight="bold")
CON = [("A  Position", "move the target to\nanother slot", ([4, 7, 2, 9], 2, ()), ([4, 7, 9, 2], 3, (3,))),
       ("B  Appending", "add one at the end; score\nthose already there", ([4, 7, 2, 9], 2, ()), ([4, 7, 2, 9, 5], 2, (4,))),
       ("C  Companions", "replace one companion;\ntarget and slot fixed", ([4, 7, 2, 9], 2, ()), ([4, 6, 2, 9], 2, (1,))),
       ("D  Task", "same ordered list under\nthe pool's 3 tasks", ([4, 7, 2, 9], 2, ()), ([4, 7, 2, 9], 2, ()))]
BW, BH = 23.4, 19.4
for i, (title, desc, before, after) in enumerate(CON):
    x, y = X2 + (i % 2) * (BW + 1.3), 23.4 - (i // 2) * (BH + 2.0)
    box(x, y, BW, BH)
    txt(x + 1.1, y + BH - 2.4, title, 6.3, fontweight="bold")
    txt(x + 1.1, y + BH - 6.6, desc, color=MUT, linespacing=1.35)
    if title.startswith("D"):
        txt(x + 1.1, y + 7.2, "story", style="italic", color=MUT); chips(x + 6.4, y + 7.2, *before)
        txt(x + 1.1, y + 3.4, "email", style="italic", fontweight="bold"); chips(x + 6.4, y + 3.4, *after)
    else:
        chips(x + 1.1, y + 7.2, *before); chips(x + 1.1, y + 3.4, *after)
    txt(x + BW - 1.1, y + 7.2, "before", 5.2, color=MUT, ha="right"); txt(x + BW - 1.1, y + 3.4, "after", 5.2, color=MUT, ha="right")
arrow(30.4, 22.4, 33.1, 22.4)

# ---------------------------------------------------------------- column 3: predictors
X3 = 85.0
txt(X3, TOP, "Predictors", 7, fontweight="bold")
box(X3, 32.5, 24.4, 10.3, fc="#F6F7F9")
txt(X3 + 1.1, 40.4, "Text baseline", 6, fontweight="bold", color=COL["text"])
txt(X3 + 1.1, 37.3, "B2 = S + R + P"); txt(X3 + 1.1, 34.6, "P: text embedding", color=MUT)
box(X3, 20.4, 24.4, 10.3, ec=COL["probe"], lw=1.0)
txt(X3 + 1.1, 28.3, "Hidden-state probe", 6, fontweight="bold", color=COL["probe"])
txt(X3 + 1.1, 25.2, "H2 = S + R + H"); txt(X3 + 1.1, 22.5, "H: final-token state", color=MUT)
txt(X3 + 0.2, 14.4, "S  count, slot, companion types\nR  instruction embedding\n+T  structure table, given\n     to both (B2+T, H2+T)",
    5.2, color=MUT, linespacing=1.4, va="center")
txt(X3 + 0.2, 4.6, "Fitted on 50 pools,\nevaluated on 22 held-out", 5.4, linespacing=1.4)
arrow(81.2, 22.4, 84.7, 22.4)
save(fig, "fig1_design")
