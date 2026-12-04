"""Design. Each of 72 pools pairs three tasks with ten verifiable instructions; a prompt is one task followed by an ordered
subset of k = 1–10 of the pool's instructions. Each prompt gets 5 sampled responses per model; deterministic verifiers score
every instruction, so a instruction's outcome is its violation rate over the 5 responses. Four matched contrasts change one thing and
hold the rest fixed: (A) the target's slot, (B) adding a instruction (scoring the instructions already there), (C) one companion instruction,
(D) the task. Before any response is generated, text baselines (B1, B2; open markers in later figures) and probes on
the model's final prompt-token hidden state (H1, H2; filled) predict each instruction's risk. Predictors are fitted on 50
pools; results are reported on the 22 held-out test pools, with the training pools as a replication.
Facts from results/k10_paper/paper/k10_design_counts.tex and the frozen pre-specification; no data are plotted.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from common import C, fk, save

INK, MUT, LINE = C["ink"], C["muted"], "#9AA1AB"
TGT, CHIP = "#2B2F36", "#E6E8EC"
W_IN, H_IN, U = 5.5, 2.45, 0.05                       # 1 axis unit = 0.05 in on both axes

fig = plt.figure(figsize=(W_IN, H_IN))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W_IN / U); ax.set_ylim(0, H_IN / U); ax.axis("off")


def box(x, y, w, h, fc="white", ec=LINE, lw=0.6, r=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def txt(x, y, s, size=5.6, **kw):
    kw.setdefault("va", "center")
    ax.text(x, y, s, fontsize=size, color=kw.pop("color", INK), **kw)


def chips(x, y, labels, target=None, changed=(), w=2.3, gap=0.4, size=5.5):
    """Row of instruction chips; target drawn dark; changed = chips the contrast alters (heavy outline)."""
    for i, lab in enumerate(labels):
        xi = x + i * (w + gap)
        fc = TGT if i == target else CHIP
        heavy = i in changed
        box(xi, y - w / 2, w, w, fc=fc, ec=INK if heavy else fc, lw=1.0 if heavy else 0.4, r=0.4)
        txt(xi + w / 2, y, str(lab), size, ha="center", color="white" if i == target else INK)
    return x + len(labels) * (w + gap)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=MUT, mutation_scale=6))


TOP = H_IN / U - 2.2                                   # header baseline
# ---------------------------------------------------------------- column 1: data
txt(0.6, TOP, "Data", 7, fontweight="bold")
box(0.6, 32.5, 29.5, 10.3, fc="#F6F7F9")
txt(1.7, 40.4, "Pool (× 72): 3 tasks, 10 instructions", 6, fontweight="bold")
txt(1.7, 37.6, "tasks", color=MUT); txt(9.4, 37.6, "story · email · poem", style="italic")
txt(1.7, 34.6, "instr.", color=MUT); chips(9.4, 34.6, range(1, 11), w=1.75, gap=0.28, size=5.0)
arrow(15.3, 32.2, 15.3, 30.3)
box(0.6, 18.4, 29.5, 11.6)
txt(1.7, 27.6, "Prompt: a task + k instructions", 6, fontweight="bold")
txt(1.7, 24.8, "“Write a story about a lost key.”", style="italic")
chips(1.7, 21.4, [4, 7, 2, 9], target=2)
txt(13.4, 21.4, "← target", color=MUT)
arrow(15.3, 18.1, 15.3, 16.2)
box(0.6, 2.0, 29.5, 13.9)
txt(1.7, 13.5, "5 sampled responses per model", 6, fontweight="bold")
for i in range(5):
    box(1.7 + i * 2.3, 7.4, 1.8, 3.6, fc=CHIP, ec=CHIP, r=0.3)
txt(13.6, 9.2, "→ verifiers check\n    every instruction", linespacing=1.4)
txt(1.7, 4.5, "outcome: target's violation rate", color=MUT)

# ---------------------------------------------------------------- column 2: contrasts
X2 = 33.4
txt(X2, TOP, "Four matched contrasts: one thing changes", 7, fontweight="bold")
CON = [("A  Position", "move the target to\nanother slot", ([4, 7, 2, 9], 2, ()), ([4, 7, 9, 2], 3, (3,))),
       ("B  Adding one", "append one; score the\ninstructions already there", ([4, 7, 2, 9], 2, ()), ([4, 7, 2, 9, 5], 2, (4,))),
       ("C  Companion", "swap one companion;\ntarget and slot fixed", ([4, 7, 2, 9], 2, ()), ([4, 6, 2, 9], 2, (1,))),
       ("D  Task", "same ordered list,\nanother of the 3 tasks", ([4, 7, 2, 9], 2, ()), ([4, 7, 2, 9], 2, ()))]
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
txt(X3 + 11.0, TOP, "(before generating)", 5.6, color=MUT)
box(X3, 32.5, 24.4, 10.3, fc="#F6F7F9")
txt(X3 + 1.1, 40.4, "Text baselines  ○", 6, fontweight="bold")
txt(X3 + 1.1, 37.3, "B1 = S + P"); txt(X3 + 1.1, 34.6, "B2 = S + P + R")
box(X3, 20.4, 24.4, 10.3, ec=INK, lw=0.8)
txt(X3 + 1.1, 28.3, "Hidden-state probes  ●", 6, fontweight="bold")
txt(X3 + 1.1, 25.2, "H1 = S + H"); txt(X3 + 1.1, 22.5, "H2 = S + R + H")
txt(X3 + 0.2, 14.4, "S  structure (k, slot, companions)\nP  prompt embedding\nR  instruction embedding\nH  final prompt-token hidden state",
    5.2, color=MUT, linespacing=1.4, va="center")
txt(X3 + 0.2, 4.6, "Fit on 50 pools; tested on 22\nheld-out pools. Primary: B1 → H1,\nB2 → H2", 5.4, linespacing=1.4)
arrow(81.2, 22.4, 84.7, 22.4)
save(fig, "design")
