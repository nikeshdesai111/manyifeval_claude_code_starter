"""Figure 2: the four controlled effects, how much of each the predictors capture, and where the probe's advantage
on the three list factors sits (22 held-out pools).

A  How large is each effect? Root-mean-square size of the real (noise-free) shift in violation probability, in
   percentage points, per factor and model. For the task this is the task-instruction effect (what a task does to
   one instruction beyond what it does to the whole list).
B  How much of it does each predictor capture? Share of that real shift captured by the text baseline and by the
   probe, both with the structure table (denominator: the real shift of that factor and model = 100%).
C  Where does the probe's advantage sit? The advantage (text error minus probe error, x0.001) split into the part
   shared by a pool's three tasks and the part specific to a task; lighter bar without the structure table, darker
   bar with it. Corrected weighting (equal weight per count).
Sources: A, B list factors: explain_l1_test_alllists.csv (signal_total_x1e3, captured_total|B2+T, |H2+T); task:
explain_b2_test_tbl.csv (component total). C: explain_l1_test_reweighted.csv (as-run: explain_l1_test.csv).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import COL, GENS, MARK, P, af, bare, fk, row, save, seg

A = pd.read_csv(P / "explain_l1_test_alllists.csv"); A = A[A.subset == "all"]
T = pd.read_csv(P / "explain_b2_test_tbl.csv"); T = T[T.component == "total"]
if "support" in T.columns and T.support.nunique() > 1:
    T = T[T.support == "all_types"]
L = pd.read_csv(P / "explain_l1_test_reweighted.csv"); L = L[L.subset == "all"]
CORRECTED = set(L.generator) == set(GENS) and all(set(L[L.generator == g].factor) == {"position", "append", "companion"} for g in GENS)
if not CORRECTED:      # the corrected rerun has not finished: draw the as-run values and stamp the panel, never silently
    L = pd.read_csv(P / "explain_l1_test.csv"); L = L[L.subset == "all"]
FACT = [("position", "Position"), ("append", "Appending"), ("companion", "Companions"), ("task", "Task")]


def size(g, f):
    e = row(A, generator=g, factor=f, quantity="signal_total_x1e3") if f != "task" else row(T, generator=g, quantity="signal_x1e3")
    return tuple(100 * np.sqrt(max(v, 0) / 1000) for v in e)


def cap(g, f, pred):
    if f == "task":
        return tuple(100 * v for v in row(T, generator=g, quantity="captured_B2_of_total" if pred == "text" else "captured_H2_of_total"))
    return tuple(100 * v for v in row(A, generator=g, factor=f, quantity="captured_total|" + ("B2+T" if pred == "text" else "H2+T")))


fig = plt.figure(figsize=(af.FULL_IN, 3.3), layout="constrained")
top, bot = fig.subfigures(2, 1, height_ratios=[1.0, 1.12])
axA, axB = top.subplots(1, 2, gridspec_kw=dict(width_ratios=[1, 2]))
axC = list(bot.subplots(1, 3))

for r, (f, name) in enumerate(FACT):
    for j, g in enumerate(GENS):
        e, lo, hi = size(g, f)
        x = r + (j - 1) * 0.26
        axA.bar(x, e, width=0.24, color=fk.model_color(g), zorder=2, label=fk.MODEL_SHORT[g] if r == 0 else None)
        axA.plot([x, x], [lo, hi], color=COL["ink"], lw=0.8, zorder=3)
axA.set_xticks(range(4), ["Position", "Append.", "Compan.", "Task"])
axA.set_ylabel("Real shift, RMS (points)")
axA.set_ylim(0, 31)
axA.grid(axis="y", color=fk.C["grid"], lw=0.6); axA.set_axisbelow(True)
axA.legend(frameon=False, loc="upper left", ncol=3, handlelength=0.7, handletextpad=0.3, columnspacing=0.6, borderaxespad=0.0, fontsize=7)
axA.set_title("How large is each effect?", loc="left"); fk.panel_label(axA, "A")

for r, (f, name) in enumerate(FACT):
    for j, g in enumerate(GENS):
        for k, pred in enumerate(("text", "probe")):
            e, lo, hi = cap(g, f, pred)
            x = r + (j - 1) * 0.3 + (k - 0.5) * 0.13
            axB.bar(x, e, width=0.125, color=COL[pred], zorder=2, label={"text": "text baseline", "probe": "probe"}[pred] if r == 0 and j == 0 else None)
            axB.plot([x, x], [lo, hi], color=COL["ink"], lw=0.7, zorder=3)
        axB.text(r + (j - 1) * 0.3, -3.2, ["L", "2B", "9B"][j], ha="center", va="top", fontsize=7, color=COL["mute"])
axB.set_xticks(range(4), [n for _, n in FACT]); axB.tick_params(axis="x", pad=15, length=0)
axB.set_ylabel("Captured share of\nthe real shift (%)")
axB.set_ylim(0, 60)
axB.grid(axis="y", color=fk.C["grid"], lw=0.6); axB.set_axisbelow(True)
axB.legend(frameon=False, loc="upper right", ncol=2, handlelength=0.9, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.1)
axB.set_title("How much does each predictor capture?", loc="left"); fk.panel_label(axB, "B")

xmax = 0
for ax, g in zip(axC, GENS):
    for r, (f, name) in enumerate(FACT[:3]):
        for j, (pair, cg, cs) in enumerate((("reg", COL["light_avg"], COL["light_dep"]), ("tbl", COL["avg"], COL["dep"]))):
            y = r * 2.7 + j
            gen = row(L, generator=g, factor=f, quantity=f"advantage_general_x1e3|{pair}")[0]
            spe = row(L, generator=g, factor=f, quantity=f"advantage_specific_x1e3|{pair}")[0]
            x = seg(ax, y, min(gen, 0), abs(gen), cg, h=0.82) if gen < 0 else seg(ax, y, 0, gen, cg, h=0.82)
            x = max(x, 0)
            x = seg(ax, y, x, max(spe, 0), cs, h=0.82)
            if spe < 0:
                ax.barh(y, spe, left=min(gen, 0), height=0.82, color=cs, alpha=0.6, zorder=2)
            tot = gen + spe
            ax.text(x + 0.07, y, f"{tot:.2f}", ha="left", va="center", fontsize=7, color=COL["ink"])
            xmax = max(xmax, x)
    ax.set_yticks([r * 2.7 + 0.5 for r in range(3)], [n for _, n in FACT[:3]] if g == "llama" else [""] * 3)
    ax.set_ylim(3 * 2.7 - 1.2, -0.65)
    ax.axvline(0, color=COL["ink"], lw=0.5)
    ax.set_title(fk.MODEL_SHORT[g], loc="left")
for ax in axC:
    bare(ax, (-0.25, xmax + 0.75), list(range(0, int(xmax) + 2)))
axC[1].set_xlabel("Probe's advantage over the text baseline ($\\times$0.001)")
fk.panel_label(axC[0], "C")
if not CORRECTED:
    axC[2].set_title("Gemma-9B   PRELIMINARY: as-run weights", loc="left", color="#b00020")
from matplotlib.patches import Patch
bot.legend([Patch(fc=COL["avg"]), Patch(fc=COL["dep"]), Patch(fc=COL["light_avg"]), Patch(fc=COL["light_dep"])],
           ["task-general", "task-specific", "task-general, no table", "task-specific, no table"], frameon=False,
           loc="outside lower center", ncol=4, handlelength=0.9, handletextpad=0.4, columnspacing=1.1, fontsize=7)
save(fig, "fig2_effects")
