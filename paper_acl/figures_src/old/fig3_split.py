"""Figure 3: the probe's advantage on the three list factors, split into a task-general and a task-specific part
(22 held-out pools, lists built as in training; corrected weighting, equal weight per count).

Each bar is the probe's advantage over the text baseline (x0.001 squared error on the shift): its length is the
advantage, its two segments the part shared by a pool's three tasks (task-general) and the part that differs
between them (task-specific). Upper, lighter bar: B2 vs H2. Lower bar: both predictors given the structure table.
Takeaway: the structure table removes most of the task-general positional advantage and leaves the task-specific
part; for appending and companions a task-general advantage remains.
Source: pilots/results_page_v2/tables/explain_l1_test_reweighted.csv (subset all); the as-run table with the
full-design weights is explain_l1_test.csv (Appendix).
"""
import pandas as pd

from common import COL, GENS, P, af, bare, fk, key, row, save, seg

L = pd.read_csv(P / "explain_l1_test_reweighted.csv")
L = L[L.subset == "all"]
FACT = [("position", "Position"), ("append", "Appending"), ("companion", "Companions")]

fig, axes = af.new_figure("full", ncols=3, height=1.6, extra_h_in=0.5, sharey=True)
xmax = 0
for ax, g in zip(axes, GENS):
    for r, (f, name) in enumerate(FACT):
        for j, (pair, cg, cs) in enumerate((("reg", COL["light_avg"], COL["light_dep"]), ("tbl", COL["avg"], COL["dep"]))):
            y = r * 2.7 + j
            gen = row(L, generator=g, factor=f, quantity=f"advantage_general_x1e3|{pair}")[0]
            spe = row(L, generator=g, factor=f, quantity=f"advantage_specific_x1e3|{pair}")[0]
            x = seg(ax, y, 0, max(gen, 0), cg, h=0.82)
            x = seg(ax, y, x, max(spe, 0), cs, h=0.82)
            tot = gen + spe
            share = f"{100 * max(spe, 0) / tot:.0f}% specific" if tot > 0.05 else ""
            ax.text(x + 0.06, y, f"{tot:.2f}" + (f" ({share})" if share else ""), ha="left", va="center", fontsize=7, color=COL["ink"])
            xmax = max(xmax, x)
    ax.set_yticks([r * 2.7 + 0.5 for r in range(3)], [n for _, n in FACT])
    ax.set_ylim(3 * 2.7 - 1.2, -0.65)
    ax.set_title(fk.MODEL_SHORT[g], loc="left")
for ax in axes:
    bare(ax, (0, xmax + 1.9), [0, 1, 2, 3, 4][: int(xmax) + 2])
axes[1].set_xlabel("Probe's advantage over the text baseline ($\\times$0.001)")
key(fig, [(COL["avg"], "task-general"), (COL["dep"], "task-specific"), (COL["light_avg"], "without the structure table (lighter)")])
save(fig, "fig3_split")
