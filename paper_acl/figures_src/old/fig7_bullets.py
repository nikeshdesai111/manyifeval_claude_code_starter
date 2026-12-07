"""Figure 7: placement of the bullet-count instruction by how list-like the task's natural answer is
(22 held-out pools, lists built as in training; observed violation rates, no predictor involved).

Takeaway: for the least list-like task of a pool the violation rate does not rise with later placement, for the
most list-like task it does. The frozen test of this pattern (risk-adjusted slope, S5) holds on the two Gemma
models and not on Llama.
Source: pilots/results_page_v2/tables/explain_org_test.csv (analysis = profile, feature F2, bullet list).
"""
import pandas as pd
from matplotlib.lines import Line2D

from common import COL, GENS, MARK, P, af, clean, fk, row, save

O = pd.read_csv(P / "explain_org_test.csv")
O = O[(O.analysis == "profile") & (O.feature == "F2") & (O.instruction == "bullet list")]
fig, axes = af.new_figure("column", ncols=3, height=1.25, extra_h_in=0.62, sharey=True)
X = [0, 1, 2]
for ax, g in zip(axes, GENS):
    col = fk.model_color(g)
    for rank, filled, ls in (("rank 1", False, (0, (3, 2))), ("rank 3", True, "-")):
        v = [tuple(100 * z for z in row(O, generator=g, measure=m, level=rank)) for m in ("first", "interior", "last")]
        ax.plot(X, [a[0] for a in v], color=col, lw=1.2, ls=ls, zorder=2)
        for x, (e, lo, hi) in zip(X, v):
            fk.dot_ci(ax, e, lo, hi, x, model=g, filled=filled, orient="v", marker=MARK[g])
    ax.set_xticks(X, ["first", "mid", "last"])
    ax.set_xlim(-0.35, 2.35)
    ax.set_title(fk.MODEL_SHORT[g], loc="left")
    clean(ax, "y")
axes[0].set_ylabel("Violation (%)")
axes[0].set_ylim(0, 55)
axes[1].set_xlabel("Slot of the bullet-count instruction")
h = [Line2D([], [], color=COL["ink"], marker="o", mfc="white", lw=1.1, ls=(0, (3, 2)), ms=4), Line2D([], [], color=COL["ink"], marker="o", lw=1.1, ms=4)]
fig.legend(h, ["least list-like task", "most list-like task"], loc="outside upper center", ncol=2, frameon=False, handletextpad=0.4, columnspacing=1.0)
save(fig, "fig7_bullets")
