"""Figure 6 (main text, one column) and its appendix companion: the task changes the effect of placement.

Violation rate of the bullet-count instruction by its slot, for the least and the most list-like task of each pool
(observed rates, no predictor). Main text: the 22 held-out pools (lists built as in training). Appendix: the 50
training pools, where the pattern was found (exploratory). The frozen test of the pattern (risk-adjusted slope per
unit of list-likeness, S5) holds on Gemma-2B and Gemma-9B and not on Llama.
Sources: explain_org_test.csv (analysis = profile, feature F2, bullet list); C2.18 (explain_org_train.csv).
"""
import pandas as pd
from matplotlib.lines import Line2D

from common import COL, GENS, MARK, P, af, clean, fk, row, save, val

O = pd.read_csv(P / "explain_org_test.csv")
O = O[(O.analysis == "profile") & (O.feature == "F2") & (O.instruction == "bullet list")]
X = [0, 1, 2]


def draw(name, data_of, xlabel):
    fig, axes = af.new_figure("column", ncols=3, height=1.15, extra_h_in=0.62, sharey=True)
    for ax, g in zip(axes, GENS):
        data = data_of(g)
        col = fk.model_color(g)
        for rk, filled, ls in (("rank 1", False, (0, (3, 2))), ("rank 3", True, "-")):
            v = data[rk]
            ax.plot(X, [a[0] for a in v], color=col, lw=1.2, ls=ls, zorder=2)
            for x, (e, lo, hi) in zip(X, v):
                fk.dot_ci(ax, e, lo, hi, x, model=g, filled=filled, orient="v", marker=MARK[g])
        ax.set_xticks(X, ["first", "mid", "last"]); ax.set_xlim(-0.35, 2.35)
        ax.set_title(fk.MODEL_SHORT[g], loc="left")
        clean(ax, "y")
    axes[0].set_ylabel("Violation (%)"); axes[0].set_ylim(0, 55)
    axes[1].set_xlabel(xlabel)
    h = [Line2D([], [], color=COL["ink"], marker="o", mfc="white", lw=1.1, ls=(0, (3, 2)), ms=4), Line2D([], [], color=COL["ink"], marker="o", lw=1.1, ms=4)]
    fig.legend(h, ["least list-like task", "most list-like task"], loc="outside upper center", ncol=2, frameon=False, handletextpad=0.4, columnspacing=1.0)
    save(fig, name)


draw("fig6_bullets", lambda g: {rk: [tuple(100 * z for z in row(O, generator=g, measure=m, level=rk)) for m in ("first", "interior", "last")] for rk in ("rank 1", "rank 3")},
     "Slot of the bullet-count instruction")
draw("figA_bullets_train", lambda g: {"rank 1": [val("C2.18", k)[g] for k in (0, 1, 2)], "rank 3": [val("C2.18", k)[g] for k in (3, 4, 5)]},
     "Slot of the bullet-count instruction")
