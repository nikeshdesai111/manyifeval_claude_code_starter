"""Figure 2: how much of each controlled effect each predictor captures (22 held-out pools, full design).

Question: for each controlled change, how much of the real shift in violation probability does the text baseline
capture, how much does the probe capture, and how much does neither? Denominator of every bar: the real
(noise-free) shift for that factor and model = 100%. Both predictors have the structure table; the tick on each bar
marks the same predictor without the table (registered pair).
Takeaway: the probe captures more than the text baseline for every factor and model, and most of every effect,
above all the task effect, is captured by neither.
Sources: position, appending, companions: pilots/results_page_v2/tables/explain_l1_test_alllists.csv
(captured_total|<predictor>, subset all); task: explain_b2_test_tbl.csv / explain_b2_test.csv (component total).
"""
import pandas as pd

from common import COL, GENS, P, af, bare, fk, key, row, save, seg

L1 = pd.read_csv(P / "explain_l1_test_alllists.csv")
L1 = L1[L1.subset == "all"]
TT, TR = pd.read_csv(P / "explain_b2_test_tbl.csv"), pd.read_csv(P / "explain_b2_test.csv")
FACT = [("position", "Position"), ("append", "Appending"), ("companion", "Companions"), ("task", "Task")]


def cap(g, f, pred, table):
    if f == "task":
        q = "captured_B2_of_total" if pred == "text" else "captured_H2_of_total"
        d = TT if table else TR
        d = d[d.component == "total"]
        if "support" in d.columns and d[(d.generator == g) & (d.quantity == q)].shape[0] > 1:
            d = d[d.support == "all_types"]
        return 100 * row(d, generator=g, quantity=q)[0]
    name = {("text", True): "B2+T", ("probe", True): "H2+T", ("text", False): "B2", ("probe", False): "H2"}[(pred, table)]
    return 100 * row(L1, generator=g, factor=f, quantity=f"captured_total|{name}")[0]


fig, axes = af.new_figure("full", ncols=3, height=2.05, extra_h_in=0.5, sharey=True)
for ax, g in zip(axes, GENS):
    yt = []
    for r, (f, name) in enumerate(FACT):
        for j, pred in enumerate(("probe", "text")):
            y = r * 2.6 + j
            c, c0 = cap(g, f, pred, True), cap(g, f, pred, False)
            assert 0 <= c <= 100 and 0 <= c0 <= 100, (g, f, pred, c, c0)
            seg(ax, y, 0, c, COL[pred], h=0.78)
            seg(ax, y, c, 100 - c, COL["none"], h=0.78)
            ax.plot([c0, c0], [y - 0.39, y + 0.39], color=COL["ink"], lw=1.0, zorder=4)
            ax.text(min(c, 100) + 1.5 if c < 80 else c - 1.5, y, f"{c:.0f}%", ha="left" if c < 80 else "right", va="center",
                    fontsize=7, color=COL["ink"] if c < 80 else "white", zorder=5)
        yt.append((r * 2.6 + 0.5, name))
    ax.set_yticks([t[0] for t in yt], [t[1] for t in yt])
    ax.set_ylim(len(FACT) * 2.6 - 1.1, -0.6)
    bare(ax, (0, 100), [0, 25, 50, 75, 100], pct=True)
    ax.set_title(fk.MODEL_SHORT[g], loc="left")
axes[1].set_xlabel("Share of the real shift in violation probability that is captured")
from matplotlib.lines import Line2D
leg = key(fig, [(COL["probe"], "probe captures"), (COL["text"], "text baseline captures"), (COL["none"], "captured by neither predictor")])
fig.legend([Line2D([], [], color=COL["ink"], lw=1.0, marker="|", ms=7, mew=1.0, ls="")], ["same predictor without the structure table"],
           loc="outside lower center", frameon=False, handletextpad=0.3)
save(fig, "fig2_captured")
