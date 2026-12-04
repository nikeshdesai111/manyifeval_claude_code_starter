"""How much of each factor's movement each predictor anticipates (per-type sizes moved to appendix Figure A3,
apx_factor_sizes.py, on 2026-12-03: the "adding" row had no size in common units and the panel crowded the figure).
Rows are the four controlled changes. (A) Share of the noise-free variation in each factor's shifts explained by the text
baseline B2 (open) and the hidden-state probe H2 (filled), among pairs with the same instruction type, contrast cell
and B2-predicted risk (levels, context only). (B) The paired gain H2 - B2 with its interval: the inferential object.
Statistics: (A) sizes from delete-one-pool jackknife over the 22 test pools (pre-specified sizes; the
ordering correction is exploratory); (B) 95% percentile intervals from 10,000 paired bootstrap resamples of the 22 test
pools, fixed effects re-estimated per resample (C; level intervals in Appendix D); exploratory, replicated on the 50
training pools. Revision after the cold read: marginal B2 and H2 intervals overlap and invite the "no difference"
misreading, so the paired gain is drawn separately (FIGURE_STATISTICS.md §3).
Design brief (scientific-figures §3): question = how much does each factor move risk, and how much does each predictor
see? Reader's comparisons = sizes across factors (common axis) and B2 vs H2 within a factor and model (adjacent, same
row). Shared rows link the two. Fill means predictor (B open, H filled) throughout, so the per-type dots in A are not
coded for significance (type counts are in the text).
Takeaway: task moves risk most (median {task}); the text baseline explains least of the position and task shifts,
and H2's gain over B2 is largest for position and task in every model.

Sources: pilots/results_page_v2/tables/comp_sizes_test.csv; encompassing_test.csv (control type_risk);
append_trend_shape_test.csv (mean cost a)
"""
import numpy as np
import pandas as pd
from common import C, G, fk, read, assert_ci, dodge, save

s = read("comp_sizes_test.csv")
E = read("encompassing_test.csv")
A = read("append_trend_shape_test.csv")
E = E[E.control == "type_risk"]
med = s.groupby(["factor", "generator"]).rms_pp.median().unstack()
cost = A[A.quantity == "mean_cost_a"].set_index("generator").est

FACT = [("position", "Position"), ("append", "Adding one"), ("companion", "Companion"), ("task", "Task")]
r2 = {}
for f, _ in FACT:
    for g in G:
        d = E[(E.factor == f) & (E.generator == g)].set_index("quantity")
        r2[(f, g)] = {p: (d.loc[f"r2true_within_{p}", "est"] * 100, d.loc[f"r2true_within_{p}", "lo"] * 100,
                          d.loc[f"r2true_within_{p}", "hi"] * 100) for p in ("B2", "H2")}
for k, v in r2.items():
    for p, (e, lo, hi) in v.items():
        assert lo - 1e-6 <= e <= hi + 1e-6, (k, p)
gain = {(f, g): r2[(f, g)]["H2"][0] - r2[(f, g)]["B2"][0] for f, _ in FACT for g in G}
gci = {}
for f, _ in FACT:
    for g in G:
        q = E[(E.factor == f) & (E.generator == g) & (E.quantity == "r2true_within_gain_#2")].iloc[0]
        gci[(f, g)] = (q.est * 100, q.lo * 100, q.hi * 100)
        assert abs(gci[(f, g)][0] - gain[(f, g)]) < 0.05 and q.lo > 0, (f, g)
print("median sizes:\n", med.round(1)); print("H2-B2 gain:", {k: round(v, 1) for k, v in gain.items()})
assert all(med.loc["task", g] == med[g].max() for g in G)
for g in G:   # position and task are the two largest gains in every model
    top2 = sorted(FACT, key=lambda fa: -gain[(fa[0], g)])[:2]
    assert {t[0] for t in top2} == {"position", "task"}, (g, top2)

fig, (axB, axC) = fk.new_figure("full", ncols=2, height=1.55, width_ratios=[1.15, 1], extra_h_in=0.6,
                                sharey=True, layout="constrained")
rows = np.arange(len(FACT))
step = 0.24
for ri, (f, name) in enumerate(FACT):
    for gi, g in enumerate(G):
        y = ri + (gi - 1) * step
        b, h = r2[(f, g)]["B2"], r2[(f, g)]["H2"]
        col = fk.model_color(g)
        axB.plot([b[0], h[0]], [y, y], color="#C9CDD3", lw=0.8, zorder=1)
        axB.plot(b[0], y, "o", ms=3.2, mfc="white", mec=col, mew=0.8, zorder=3)
        axB.plot(h[0], y, "o", ms=3.9, color=col, mec="white", mew=0.3, zorder=3)
        fk.dot_ci(axC, *gci[(f, g)], y, model=g, filled=True, ms=3.2)
fk.ref_line(axB, 0, "v")
axB.set_yticks(rows, [n for _, n in FACT]); axB.set_ylim(len(FACT) - 0.5, -0.55); axB.tick_params(axis="y", length=0)
axB.set_xlim(-2, 38); axB.set_xticks([0, 10, 20, 30]); axB.grid(axis="x")
axB.set_xlabel("Noise-free variance of the shifts explained (%)")
axB.set_title("Text baseline B2 → probe H2"); fk.panel_label(axB, "A")
fk.ref_line(axC, 0, "v")
axC.set_xlim(-2, 28); axC.set_xticks([0, 10, 20]); axC.grid(axis="x")
axC.set_xlabel("Gain, H2 − B2 (points)")
axC.set_title("Paired gain"); fk.panel_label(axC, "B")
axC.tick_params(axis="y", length=0)
from matplotlib.lines import Line2D
fk.model_legend(fig, short=True, extra=[(Line2D([], [], marker="o", lw=0, mfc="white", mec=C["ink"], ms=3.4), "B2 (text)"),
                                        (Line2D([], [], marker="o", lw=0, color=C["ink"], ms=3.4), "H2 (hidden state)")])
save(fig, "sizes_predictability")
