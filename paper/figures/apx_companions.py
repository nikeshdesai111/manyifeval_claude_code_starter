"""A few specific companions change an instruction's risk in every model; the largest is a title instruction raising the risk of a
quotation instruction by about 30–50 pts.
Effect of having a given companion instruction present on the target instruction's violation risk, relative to the median companion
for that target (additive model fitted to every strict one-companion swap: same task, k, target, slot and other instructions).
Shown: the {n} target–companion cells that are significant with the same sign in all three models on test (BH within
each model over cells with ≥ 6 pools; {per_model} of 154 cells significant per model). Filled: also significant with the
same sign in all three models on the 50 training pools; open: test only.
Statistics: 95% percentile intervals from 10,000 bootstrap resamples of the 22 test pools, model refitted in each.
Exploratory (PRESPEC_companion_additive.md). Companion effects are mostly additive (one effect per companion explains
92 / 91 / 83% of the noise-free variation in pair shifts).

Sources: tables/companion_additive_theta_{test,train}.csv, companion_additive_additivity_test.csv
"""
import numpy as np
import pandas as pd
from common import C, G, fk, read, assert_ci, dodge, save

T = read("companion_additive_theta_test.csv"); Tr = read("companion_additive_theta_train.csv")
assert_ci(T, "theta_vs_median_pp", "lo", "hi", "theta")


def all3(T):
    w = T.pivot_table(index=["target_type", "companion_type"], columns="generator", values=["theta_vs_median_pp", "q_bh"])
    out = []
    for idx, r in w.iterrows():
        qs = [r.get(("q_bh", g)) for g in G]; es = [r.get(("theta_vs_median_pp", g)) for g in G]
        if all(pd.notna(q) and q < .05 for q in qs) and (all(e > 0 for e in es) or all(e < 0 for e in es)):
            out.append(idx)
    return out


te, tr = all3(T), set(all3(Tr))
per_model = " / ".join(str(int(((T.generator == g) & (T.q_bh < .05)).sum())) for g in G)
mean_eff = {c: T.set_index(["target_type", "companion_type"]).loc[c].theta_vs_median_pp.mean() for c in te}
order = sorted(te, key=lambda c: -mean_eff[c])
print("cells:", len(te), "train-confirmed:", sum(c in tr for c in te), "per model:", per_model)
assert len(te) >= 1

fig, ax = fk.new_figure("three_quarter", height=2.35, extra_h_in=0.55)
Ti = T.set_index(["target_type", "companion_type", "generator"])
for yi, cell in enumerate(order):
    for gi, g in enumerate(G):
        r = Ti.loc[(cell[0], cell[1], g)]
        fk.dot_ci(ax, r.theta_vs_median_pp, r.lo, r.hi, yi + dodge(gi), model=g, filled=cell in tr, ms=3.0)
labels = [f"{fk.short_type(t)}  ← with {fk.short_type(c)}" for t, c in order]
ax.set_yticks(range(len(order)), labels); ax.set_ylim(len(order) - 0.5, -0.6); ax.tick_params(axis="y", length=0)
fk.ref_line(ax, 0, "v", label="median companion", label_pos=0.99)
ax.set_xlabel("Target's violation risk vs the median companion (pts)"); ax.grid(axis="x")
ax.set_xlim(min(-32, Ti.loc[[(c[0], c[1], g) for c in order for g in G]].lo.min() - 2), max(56, Ti.loc[[(c[0], c[1], g) for c in order for g in G]].hi.max() + 2))
ax.text(-0.01, 1.01, "target instruction  ← companion present", transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=C["muted"])
fk.model_legend(fig, short=True, extra=fk.sig_keys("also on train", "test only"))
save(fig, "companions", width="three_quarter")
