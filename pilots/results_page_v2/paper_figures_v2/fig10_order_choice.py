"""Choosing the rule order with the probe lowers violations: H2's choice recovers 60–70% of what an outcome oracle
could gain, against 44–54% for the text baseline B2.
Every rule set (pool, task, exact rules; k = 2–10) was answered under several orderings, so choosing an ordering is
scored exactly on observed outcomes. (A) Fall in the per-rule violation rate versus a random ordering when the ordering
with the lowest predicted risk is chosen by B2 (open) or H2 (filled); grey bar: leave-one-response-out oracle (orders
chosen on 4 responses, scored on the 5th), the practical ceiling. Labels: share of the oracle gain. (B) Paired
difference H2 − B2 in that gain at each k.
Statistics: 95% percentile intervals from 10,000 paired bootstrap resamples of the 22 test pools; pointwise. Exploratory
(PRESPEC_new_claims_N1_N4.md), replicated on the 50 training pools (dashed in B).

Sources: tables/n1_order_choice_{test,train}.csv
"""
import numpy as np
from common import C, G, fk, read, dodge, save, mn

d = {s: read(f"n1_order_choice_{s}.csv").set_index(["generator", "quantity", "k"]) for s in ("test", "train")}
t = d["test"]
q = lambda g, name, k="all", s="test": d[s].loc[(g, name, k)]
for g in G:
    assert q(g, "gain_H2_minus_B2_pp").lo > 0 and q(g, "gain_H2_minus_B2_pp", s="train").lo > 0
    assert q(g, "gain_H2_pp").est < q(g, "gain_oracle_loo_pp").est
print({g: (round(q(g, "share_of_oracle_B2").est, 2), round(q(g, "share_of_oracle_H2").est, 2)) for g in G})

fig, axs = fk.new_figure("full", ncols=2, height="m", width_ratios=[1, 1.15], extra_h_in=0.45)
A, B = axs
for gi, g in enumerate(G):
    o = q(g, "gain_oracle_loo_pp")
    A.barh(gi, o.est, height=0.5, color="#E3E6EA", zorder=0)
    A.errorbar(o.est, gi, xerr=[[o.est - o.lo], [o.hi - o.est]], fmt="|", ms=7, color=C["muted"], lw=0.7, capsize=0, zorder=0.5)
    if gi == 0:
        A.text(o.est - 0.1, gi + 0.29, "oracle (outcomes known)", fontsize=5.6, color=C["muted"], ha="right", va="top")
    rb, rh = q(g, "gain_B2_pp"), q(g, "gain_H2_pp")
    y = gi
    A.plot([rb.est, rh.est], [y, y], color="#C9CDD3", lw=0.8, ls=(0, (1, 1.2)), zorder=1)
    fk.dot_ci(A, rb.est, rb.lo, rb.hi, y, model=g, filled=False, ms=3.6)
    fk.dot_ci(A, rh.est, rh.lo, rh.hi, y, model=g, filled=True, ms=3.6)
    sb, sh = q(g, "share_of_oracle_B2").est, q(g, "share_of_oracle_H2").est
    A.text(6.45, y, f"{100 * sb:.0f}% → {100 * sh:.0f}%", ha="left", va="center", fontsize=5.8, color=fk.model_color(g, text=True))
    if gi == 0:
        A.text(6.45, y - 0.33, "share of oracle\nB2 → H2", ha="left", va="bottom", fontsize=5.6, color=C["muted"])
A.set_yticks(range(3), [fk.MODEL_SHORT[g] for g in G]); A.set_ylim(2.6, -0.6); A.tick_params(axis="y", length=0)
A.set_xlim(0, 8.3); A.set_xticks(range(0, 8)); A.grid(axis="x")
A.set_xlabel("Violation rate cut vs random order (pts per rule)")
A.set_title("Order chosen by B2 (open) or H2 (filled)"); fk.panel_label(A, "A")

ks = list(range(2, 11))
for gi, g in enumerate(G):
    for s in ("train", "test"):
        x = np.array(ks) + dodge(gi, step=0.12) * (s == "test")
        rows = [q(g, "gain_H2_minus_B2_pp", str(k), s) for k in ks]
        e = np.array([r.est for r in rows]); lo = np.array([r.lo for r in rows]); hi = np.array([r.hi for r in rows])
        if s == "test":
            A_ = B.errorbar(x, e, yerr=[e - lo, hi - e], fmt="o", ms=2.6, color=fk.model_color(g), lw=0.8, capsize=0, mec="white", mew=0.3)
            B.plot(x, e, color=fk.model_color(g), lw=0.7, alpha=0.6)
        else:
            B.plot(x, e, color=fk.model_color(g), lw=0.7, ls="--", alpha=0.8)
fk.ref_line(B, 0, "h")
B.set_xticks(ks); B.set_xlabel("Rules in the prompt, $k$"); B.set_ylabel("H2 − B2 gain (pts per rule)")
B.grid(axis="y"); B.set_title("Probe minus baseline, by $k$"); fk.panel_label(B, "B")
from matplotlib.lines import Line2D
fk.model_legend(fig, short=True, extra=[(Line2D([], [], color=C["ink"], ls="--", lw=0.7), "B: training pools")])
save(fig, "fig10_order_choice")
