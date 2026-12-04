"""More instructions, more violations, and why almost no response follows them all (main text: panels A-B only).
(A) Per-instruction violation rate by number of instructions k. (B) Share of responses that follow every instruction
(dots) and the share predicted if each instruction were broken independently at its own rate (line; prediction from the
other four responses of each prompt): the collapse is the per-instruction risks multiplying.
Statistics: hierarchical means (equal per k, pool, task, prompt); 95% percentile intervals from 10,000 bootstrap
resamples of the 22 test pools. A descriptive; B exploratory, replicated on the 50 training pools.
The per-type panel (change from k = 1 to 10) moved to the appendix (FIGURE_PLAN.md, 2026-12-03).
Takeaway: violation rises from {v1} to {v10}% (Llama / Gemma-2B / Gemma-9B), and independence predicts the
all-followed share within {gap} pts.

Sources: results/k10_paper/test/tables/failure_by_k.csv; pilots/results_page_v2/tables/n2_clustering_test.csv
"""
import numpy as np
from matplotlib.lines import Line2D
from common import C, G, fk, read, assert_ci, save

f = read("failure_by_k.csv", "tt")
n2 = read("n2_clustering_test.csv")
assert_ci(f, "pct", "lo", "hi", "failure"); assert_ci(n2, "est", "lo", "hi", "n2")
v = f[f.quantity == "rule_violation_rate"]
v1 = {g: v[(v.generator == g) & (v.k == 1)].pct.item() for g in G}
v10 = {g: v[(v.generator == g) & (v.k == 10)].pct.item() for g in G}
gap = n2[(n2.k.astype(str) == "all") & (n2.quantity == "allfollow_obs_minus_pred_pp")].set_index("generator").est
print("takeaway:", {g: (round(v1[g], 1), round(v10[g], 1)) for g in G}, "obs-pred:", gap.round(2).to_dict())
assert all(v10[g] > v1[g] for g in G) and (gap.abs() < 0.5).all()

fig, (axA, axB) = fk.new_figure("full", ncols=2, height=1.6, extra_h_in=0.6, layout="constrained")
ax = axA
for g in G:
    x = v[v.generator == g].sort_values("k")
    fk.band(ax, x.k, x.pct, x.lo, x.hi, model=g)
    ax.text(10.3, x.pct.iloc[-1], f"{x.pct.iloc[-1]:.0f}%", color=fk.model_color(g, text=True), va="center", fontsize=6)
ax.set_xticks([1, 4, 7, 10]); ax.set_xlim(0.6, 11.4); ax.set_ylim(0, 52)
ax.set_xlabel("Instructions in the prompt, $k$"); ax.set_ylabel("Instructions violated (%)")
ax.set_title("Each instruction breaks more often"); fk.panel_label(ax, "A")
ax.grid(axis="y")

ax = axB
nk = n2[n2.k.astype(str) != "all"].copy(); nk["k"] = nk.k.astype(int)
for g in G:
    o = nk[(nk.generator == g) & (nk.quantity == "allfollow_obs_pp")].sort_values("k")
    p = nk[(nk.generator == g) & (nk.quantity == "allfollow_indep_pred_pp")].sort_values("k")
    a = f[(f.generator == g) & (f.quantity == "all_rules_followed") & (f.k == 1)]
    ks = np.r_[1, o.k]; ys = np.r_[a.pct.item(), o.est]; lo = np.r_[a.lo.item(), o.lo]; hi = np.r_[a.hi.item(), o.hi]
    ax.plot(p.k, p.est, color=fk.model_color(g), lw=1.6, alpha=0.45, solid_capstyle="round", zorder=1)
    ax.errorbar(ks, ys, yerr=[ys - lo, hi - ys], fmt="o", color=fk.model_color(g), ms=2.6, mec="white", mew=0.4,
                elinewidth=0.7, capsize=0, zorder=3)
ax.set_ylim(0, 100); ax.set_xticks([1, 4, 7, 10]); ax.set_xlim(0.6, 10.6)
ax.set_xlabel("Instructions in the prompt, $k$"); ax.set_ylabel("Responses following all (%)")
ax.set_title("Every instruction followed"); fk.panel_label(ax, "B")
ax.grid(axis="y")
ax.legend([Line2D([], [], color=C["ink"], marker="o", lw=0, ms=2.6), Line2D([], [], color=C["ink"], lw=1.6, alpha=0.45)],
          ["observed", "if independent"], loc="upper right", fontsize=6, handlelength=1.2)
fk.model_legend(fig, short=True)
save(fig, "failure")
