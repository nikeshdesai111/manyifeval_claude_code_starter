"""More rules, more violations, and why almost no response follows them all.
(A) Per-rule violation rate by number of rules k. (B) Share of responses that follow every rule (dots, linear scale) and
the share predicted if each rule were broken independently with its own rate (line; prediction from the other four
responses of each prompt): the collapse is the per-rule risks multiplying, not a few broken responses. (C) Change in
each rule type's violation rate from alone (k = 1) to among 10 rules, same exact rules; filled = significant after
Benjamini–Hochberg across the 45 type × model tests;
open = interval includes 0 after correction (few pools for some types), not "no change". Thin lines: median over
types; count of positive and significant estimates at the bottom.
Statistics: hierarchical means (equal per k, pool, task, prompt); 95% percentile intervals from 10,000 bootstrap
resamples of the 22 test pools (A, B); C uses delete-one-pool jackknife-t intervals (pools − 1 df). A descriptive;
B, C exploratory (spec PRESPEC_new_claims_N1_N4.md, PRESPEC_inference_hygiene.md), replicated on the 50 training pools.
Takeaway: violation rises from {v1} to {v10}% (Llama / Gemma-2B / Gemma-9B), and independence predicts the
all-followed share within {gap} pts.

Sources: results/k10_paper/test/tables/failure_by_k.csv; tables/n2_clustering_test.csv; tables/hyg_pertype_test.csv
"""
import numpy as np
from common import C, G, fk, read, assert_ci, type_rows, type_summary, stack_and_tall, save

f = read("failure_by_k.csv", "tt")
n2 = read("n2_clustering_test.csv")
H = read("hyg_pertype_test.csv"); H = H[H.table == "H2_k10_k1"]
assert_ci(f, "pct", "lo", "hi", "failure"); assert_ci(H, "est_pp", "lo", "hi", "k10-k1")
v = f[f.quantity == "rule_violation_rate"]
v1 = {g: v[(v.generator == g) & (v.k == 1)].pct.item() for g in G}
v10 = {g: v[(v.generator == g) & (v.k == 10)].pct.item() for g in G}
gap = n2[(n2.k.astype(str) == "all") & (n2.quantity == "allfollow_obs_minus_pred_pp")].set_index("generator").est
print("takeaway:", {g: (round(v1[g], 1), round(v10[g], 1)) for g in G}, "obs-pred:", gap.round(2).to_dict())
assert all(v10[g] > v1[g] for g in G) and (gap.abs() < 0.5).all()

fig, axA, axB, axC = stack_and_tall(height=3.15, extra_h_in=0.5)
# A
ax = axA
for g in G:
    x = v[v.generator == g].sort_values("k")
    fk.band(ax, x.k, x.pct, x.lo, x.hi, model=g)
    ax.text(10.25, x.pct.iloc[-1], f"{x.pct.iloc[-1]:.0f}%", color=fk.model_color(g, text=True), va="center", fontsize=6)
ax.set_xticks([1, 4, 7, 10]); ax.set_xlim(0.6, 11.2); ax.set_ylim(0, 52)
ax.set_xlabel("Rules in the prompt, $k$"); ax.set_ylabel("Rule checks violated (%)")
ax.set_title("Each rule breaks more often"); fk.panel_label(ax, "A")
ax.grid(axis="y")
# B
ax = axB
nk = n2[n2.k.astype(str) != "all"].copy(); nk["k"] = nk.k.astype(int)
for g in G:
    o = nk[(nk.generator == g) & (nk.quantity == "allfollow_obs_pp")].sort_values("k")
    p = nk[(nk.generator == g) & (nk.quantity == "allfollow_indep_pred_pp")].sort_values("k")
    a = f[(f.generator == g) & (f.quantity == "all_rules_followed") & (f.k == 1)]
    ks = np.r_[1, o.k]; ys = np.r_[a.pct.item(), o.est]; lo = np.r_[a.lo.item(), o.lo]; hi = np.r_[a.hi.item(), o.hi]
    ax.plot(p.k, p.est, color=fk.model_color(g), lw=1.6, alpha=0.45, solid_capstyle="round", zorder=1)
    ax.errorbar(ks, ys, yerr=[ys - lo, hi - ys], fmt="o", color=fk.model_color(g), ms=2.8, mec="white", mew=0.4,
                elinewidth=0.7, capsize=0, zorder=3)
ax.set_ylim(0, 100)
ax.set_xticks([1, 4, 7, 10]); ax.set_xlim(0.6, 10.6)
ax.set_xlabel("Rules in the prompt, $k$"); ax.set_ylabel("Responses following every rule (%)")
ax.set_title("All rules followed"); fk.panel_label(ax, "B")
ax.grid(axis="y")
from matplotlib.lines import Line2D
ax.legend([Line2D([], [], color=C["ink"], marker="o", lw=0, ms=2.8), Line2D([], [], color=C["ink"], lw=1.6, alpha=0.45)],
          ["observed", "independence\nprediction"], loc="upper right", fontsize=6, handlelength=1.2)
# C
ax = axC
H = H.assign(sig=H.q_bh < 0.05)
type_rows(ax, H, "est_pp", "lo", "hi", sig="sig", xlabel="Violation change, $k$ = 1 → 10 (pts)")
counts = type_summary(ax, H, "est_pp", "sig"); print("C counts:", counts)
ax.set_title("Per rule type, alone → among 10"); fk.panel_label(ax, "C")
fk.model_legend(fig, short=True, extra=fk.sig_keys("C: significant (BH)", "C: not significant"))
save(fig, "fig02_failure")
