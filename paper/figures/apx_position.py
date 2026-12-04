"""The last instruction in the list is the riskiest, but which instructions are affected, and in which direction, depends on the
instruction type and the model.
(A) Violation risk at each slot minus the mean over the context's slots, k = 10 (same task, instruction set and target; only
the target's slot changes). (B) Last minus middle slots by k, with the estimate pooled over k = 3–10 (right).
(C) Last minus middle per instruction type, pooled over k; filled = significant after BH across 45 type × model tests.
Statistics: 95% percentile intervals from 10,000 bootstrap resamples of the 22 test pools (A, B); the pooled estimate
is tested by a pool-level sign-flip permutation test, Holm across models; C uses jackknife-t intervals. Exploratory
(contrast chosen after the test set was opened), replicated on the 50 training pools.
Takeaway: last − middle = {pooled} pts (pooled over k), with large opposite-signed type effects (e.g. quotation).

Sources: results/k10_paper/test/tables/pos2_slot_deviation.csv, pos2_ends_by_k.csv; tables/sig_position_last_mid_test.csv,
hyg_pertype_test.csv
"""
import numpy as np
from common import C, G, fk, read, assert_ci, type_rows, type_summary, stack_and_tall, dodge, save

d = read("pos2_slot_deviation.csv", "tt"); e = read("pos2_ends_by_k.csv", "tt")
sg = read("sig_position_last_mid_test.csv").query("contrast == 'last_mid'").set_index("generator")
H = read("hyg_pertype_test.csv"); H = H[H.table == "H1a_last_mid"].assign(sig=lambda x: x.q_bh < 0.05)
assert_ci(d, "dev_pp", "lo", "hi", "slot"); assert_ci(e, "pp", "lo", "hi", "ends"); assert_ci(H, "est_pp", "lo", "hi", "type")
print("pooled last-mid:", sg.pp.round(2).to_dict(), "holm p:", sg.p_holm.to_dict())
assert (sg.lo > 0).all() and (sg.p_holm < 0.05).all()

fig, axA, axB, axC = stack_and_tall(height=3.15, extra_h_in=0.5)
ax = axA
for gi, g in enumerate(G):
    x = d[(d.generator == g) & (d.k == 10)].sort_values("slot")
    xs = x.slot + dodge(gi, step=0.2)
    ax.plot(xs, x.dev_pp, color=fk.model_color(g), lw=0.9, alpha=0.6, zorder=2)
    ax.errorbar(xs, x.dev_pp, yerr=[x.dev_pp - x.lo, x.hi - x.dev_pp], fmt="o", ms=2.6, color=fk.model_color(g),
                mec="white", mew=0.4, elinewidth=0.6, capsize=0, zorder=3)
fk.ref_line(ax, 0, "h")
ax.set_xticks([1, 2, 5, 9, 10], ["1\nfirst", "2", "5", "9", "10\nlast"]); ax.set_xlim(0.5, 10.5)
ax.set_xlabel("Target's slot ($k$ = 10)"); ax.set_ylabel("Risk − context mean (pts)")
ax.set_title("Risk by slot"); fk.panel_label(ax, "A")
ax = axB
for gi, g in enumerate(G):
    x = e[(e.generator == g) & (e.contrast == "last_mid")].sort_values("k")
    xs = x.k + dodge(gi, step=0.2)
    ax.plot(xs, x.pp, color=fk.model_color(g), lw=0.9, alpha=0.6)
    ax.errorbar(xs, x.pp, yerr=[x.pp - x.lo, x.hi - x.pp], fmt="o", ms=2.6, color=fk.model_color(g), mec="white", mew=0.4, elinewidth=0.6, capsize=0)
    r = sg.loc[g]
    ax.errorbar(12 + dodge(gi, step=0.3), r.pp, yerr=[[r.pp - r.lo], [r.hi - r.pp]], fmt="D", ms=3.6, color=fk.model_color(g),
                mec="white", mew=0.4, elinewidth=0.9, capsize=0)
ax.axvline(11, color=C["grid"], lw=0.6)
fk.ref_line(ax, 0, "h")
ax.set_xticks([3, 5, 7, 9, 12], ["3", "5", "7", "9", "pooled"]); ax.set_xlim(2.5, 12.8)
ax.set_xlabel("Instructions in the prompt, $k$"); ax.set_ylabel("Last − middle slots (pts)")
ax.set_title("Last vs middle"); fk.panel_label(ax, "B")
ax = axC
type_rows(ax, H, "est_pp", "lo", "hi", sig="sig", xlabel="Last − middle, pooled over $k$ (pts)")
print("C counts:", type_summary(ax, H, "est_pp", "sig"))
ax.set_title("Per instruction type"); fk.panel_label(ax, "C")
fk.model_legend(fig, short=True, extra=fk.sig_keys("C: significant (BH)", "C: not significant"))
save(fig, "position")
