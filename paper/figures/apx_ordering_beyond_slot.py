"""Order matters in two ways: where the instruction sits, and how the other instructions are arranged around it, and the
hidden-state probe tracks both far better than the text baseline.
(A) Noise-adjusted RMS change in an instruction's risk when only its slot changes (square; slot means averaged over the
orderings that put the instruction there, ordering variance removed) and when only the order of the other instructions changes with
the target's slot fixed (circle), k ≥ 3. Both remove binomial noise; the slot size weights instruction types equally and the
arrangement size weights contexts equally, so compare them as magnitudes, not as a formal test (none was run).
(B) Share of the noise-free variation in these shifts explained by the text baseline B2 (open) and the hidden-state
probe H2 (filled), within cells of the same instruction type, k, slot and B2-predicted risk; slot shifts from matched pairs
(only the target moves, k = 3–7).
Statistics: 95% percentile intervals from 10,000 bootstrap resamples of the 22 test pools. Exploratory
(PRESPEC_new_claims_N1_N4.md, PRESPEC_encompassing.md), replicated on the 50 training pools.
Takeaway: arrangement {arr} vs slot {slot} pts; H2 explains {h2} of arrangement-driven variation vs {b2} for B2.

Sources: results/k10_paper/test/tables/position_rms_ordercorr_summary_placebo.csv (variant observed_k3plus);
tables/n3_arrangement_test.csv; tables/encompassing_test.csv
"""
import numpy as np
from common import C, G, fk, read, dodge, save

ps = read("position_rms_ordercorr_summary_placebo.csv", "tt").query("variant == 'observed_k3plus'").set_index("generator")
n3 = read("n3_arrangement_test.csv"); n3 = n3[n3.k.astype(str) == "all"]
arr = n3[n3.quantity == "arrangement_rms_pp"].set_index("generator")
en = read("encompassing_test.csv").query("control == 'type_risk'")
def r2(src, g, pred, fac=None):
    if fac is None:
        x = n3[(n3.part == "encompassing_type_risk") & (n3.generator == g) & (n3.quantity == f"r2true_within_{pred}")]
    else:
        x = en[(en.factor == fac) & (en.generator == g) & (en.quantity == f"r2true_within_{pred}")]
    return x.iloc[0]
print("slot:", ps.all_types_rms_pp.round(1).to_dict(), "arrangement:", arr.est.round(1).to_dict())
assert all(arr.loc[g, "lo"] > 0 and ps.loc[g, "all_types_lo"] > 0 for g in G)
assert all(r2(None, g, "H2").est > r2(None, g, "B2").est for g in G)

fig, axs = fk.new_figure("full", ncols=2, height="s", width_ratios=[1, 1.25], extra_h_in=0.62)
ax = axs[0]
for gi, g in enumerate(G):
    col = fk.model_color(g)
    s_, a_ = ps.loc[g], arr.loc[g]
    ax.plot([s_.all_types_rms_pp, a_.est], [gi, gi], color="#C9CDD3", lw=0.8, ls=(0, (1, 1.2)), zorder=1)
    fk.dot_ci(ax, s_.all_types_rms_pp, s_.all_types_lo, s_.all_types_hi, gi, model=g, marker="s", ms=3.4)
    fk.dot_ci(ax, a_.est, a_.lo, a_.hi, gi, model=g, marker="o", ms=3.6)
ax.set_yticks(range(3), [fk.MODEL_SHORT[g] for g in G]); ax.set_ylim(2.6, -0.6); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 19); ax.set_xlabel("RMS change in an instruction's risk (pts), $k$ ≥ 3"); ax.grid(axis="x")
ax.set_title("Size of the two ordering effects"); fk.panel_label(ax, "A")
from matplotlib.lines import Line2D
ax.legend([Line2D([], [], marker="s", lw=0, color=C["ink"], ms=3.4), Line2D([], [], marker="o", lw=0, color=C["ink"], ms=3.6)],
          ["move the instruction (slot)", "reorder the others"], loc="upper left", fontsize=6, handletextpad=0.3)
ax = axs[1]
rows = [("slot", "position_matched"), ("arrangement", None)]
ylab, yi = [], 0
for name, fac in rows:
    for gi, g in enumerate(G):
        b, h = r2(None, g, "B2", fac), r2(None, g, "H2", fac)
        y = yi
        col = fk.model_color(g)
        ax.plot([100 * b.est, 100 * h.est], [y, y], color="#C9CDD3", lw=0.8, ls=(0, (1, 1.2)), zorder=1)
        fk.dot_ci(ax, 100 * b.est, 100 * b.lo, 100 * b.hi, y, model=g, filled=False, ms=3.2)
        fk.dot_ci(ax, 100 * h.est, 100 * h.lo, 100 * h.hi, y, model=g, filled=True, ms=3.2)
        ylab.append(fk.MODEL_SHORT[g]); yi += 1
    yi += 0.6
ax.set_yticks([0, 1, 2, 3.6, 4.6, 5.6], ylab); ax.set_ylim(6.1, -1.25); ax.tick_params(axis="y", length=0)
ax.text(39.5, -0.85, "move the instruction (matched pairs, $k$ = 3–7)", ha="right", va="center", fontsize=6, color=C["muted"])
ax.text(39.5, 2.95, "reorder the others ($k$ ≥ 3)", ha="right", va="center", fontsize=6, color=C["muted"])
fk.ref_line(ax, 0, "v")
ax.set_xlim(-2, 40); ax.set_xlabel("Noise-free variance explained (%)"); ax.grid(axis="x")
ax.set_title("What the predictors capture"); fk.panel_label(ax, "B")
fk.model_legend(fig, short=True, extra=[(Line2D([], [], marker="o", lw=0, mfc="white", mec=C["ink"], ms=3.2, mew=0.7), "B: B2 baseline"),
                                        (Line2D([], [], marker="o", lw=0, color=C["ink"], ms=3.2), "B: H2 probe")])
save(fig, "ordering_beyond_slot")
