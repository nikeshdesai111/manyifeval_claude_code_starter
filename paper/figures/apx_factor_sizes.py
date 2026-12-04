"""How much each controlled change moves an instruction's risk, per instruction type, on one scale.
Noise-adjusted RMS change in an instruction's violation probability when only its slot changes (position; sampling noise and
the variation between orderings within a slot removed), when one companion instruction is swapped (companion), or when the
same ordered instructions are attached to another of the pool's tasks (task). Vertical lines: median over the 15 types, in each model's colour.
Filled: size detectably above zero (jackknife-t on the pools, BH across 45 type × model tests); open: not detectable.
Statistics: per-type mean squares with delete-one-pool jackknife-t intervals over the 22 test pools, shown as RMS
(lower ends clipped at 0). Sizes pre-specified; the ordering correction and the per-type tests are exploratory
(PRESPEC_completion.md), replicated on the training pools.
Takeaway: task ≫ companion > position for every model (median {med}).

Sources: tables/comp_sizes_test.csv
"""
import numpy as np
from common import C, G, fk, read, assert_ci, type_rows, save

s = read("comp_sizes_test.csv")
assert_ci(s, "rms_pp", "rms_lo_t", "rms_hi_t", "sizes")
s = s.assign(sig=s.q_bh < 0.05)
med = s.groupby(["factor", "generator"]).rms_pp.median().unstack()
print("median per type:\n", med.round(1))
assert all(med.loc["task", g] > med.loc["companion", g] > med.loc["position", g] for g in G)

FAC = [("position", "Position: move it"), ("companion", "Companion: swap one"), ("task", "Task: change it")]
fig, axs = fk.new_figure("full", ncols=3, height=3.15, width_ratios=[1, 1, 1], extra_h_in=0.55, sharey=True, sharex=True)
order = fk.type_order(s.type_id)
for i, (ax, (fac, title)) in enumerate(zip(axs, FAC)):
    d = s[s.factor == fac]
    for gi, g in enumerate(G):
        m = med.loc[fac, g]
        ax.axvline(m, color=fk.model_color(g), lw=0.8, alpha=0.55, zorder=0, ymin=0, ymax=1)
    type_rows(ax, d, "rms_pp", "rms_lo_t", "rms_hi_t", sig="sig", order=order, zero=False, xlabel="RMS change (pts)")
    if i:
        ax.tick_params(labelleft=False)
    ax.set_title(title, fontsize=7); fk.panel_label(ax, "ABC"[i])
    ax.set_xlim(0, 66); ax.set_xticks([0, 20, 40, 60])
    ax.grid(axis="x")
fk.model_legend(fig, short=True, extra=fk.sig_keys("detectable (BH)", "not detectable") +
                [(fk.mpl.lines.Line2D([], [], color=C["muted"], lw=0.8), "type median")])
save(fig, "factor_sizes")
