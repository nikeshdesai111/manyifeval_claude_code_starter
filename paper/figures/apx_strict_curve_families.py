"""Appendix Figures A4 and A8 (redrawn in the paper style; analyses unchanged). Labels come from figure_registry.py.

Figure A4 (strict-prefix append curve). Change in the violation risk of the instructions already in the prompt when one instruction is
appended at the end (k → k + 1, the first k instructions keep their order), test pools. Solid with band: the other instructions
already there; dashed: the instruction that was last before the append; dotted grey: all instructions already there (the original
card B curve). 9 → 10 cannot be measured this way (10-instruction orderings never extend a 9-instruction ordering). Descriptive: this
curve mixes in the end-of-list position effect; the position-balanced measure and its shape test are in Figure A5.
95% percentile intervals from 10,000 bootstrap resamples of the 22 test pools.
Source: tables/append_curve_test.csv

Figure A8 (task families). Each family's task minus the mean of the other two tasks in the same pool, same exact instruction
configurations (pts). Filled: pointwise 95% pool-bootstrap interval excludes 0. Grey band: ±2 pts equivalence margin;
no family is shown to lie within it (TOST fails for all 18). Family is confounded with the particular task texts (5–18
pools per family), so this is descriptive.
Source: results/k10_paper/test/tables/eval2_task_family.csv; tables/hyg_tost.csv
"""
import numpy as np
from common import C, G, fk, read, assert_ci, dodge, save

# ---------------------------------------------------------------- A5
ac = read("append_curve_test.csv")
assert_ci(ac, "effect_pp", "lo", "hi", "strict curve")
ac["kb"] = ac.transition.str.split("->").str[0].astype(int)
rest_pos = int((ac[ac.subset == "rest"].lo > 0).sum()); rest_n = int((ac.subset == "rest").sum())
print("rest intervals above 0:", rest_pos, "of", rest_n)
fig, axs = fk.new_figure("full", ncols=3, height="s", extra_h_in=0.62, sharey=True)
for ax, g in zip(axs, G):
    d = ac[ac.generator == g]
    r = d[d.subset == "rest"].sort_values("kb")
    fk.band(ax, r.kb, r.effect_pp, r.lo, r.hi, model=g)
    f = d[d.subset == "former_last"].sort_values("kb")
    ax.plot(f.kb, f.effect_pp, color=fk.model_color(g), ls="--", lw=1.0)
    a = d[d.subset == "all"].sort_values("kb")
    ax.plot(a.kb, a.effect_pp, color=C["muted"], ls=":", lw=1.0)
    fk.ref_line(ax, 0, "h")
    ax.set_title(fk.MODEL_SHORT[g], color=fk.model_color(g, text=True))
    ax.set_xticks(range(1, 9)); ax.set_xlabel("Instructions before the addition, $k$"); ax.grid(axis="y")
axs[0].set_ylabel("Δ risk of the instructions\nalready there (pts)")
for i, ax in enumerate(axs):
    fk.panel_label(ax, "ABC"[i])
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=C["ink"], marker="o", ms=2.8), Line2D([], [], color=C["ink"], ls="--"), Line2D([], [], color=C["muted"], ls=":")],
           ["other instructions (95% band)", "the instruction that was last", "all instructions already there"], loc="outside upper center", ncol=3)
save(fig, "strict_curve")

# ---------------------------------------------------------------- A6
fm = read("eval2_task_family.csv", "tt")
assert_ci(fm, "effect_pp", "lo", "hi", "family")
order = fm.groupby("family").n_pools.first().sort_values(ascending=False).index.tolist()
fig, ax = fk.new_figure("three_quarter", height=1.9, extra_h_in=0.55)
ax.axvspan(-2, 2, color="#EEF0F2", zorder=0, lw=0)
for gi, g in enumerate(G):
    d = fm[fm.generator == g].set_index("family").reindex(order)
    for yi, (fam, r) in enumerate(d.iterrows()):
        fk.dot_ci(ax, r.effect_pp, r.lo, r.hi, yi + dodge(gi), model=g, filled=bool(r.lo > 0 or r.hi < 0), ms=3.0)
npool = fm.groupby("family").n_pools.first()
ax.set_yticks(range(len(order)), [f"{f.title()} ({npool[f]} pools)" for f in order]); ax.set_ylim(len(order) - 0.5, -0.6)
ax.tick_params(axis="y", length=0); fk.ref_line(ax, 0, "v"); ax.grid(axis="x")
ax.text(2.2, len(order) - 0.55, "±2 pts margin", ha="left", va="bottom", fontsize=5.6, color=C["muted"])
ax.set_xticks(range(-10, 11, 5))
ax.set_xlabel("Family's task minus the pool's other two tasks (pts)")
fk.model_legend(fig, short=True, extra=fk.sig_keys("interval excludes 0", "includes 0"))
print("families excluding 0:", int(((fm.lo > 0) | (fm.hi < 0)).sum()), "of", len(fm))
save(fig, "task_families", width="three_quarter")
