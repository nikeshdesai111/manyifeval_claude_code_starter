"""The task changes which instructions break, not just how many: most of the task effect is specific to the instruction.
(A) One test pool, unselected (the first by ID, g03), Llama-3.1-8B: each line is one exact instruction; points are its
violation rate under each of the pool's three tasks (same instructions, pooled over the pool's instruction configurations). If a task
were simply "harder", the lines would be parallel; instead they cross. (B) Across all pools and configurations
(k ≥ 3): noise-corrected SD of the task effect shared by all of a configuration's instructions (square) and of the part
specific to each instruction (circle, the task × instruction interaction).
(C) Share of the text baseline B2's noise-free error that the probe H2 removes on each part (same markers as B).
In A the three instructions whose rate varies most across the three tasks (largest range; a fixed rule, not a choice)
are drawn in the model colour and labelled; the other seven are grey.
Statistics: B and C use 95% percentile intervals from 10,000 bootstrap resamples of the 22 test pools; A is descriptive.
Exploratory (PRESPEC_completion.md F2), replicated on the 50 training pools.
Takeaway: instruction-specific SD {inter} pts vs shared {main} pts.

Sources: results/k10_paper/test/tables/task_instruction_rates.csv; tables/comp_varsplit_test.csv;
pilots/k10_task_extras/tables/partB_task_edge_test.csv
"""
import numpy as np
from common import C, G, fk, read, dodge, save

tr = read("task_rule_rates.csv", "tt")
vs = read("comp_varsplit_test.csv").query("part == 'varsplit_k3plus'").set_index(["generator", "quantity"])
pool = sorted(tr.group_id.unique())[0]
ex = tr[(tr.group_id == pool) & (tr.generator == "llama")]
tasks = list(dict.fromkeys(ex.sort_values("family").task_key))
fam = ex.drop_duplicates("task_key").set_index("task_key").family.str.title()
W = ex.pivot_table(index="rule_id", columns="task_key", values="rate")[tasks]
types = ex.drop_duplicates("rule_id").set_index("rule_id").type_id
inter = {g: vs.loc[(g, "interaction_var")].sd_pp for g in G}; main = {g: vs.loc[(g, "main_task_var")].sd_pp for g in G}
print("pool", pool, "rules", len(W), "| interaction SD", {g: round(v, 1) for g, v in inter.items()}, "main SD", {g: round(v, 1) for g, v in main.items()})
assert all(inter[g] > main[g] for g in G)

import pandas as pd
from common import REPO
pb = pd.read_csv(REPO / "pilots/k10_task_extras/tables/partB_task_edge_test.csv").set_index(["generator", "part"])
for g in G:
    for part in ("rule_specific", "shared"):
        r = pb.loc[(g, part)]
        assert r.nc_lo <= r.nc_pct <= r.nc_hi and r.nc_lo > 0, (g, part)

NHI = 3
rng = (W.max(axis=1) - W.min(axis=1)).sort_values(ascending=False)
hi = list(rng.index[:NHI])
print("highlighted:", [(fk.short_type(types[r]), round(rng[r], 1)) for r in hi])
fig, axs = fk.new_figure("full", ncols=3, height=1.5, width_ratios=[1.3, 0.72, 0.66], extra_h_in=0.45, layout="constrained")
ax = axs[0]
col = fk.model_color("llama")
xs = np.arange(len(tasks))
for rid, row in W.iterrows():
    if rid in hi:
        continue
    ax.plot(xs, row.values, color="#B9BEC6", lw=0.7, marker="o", ms=2.0, mec="white", mew=0.3, zorder=1)
ends = sorted((W.loc[rid].values[-1], fk.short_type(types[rid])) for rid in hi)
placed, gap = [], 6.5
for rid in hi:
    ax.plot(xs, W.loc[rid].values, color=col, lw=1.3, marker="o", ms=3.0, mec="white", mew=0.4, zorder=3)
for y, name in ends:
    yy = max(y, placed[-1] + gap) if placed else y
    placed.append(yy)
    ax.text(xs[-1] + 0.08, yy, name, fontsize=5.8, va="center", color=fk.model_color("llama", text=True))
ax.text(xs[-1] + 0.08, 43.5, "other seven\ninstructions", fontsize=5.6, va="center", color=C["muted"])
ax.set_xticks(xs, [f"{fam[t]}\ntask" for t in tasks]); ax.set_xlim(-0.15, len(tasks) - 1 + 0.95)
ax.set_ylim(-3, 103); ax.set_ylabel("Violation rate (%)")
ax.spines["bottom"].set_bounds(0, len(tasks) - 1)
ax.set_title("One pool, Llama: same ten instructions"); fk.panel_label(ax, "A")

ax = axs[1]
for gi, g in enumerate(G):
    m, i = vs.loc[(g, "main_task_var")], vs.loc[(g, "interaction_var")]
    ax.plot([m.sd_pp, i.sd_pp], [gi, gi], color="#C9CDD3", lw=0.8, ls=(0, (1, 1.2)), zorder=1)
    fk.dot_ci(ax, m.sd_pp, m.sd_lo, m.sd_hi, gi, model=g, marker="s", ms=3.4)
    fk.dot_ci(ax, i.sd_pp, i.sd_lo, i.sd_hi, gi, model=g, marker="o", ms=3.6)
ax.set_yticks(range(3), [fk.MODEL_SHORT[g] for g in G]); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 26); ax.set_xticks([0, 10, 20]); ax.grid(axis="x"); ax.set_xlabel("SD across tasks (pts)")
ax.set_title("Size of each part"); fk.panel_label(ax, "B")
m0, i0 = vs.loc[("llama", "main_task_var")].sd_pp, vs.loc[("llama", "interaction_var")].sd_pp
ax.annotate("shared by\nthe list", (m0, 0), xytext=(0, 7), textcoords="offset points", ha="center", va="bottom", fontsize=5.6, color=C["muted"])
ax.annotate("instruction-\nspecific", (i0, 0), xytext=(0, 7), textcoords="offset points", ha="center", va="bottom", fontsize=5.6, color=C["muted"])
ax.set_ylim(2.6, -1.15)

ax = axs[2]
for gi, g in enumerate(G):
    for part, mk, dy in (("shared", "s", -0.16), ("rule_specific", "o", 0.16)):
        r = pb.loc[(g, part)]
        fk.dot_ci(ax, r.nc_pct, r.nc_lo, r.nc_hi, gi + dy, model=g, marker=mk, ms=3.4)
fk.ref_line(ax, 0, "v")
ax.set_yticks(range(3), []); ax.tick_params(axis="y", length=0); ax.set_ylim(2.6, -1.15)
ax.set_xlim(-3, 32); ax.set_xticks([0, 10, 20, 30]); ax.grid(axis="x"); ax.set_xlabel("Error removed (%)")
ax.set_title("H2 vs B2 on each"); fk.panel_label(ax, "C")
save(fig, "task")
