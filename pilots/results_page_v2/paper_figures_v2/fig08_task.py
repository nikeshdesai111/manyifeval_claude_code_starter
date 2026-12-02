"""The task changes which rules break, not just how many: most of the task effect is specific to the rule.
(A) One test pool, unselected (the first by ID, g03), Llama-3.1-8B: each line is one exact rule; points are its
violation rate under each of the pool's three tasks (same rules, pooled over the pool's rule configurations). If a task
were simply "harder", the lines would be parallel; instead they cross. (B) Across all pools and configurations
(k ≥ 3): noise-corrected SD of the task effect shared by all of a configuration's rules (square) and of the part
specific to each rule (circle, the task × rule interaction).
Statistics: B uses 95% percentile intervals from 10,000 bootstrap resamples of the 22 test pools; A is descriptive.
Exploratory (PRESPEC_completion.md F2), replicated on the 50 training pools.
Takeaway: rule-specific SD {inter} pts vs shared {main} pts.

Sources: results/k10_paper/test/tables/task_rule_rates.csv; tables/comp_varsplit_test.csv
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

fig, axs = fk.new_figure("full", ncols=2, height="m", width_ratios=[1.25, 1], extra_h_in=0.45)
ax = axs[0]
col = fk.model_color("llama")
xs = np.arange(len(tasks))
for rid, row in W.iterrows():
    ax.plot(xs, row.values, color=col, lw=0.9, alpha=0.75, marker="o", ms=2.4, mec="white", mew=0.4)
# right-end labels with simple vertical de-overlap
ends = sorted(((row.values[-1], fk.short_type(types[rid])) for rid, row in W.iterrows()))
placed, gap = [], 5.2
for y, name in ends:
    yy = max(y, placed[-1] + gap) if placed else y
    placed.append(yy)
    ax.plot([xs[-1] + 0.03, xs[-1] + 0.12], [y, yy], color=C["muted"], lw=0.4)
    ax.text(xs[-1] + 0.14, yy, name, fontsize=5.6, va="center", color=fk.model_color("llama", text=True))
ax.set_xticks(xs, [f"{fam[t]}\ntask" for t in tasks]); ax.set_xlim(-0.15, len(tasks) - 1 + 1.1)
ax.set_ylim(-3, 103); ax.set_ylabel("Violation rate of the rule (%)")
ax.spines["bottom"].set_bounds(0, len(tasks) - 1)
ax.set_title(f"One pool ({pool}), Llama: same rules, three tasks"); fk.panel_label(ax, "A")
ax = axs[1]
for gi, g in enumerate(G):
    m, i = vs.loc[(g, "main_task_var")], vs.loc[(g, "interaction_var")]
    ax.plot([m.sd_pp, i.sd_pp], [gi, gi], color="#C9CDD3", lw=0.8, ls=(0, (1, 1.2)), zorder=1)
    fk.dot_ci(ax, m.sd_pp, m.sd_lo, m.sd_hi, gi, model=g, marker="s", ms=3.4)
    fk.dot_ci(ax, i.sd_pp, i.sd_lo, i.sd_hi, gi, model=g, marker="o", ms=3.6)
ax.set_yticks(range(3), [fk.MODEL_SHORT[g] for g in G]); ax.set_ylim(2.6, -0.6); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 26); ax.grid(axis="x"); ax.set_xlabel("SD of the task effect across tasks (pts), $k$ ≥ 3")
ax.set_title("All pools: shared vs rule-specific"); fk.panel_label(ax, "B")
m0, i0 = vs.loc[("llama", "main_task_var")].sd_pp, vs.loc[("llama", "interaction_var")].sd_pp
ax.annotate("shared by all rules\n(task \"difficulty\")", (m0, 0), xytext=(0, 7), textcoords="offset points", ha="center", va="bottom", fontsize=5.8, color=C["muted"])
ax.annotate("specific to the rule\n(task × rule)", (i0, 0), xytext=(0, 7), textcoords="offset points", ha="center", va="bottom", fontsize=5.8, color=C["muted"])
ax.set_ylim(2.6, -1.1)
save(fig, "fig08_task")
