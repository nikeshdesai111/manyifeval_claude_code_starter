"""Figure 5: placement of the bullet-count instruction, by how list-like the task's natural answer is.

Takeaway: later placement helps tasks whose natural answer is prose and hurts tasks whose natural answer is
already a list. Observed violation rates on the 50 training pools (exploratory); no predictor involved.
Source: C2.18 (pilots/results_page_v2/tables/explain_org_train.csv).
"""
from matplotlib.lines import Line2D

from common import GENS, INK, MARK, af, clean, fk, save, val

fig, axes = af.new_figure("column", ncols=3, height=1.3, extra_h_in=0.62, sharey=True)
X = [0, 1, 2]
prose = [val("C2.18", i) for i in (0, 1, 2)]
listy = [val("C2.18", i) for i in (3, 4, 5)]
for ax, g in zip(axes, GENS):
    col = fk.model_color(g)
    for series, filled, ls in ((prose, False, (0, (3, 2))), (listy, True, "-")):
        e = [s[g][0] for s in series]
        ax.plot(X, e, color=col, lw=1.2, ls=ls, zorder=2)
        for x, s in zip(X, series):
            fk.dot_ci(ax, s[g][0], s[g][1], s[g][2], x, model=g, filled=filled, orient="v", marker=MARK[g])
    ax.set_xticks(X)
    ax.set_xticklabels(["first", "mid", "last"])
    ax.set_xlim(-0.35, 2.35)
    ax.set_title(fk.MODEL_SHORT[g], loc="left")
    clean(ax, "y")
axes[0].set_ylabel("Violation (%)")
axes[0].set_ylim(0, 48)
axes[1].set_xlabel("Slot of the bullet-count instruction")
h = [Line2D([], [], color=INK, marker="o", mfc="white", lw=1.1, ls=(0, (3, 2)), ms=4),
     Line2D([], [], color=INK, marker="o", lw=1.1, ms=4)]
fig.legend(h, ["prose-like task", "list-like task"], loc="outside upper center", ncol=2,
           frameon=False, handletextpad=0.4, columnspacing=1.0)
save(fig, "fig5_bullets")
