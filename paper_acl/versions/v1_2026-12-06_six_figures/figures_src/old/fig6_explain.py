"""Figure 6: what accounts for the probe's context-averaged task advantage (22 held-out pools; both predictors have
the structure table; feature scaling corrected after the frozen run, post hoc).

Denominator of every bar: the probe's context-averaged advantage over the text baseline for that model = 100%.
Top bar per model: a sequential accounting that adds up: the three natural-response properties jointly, what
single-instruction compliance adds beyond them, and what is accounted for by neither. Thin bars: each property
given alone; these overlap and do not add up.
Takeaway: 56-74% of the context-averaged advantage overlaps with the four behavioural references; natural
tendencies account for a third to a half and single-instruction compliance adds 14-28 points.
Sources: C3.4, C3.5 (pilots/results_page_v2/tables/explain_g_test_corrected_tbl.csv).
"""
from common import COL, GENS, af, bare, fk, key, save, seg, val

C_NAT, C_SI = "#4f7cac", "#d9a441"
nat, add, allf = val("C3.5", 14), val("C3.5", 11), val("C3.4", 14)
ALONE = [("Length", val("C3.4", 2), C_NAT), ("Organization", val("C3.4", 5), C_NAT), ("Propensity", val("C3.4", 8), C_NAT),
         ("Single-instr. compliance", val("C3.4", 11), C_SI)]

fig, axes = af.new_figure("full", ncols=3, height=1.5, extra_h_in=0.55, sharey=True)
for ax, g in zip(axes, GENS):
    n, a, t = 100 * nat[g][0], 100 * add[g][0], 100 * allf[g][0]
    assert abs(n + a - t) < 1.5, (g, n, a, t)                     # the sequential parts add up to the joint value
    x = seg(ax, 0, 0, n, C_NAT, h=0.8, label=f"{n:.0f}%")
    x = seg(ax, 0, x, a, C_SI, h=0.8, label=f"{a:.0f}%", light=False)
    seg(ax, 0, x, 100 - x, COL["none"], h=0.8, label=f"{100 - x:.0f}%", light=False)
    for i, (name, v, c) in enumerate(ALONE):
        e, lo, hi = (100 * z for z in v[g])
        y = 1.45 + i * 0.8
        ax.barh(y, e, height=0.5, color=c, alpha=0.75, zorder=2)
        ax.plot([lo, hi], [y, y], color=COL["ink"], lw=0.8, zorder=3)
    ax.axhline(0.85, color=COL["mute"], lw=0.5, ls=(0, (2, 2)))
    ax.axvline(0, color=COL["ink"], lw=0.5)
    ax.set_yticks([0] + [1.45 + i * 0.8 for i in range(4)], ["Jointly, in sequence"] + [n_ + " alone" for n_, _, _ in ALONE])
    ax.set_ylim(4.35, -0.6)
    bare(ax, (-22, 100), [0, 25, 50, 75, 100], pct=True)
    ax.set_title(fk.MODEL_SHORT[g], loc="left")
axes[1].set_xlabel("Share of the probe's context-averaged advantage")
key(fig, [(C_NAT, "natural response properties"), (C_SI, "single-instruction compliance"), (COL["none"], "accounted for by neither")])
save(fig, "fig6_explain")
