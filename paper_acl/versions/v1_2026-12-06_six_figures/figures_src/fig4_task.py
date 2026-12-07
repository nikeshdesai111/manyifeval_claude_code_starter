"""Figure 4: what the task-instruction effect consists of, how much of each part each predictor captures, and where
the probe's advantage sits (22 held-out pools, full design; both predictors have the structure table).

Three denominators, kept apart: rows 1-3 of each model share one denominator, the real (noise-free)
task-instruction effect = 100%; row 4 has its own, the probe's advantage over the text baseline = 100%.
Takeaway: the real effect is about half context-averaged; the probe captures about twice what the text baseline
captures, most of both effect and predictors' capture is left uncaptured, and 60-80% of the probe's advantage is in
the context-averaged part.
Sources: C3.1 (shares of the real effect), C3.3 (share of each part captured by each predictor), C3.2 (shares of
the advantage): pilots/results_page_v2/tables/explain_b2_test_tbl.csv.
"""
from common import COL, GENS, af, bare, fk, key, save, seg, val

PARTS = [("avg", "Context-averaged", 3, 7, 5, 7), ("count", "Count", 5, 11, 9, 9), ("slot", "Target slot", 7, 15, 13, 11),
         ("companions", "Which companions", 9, 19, 17, 13), ("arrangement", "Arrangement", 11, 23, 21, 15)]
# per part: key, name, C3.1 index (share of real effect), C3.3 probe index, C3.3 text index, C3.2 index (share of advantage)
share = {k: val("C3.1", i) for k, _, i, _, _, _ in PARTS}
capP = {k: val("C3.3", i) for k, _, _, i, _, _ in PARTS}
capT = {k: val("C3.3", i) for k, _, _, _, i, _ in PARTS}
adv = {k: val("C3.2", i) for k, _, _, _, _, i in PARTS}
totP, totT = val("C3.3", 3), val("C3.3", 1)

fig, axes = af.new_figure("full", nrows=3, height=0.6, extra_h_in=0.52, sharex=True)
ROWS = ["Real task–instruction effect", "Probe captures", "Text baseline captures", "Probe's advantage (own 100%)"]
for ax, g in zip(axes, GENS):
    x = 0
    for k, _, *_ in PARTS:
        w = 100 * share[k][g][0]
        x = seg(ax, 0, x, w, COL[k], label=f"{w:.0f}%", light=k in ("avg", "count", "arrangement"), min_label=5)
    for y, cap, tot in ((1, capP, totP), (2, capT, totT)):
        x = 0
        for k, _, *_ in PARTS:
            w = 100 * share[k][g][0] * max(cap[k][g][0], 0)
            x = seg(ax, y, x, w, COL[k], label=f"{w:.0f}%", light=k in ("avg", "count", "arrangement"), min_label=6)
        t = 100 * tot[g][0]
        assert abs(x - t) < 1.5, (g, y, x, t)          # parts add up to the saved total
        seg(ax, y, x, 100 - x, COL["none"], label=f"{100 - t:.0f}% not captured", light=False)
        ax.text(101, y, f"{t:.0f}%", ha="left", va="center", fontsize=7.5, fontweight="bold", color=COL["ink"])
    x, tot_adv = 0, sum(max(adv[k][g][0], 0) for k, *_ in PARTS)
    for k, _, *_ in PARTS:
        w = 100 * max(adv[k][g][0], 0) / tot_adv
        x = seg(ax, 3.25, x, w, COL[k], label=f"{w:.0f}%", light=k in ("avg", "count", "arrangement"), min_label=5)
    ax.axhline(2.62, color=COL["mute"], lw=0.5, ls=(0, (2, 2)))
    ax.set_yticks([0, 1, 2, 3.25], ROWS)
    ax.set_ylim(3.75, -0.5)
    bare(ax, (0, 108), [0, 25, 50, 75, 100], pct=True)
    ax.text(-0.31, 1.02, fk.MODEL_SHORT[g], transform=ax.transAxes, ha="left", va="bottom", fontsize=9, fontweight="bold")
axes[1].text(101, 1, "", fontsize=7)
key(fig, [(COL[k], n) for k, n, *_ in PARTS] + [(COL["none"], "Not captured")])
save(fig, "fig4_task")
