"""Figure 5: what accounts for the probe's context-averaged task advantage (22 held-out pools; both predictors
have the structure table).

Denominator of every bar: the probe's context-averaged advantage over the text baseline for that model = 100%.
A  Each behavioral reference given alone to both predictors: share of the advantage removed. These overlap and
   must not be added.
B  Sequential accounting that does add up: the three natural-response properties jointly, what single-instruction
   compliance adds beyond them, and what neither accounts for. Values use the feature scaling corrected after the
   frozen run (post hoc); the frozen joint result is printed beside each bar.
Sources: C3.4, C3.5 (explain_g_test_corrected_tbl.csv; frozen: explain_g_test.csv).
"""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from common import COL, GENS, af, bare, fk, save, seg, val

from v2 import PAL

C_NAT, C_SI = PAL["natural"], PAL["incr"]
ALONE = [("Natural\nlength", 2, C_NAT), ("Natural\norganiz.", 5, C_NAT), ("Natural\npropens.", 8, C_NAT), ("Single-instr.\ncompliance", 11, C_SI)]
fig = plt.figure(figsize=(af.FULL_IN, 1.9), layout="constrained")
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15])
axA, axB = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
for r, (lab, idx, c) in enumerate(ALONE):
    for j, g in enumerate(GENS):
        e, lo, hi = (100 * v for v in val("C3.4", idx)[g])
        x = r + (j - 1) * 0.27
        axA.bar(x, e, width=0.25, color=c, alpha=[1.0, 0.55, 0.8][j], zorder=2)
        axA.plot([x, x], [lo, hi], color=COL["ink"], lw=0.8, zorder=3)
        axA.text(x, -26.5, ["L", "2B", "9B"][j], ha="center", va="top", fontsize=7, color=COL["mute"])
axA.axhline(0, color=COL["ink"], lw=0.5)
axA.set_xticks(range(4), [a[0] for a in ALONE]); axA.tick_params(axis="x", pad=11, length=0)
axA.set_ylim(-25, 100); axA.set_yticks([0, 25, 50, 75, 100])
axA.set_ylabel("Advantage removed (%)")
axA.grid(axis="y", color=fk.C["grid"], lw=0.6); axA.set_axisbelow(True)
axA.set_title("Each property alone (overlapping)", loc="left"); fk.panel_label(axA, "A")

nat, add, allf, frozen = val("C3.5", 14), val("C3.5", 11), val("C3.4", 14), val("C3.4", 13)
for r, g in enumerate(GENS):
    n, a, t = 100 * nat[g][0], 100 * add[g][0], 100 * allf[g][0]
    assert abs(n + a - t) < 1.5, (g, n, a, t)
    x = seg(axB, r, 0, n, C_NAT, h=0.6, label=f"{n:.0f}%")
    x = seg(axB, r, x, a, C_SI, h=0.6, label=f"{a:.0f}%", light=False)
    seg(axB, r, x, 100 - x, COL["none"], h=0.6, label=f"{100 - x:.0f}%", light=False)
    lo, hi = 100 * allf[g][1], 100 * allf[g][2]
    axB.plot([lo, hi], [r + 0.38, r + 0.38], color=COL["ink"], lw=0.9, zorder=3)
    f = [100 * v for v in frozen[g]]
    axB.text(102, r, f"frozen: {f[0]:.0f}%\n[{f[1]:.0f}, {f[2]:.0f}]".replace("-", "−"), ha="left", va="center", fontsize=7, color=COL["mute"])
axB.set_yticks(range(3), [fk.MODEL_SHORT[g] for g in GENS]); axB.set_ylim(2.6, -0.95)
bare(axB, (0, 132), [0, 25, 50, 75, 100], pct=True)
axB.set_xlabel("Share of the probe's context-averaged advantage\n(line under each bar: 95% interval of the explained share)")
axB.legend([Patch(fc=C_NAT), Patch(fc=C_SI), Patch(fc=COL["none"])], ["Natural responses", "+ single-instruction compliance", "unexplained"],
           frameon=False, loc="upper center", ncol=3, handlelength=0.9, handletextpad=0.4, columnspacing=0.9, borderaxespad=0.0, fontsize=7)
axB.set_title("Sequential accounting (adds up)", loc="left"); fk.panel_label(axB, "B")
save(fig, "fig5_explain")
