"""Appendix figure: reliability curves of the original predictors on held-out pools.
Source: results/k10_paper/test/tables/eval1_calibration.csv (ten bins with edges at the deciles of each predictor's
out-of-fold training predictions; mean prediction and observed violation rate per bin). No uncertainty is drawn: the
table holds point values per bin; pool-bootstrap intervals for ECE and calibration slope are in the appendix table.
"""
import matplotlib.pyplot as plt
import pandas as pd
from v2 import FS, FS_S, GENS, NAME, PAL, ROOT, af, save

d = pd.read_csv(ROOT / "results/k10_paper/test/tables/eval1_calibration.csv")
fig = plt.figure(figsize=(af.FULL_IN, 2.15))
for j, g in enumerate(GENS):
    ax = fig.add_axes([0.075 + j * 0.315, 0.20, 0.265, 0.66])
    ax.plot([0, 1], [0, 1], color=PAL["guide"], lw=0.8, zorder=1)
    for p, key, kw in (("B2", "text", dict(mfc="white", mew=1.0)), ("H2", "gen", {})):
        x = d[(d.generator == g) & (d.predictor == p)].sort_values("bin")
        assert len(x) == 10
        ax.plot(x.mean_pred, x.obs_rate, "-o", color=PAL[key], mec=PAL[key], ms=3.4, lw=1.0, zorder=3, label={"B2": "Text (B2)", "H2": "Probe (H2)"}[p], **kw)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.tick_params(labelsize=FS_S); ax.set_title(NAME[g], fontsize=9, fontweight="bold", color=PAL["ink"], pad=3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Mean predicted probability", fontsize=FS_S, color=PAL["mute"])
    if j == 0:
        ax.set_ylabel("Observed violation rate", fontsize=FS_S, color=PAL["mute"])
        ax.legend(frameon=False, fontsize=FS_S, loc="upper left", handlelength=1.4)
save(fig, "figA_reliability")
