"""Per-type size figures with jackknife-t intervals and BH fill (PRESPEC_completion.md F3). Reads tables/comp_sizes_test.csv.
Rewrites figures/{A_position_sensitivity_sig,C_companion_sensitivity_sig,D_task_sensitivity_family}.png and page/figures copies."""
import shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v2 as V  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
S = pd.read_csv(Path(__file__).parent / "tables/comp_sizes_test.csv")
S = S.rename(columns={"rms_lo_t": "rms_lo", "rms_hi_t": "rms_hi"})
S["sig"] = S.q_bh < 0.05
T = "filled: lower end of the jackknife-t interval above 0 after BH across 45; open: not"
def one(factor, name, xlabel):
    fig, ax = plt.subplots(figsize=(8, 6.6), constrained_layout=True)
    V.sens_plot(ax, S[S.factor == factor], "sig", f"{factor.title()} sensitivity by rule type (filled: detectable after BH)", xlabel)
    ax.legend(loc="lower right", fontsize=8)
    V.save(fig, name)
one("position", "A_position_sensitivity_sig", "RMS change over all slot pairs, sampling and ordering noise removed (pts)")
one("companion", "C_companion_sensitivity_sig", "noise-adjusted RMS change when one companion is swapped (pts)")
# task: panel A from the new sizes, panel B family as before
rms = S[S.factor == "task"]
tf = V.rd("eval2_task_family"); fams = sorted(tf.family.unique())
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.4), gridspec_kw=dict(width_ratios=[1.35, 1]), constrained_layout=True)
V.sens_plot(a1, rms, "sig", "A. Task sensitivity by rule type (filled: detectable after BH)", "noise-adjusted RMS change, same exact rules, another task (pts)")
y = np.arange(len(fams))
for i, g in enumerate(V.G):
    s = tf[tf.generator == g].set_index("family").reindex(fams)
    sig = ((s.lo > 0) | (s.hi < 0)).values; off = (i - 1) * 0.22
    a2.errorbar(s.effect_pp, y + off, xerr=[s.effect_pp - s.lo, s.hi - s.effect_pp], fmt="none", ecolor=V.COL[g], elinewidth=1.3)
    a2.scatter(s.effect_pp[sig], (y + off)[sig], s=30, color=V.COL[g], zorder=3, label=V.GEN_LABEL[g])
    a2.scatter(s.effect_pp[~sig], (y + off)[~sig], s=30, facecolor="white", edgecolor=V.COL[g], zorder=3)
for j, fam in enumerate(fams):
    a2.text(1.01, j, f"{int(tf[tf.family == fam].n_pools.iloc[0])} pools", transform=a2.get_yaxis_transform(), fontsize=8, color=V.MUTED, va="center")
a2.axvline(0, color=V.BASE, lw=1); a2.set_yticks(y, [f.title() for f in fams]); a2.invert_yaxis(); a2.grid(axis="x", color=V.GRID, lw=0.6)
a2.set_xlabel("family task − mean of the other two matched tasks (pts)")
a2.set_title("B. Task family (filled: interval excludes 0)", loc="left", fontsize=10)
for sp in ("top", "right"):
    a2.spines[sp].set_visible(False)
a1.legend(loc="lower right", fontsize=8)
V.save(fig, "D_task_sensitivity_family")
for n in ("A_position_sensitivity_sig", "C_companion_sensitivity_sig", "D_task_sensitivity_family"):
    shutil.copy(V.FIG / f"{n}.png", V.PAGE / "figures" / f"{n}.png")
print("ok")
