"""Figure 2 (proposal v3, 2026-12-07): where the instruction-list advantage resides. Equal-model averages.

A  For each list factor: the real effect (= 100% within each model), and what the ORIGINAL text baseline (B2) and probe
   (H2) forecast of it, split into a task-general part, a task-specific part and the uncaptured remainder. Each share
   is normalised by that model's own total noise-corrected effect, then averaged over the three models with equal
   weight. Whisker: 95% interval of the total captured share (same pool resample for the three models).
B  Text-minus-probe squared error (x0.001) on each part, for the original pair (open) and with the structure table T
   given to both (filled); equal-model mean with synchronized 95% intervals; small grey marks: the three models.
   Right: the paired change (original minus +T) of the mean with its interval.
Estimator: corrected population-oriented split (the paper's primary; exact and design-based versions in the appendix).
Source: paper_acl/derived/avg/tables/model_average.csv (paper_acl/tools/model_average.py), from the held-out original
lists with corrected weights; post hoc.
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import v2
from v2 import FS, FS_S, GENS, PAL, af, bare, row, zero

pass  # approved 2026-12-07: written to paper_acl/latex/figures
MA = v2.ROOT / "paper_acl/derived/avg/tables/model_average.csv"
q = lambda f, quantity, g="mean": row(MA, source="l1", scope=f, quantity=quantity, generator=g)
FACT = [("position", "Position"), ("append", "Appending"), ("companion", "Companions")]
MK = {"llama": "o", "gemma2b": "s", "gemma9b": "D"}
fig = plt.figure(figsize=(af.FULL_IN, 2.7))
T = dict(fontweight="bold", color=PAL["ink"], va="center")
fig.text(0.005, 0.962, "A", fontsize=10, **T); fig.text(0.03, 0.962, "What the original predictors capture", fontsize=9, **T)
fig.text(0.005, 0.45, "B", fontsize=10, **T); fig.text(0.03, 0.45, "What explicit structure changes", fontsize=9, **T)
X0, W, GAP = 0.125, 0.262, 0.03

for i, (f, name) in enumerate(FACT):
    # ------------------------------------------------------------ A
    a = fig.add_axes([X0 + i * (W + GAP), 0.625, W, 0.25])
    a.set_title(name, fontsize=FS, fontweight="bold", color=PAL["ink"], pad=2)
    g_, s_ = 100 * q(f, "share_of_signal_general")[0], 100 * q(f, "share_of_signal_specific")[0]
    assert abs(g_ + s_ - 100) < 1e-6
    a.barh(0, g_, color=PAL["gen"], height=0.62, zorder=2); a.barh(0, s_, left=g_, color=PAL["spec"], height=0.62, zorder=2)
    a.text(g_ / 2, 0, f"{g_:.0f}", ha="center", va="center", fontsize=FS_S, color=PAL["on"])
    a.text(g_ + s_ / 2, 0, f"{s_:.0f}", ha="center", va="center", fontsize=FS_S, color=PAL["on"])
    tot = {}
    for r, p in enumerate(("B2", "H2"), start=1):
        cg, cs, un = (100 * q(f, f"{k}|{p}")[0] for k in ("captured_general_of_total", "captured_specific_of_total", "uncaptured_of_total"))
        assert abs(cg + cs + un - 100) < 1e-6 and cg > 0 and cs > 0, (f, p, cg, cs, un)
        a.barh(r, cg, color=PAL["gen"], height=0.62, zorder=2); a.barh(r, cs, left=cg, color=PAL["spec"], height=0.62, zorder=2)
        a.barh(r, un, left=cg + cs, color=PAL["none"], height=0.62, zorder=2)
        a.text(cg / 2, r, f"{cg:.0f}", ha="center", va="center", fontsize=FS_S, color=PAL["on"])
        e, lo, hi = (100 * v for v in q(f, f"captured_total_of_total|{p}"))
        assert abs(e - cg - cs) < 1e-6
        a.plot([lo, hi], [r + 0.43, r + 0.43], color=PAL["ink"], lw=0.9, zorder=4)
        a.plot([e, e], [r + 0.35, r + 0.51], color=PAL["ink"], lw=0.9, zorder=4)
        a.text(97, r, f"{un:.0f}", ha="right", va="center", fontsize=FS_S, color=PAL["mute"])
        tot[p] = (e, lo, hi)
    assert tot["H2"][0] > tot["B2"][0]
    a.set_xlim(0, 100); a.set_ylim(2.62, -0.42); a.set_xticks([0, 50, 100]); bare(a, guides=False)
    a.tick_params(axis="x", pad=1)
    a.set_yticks(range(3), ["Real effect", "Text (B2)", "Probe (H2)"] if i == 0 else ["", "", ""])
    if i == 1:
        a.set_xlabel("% of each model's real effect, equal-model mean", fontsize=FS_S, color=PAL["mute"], labelpad=1.5)
    # ------------------------------------------------------------ B
    b = fig.add_axes([X0 + i * (W + GAP), 0.115, W, 0.285])
    for r, (c, key) in enumerate((("general", "gen"), ("specific", "spec"))):
        o, t_, ch = q(f, f"advantage_{c}_x1e3|reg"), q(f, f"advantage_{c}_x1e3|tbl"), q(f, f"advantage_change_{c}_x1e3|reg_minus_tbl")
        y = r * 1.45
        for j, g in enumerate(GENS):                     # the three models: small grey marks under the mean
            yo = y + 0.47
            mo, mt = q(f, f"advantage_{c}_x1e3|reg", g)[0], q(f, f"advantage_{c}_x1e3|tbl", g)[0]
            b.plot([mo, mt], [yo, yo], color="#B6BEC7", lw=0.5, zorder=1)
            b.plot([mo], [yo], MK[g], mfc="white", mec="#7B8794", mew=0.6, ms=2.6, zorder=2)
            b.plot([mt], [yo], MK[g], color="#7B8794", ms=2.6, zorder=2)
        yo_, yt_ = y - 0.13, y + 0.13                    # original above, +T below, each with its own interval
        b.plot([o[1], o[2]], [yo_, yo_], color=PAL[key], lw=0.9, zorder=3)
        b.plot([t_[1], t_[2]], [yt_, yt_], color=PAL[key], lw=0.9, zorder=3)
        b.plot([o[0]], [yo_], "o", mfc="white", mec=PAL[key], mew=1.2, ms=4.6, zorder=5)
        b.plot([t_[0]], [yt_], "o", color=PAL[key], ms=4.4, zorder=6)
        b.text(3.6, y - 0.5, f"Δ {-ch[0]:+.2f} [{-ch[2]:.2f}, {-ch[1]:.2f}]".replace("-", "−"), fontsize=7, color=PAL["mute"], ha="right", va="center")
    b.set_xlim(-0.6, 3.6); b.set_ylim(2.15, -0.85); b.set_xticks([0, 1, 2, 3]); bare(b); zero(b)
    b.tick_params(axis="x", pad=1)
    b.set_yticks([0, 1.45], ["general", "specific"] if i == 0 else ["", ""])
    if i == 0:
        for lab, key in zip(b.get_yticklabels(), ("gen", "spec")):
            lab.set_color(PAL[key]); lab.set_fontweight("bold")
    if i == 1:
        b.set_xlabel("Text minus probe squared error (×0.001), equal-model mean", fontsize=FS_S, color=PAL["mute"], labelpad=1.5)
    # the reduction of the task-general mean is reliable in every factor; no change of the task-specific mean is established
    assert q(f, "advantage_change_general_x1e3|reg_minus_tbl")[1] > 0
    cs_ = q(f, "advantage_change_specific_x1e3|reg_minus_tbl")
    assert cs_[1] < 0 < cs_[2], (f, cs_)

fig.legend([Rectangle((0, 0), 1, 1, fc=PAL[k]) for k in ("gen", "spec", "none")], ["task-general", "task-specific", "not captured"], loc="center right",
           bbox_to_anchor=(0.995, 0.962), ncol=3, frameon=False, fontsize=FS_S, handlelength=0.9, handletextpad=0.35, columnspacing=0.9, borderaxespad=0)
fig.legend([Line2D([], [], marker="o", ls="", mfc="white", mec=PAL["ink"], mew=1.2, ms=5.0), Line2D([], [], marker="o", ls="", color=PAL["ink"], ms=4.6),
            Line2D([], [], marker="o", ls="", color="#7B8794", ms=2.6), Line2D([], [], ls="")],
           ["original (B2, H2)", "with structure (+T)", "single models", "Δ: change with T"], loc="center right", bbox_to_anchor=(0.995, 0.45), ncol=4, handlelength=0.8, handletextpad=0.35, frameon=False,
           fontsize=FS_S, columnspacing=0.8, borderaxespad=0)
v2.save(fig, "fig2_list")
