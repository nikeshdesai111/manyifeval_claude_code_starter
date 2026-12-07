"""Figure 3: ordered relationships between instructions: the phenomenon, its link to the probe's advantage, and
its validation.

A  The phenomenon (training pools; pairs selected for the size of their effect, so illustrations, not typical
   pairs). Target slot, list membership, count and task fixed; one companion is before instead of after the target.
   Observed change in the target's violation rate against the forecasts of the text baseline, the probe and the
   text baseline with the structure table.
B  Behavior versus advantage (training pools, registered contrasts and weights; position). For each structural
   property: the share of the real task-general positional shift it accounts for, and the share of the probe's
   task-general advantage that sits on it. Two denominators, drawn as two bar colours. The slot number accounts
   for much of the behavior and none of the advantage, because the text baseline already has it.
C  Validation (22 held-out pools, frozen specification). Each bar is the probe's task-general advantage, split into
   the part closed by ordered-companion features (quotation targets / other targets; that split is post hoc), the
   further part closed by boundary and neighbor features (secondary), and the remainder.
D  Validation: transfer. A table of append effects from training pools forecasts held-out companion replacements
   after the target better than before it.
Sources: C2.28 (A), C2.32 behaviour_registered_train.csv (B), C2.29 heldout_summary_test.csv and C2.30
diag_bytype_test.csv (C, D).
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

from common import BF, COL, GENS, af, bare, fk, row, save, seg, val

H = pd.read_csv(BF / "heldout_summary_test.csv")
C_Q, C_O, C_BN, C_OBS, C_TT = "#1f3a5f", "#4f7cac", "#86bcc4", "#3b4656", "#b7bdc8"
fig = plt.figure(figsize=(af.FULL_IN, 3.55), layout="constrained")
top, bot = fig.subfigures(2, 1, height_ratios=[1.0, 1.05])
axA, axO, axB = top.subplots(1, 3, gridspec_kw=dict(width_ratios=[4.4, 2.5, 5.3]))
axs = bot.subplots(1, 4, gridspec_kw=dict(width_ratios=[3, 3, 3, 2.6]))
axC, axD = list(axs[:3]), axs[3]

# A: two concrete ordering effects
EX = [("Quotation target,\ntitle moves (9B)", "gemma9b", 0), ("No-comma target,\nlowercase (2B)", "gemma2b", 8)]
SER = [("observed", C_OBS, 0), ("text baseline", COL["text"], 1), ("probe", COL["probe"], 2), ("text + structure table", C_TT, 3)]
for r, (lab, g, o) in enumerate(EX):
    for j, (name, c, k) in enumerate(SER):
        e, lo, hi = val("C2.28", o + k)[g]
        x = r + (j - 1.5) * 0.2
        axA.bar(x, e, width=0.19, color=c, zorder=2, label=name if r == 0 else None)
        axA.plot([x, x], [lo, hi], color=COL["ink"], lw=0.8, zorder=3)
axA.axhline(0, color=COL["ink"], lw=0.5)
axA.set_xticks(range(2), [e[0] for e in EX])
axA.set_ylabel("Change in violation (points)")
axA.grid(axis="y", color=fk.C["grid"], lw=0.6); axA.set_axisbelow(True)
axA.legend(frameon=False, loc="lower right", handlelength=0.9, handletextpad=0.4, borderaxespad=0.1, labelspacing=0.2, fontsize=7)
axA.set_title("Two ordering effects", loc="left"); fk.panel_label(axA, "A")

# B: how much of slot-fixed ordering effects each predictor captures (training pools, fold-respecting estimator)
FS = pd.read_csv(BF / "strength_order_foldsafe_train.csv")
FS = FS[FS.scope == "all pairs"]
for j, g in enumerate(GENS):
    for k, who in enumerate(("text", "probe")):
        r_ = FS[(FS.generator == g) & (FS.quantity == f"all pairs: share of the ordering effect captured by {who}")]
        assert len(r_) == 1
        e, lo, hi = 100 * r_.est.iloc[0], 100 * r_.lo_recentred.iloc[0], 100 * r_.hi_recentred.iloc[0]
        x = j + (k - 0.5) * 0.38
        axO.bar(x, e, width=0.36, color=COL[who], zorder=2)
        axO.plot([x, x], [lo, hi], color=COL["ink"], lw=0.8, zorder=3)
axO.set_xticks(range(3), ["L", "2B", "9B"]); axO.set_ylim(0, 105)
axO.set_ylabel("Ordering effect\ncaptured (%)")
axO.grid(axis="y", color=fk.C["grid"], lw=0.6); axO.set_axisbelow(True)
axO.set_title("Captured", loc="left"); fk.panel_label(axO, "B")

# B: behaviour share vs advantage share, by structural property
PROP = [("Slot\nnumber", 2, 3), ("First /\nlast", 4, 5), ("Ordered\ncompanions", 8, 9), ("Both", 10, 11)]
for r, (lab, ib, ia) in enumerate(PROP):
    for j, g in enumerate(GENS):
        for k, (idx, c) in enumerate(((ib, C_OBS), (ia, COL["probe"]))):
            e, lo, hi = (100 * v for v in val("C2.32", idx)[g])
            x = r + (j - 1) * 0.3 + (k - 0.5) * 0.13
            axB.bar(x, e, width=0.125, color=c, zorder=2)
            axB.plot([x, x], [lo, hi], color=COL["ink"], lw=0.7, zorder=3)
        axB.text(r + (j - 1) * 0.3, -4, ["L", "2B", "9B"][j], ha="center", va="top", fontsize=7, color=COL["mute"])
axB.set_xticks(range(4), [p[0] for p in PROP]); axB.tick_params(axis="x", pad=11, length=0)
axB.set_ylim(0, 105); axB.set_ylabel("Share (%)")
axB.grid(axis="y", color=fk.C["grid"], lw=0.6); axB.set_axisbelow(True)
axB.legend([Patch(fc=C_OBS), Patch(fc=COL["probe"])], ["of real task-general shift", "of probe's advantage"], frameon=False,
           loc="upper left", handlelength=0.9, handletextpad=0.4, borderaxespad=0.1, labelspacing=0.25)
axB.set_title("Behavior vs. advantage (position)", loc="left"); fk.panel_label(axB, "C")

# C: held-out closure
FACT = [("position", "Position", 0, 0), ("append", "Appending", 13, 6), ("companion", "Companions", 26, 12)]
for ax, g in zip(axC, GENS):
    for r, (f, name, o, qi) in enumerate(FACT):
        adv, alo, ahi = val("C2.29", o)[g]
        clo = val("C2.29", o + 1)[g][0]
        all3 = row(H, generator=g, factor=f, quantity="O+Bd+N||closure_x1e3")[0]
        if alo <= 0:
            ax.barh(r, max(adv, 0), height=0.62, color="white", edgecolor=COL["mute"], linewidth=0.7, zorder=2)
            ax.text(max(adv, 0) + 0.1, r, "not distinguish-\nable from 0", ha="left", va="center", fontsize=7, color=COL["mute"])
            continue
        q = min(max(val("C2.30", qi)[g][0], 0), 1) * clo
        x = seg(ax, r, 0, q, C_Q); x = seg(ax, r, x, clo - q, C_O); x = seg(ax, r, x, max(all3 - clo, 0), C_BN)
        seg(ax, r, x, max(adv - x, 0), COL["none"])
        ax.text(max(adv, x) + 0.08, r, f"{100 * clo / adv:.0f}%", ha="left", va="center", fontsize=7, color=COL["ink"])
    ax.set_yticks(range(3), [n for _, n, _, _ in FACT] if g == "llama" else [""] * 3)
    ax.set_ylim(2.55, -0.55)
    bare(ax, (0, 4.3), [0, 1, 2, 3, 4])
    ax.set_title(fk.MODEL_SHORT[g], loc="left")
axC[1].set_xlabel("Task-general advantage ($\\times$0.001)")
fk.panel_label(axC[0], "D")
bot.legend([Patch(fc=C_Q), Patch(fc=C_O), Patch(fc=C_BN), Patch(fc=COL["none"])],
           ["closed by order: quotation targets", "closed by order: other targets", "further closed by boundary, neighbors", "remaining (label: % closed by order)"],
           frameon=False, loc="outside lower center", ncol=2, handlelength=0.9, handletextpad=0.4, columnspacing=1.2, fontsize=7)

# D: transfer
for j, g in enumerate(GENS):
    for i, idx in enumerate((41, 42)):
        e, lo, hi = val("C2.29", idx)[g]
        y = i * 3.6 + j
        axD.barh(y, e, height=0.8, color=fk.model_color(g), zorder=2)
        axD.plot([lo, hi], [y, y], color=COL["ink"], lw=0.9, zorder=3)
    axD.text(20.5, 3.6 + j, fk.MODEL_SHORT[g], ha="right", va="center", fontsize=7, color=fk.model_color(g, text=True))
axD.axvline(0, color=COL["ink"], lw=0.6)
axD.set_yticks([1, 4.6], ["after\ntarget", "before\ntarget"])
axD.set_ylim(6.3, -0.7)
bare(axD, (-9, 21), [0, 10, 20])
axD.set_xlabel("Gain ($\\times$0.001)")
axD.set_title("Transfer", loc="left"); fk.panel_label(axD, "E")
save(fig, "fig3_ordered")
