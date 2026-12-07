"""Figure 3: ordered relationships between instructions.

A  The behavioural phenomenon: with the target's slot, the list, the count and the task fixed, a companion placed before
   the target instead of after it changes the target's violation rate; observed change and each original predictor's
   forecast for one quotation pair and one pair without quotation (pairs chosen for effect size; training pools,
   out of fold, exploratory). Source: BF/examples_slot_fixed_train.csv.
B  Direct predictive capability on such slot-fixed ordering effects: share of the effect's mean square captured by B2
   and by H2 across all type pairs, and without quotation targets (training pools; fold-respecting estimator;
   recentred 95% intervals). Source: BF/strength_order_foldsafe_train.csv.
C  Cross-intervention transfer on held-out pools (behaviour only): a table learned from appending forecasts swaps
   after the target better than before it; an order table learned from position moves forecasts swaps.
D  Share of the original task-general advantage closed when both predictors receive ordered-companion features; a
   dagger marks cells whose absolute closure is also positive without quotation targets (post hoc, unadjusted).
   C, D: BF/heldout_summary_test.csv (frozen PRESPEC_ordered_relationships); dagger: BF/diag_bytype_test.csv.
"""
import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from v2 import BF, FS, FS_S, GENS, NAME, PAL, af, bare, row, save, zero

H = BF / "heldout_summary_test.csv"
q = lambda g, f, quantity: row(H, generator=g, factor=f, quantity=quantity)
S3 = "S3 appended-after table: gain on after-side minus before-side swaps_x1e3"
AFT, BEF = "S3 gain on after-side swaps_x1e3", "S3 gain on before-side swaps_x1e3"
S4 = "S4 order table from position: gain on swaps beyond presence_x1e3"
T = dict(fontweight="bold", color=PAL["ink"], va="center")

# Author's decision (2026-12-07): the main figure keeps the two held-out panels (transfer, closure); the two
# training-pool panels (behaviour, direct skill) are the appendix figure figA_ordering_train (FIG3_PART=train).
TRAIN = os.environ.get("FIG3_PART", "main") == "train"
if TRAIN:
    fig = plt.figure(figsize=(af.FULL_IN, 2.0))
    fig.text(0.005, 0.95, "A", fontsize=10, **T); fig.text(0.03, 0.95, "Order changes behavior (target slot fixed)", fontsize=9, **T)
    fig.text(0.535, 0.95, "B", fontsize=10, **T); fig.text(0.56, 0.95, "Ordering effects captured", fontsize=9, **T)
    RA, RB = [0.112, 0.21, 0.36, 0.56], [0.672, 0.21, 0.318, 0.60]
else:
    fig = plt.figure(figsize=(af.FULL_IN, 2.2))
    fig.text(0.005, 0.95, "A", fontsize=10, **T); fig.text(0.03, 0.95, "Transfer to held-out swaps", fontsize=9, **T)
    fig.text(0.535, 0.95, "B", fontsize=10, **T); fig.text(0.56, 0.95, "Gap closed by companion order", fontsize=9, **T)

if TRAIN:
    # ------------------------------------------------------------------ A: two slot-fixed ordering effects
    a = fig.add_axes(RA)
    EX = BF / "examples_slot_fixed_train.csv"
    PAIRS = [("quotation", "title", "Quotation, title before vs. after"), ("no comma", "all lowercase", "No commas, lowercase before vs. after")]
    y, yt, yl = 0.0, [], []
    for tgt, comp, lab in PAIRS:
        a.text(-0.30, y - 0.85, lab, fontsize=FS_S, color=PAL["ink"], va="center", ha="left", style="italic", transform=a.get_yaxis_transform())
        for g in GENS:
            o = row(EX, generator=g, target=tgt, companion=comp, quantity="observed")
            t_, p_ = (row(EX, generator=g, target=tgt, companion=comp, quantity=k_) for k_ in ("B2", "H2"))
            a.plot([o[1], o[2]], [y, y], color=PAL["ink"], lw=1.0, zorder=2)
            a.plot([o[0]], [y], "D", color=PAL["ink"], ms=4.2, zorder=3)
            a.plot([t_[0]], [y], "o", mfc="white", mec=PAL["text"], mew=1.1, ms=4.0, zorder=4)
            a.plot([p_[0]], [y], "o", color=PAL["gen"], ms=3.6, zorder=5)
            yt.append(y); yl.append(NAME[g]); y += 1
        y += 1.1
    a.set_yticks(yt, yl); a.set_ylim(y - 1.6, -1.35)
    a.set_xlim(-62, 30); a.set_xticks([-60, -40, -20, 0, 20]); bare(a); zero(a)
    a.set_xlabel("Change in violation rate (points)", fontsize=FS_S, color=PAL["mute"], labelpad=1.5)
    a.legend([Line2D([], [], marker="D", ls="-", lw=1.0, color=PAL["ink"], ms=4.2), Line2D([], [], marker="o", ls="", mfc="white", mec=PAL["text"], mew=1.1, ms=4.0),
              Line2D([], [], marker="o", ls="", color=PAL["gen"], ms=3.6)], ["Observed", "Text (B2)", "Probe (H2)"], loc="lower right", bbox_to_anchor=(1.02, 1.0),
             ncol=3, frameon=False, fontsize=FS_S, handletextpad=0.2, columnspacing=0.7, borderaxespad=0)
    g9 = {k_: row(EX, generator="gemma9b", target="quotation", companion="title", quantity=k_)[0] for k_ in ("observed", "B2", "H2")}
    assert abs(g9["H2"] - g9["observed"]) < abs(g9["B2"] - g9["observed"])

    # ------------------------------------------------------------------ B: share of slot-fixed ordering effects captured
    b = fig.add_axes(RB)
    SO = BF / "strength_order_foldsafe_train.csv"
    XL = (-10, 105)
    y, yt, yl = 0.0, [], []
    for g in GENS:
        b.text(-0.03, y - 0.8, NAME[g], fontsize=FS, fontweight="bold", color=PAL["ink"], va="center", ha="right", transform=b.get_yaxis_transform())
        for scope, lab in (("all pairs", "All pairs"), ("without quotation targets", "No quotation")):
            for who, key, mk in (("text", "text", dict(mfc="white", mec=PAL["text"], mew=1.1, ms=4.0)), ("probe", "gen", dict(color=PAL["gen"], ms=3.8))):
                import pandas as pd
                d_ = pd.read_csv(SO); d_ = d_[(d_.generator == g) & (d_.scope == scope) & (d_.quantity == f"all pairs: share of the ordering effect captured by {who}")]
                assert len(d_) == 1
                e, lo, hi = 100 * d_.est.iloc[0], 100 * d_.lo_recentred.iloc[0], 100 * d_.hi_recentred.iloc[0]
                yy = y + (0.17 if who == "probe" else -0.17)
                b.plot([max(lo, XL[0]), min(hi, XL[1])], [yy, yy], color=PAL[key], lw=1.0, zorder=2)
                if lo < XL[0]:
                    b.plot([XL[0] + 1.5], [yy], "<", color=PAL[key], ms=3, zorder=3)      # interval extends beyond the axis
                if hi > XL[1]:
                    b.plot([XL[1] - 1.5], [yy], ">", color=PAL[key], ms=3, zorder=3)
                b.plot([e], [yy], "o", zorder=4, **mk)
            yt.append(y); yl.append(lab); y += 1
        y += 0.95
    b.set_yticks(yt, yl); b.set_ylim(y - 1.5, -1.25)
    b.set_xlim(*XL); b.set_xticks([0, 25, 50, 75, 100]); bare(b); zero(b)
    b.set_xlabel("% of ordering effect captured", fontsize=FS_S, color=PAL["mute"], labelpad=1.5)

    save(fig, "figA_ordering_train")
    raise SystemExit(0)

raise SystemExit("main Figure 3 is drawn by fig3_transfer_v3.py since 2026-12-07; this script only draws figA_ordering_train (FIG3_PART=train)")
# ------------------------------------------------------------------ C: transfer (held-out, behaviour only)
c1 = fig.add_axes([0.112, 0.57, 0.235, 0.23])
c2 = fig.add_axes([0.112, 0.155, 0.235, 0.20])
for i, g in enumerate(GENS):
    af_, be = q(g, "companion", AFT), q(g, "companion", BEF)
    d = q(g, "companion", S3)
    assert d[1] > 0, "S3: after-minus-before interval must exclude zero"
    c1.barh(i - 0.19, af_[0], height=0.34, color=PAL["ink"], zorder=2)
    c1.barh(i + 0.19, be[0], height=0.34, facecolor="white", edgecolor=PAL["ink"], linewidth=0.8, zorder=2)
    c1.text(1.04, i, f"$\\Delta$ {d[0]:.1f} [{d[1]:.1f}, {d[2]:.1f}]", fontsize=FS_S, color=PAL["ink"], va="center", transform=c1.get_yaxis_transform())
c1.set_yticks(range(3), [NAME[g] for g in GENS]); c1.set_ylim(2.6, -0.6)
c1.set_xlim(-8, 20); c1.set_xticks([-5, 0, 5, 10, 15]); bare(c1); zero(c1)
c1.text(0.0, 1.04, "Learned from appending:  ■ after target  □ before", transform=c1.transAxes, fontsize=FS_S, color=PAL["ink"], va="bottom")
for i, g in enumerate(GENS):
    e, lo, hi = q(g, "companion", S4)
    assert lo > 0
    c2.plot([lo, hi], [i, i], color=PAL["ink"], lw=1.2, zorder=2); c2.plot([e], [i], "o", color=PAL["ink"], ms=4.0, zorder=3)
    c2.text(1.04, i, f"{e:.2f} [{lo:.2f}, {hi:.2f}]", fontsize=FS_S, color=PAL["ink"], va="center", transform=c2.get_yaxis_transform())
c2.set_yticks(range(3), [NAME[g] for g in GENS]); c2.set_ylim(2.6, -0.6)
c2.set_xlim(0, 2.5); c2.set_xticks([0, 1, 2]); bare(c2); zero(c2)
c2.text(0.0, 1.05, "Learned from position changes", transform=c2.transAxes, fontsize=FS_S, color=PAL["ink"], va="bottom")
c2.set_xlabel("Gain in MSE (×0.001)", fontsize=FS_S, color=PAL["mute"], labelpad=1.5)

# ------------------------------------------------------------------ D: gap closed by ordered-companion features
dax = fig.add_axes([0.672, 0.155, 0.318, 0.70])
DG = BF / "diag_bytype_test.csv"
FACT = [("position", "Position"), ("append", "Appending"), ("companion", "Companions")]
y, yt, yl, beyond = 0, [], [], set()
for g in GENS:
    dax.text(-0.03, y - 0.8, NAME[g], fontsize=FS, fontweight="bold", color=PAL["ink"], va="center", ha="right", transform=dax.get_yaxis_transform())
    for f, lab in FACT:
        adv = q(g, f, "adv_general_x1e3|B2 vs H2")
        if adv[1] <= 0:                                   # no reliable advantage: a share has no denominator
            dax.text(6, y, "No reliable initial gap", fontsize=FS_S, color=PAL["mute"], va="center", style="italic")
        else:
            e, lo, hi = (100 * v for v in q(g, f, "O||closure_share"))
            assert q(g, f, "O||closure_x1e3")[1] > 0
            # dagger: without quotation targets there is still a reliable advantage AND a reliable closure of it
            nq = (row(DG, generator=g, factor=f, quantity="WITHOUT QUOTATION||adv_x1e3")[1] > 0
                  and row(DG, generator=g, factor=f, quantity="WITHOUT QUOTATION||closure_x1e3")[1] > 0)
            beyond |= {(g, f)} if nq else set()
            dax.plot([lo, hi], [y, y], color=PAL["gen"], lw=1.4, zorder=2); dax.plot([e], [y], "o", color=PAL["gen"], ms=4.2, zorder=3)
            dax.text(hi + 2, y, f"{e:.0f}%" + ("†" if nq else ""), fontsize=FS_S, color=PAL["ink"], va="center")
        yt.append(y); yl.append(lab); y += 1
    y += 1.05
# beyond-quotation closure is supported on Gemma-2B (all three factors) and on Llama for appending and companions only
assert beyond == {("gemma2b", "position"), ("gemma2b", "append"), ("gemma2b", "companion"), ("llama", "append"), ("llama", "companion")}, beyond
dax.set_yticks(yt, yl); dax.set_ylim(y - 1.6, -1.25)
dax.set_xlim(0, 85); dax.set_xticks([0, 20, 40, 60, 80], ["0%", "20%", "40%", "60%", "80%"]); bare(dax); zero(dax)
dax.set_xlabel("Share of original task-general advantage closed", fontsize=FS_S, color=PAL["mute"], labelpad=1.5)
save(fig, "fig3_transfer")
