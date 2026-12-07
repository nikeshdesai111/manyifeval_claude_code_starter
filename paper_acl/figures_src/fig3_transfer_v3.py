"""Figure 3 (proposal v3, 2026-12-07): ordered relationships between instructions.

A  Transfer experiment, behaviour only (no predictor). Schematic: relationships are learned on training pools from one
   intervention (appending; position moves) and used to forecast a different intervention (companion replacement) on
   held-out pools, after or before the target. Beside each held-out row: the gain in squared error over the reference
   forecast, per model, with 95% pool-bootstrap intervals.
B  Share of the original task-general advantage (B2 vs H2) closed when both predictors receive ordered-companion
   features (residual augmentation), and the share remaining; whisker = 95% interval of the closed share; dagger =
   a reliable advantage and closure also without quotation targets (post hoc).
Sources: BF/heldout_summary_test.csv (frozen PRESPEC_ordered_relationships); BF/diag_bytype_test.csv (dagger).
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import v2
from v2 import BF, FS, FS_S, GENS, NAME, PAL, af, bare, row, zero

pass  # approved 2026-12-07: written to paper_acl/latex/figures
H = BF / "heldout_summary_test.csv"
q = lambda g, f, quantity: row(H, generator=g, factor=f, quantity=quantity)
S3 = "S3 appended-after table: gain on after-side minus before-side swaps_x1e3"
AFT, BEF = "S3 gain on after-side swaps_x1e3", "S3 gain on before-side swaps_x1e3"
S4 = "S4 order table from position: gain on swaps beyond presence_x1e3"
MK = {"llama": "o", "gemma2b": "s", "gemma9b": "D"}
W_IN, H_IN = af.FULL_IN, 2.5
fig = plt.figure(figsize=(W_IN, H_IN))
U = 160.0
TOP = U * H_IN / W_IN
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, U); ax.set_ylim(0, TOP); ax.axis("off")
CH = 3.5


def txt(x, y, s, size=FS_S, **kw):
    kw.setdefault("va", "center"); kw.setdefault("color", PAL["ink"])
    ax.text(x, y, s, fontsize=size, **kw)


def chips(x, y, labels, edit=()):
    for i, lab in enumerate(labels):
        xi = x + i * (CH + 0.5)
        tgt, ed = lab == "X", i in edit
        ax.add_patch(Rectangle((xi, y - CH / 2), CH, CH, fc=PAL["gen"] if tgt else ("#F3E3C3" if ed else "#E2E6EA"),
                               ec=PAL["incr"] if ed else "none", lw=1.2 if ed else 0))
        txt(xi + CH / 2, y, lab, 7.0, ha="center", color=PAL["on"] if tgt else PAL["ink"], fontweight="bold" if tgt else "normal")
    return x + len(labels) * (CH + 0.5)


def pair(x, y, before, after, e1=(), e2=()):
    xe = chips(x, y, before, e1)
    txt(xe + 1.2, y, "→", 8.5, color=PAL["text"], ha="center")
    return chips(xe + 3.0, y, after, e2)


txt(0.6, TOP - 2.6, "A", 10, fontweight="bold"); txt(4.6, TOP - 2.6, "Learn from one change, forecast another", 9, fontweight="bold")
txt(87, TOP - 2.6, "B", 10, fontweight="bold"); txt(91, TOP - 2.6, "Order closes part of the advantage", 9, fontweight="bold")

# ---- A, learn
y0 = TOP - 8.2
txt(0.6, y0, "Training pools: learn how one instruction affects another (behavior only)", color=PAL["mute"])
ya, yp = y0 - 5.0, y0 - 10.0
txt(0.6, ya, "Append C", 8); xe = pair(17, ya, ["A", "X"], ["A", "X", "C"], e2=(2,))
txt(48, ya, "append table: C after X", color=PAL["ink"])
txt(0.6, yp, "Move X", 8); xe2 = pair(17, yp, ["A", "X", "B"], ["A", "B", "X"])
txt(48, yp, "order table: B before vs. after X", color=PAL["ink"])
ax.plot([0.6, 82], [yp - 3.7, yp - 3.7], color=PAL["guide"], lw=0.6)

# ---- A, predict
y1 = yp - 6.9
txt(0.6, y1, "Held-out pools: forecast the effect of replacing a companion", color=PAL["mute"])
yA, yB, yO = y1 - 5.3, y1 - 10.3, y1 - 19.0
txt(0.6, yA, "After X", 8); pair(17, yA, ["A", "X", "B"], ["A", "X", "C"], (2,), (2,))
txt(0.6, yB, "Before X", 8); pair(17, yB, ["B", "X", "A"], ["C", "X", "A"], (0,), (0,))
txt(0.6, (yA + yB) / 2 - 6.4, "with the append table", 7, color=PAL["mute"], style="italic")
txt(0.6, yO, "Either side", 8); txt(17, yO, "with the order table", 7, color=PAL["mute"], style="italic")


def frac(yu):          # axis units -> figure fraction
    return yu / TOP


x0, w = 54.0 / U, 27.0 / U
c1 = fig.add_axes([x0, frac(yB - 2.6), w, frac(yA - yB + 5.2)])
for i, quant in enumerate((AFT, BEF)):
    for j, g in enumerate(GENS):
        e, lo, hi = q(g, "companion", quant)
        yy = i + (j - 1) * 0.27
        c1.plot([lo, hi], [yy, yy], color=PAL["ink"], lw=0.9, zorder=2)
        c1.plot([e], [yy], MK[g], color=PAL["ink"], ms=3.4, zorder=3)
for g in GENS:
    assert q(g, "companion", S3)[1] > 0 and q(g, "companion", AFT)[1] > 0, "after-side transfer and after-minus-before must hold in every model"
c1.set_ylim(1.52, -0.52); c1.set_yticks([]); c1.set_xlim(-9, 21); c1.set_xticks([0, 10, 20]); bare(c1); zero(c1)
c1.tick_params(axis="x", labelsize=7, pad=1)
c2 = fig.add_axes([x0, frac(yO - 2.3), w, frac(4.6)])
for j, g in enumerate(GENS):
    e, lo, hi = q(g, "companion", S4)
    assert lo > 0
    yy = (j - 1) * 0.27
    c2.plot([lo, hi], [yy, yy], color=PAL["ink"], lw=0.9, zorder=2); c2.plot([e], [yy], MK[g], color=PAL["ink"], ms=3.4, zorder=3)
c2.set_ylim(0.55, -0.55); c2.set_yticks([]); c2.set_xlim(-0.9, 2.5); c2.set_xticks([0, 1, 2]); bare(c2); zero(c2)
c2.tick_params(axis="x", labelsize=7, pad=1)
c2.set_xlabel("MSE gain over reference forecast (×0.001)", fontsize=FS_S, color=PAL["mute"], labelpad=1.5, x=0.2)
fig.legend([Line2D([], [], marker=MK[g], ls="", color=PAL["ink"], ms=3.4) for g in GENS], [NAME[g] for g in GENS], loc="lower left",
           bbox_to_anchor=(0.0, 0.0), ncol=1, frameon=False, fontsize=FS_S, handletextpad=0.1, labelspacing=0.2, borderaxespad=0.2)

# ---- B: closed and remaining share of the original task-general advantage
bx = fig.add_axes([105 / U, 0.15, 44 / U, 0.68])
DG = BF / "diag_bytype_test.csv"
FACT = [("position", "Position"), ("append", "Appending"), ("companion", "Companions")]
y, yt, yl, beyond = 0, [], [], set()
for g in GENS:
    bx.text(-0.03, y - 0.82, NAME[g], fontsize=FS, fontweight="bold", color=PAL["ink"], va="center", ha="right", transform=bx.get_yaxis_transform())
    for f, lab in FACT:
        adv = q(g, f, "adv_general_x1e3|B2 vs H2")
        if adv[1] <= 0:                                   # no reliable advantage: a share has no denominator
            bx.text(2, y, "no reliable initial advantage", fontsize=FS_S, color=PAL["mute"], va="center", style="italic")
        else:
            e, lo, hi = (100 * v for v in q(g, f, "O||closure_share"))
            assert q(g, f, "O||closure_x1e3")[1] > 0 and 0 < lo and hi < 100
            nq = (row(DG, generator=g, factor=f, quantity="WITHOUT QUOTATION||adv_x1e3")[1] > 0
                  and row(DG, generator=g, factor=f, quantity="WITHOUT QUOTATION||closure_x1e3")[1] > 0)
            beyond |= {(g, f)} if nq else set()
            bx.barh(y, e, height=0.66, color=PAL["incr"], zorder=2)
            bx.barh(y, 100 - e, left=e, height=0.66, color=PAL["gen"], zorder=2)
            bx.plot([lo, hi], [y, y], color=PAL["ink"], lw=1.0, zorder=4)
            bx.plot([lo, lo], [y - 0.16, y + 0.16], color=PAL["ink"], lw=1.0, zorder=4); bx.plot([hi, hi], [y - 0.16, y + 0.16], color=PAL["ink"], lw=1.0, zorder=4)
            bx.text(102, y, f"{e:.0f}%" + ("†" if nq else ""), fontsize=FS_S, color=PAL["ink"], va="center")
        yt.append(y); yl.append(lab); y += 1
    y += 1.0
assert beyond == {("gemma2b", "position"), ("gemma2b", "append"), ("gemma2b", "companion"), ("llama", "append"), ("llama", "companion")}, beyond
bx.set_yticks(yt, yl); bx.set_ylim(y - 1.55, -1.3)
bx.set_xlim(0, 100); bx.set_xticks([0, 50, 100]); bare(bx, guides=False)
bx.set_xlabel("% of original task-general advantage", fontsize=FS_S, color=PAL["mute"], labelpad=1.5)
bx.legend([Rectangle((0, 0), 1, 1, fc=PAL["incr"]), Rectangle((0, 0), 1, 1, fc=PAL["gen"])], ["closed by order", "remaining"], loc="lower left",
          bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False, fontsize=FS_S, handlelength=0.9, handletextpad=0.35, columnspacing=1.0, borderaxespad=0)
v2.save(fig, "fig3_transfer")
