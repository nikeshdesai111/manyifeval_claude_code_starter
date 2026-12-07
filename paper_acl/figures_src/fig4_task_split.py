"""Figure 4: where the task advantage resides and what accounts for it.

A  conceptual split of the task-instruction effect (no data).
B  real effect, what each predictor (with the structure table) captures, and the probe's advantage, each split into
   a context-averaged and a context-dependent part. Rows 1-3 share one denominator (the real noise-free effect);
   the advantage row has its own (the advantage = 100%).
   Source: pilots/results_page_v2/tables/explain_b2_test_tbl.csv (22 held-out pools; frozen PRESPEC_task_explanation,
   table-augmented pair adopted post hoc); intervals of the context-dependent component from the derived, scoring-only
   rerun paper_acl/derived/tables/explain_b2_test_tbl.csv (same bootstrap; paper_acl/tools/derive_fig4_components.py).
C  sequential overlap of the context-averaged advantage with behavioural references (corrected scaling, post hoc):
   pilots/results_page_v2/tables/explain_g_test_corrected_tbl.csv; the frozen run (B2/H2) and its like-for-like
   corrected value from explain_g_test.csv and explain_g_test_corrected.csv.
"""
import os

import matplotlib.pyplot as plt
from v2 import DER, FS, FS_S, GENS, NAME, P, PAL, af, bare, row, save, strip

DRAFT = os.environ.get("FIG_DRAFT") == "1"
REG = os.environ.get("FIG4_PAIR", "tbl") == "reg"       # appendix variant: panel B only, for the original pair B2 / H2
B2 = P / ("explain_b2_test.csv" if REG else "explain_b2_test_tbl.csv")
D2 = DER / "explain_b2_test_tbl.csv"
q = lambda g, comp, quantity: row(B2, generator=g, component=comp, quantity=quantity)


def dep(g, quantity):
    if DRAFT or REG:       # appendix variant: point values by subtraction (the sum of four saved components); no interval is drawn
        t, p = q(g, "total", quantity), q(g, "persistent", quantity)
        return (t[0] - p[0], float("nan"), float("nan"))
    for comp in ("persistent", "total"):                 # the derived rerun must reproduce the saved rows
        a, b = row(D2, generator=g, component=comp, quantity=quantity), q(g, comp, quantity)
        assert max(abs(x - y) for x, y in zip(a, b)) < 1e-9, (g, comp, quantity)
    return row(D2, generator=g, component="context_dependent", quantity=quantity)


if REG:
    fig = plt.figure(figsize=(af.FULL_IN, 2.25))
    b = fig.add_axes([0.24, 0.115, 0.55, 0.80])
    fig.text(0.005, 0.965, "Task--instruction effect, original predictors (B2, H2)".replace("--", "–"), fontsize=9, fontweight="bold", color=PAL["ink"], va="center")
else:
    fig = plt.figure(figsize=(af.FULL_IN, 3.9))
    sa = fig.add_axes([0.005, 0.785, 0.99, 0.15])
    strip(sa, "Change the task", "same target and exact instruction list;\ngeneral task and instruction difficulty removed",
          "Context-averaged", "the pair's mean effect over\nall lists that contain it",
          "Context-dependent", "each list's deviation from that mean:\ncount, slot, companions, arrangement")
    fig.text(0.005, 0.968, "A", fontsize=10, fontweight="bold", color=PAL["ink"], va="center")
    fig.text(0.03, 0.968, "How task effects vary across instruction lists", fontsize=9, fontweight="bold", color=PAL["ink"], va="center")
    # ------------------------------------------------------------------ B
    b = fig.add_axes([0.172, 0.09, 0.345, 0.585])
ROWS = [("Real effect", None), ("Text (B2) captures" if REG else "Text + T", "B2"), ("Probe (H2) captures" if REG else "Probe + T", "H2")]
y, yt, yl = 0.0, [], []
H = 0.74


def bar(y, parts, labels, light):
    x = 0.0
    for (w, c), lab, lt in zip(parts, labels, light):
        b.barh(y, w, left=x, height=H, color=c, edgecolor="white", linewidth=0.4, zorder=2)
        if lab and w >= 9:
            b.text(x + w / 2, y, lab, ha="center", va="center", fontsize=FS_S, color=PAL["on"] if lt else PAL["ink"], zorder=3)
        x += w


for g in GENS:
    b.text(-0.42 if REG else -0.49, y - 0.95, NAME[g], fontsize=FS, fontweight="bold", color=PAL["ink"], va="center", ha="left", transform=b.get_yaxis_transform())
    ca = 100 * q(g, "persistent", "share_of_signal")[0]
    bar(y, [(ca, PAL["gen"]), (100 - ca, PAL["spec"])], [f"{ca:.0f}%", f"{100 - ca:.0f}%"], [True, True])
    yt.append(y); yl.append("Real effect"); y += 1
    for lab, p in ROWS[1:]:
        a = 100 * q(g, "persistent", f"captured_{p}_of_total")[0]
        d = 100 * dep(g, f"captured_{p}_of_total")[0]
        t = 100 * q(g, "total", f"captured_{p}")[0]
        assert abs(a + d - t) < 0.05 and d >= 0
        bar(y, [(a, PAL["gen"]), (d, PAL["spec"]), (100 - t, PAL["none"])], [f"{a:.0f}%", None, f"{100 - t:.0f}%"], [True, True, False])
        yt.append(y); yl.append(lab); y += 1
    y += 0.25
    s, lo, hi = (100 * v for v in q(g, "persistent", "share_of_edge"))
    assert s > 50, "context-averaged part holds most of the advantage"
    bar(y, [(s, PAL["gen"]), (100 - s, PAL["spec"])], [f"{s:.0f}% [{lo:.0f}, {hi:.0f}]", f"{100 - s:.0f}%"], [True, True])
    b.plot([0, 100], [y - 0.62, y - 0.62], color=PAL["mute"], lw=0.5, ls=(0, (2, 2)), zorder=1)
    yt.append(y); yl.append("Probe advantage"); y += 2.15
b.set_yticks(yt, yl); b.set_ylim(y - 1.6, -1.5)
b.set_xlim(0, 100); b.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"]); bare(b, guides=False)
b.set_xlabel("Effect (rows 1–3) or advantage (row 4), %", fontsize=FS_S, color=PAL["mute"], labelpad=1.5)
if REG:
    save(fig, "figA_task_reg")
    raise SystemExit(0)
fig.text(0.005, 0.735, "B", fontsize=10, fontweight="bold", color=PAL["ink"], va="center")
fig.text(0.03, 0.735, "Behavior and probe advantage", fontsize=9, fontweight="bold", color=PAL["ink"], va="center")

# ------------------------------------------------------------------ C: each behavioural reference alone
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
G = P / "explain_g_test_corrected_tbl.csv"
NAT = PAL["natural"]
MK = {"llama": "o", "gemma2b": "s", "gemma9b": "D"}
PROPS = [("Natural length", "L", NAT), ("Natural organization", "F", NAT), ("Natural propensity", "N", NAT), ("Compliance alone", "S", PAL["incr"])]
c = fig.add_axes([0.735, 0.545, 0.245, 0.135])
for r, (lab, blk, col) in enumerate(PROPS):
    for j, g in enumerate(GENS):
        e, lo, hi = (100 * v for v in row(G, generator=g, component="persistent", block=blk, quantity="share_of_edge"))
        y = r + (j - 1) * 0.26
        c.plot([lo, hi], [y, y], color=col, lw=1.1, zorder=2)
        c.plot([e], [y], MK[g], color=col, ms=3.4, zorder=3)
c.set_yticks(range(4), [p_[0] for p_ in PROPS]); c.set_ylim(3.55, -0.55)
c.set_xlim(-25, 100); c.set_xticks([0, 25, 50, 75, 100]); bare(c); c.axvline(0, color=PAL["ink"], lw=0.7, zorder=1)
for g_ in GENS:                                           # compliance alone overlaps most in every model
    s_ = row(G, generator=g_, component="persistent", block="S", quantity="share_of_edge")[0]
    assert all(s_ > row(G, generator=g_, component="persistent", block=b_, quantity="share_of_edge")[0] for b_ in ("L", "F", "N"))
fig.text(0.56, 0.735, "C", fontsize=10, fontweight="bold", color=PAL["ink"], va="center")
fig.text(0.585, 0.735, "Each reference alone (overlapping)", fontsize=9, fontweight="bold", color=PAL["ink"], va="center")
c.legend([Line2D([], [], marker=MK[g], ls="", color=PAL["ink"], ms=3.4) for g in GENS], [NAME[g] for g in GENS], loc="lower right",
         bbox_to_anchor=(1.02, 1.0), ncol=3, frameon=False, fontsize=FS_S, handletextpad=0.1, columnspacing=0.6, borderaxespad=0)

# ------------------------------------------------------------------ D: sequential accounting
d = fig.add_axes([0.585, 0.09, 0.395, 0.30])
for i, g in enumerate(GENS):
    nat = 100 * row(G, generator=g, component="persistent", block="L+F+N", quantity="share_of_edge")[0]
    inc = 100 * row(G, generator=g, component="persistent", block="S_beyond_other_three", quantity="share_of_edge_increment")[0]
    al, lo, hi = (100 * v for v in row(G, generator=g, component="persistent", block="L+F+N+S", quantity="share_of_edge"))
    assert abs(nat + inc - al) < 0.1 and lo > 0
    fr = [100 * v for v in row(P / "explain_g_test.csv", generator=g, component="persistent", block="L+F+N+S", quantity="share_of_edge")]
    cr = 100 * row(P / "explain_g_test_corrected.csv", generator=g, component="persistent", block="L+F+N+S", quantity="share_of_edge")[0]
    y0 = i * 3.0
    x = 0.0
    for w, col, lt in ((nat, NAT, True), (inc, PAL["incr"], False), (100 - al, PAL["none"], False)):
        d.barh(y0, w, left=x, height=0.8, color=col, edgecolor="white", linewidth=0.4, zorder=2)
        d.text(x + w / 2, y0, f"{w:.0f}%", ha="center", va="center", fontsize=FS_S, color=PAL["on"] if lt else PAL["ink"], zorder=3)
        x += w
    d.plot([lo, hi], [y0 + 0.6, y0 + 0.6], color=PAL["ink"], lw=1.0, zorder=3)
    d.plot([al], [y0 + 0.6], "|", color=PAL["ink"], ms=4, zorder=3)
    d.text(0, y0 - 0.85, NAME[g], fontsize=FS, fontweight="bold", color=PAL["ink"], va="center")
    d.text(0, y0 + 1.25, f"B2/H2 as frozen: {fr[0]:.0f}% [{fr[1]:.0f}, {fr[2]:.0f}];  corrected: {cr:.0f}%".replace("-", "−"),
           fontsize=FS_S, color=PAL["mute"], va="center")
d.set_ylim(8.0, -1.45); d.set_yticks([])
d.set_xlim(0, 100); d.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"]); bare(d, guides=False)
d.spines["left"].set_visible(False)
d.set_xlabel("% of context-averaged advantage (corrected scaling)", fontsize=FS_S, color=PAL["mute"], labelpad=1.5)
fig.text(0.56, 0.475, "D", fontsize=10, fontweight="bold", color=PAL["ink"], va="center")
fig.text(0.585, 0.475, "Added in sequence", fontsize=9, fontweight="bold", color=PAL["ink"], va="center")
d.legend([Patch(fc=NAT), Patch(fc=PAL["incr"]), Patch(fc=PAL["none"])], ["natural", "+ compliance alone", "unexplained"],
         loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=3, columnspacing=0.6, handletextpad=0.3, frameon=False, fontsize=FS_S, handlelength=0.7,
         handleheight=0.8, borderaxespad=0)
save(fig, "figA_task_models")   # per-model version: appendix since 2026-12-07 (main: fig4_task_v3.py)
