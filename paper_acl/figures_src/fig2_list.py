"""Figure 2: where the instruction-list advantage resides (first decomposition).

A  conceptual split of a list change's effect (no data).
B  for position, appending and companions: the real (noise-free) squared shift split into a task-general and a
   task-specific part, and how much of each part the ORIGINAL predictors (B2, H2; the registered pair) capture, all on
   ONE denominator, the total real effect of that factor and model. Negative capture is drawn left of zero.
   (Author's decision, 2026-12-06: the main panel shows the original pair, so that the advantage is visible before
   any structural information is supplied; the same display for B2+T / H2+T is the appendix figure figA_list_tbl,
   written by this script with FIG2_PAIR=tbl.)
C  what explicit structure does: the probe's advantage in each part, in absolute units (x 1e-3 squared error on the
   shift), for the original pair (open) and with the structure table given to both (filled), 95% pool-bootstrap
   intervals of the paired difference.
Source: pilots/results_page_v2/tables/explain_l1_test_reweighted.csv (22 held-out pools, original chain lists,
corrected three-task split; frozen PRESPEC_position_explanations, weights corrected post hoc, METHODOLOGY 2.21;
appending and companion rows are secondary). Captured shares on the common denominator are
captured_c x signal_c / signal_total, an identity checked against the derived table when it exists
(paper_acl/derived/tables/explain_l1_test_reweighted_derived.csv), which also carries their intervals.
"""
import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from v2 import DER, FS, FS_S, GENS, NAME, P, PAL, af, bare, row, save, strip, zero

L1 = P / "explain_l1_test_reweighted.csv"
D1 = DER / "explain_l1_test_reweighted_derived.csv"
TBL = os.environ.get("FIG2_PAIR", "reg") == "tbl"            # appendix variant: coverage of B2+T and H2+T only
PREDS = (("Text+T captures", "B2+T"), ("Probe+T captures", "H2+T")) if TBL else (("Text (B2)", "B2"), ("Probe (H2)", "H2"))
FACT = [("position", "Position"), ("append", "Appending"), ("companion", "Companions")]
q = lambda g, f, quantity: row(L1, generator=g, factor=f, subset="all", quantity=quantity)


def parts(g, f, pred=None):
    """(% task-general, % task-specific) of the total real effect: the effect itself, or what `pred` captures."""
    tot = q(g, f, "signal_total_x1e3")[0]
    out = []
    for c in ("general", "specific"):
        s = q(g, f, f"signal_{c}_x1e3")[0]
        v = 100 * s / tot * (1 if pred is None else q(g, f, f"captured_{c}|{pred}")[0])
        if D1.exists():
            name = f"share_of_signal_{c}" if pred is None else f"captured_{c}_of_total|{pred}"
            assert abs(100 * row(D1, generator=g, factor=f, subset="all", quantity=name)[0] - v) < 1e-6, (g, f, name)
        out.append(v)
    return out


T = dict(fontweight="bold", color=PAL["ink"], va="center")
if TBL:
    fig = plt.figure(figsize=(af.FULL_IN, 2.25))
    BY, BH, TY = 0.13, 0.63, 0.955
    fig.text(0.005, TY, "Share captured with structure (%)", fontsize=9, **T)
else:
    fig = plt.figure(figsize=(af.FULL_IN, 4.0))
    BY, BH, TY = 0.385, 0.335, 0.775
    sa = fig.add_axes([0.005, 0.815, 0.99, 0.125])
    strip(sa, "Change the instruction list", "position · appending · companions; same target;\neach contrast repeated under the pool's 3 tasks",
          "Task-general", "the mean of the three\ntasks' shifts",
          "Task-specific", "each task's deviation\nfrom that mean")
    fig.text(0.005, 0.972, "A", fontsize=10, **T); fig.text(0.03, 0.972, "How list effects vary across tasks", fontsize=9, **T)
    fig.text(0.005, TY, "B", fontsize=10, **T); fig.text(0.03, TY, "Share of the list effect captured (%)", fontsize=9, **T)
    fig.text(0.005, 0.318, "C", fontsize=10, **T); fig.text(0.03, 0.318, "Probe advantage by component", fontsize=9, **T)

X0, W, GAP = 0.172, 0.258, 0.02
H = 0.74
for j, (f, title) in enumerate(FACT):
    # ------------------------------------------------------------ B
    b = fig.add_axes([X0 + j * (W + GAP), BY, W, BH])
    y, yt, yl = 0.0, [], []
    for g in GENS:
        if j == 0:
            b.text(-0.66, y - 0.95, NAME[g], fontsize=FS, fontweight="bold", color=PAL["ink"], va="center", ha="left", transform=b.get_yaxis_transform())
        for lab, pred in (("Real effect", None),) + PREDS:
            ge, sp = parts(g, f, pred)
            b.barh(y, ge, left=0, height=H, color=PAL["gen"], edgecolor="white", linewidth=0.4, zorder=2)
            if sp >= 0:
                b.barh(y, sp, left=ge, height=H, color=PAL["spec"], edgecolor="white", linewidth=0.4, zorder=2)
                end = ge + sp
            else:                                         # negative capture: drawn left of zero, hatched
                b.barh(y, sp, left=0, height=H, color=PAL["spec"], edgecolor="white", linewidth=0.4, hatch="////", zorder=2)
                end = ge
            b.text(ge / 2, y, f"{ge:.0f}", ha="center", va="center", fontsize=FS_S, color=PAL["on"], zorder=3)
            if pred is None:
                assert abs(ge + sp - 100) < 1e-6
                b.text(ge + sp / 2, y, f"{sp:.0f}", ha="center", va="center", fontsize=FS_S, color=PAL["on"], zorder=3)
            else:
                b.barh(y, 100 - end, left=end, height=H, color=PAL["none"], edgecolor="white", linewidth=0.4, zorder=2)
                b.text(end + 2.5, y, (f"{sp:.0f}" if round(sp) != 0 else ("−0" if sp < 0 else "0")).replace("-", "−"), ha="left", va="center", fontsize=FS_S, color=PAL["spec"], zorder=3)
            yt.append(y); yl.append(lab); y += 1
        y += 1.35
    b.set_yticks(yt, yl if j == 0 else [""] * len(yt)); b.set_ylim(y - 1.85, -1.5)
    b.set_xlim(-4, 100); b.set_xticks([0, 25, 50, 75, 100]); bare(b, guides=False); zero(b)
    b.set_title(title, fontsize=9, fontweight="bold", color=PAL["ink"], pad=1.5)

    if TBL:
        continue
    # ------------------------------------------------------------ C
    c = fig.add_axes([X0 + j * (W + GAP), 0.078, W, 0.20])
    y, yt, yl = 0.0, [], []
    for g in GENS:
        for comp, key, lab in (("general", "gen", "general"), ("specific", "spec", "specific")):
            r, t = q(g, f, f"advantage_{comp}_x1e3|reg"), q(g, f, f"advantage_{comp}_x1e3|tbl")
            c.plot([r[0], t[0]], [y, y], color="#C9CDD3", lw=1.6, zorder=1, solid_capstyle="round")
            c.plot([r[1], r[2]], [y - 0.16, y - 0.16], color=PAL[key], lw=0.7, zorder=2)
            c.plot([t[1], t[2]], [y + 0.16, y + 0.16], color=PAL[key], lw=1.5, zorder=2)
            c.plot([r[0]], [y - 0.16], "o", mfc="white", mec=PAL[key], mew=0.9, ms=3.4, zorder=3)
            c.plot([t[0]], [y + 0.16], "o", color=PAL[key], ms=3.6, zorder=4)
            yt.append(y); yl.append(lab); y += 1
        if j == 0:
            c.text(-0.66, y - 1.5, NAME[g], fontsize=FS, fontweight="bold", color=PAL["ink"], va="center", ha="left", transform=c.get_yaxis_transform())
        y += 0.55
    c.set_yticks(yt, yl if j == 0 else [""] * len(yt)); c.set_ylim(y - 0.95, -0.6)
    for lbl, k in zip(c.get_yticklabels(), ["gen", "spec"] * 3):
        lbl.set_color(PAL[k]); lbl.set_fontsize(FS_S)
    c.set_xlim(-1.1, 4.6); c.set_xticks([-1, 0, 1, 2, 3, 4]); bare(c); zero(c)
    if j == 1:
        c.set_xlabel("Text minus probe MSE (×0.001)", fontsize=FS_S, color=PAL["mute"], labelpad=1.5)

# what the figure is built to show: (B) the original probe captures more of the task-general positional effect than
# the original text baseline; (C) with the table the remaining positional advantage is task-specific
for g in GENS:
    assert q(g, "position", "captured_general|H2")[0] > q(g, "position", "captured_general|B2")[0]
    assert q(g, "position", "advantage_specific_x1e3|tbl")[0] > q(g, "position", "advantage_general_x1e3|tbl")[0]
    assert q(g, "position", "advantage_general_x1e3|tbl")[0] < q(g, "position", "advantage_general_x1e3|reg")[0]
hs = [Line2D([], [], marker="s", ls="", color=PAL["gen"], ms=5), Line2D([], [], marker="s", ls="", color=PAL["spec"], ms=5),
      Line2D([], [], marker="s", ls="", color=PAL["none"], ms=5)]
fig.legend(hs, ["task-general", "task-specific", "not captured"], loc="center right", bbox_to_anchor=(0.995, TY), ncol=3, frameon=False,
           fontsize=FS_S, handletextpad=0.1, columnspacing=0.8, borderaxespad=0)
if not TBL:
    hc = [Line2D([], [], marker="o", ls="-", lw=0.7, mfc="white", mec=PAL["ink"], color=PAL["ink"], ms=3.4),
          Line2D([], [], marker="o", ls="-", lw=1.5, color=PAL["ink"], ms=3.6)]
    fig.legend(hc, ["Original", "With structure (T)"], loc="center right", bbox_to_anchor=(0.995, 0.318), ncol=2,
               frameon=False, fontsize=FS_S, handletextpad=0.4, columnspacing=1.0, borderaxespad=0)
save(fig, "figA_list_tbl" if TBL else "figA_list_models")   # per-model version: appendix since 2026-12-07 (main: fig2_list_v3.py)
