"""Figure 4: ordered relationships between instructions and the probe's task-general advantage
(22 held-out pools, lists built as in training; frozen specification).

A-C, one panel per model. Each bar is the probe's task-general advantage over the text baseline (B2 vs H2) for one
factor: its length is the advantage, and its segments say what happens to it when both predictors are given
explicit structure: the part closed by ordered-companion features (split into quotation targets and all other
targets; post hoc split), the further part closed when boundary and neighbour features are added (secondary), and
what remains. D: the transfer test, which involves no predictor.
Denominator: each bar is its own advantage (x0.001 squared error); bars are not shares of behaviour.
Sources: pilots/behaviour_factors/tables/heldout_summary_test.csv (C2.29), diag_bytype_test.csv (C2.30).
"""
import pandas as pd

from common import BF, COL, GENS, af, bare, fk, key, row, save, seg, val

H = pd.read_csv(BF / "heldout_summary_test.csv")
FACT = [("position", "Position", 0, 0), ("append", "Appending", 13, 6), ("companion", "Companions", 26, 12)]
C_Q, C_O, C_BN = "#1f3a5f", "#4f7cac", "#86bcc4"

fig, axes = af.new_figure("full", ncols=4, height=1.45, extra_h_in=0.72, width_ratios=[1, 1, 1, 0.95])
for ax, g in zip(axes[:3], GENS):
    for r, (f, name, o, qi) in enumerate(FACT):
        adv, alo, ahi = val("C2.29", o)[g]
        clo = val("C2.29", o + 1)[g][0]
        qsh = val("C2.30", qi)[g][0]
        all3 = row(H, generator=g, factor=f, quantity="O+Bd+N||closure_x1e3")[0]
        if alo <= 0:                      # advantage not distinguishable from zero: nothing to partition
            ax.barh(r, max(adv, 0), height=0.62, color="white", edgecolor=COL["mute"], linewidth=0.7, zorder=2)
            ax.text(max(adv, 0) + 0.08, r, "advantage not\ndistinguishable from 0", ha="left", va="center", fontsize=7, color=COL["mute"])
            continue
        q = min(max(qsh, 0), 1) * clo
        x = seg(ax, r, 0, q, C_Q)
        x = seg(ax, r, x, clo - q, C_O)
        x = seg(ax, r, x, max(all3 - clo, 0), C_BN)
        seg(ax, r, x, max(adv - x, 0), COL["none"])
        ax.text(adv + 0.06, r, f"{100 * clo / adv:.0f}% by order", ha="left", va="center", fontsize=7, color=COL["ink"])
    ax.set_yticks(range(3), [n for _, n, _, _ in FACT] if g == "llama" else [""] * 3)
    ax.set_ylim(2.55, -0.55)
    bare(ax, (0, 5.4), [0, 1, 2, 3, 4])
    ax.set_title(fk.MODEL_SHORT[g], loc="left")
axes[1].set_xlabel("Probe's task-general advantage ($\\times$0.001)")
fk.panel_label(axes[0], "A")

ax = axes[3]
for j, g in enumerate(GENS):
    for i, idx in enumerate((41, 42)):
        e, lo, hi = val("C2.29", idx)[g]
        y = i * 3.6 + j
        ax.barh(y, e, height=0.8, color=fk.model_color(g), zorder=2)
        ax.plot([lo, hi], [y, y], color=COL["ink"], lw=0.9, zorder=3)
ax.axvline(0, color=COL["ink"], lw=0.6)
ax.set_yticks([1, 4.6], ["Replaced\nafter target", "Replaced\nbefore target"])
ax.set_ylim(6.3, -0.7)
bare(ax, (-9, 21), [0, 10, 20])
ax.set_xlabel("Gain from append\ntable ($\\times$0.001)")
ax.set_title("Transfer", loc="left")
fk.panel_label(ax, "B")
for j, g in enumerate(GENS):
    ax.text(20.5, 3.6 + j, fk.MODEL_SHORT[g], ha="right", va="center", fontsize=7, color=fk.model_color(g, text=True))
key(fig, [(C_Q, "closed by order: quotation targets"), (C_O, "closed by order: other targets"),
          (C_BN, "further closed by boundary and neighbors"), (COL["none"], "remaining")], ncol=2)
save(fig, "fig4_ordered")
