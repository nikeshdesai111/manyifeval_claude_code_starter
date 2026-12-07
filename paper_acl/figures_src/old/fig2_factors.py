"""Figure 2: what the probe forecasts better, and whether that advantage is shared across tasks.

Takeaway: (A) the probe forecasts the shift better than the text baseline for all four factors; giving both
predictors the structure table shrinks the advantage for position, appending and companions, not for task.
(B) With the table, the task-general positional advantage nearly vanishes while the task-specific one stays.
Open marker = text vs. probe (B2, H2); filled marker with interval = both given the structure table.
Sources: C2.1 (eval2_*_skill.csv), C2.33 (pilots/results_page_v2/tables/explain_l1_test.csv).
"""
from matplotlib.lines import Line2D

from common import legend, INK, af, fk, model_rows, save, val

fig, axes = af.new_figure("full", ncols=3, height=1.7, extra_h_in=0.55, width_ratios=[1.3, 0.6, 1.75])
axA, axT, axB = axes

model_rows(axA, [val("C2.1", 0), val("C2.1", 1), val("C2.1", 2)], ["Position", "Appending", "Companions"],
           before=[val("C2.1", 4), val("C2.1", 5), val("C2.1", 6)])
fk.ref_line(axA, 0)
axA.set_xlim(-0.3, 5.0)
axA.set_xlabel("Error reduction ($\\times$0.001)")
axA.set_title("Probe vs. text: list factors", loc="left")
fk.panel_label(axA, "A")

model_rows(axT, [val("C2.1", 3)], ["Task"], before=[val("C2.1", 7)])
fk.ref_line(axT, 0)
axT.set_xlim(-2, 24)
axT.set_xticks([0, 10, 20])
axT.set_ylim(1.2, -1.3)
axT.set_xlabel("Same; own scale")
axT.set_title("Task", loc="left")

b = "C2.33"
model_rows(axB, [val(b, 2), val(b, 3), val(b, 10), val(b, 11), val(b, 18), val(b, 19)],
           ["Position, general", "Position, specific", "Appending, general", "Appending, specific",
            "Companions, general", "Companions, specific"],
           before=[val(b, 0), val(b, 1), val(b, 8), val(b, 9), val(b, 16), val(b, 17)], step=0.24)
fk.ref_line(axB, 0)
axB.set_xlim(-0.5, 3.3)
axB.set_xlabel("Probe advantage ($\\times$0.001)")
axB.set_title("Task-general vs. task-specific", loc="left")
fk.panel_label(axB, "B")

extra = [(Line2D([], [], color=INK, marker="o", mfc="white", lw=0, ms=4), "no table"),
         (Line2D([], [], color=INK, marker="o", lw=1.0, ms=4), "with structure table")]
legend(fig, extra)
save(fig, "fig2_factors")
