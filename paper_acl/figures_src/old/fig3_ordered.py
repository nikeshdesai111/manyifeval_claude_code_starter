"""Figure 3: ordered relationships between instructions (22 held-out pools, frozen specification).

Takeaway: (A) a table of append effects learned on training pools predicts companion swaps after the target far
better than swaps before it, so the relationship is ordered; (B) giving both predictors ordered-companion
features closes part of the probe's task-general advantage (not on Llama for position); (C) without quotation
targets the closure is much smaller, and on Gemma-9B close to zero.
Sources: C2.29 (pilots/behaviour_factors/tables/heldout_summary_test.csv), C2.30 (diag_bytype_test.csv).
"""
from common import legend, af, fk, model_rows, save, val

fig, axes = af.new_figure("full", ncols=3, height=1.5, extra_h_in=0.55, width_ratios=[1.0, 1.0, 1.0])
axA, axB, axC = axes
FACT = ["Position", "Appending", "Companions"]

model_rows(axA, [val("C2.29", 41), val("C2.29", 42)], ["Replaced after\nthe target", "Replaced before\nthe target"])
fk.ref_line(axA, 0)
axA.set_xlabel("Gain from append table ($\\times$0.001)")
axA.set_title("Transfer", loc="left")
fk.panel_label(axA, "A")

model_rows(axB, [val("C2.29", 1), val("C2.29", 14), val("C2.29", 27)], FACT)
fk.ref_line(axB, 0)
axB.set_xlim(-0.3, 2.5)
axB.set_xlabel("Closed ($\\times$0.001)")
axB.set_title("Closure by order", loc="left")
fk.panel_label(axB, "B")

model_rows(axC, [val("C2.30", 3), val("C2.30", 9), val("C2.30", 15)], FACT)
fk.ref_line(axC, 0)
axC.set_xlim(-0.3, 2.5)
axC.set_xlabel("Closed ($\\times$0.001)")
axC.set_title("Without quotation", loc="left")
fk.panel_label(axC, "C")

legend(fig)
save(fig, "fig3_ordered")
