"""Figure 4: where the task advantage sits and what overlaps with it (22 held-out pools).

Takeaway: (A) about half of the real task-instruction effect is context-averaged, but 60-80% of the probe's
advantage is; (B) of four behavioral references given to both predictors, single-instruction compliance
overlaps most with that advantage, and it adds to the three natural-response properties.
Sources: C3.1, C3.2 (explain_b2_test*.csv), C3.4, C3.5 (explain_g_test_corrected_tbl.csv). Panel B uses the
post-hoc corrected feature scaling.
"""
from common import legend, af, fk, model_rows, save, val

fig, axes = af.new_figure("full", ncols=2, height=1.65, extra_h_in=0.55, width_ratios=[1.0, 1.5])
axA, axB = axes

model_rows(axA, [val("C3.1", 3, 100), val("C3.2", 1, 100)], ["Share of the\nreal effect", "Share of the\nprobe's advantage"])
fk.ref_line(axA, 50, label="half")
axA.set_xlim(35, 100)
axA.set_xlabel("Context-averaged share (%)")
axA.set_title("Where the task advantage sits", loc="left")
fk.panel_label(axA, "A")

model_rows(axB, [val("C3.4", 2, 100), val("C3.4", 5, 100), val("C3.4", 8, 100), val("C3.4", 11, 100),
                 val("C3.5", 14, 100), val("C3.5", 11, 100), val("C3.4", 14, 100)],
           ["Natural length", "Natural organization", "Natural propensity", "Single-instruction compliance",
            "Three natural properties", "Added by single-instr. compliance", "All four"], step=0.24)
axB.axhline(3.5, color=fk.C["muted"], lw=0.6, zorder=0)
fk.ref_line(axB, 0)
axB.set_xlim(-25, 102)
axB.set_xlabel("Advantage removed (%)")
axB.set_title("Overlap with behavioral references", loc="left")
fk.panel_label(axB, "B")

legend(fig)
save(fig, "fig4_task")
