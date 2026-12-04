"""Where H2 beats B2. (A) Share of B2's noise-free squared error on the matched shifts that H2 removes, within subsets
of each contrast: position pairs with or without the last slot; added-instruction steps for the instruction that was last and for
the other instructions at early (2→3…5→6) and late (5→6…8→9) steps (the 5→6 step is in both, as specified); companion swaps
involving a strong pair or only weak pairs; task shifts of high- or low-interaction instruction types. Strong pairs and high
types were chosen on the training pools, so the test set never selected them. (B) Paired difference between the two
subsets of each contrast (first minus second listed).
Statistics: 95% percentile intervals from 10,000 paired bootstrap resamples of the 22 test pools; pointwise.
Exploratory (PRESPEC_completion.md F1); training-pool values (cross-fitted for strong / high) in the tables.

Sources: tables/comp_errorcut_test.csv, comp_errorcut_diff_test.csv
"""
from common import C, G, fk, read, dodge, save

ec = read("comp_errorcut_test.csv").set_index(["generator", "factor", "subset"])
df = read("comp_errorcut_diff_test.csv").set_index(["generator", "factor", "contrast"])
ROWS = [("Position", [("position", "with_last_slot", "pairs with the last slot"), ("position", "without_last_slot", "pairs without it")]),
        ("Increasing $k$", [("append", "former_last", "the instruction that was last"), ("append", "other_early", "other instructions, early steps"),
                            ("append", "other_late", "other instructions, late steps")]),
        ("Companion", [("companion", "strong", "strong pairs (train-chosen)"), ("companion", "weak", "weak pairs only")]),
        ("Task", [("task", "high", "high-interaction types"), ("task", "low", "low-interaction types")])]
DIFF = [("Position", "position", "with_last_slot_minus_without_last_slot", "with − without last slot"),
        ("Increasing $k$", "append", "other_early_minus_other_late", "early − late steps"),
        ("Companion", "companion", "strong_minus_weak", "strong − weak pairs"),
        ("Task", "task", "high_minus_low", "high − low types")]
for g in G:
    assert ec.loc[(g, "companion", "strong")].nc_pct > ec.loc[(g, "companion", "weak")].nc_pct
print({g: round(df.loc[(g, "position", DIFF[0][2])].nc_diff, 1) for g in G})

fig, (A, B) = fk.new_figure("full", ncols=2, height=2.25, width_ratios=[1.35, 1], extra_h_in=0.5)
y, ticks, labels, heads = 0, [], [], []
for head, rows in ROWS:
    heads.append((y - 0.75, head))
    for f, sub, lab in rows:
        for gi, g in enumerate(G):
            r = ec.loc[(g, f, sub)]
            fk.dot_ci(A, r.nc_pct, r.nc_lo, r.nc_hi, y + dodge(gi), model=g, ms=2.6)
        ticks.append(y); labels.append(lab); y += 1
    y += 0.9
A.set_yticks(ticks, labels); A.set_ylim(y - 0.6, -1.3); A.tick_params(axis="y", length=0)
for yy, h in heads:
    A.text(-0.02, yy, h, transform=A.get_yaxis_transform(), ha="right", va="center", fontsize=6, fontweight="bold")
fk.ref_line(A, 0, "v"); A.grid(axis="x"); A.set_xlabel("Noise-free error removed by H2 vs B2 (%)")
A.set_title("Within subsets"); fk.panel_label(A, "A", x=-0.6)

for yi, (head, f, con, lab) in enumerate(DIFF):
    for gi, g in enumerate(G):
        r = df.loc[(g, f, con)]
        fk.dot_ci(B, r.nc_diff, r.nc_lo, r.nc_hi, yi + dodge(gi), model=g, ms=2.6)
B.set_yticks(range(4), [f"{h}\n{l}" for h, _, _, l in DIFF]); B.set_ylim(3.6, -0.6); B.tick_params(axis="y", length=0)
fk.ref_line(B, 0, "v"); B.grid(axis="x"); B.set_xlabel("Difference (percentage points)")
B.set_title("Paired difference"); fk.panel_label(B, "B", x=-0.45)
fk.model_legend(fig, short=True)
save(fig, "where_probe_wins")
