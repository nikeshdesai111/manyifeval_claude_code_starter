"""Before generating, the model's own hidden state predicts which rules it will break, and how that risk shifts under
each controlled change, better than strong text embeddings.
(A) Who breaks which rule: NLL reduction per response–rule outcome when the hidden state replaces (#1, #2) or is added
to (#5, #6) the text embeddings; #2 B2 → H2 is the primary comparison. (B) How risk shifts: share of the text baseline's
noise-free squared error on the matched shifts (cards A–D) that H2 removes. (C) Does H2 add information beyond B2? Weight
on H2's predicted shift with B2's in the same regression, comparing only shifts of the same rule type, cell and
B2-predicted risk (0 = adds nothing; 1 = full-size shift). (D) Share of the noise-free variance in shifts explained by
B2 (open) and H2 (filled), same control.
Statistics: 95% percentile intervals from 10,000 paired bootstrap resamples of the 22 test pools. A is pre-specified and
read pointwise (all six primary contrasts also survive Holm); B–D are exploratory (PRESPEC_completion.md,
PRESPEC_encompassing.md), replicated on the 50 training pools.
Takeaway: #2 NLL reduction {a}; H2 removes {b}% of B2's noise-free error; β {c}.

Sources: results/k10_paper/test/tables/eval1_contrasts.csv; tables/comp_errorcut_test.csv, encompassing_test.csv
"""
import numpy as np
from common import C, G, fk, read, dodge, save

c = read("eval1_contrasts.csv", "tt")
ec = read("comp_errorcut_test.csv")
en = read("encompassing_test.csv").query("control == 'type_risk'")
FAC = [("position", "Position", "all"), ("append", "Increasing $k$", "other_rules"), ("companion", "Companion", "all"), ("task", "Task", "all")]
COMPS = [("#2", "#2  B2 → H2"), ("#6", "#6  B2 → B2+H"), ("#1", "#1  B1 → H1"), ("#5", "#5  B1 → B1+H")]
a = c[c.comparison == "#2"].set_index("generator").nll_reduction
assert (c[c.comparison.isin([k for k, _ in COMPS])].nll_reduction_lo > 0).all()
b = ec[ec.factor.isin([f for f, _, _ in FAC])]
beta = en[(en.quantity == "beta_cand_#2") & en.factor.isin([f for f, _, _ in FAC])]
assert (beta.lo > 0).all()
print("#2 NLL:", a.round(3).to_dict(), "| beta range:", round(beta.est.min(), 2), round(beta.est.max(), 2))

fig, axs = fk.new_figure("full", nrows=2, ncols=2, height=1.32, extra_h_in=0.75)
A, B, Cc, D = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]


def tag(ax, text):
    ax.text(1.0, 1.02, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=5.6, color=C["muted"])


for gi, g in enumerate(G):
    s = c[c.generator == g].set_index("comparison")
    for yi, (k, _) in enumerate(COMPS):
        r = s.loc[k]
        fk.dot_ci(A, r.nll_reduction, r.nll_reduction_lo, r.nll_reduction_hi, yi + dodge(gi), model=g, ms=2.9)
A.set_yticks(range(4), [l for _, l in COMPS]); A.set_ylim(3.6, -0.6); A.tick_params(axis="y", length=0)
A.get_yticklabels()[0].set_fontweight("bold")
fk.ref_line(A, 0, "v"); A.set_xlim(-0.004, 0.08); A.grid(axis="x")
A.set_xlabel("NLL reduction (nats per outcome)"); A.set_title("Who breaks which rule"); fk.panel_label(A, "A"); tag(A, "pre-specified")

for ax in (B, Cc, D):
    ax.set_yticks(range(4), [l for _, l, _ in FAC]); ax.set_ylim(3.6, -0.6); ax.tick_params(axis="y", length=0); ax.grid(axis="x")
for gi, g in enumerate(G):
    for yi, (f, _, sub) in enumerate(FAC):
        r = b[(b.generator == g) & (b.factor == f) & (b.subset == sub)].iloc[0]
        fk.dot_ci(B, r.nc_pct, r.nc_lo, r.nc_hi, yi + dodge(gi), model=g, ms=2.9)
        r = beta[(beta.generator == g) & (beta.factor == f)].iloc[0]
        fk.dot_ci(Cc, r.est, r.lo, r.hi, yi + dodge(gi), model=g, ms=2.9)
        rb = en[(en.generator == g) & (en.factor == f) & (en.quantity == "r2true_within_B2")].iloc[0]
        rh = en[(en.generator == g) & (en.factor == f) & (en.quantity == "r2true_within_H2")].iloc[0]
        y = yi + dodge(gi)
        D.plot([100 * rb.est, 100 * rh.est], [y, y], color="#C9CDD3", lw=0.8, ls=(0, (1, 1.2)), zorder=1)
        fk.dot_ci(D, 100 * rb.est, 100 * rb.lo, 100 * rb.hi, y, model=g, filled=False, ms=2.9)
        fk.dot_ci(D, 100 * rh.est, 100 * rh.lo, 100 * rh.hi, y, model=g, filled=True, ms=2.9)
fk.ref_line(B, 0, "v"); B.set_xlim(-1, 30)
B.set_xlabel("Noise-free error removed by H2 (%)"); B.set_title("How risk shifts under each change"); fk.panel_label(B, "B"); tag(B, "exploratory")
fk.ref_line(Cc, 0, "v"); fk.ref_line(Cc, 1, "v"); Cc.set_xlim(-0.05, 1.25)
Cc.set_xlabel("β: weight on H2 given B2"); Cc.set_title("Beyond rule type and predicted risk"); fk.panel_label(Cc, "C"); tag(Cc, "exploratory")
r2 = en[en.quantity.isin(["r2true_within_B2", "r2true_within_H2"]) & en.factor.isin([f for f, _, _ in FAC])]
fk.ref_line(D, 0, "v"); D.set_xlim(min(-2, 100 * r2.lo.min() - 1), max(40, 100 * r2.hi.max() + 1))
D.set_xlabel("Noise-free variance explained (%)"); D.set_title("B2 (open) → H2 (filled)"); fk.panel_label(D, "D"); tag(D, "exploratory")
from matplotlib.lines import Line2D
fk.model_legend(fig, short=True, extra=[(Line2D([], [], marker="o", lw=0, mfc="white", mec=C["ink"], ms=3, mew=0.7), "D: B2"),
                                        (Line2D([], [], marker="o", lw=0, color=C["ink"], ms=3), "D: H2")])
save(fig, "fig09_probes")
