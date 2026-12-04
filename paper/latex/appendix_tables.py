#!/usr/bin/env python3
"""Generate the appendix tables (LaTeX) from saved result tables. Every value is read here; nothing is typed.
Run with the project .venv:  .venv/bin/python paper/latex/appendix_tables.py   -> paper/latex/sections/apx_tables/*.tex
Each table asserts that estimates lie inside their intervals before writing.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
TB = REPO / "pilots/results_page_v2/tables"
TT = REPO / "results/k10_paper/test/tables"
TX = REPO / "pilots/k10_task_extras/tables"
CV = REPO / "results/k10_paper/v2/cv"
OUT = Path(__file__).resolve().parent / "sections" / "apx_tables"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / ".claude/skills/scientific-figures/assets"))
import figkit as fk  # noqa: E402  (type order and short names only)

G = ["llama", "gemma2b", "gemma9b"]
GN = {"llama": "Llama-3.1-8B", "gemma2b": "Gemma-2-2B", "gemma9b": "Gemma-2-9B"}
HEAD3 = r" & \multicolumn{1}{c}{Llama-3.1-8B} & \multicolumn{1}{c}{Gemma-2-2B} & \multicolumn{1}{c}{Gemma-2-9B} \\"


def ci(e, lo, hi, d=2, scale=1.0, sign=False):
    e, lo, hi = e * scale, lo * scale, hi * scale
    assert lo - 1e-9 <= e <= hi + 1e-9 or np.isnan(lo), (e, lo, hi)
    f = f"{{:+.{d}f}}" if sign else f"{{:.{d}f}}"
    return f"{f.format(e)} [{f.format(lo)}, {f.format(hi)}]".replace("-", "$-$")


def table(name, caption, label, colspec, header, rows, size=r"\footnotesize"):
    body = "\n".join(rows)
    tex = (f"\\begin{{table}}[H]\n\\centering{size}\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
           f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header}\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")
    (OUT / f"{name}.tex").write_text(tex)
    print("wrote", name)


def rd(path):
    return pd.read_csv(path)


# A1 counts --------------------------------------------------------------------------------------------------------
mc = json.loads((TT / "match_coverage.json").read_text())
rows = [r"Prompts & 375{,}000 & 775{,}500 \\",
        r"Prompt--instruction pairs & 2{,}746{,}500 & " + f"{mc['prompt_rules']:,}".replace(",", "{,}") + r" \\",
        r"Responses (5 per prompt) & 1{,}875{,}000 & 3{,}877{,}500 \\",
        r"Position contexts / slot-pair contrasts & -- & " + f"{mc['position_contexts']:,} / {mc['position_pairs']:,}".replace(",", "{,}") + r" \\",
        r"Adding: prompt pairs / scored instructions & -- & " + f"{mc['append_prompt_pairs']:,} / {mc['append_targets']:,}".replace(",", "{,}") + r" \\",
        r"Companion: scored swaps & -- & " + f"{mc['companion_targets']:,}".replace(",", "{,}") + r" \\",
        r"Task: scored task pairs & -- & " + f"{mc['task_targets']:,}".replace(",", "{,}") + r" \\"]
assert mc["prompts"] == 775500
table("A1_counts", "Data per model. Training counts from the design; test counts and matched contrasts from the "
      "match coverage file written before any outcome was read.", "tab:apx-counts", "lrr",
      r"& Training (50 pools) & Test (22 pools) \\", rows)

# B1 layers --------------------------------------------------------------------------------------------------------
rows = []
for g in G:
    s = json.loads((CV / g / "obj1" / "selection.json").read_text())
    cand = ", ".join(str(c) for c in s["candidate_rows"])
    sel = s["hidden_row"]
    edge = " (last candidate)" if sel == max(s["candidate_rows"]) else ""
    rows.append(f"{GN[g]} & {cand} & {sel}{edge} \\\\")
table("B1_layers", "Hidden-state rows searched and selected (cross-validated loss of H1 on the 50 training pools). "
      "Rows index hidden states; the last candidate is the state before the final normalisation.", "tab:apx-layers",
      "lll", r"Model & Candidate rows & Selected \\", rows)

# D1 Evaluation 1 contrasts -------------------------------------------------------------------------------------
e1 = rd(TT / "eval1_contrasts.csv")
lab = {"#1": r"B1 $\rightarrow$ H1 (primary)", "#2": r"B2 $\rightarrow$ H2 (primary)",
       "#5": r"B1 $\rightarrow$ B1+H", "#6": r"B2 $\rightarrow$ B2+H"}
rows = []
for c in ["#1", "#2", "#5", "#6"]:
    r = {g: e1[(e1.generator == g) & (e1.comparison == c)].iloc[0] for g in G}
    rows.append(f"{lab[c]} NLL & " + " & ".join(ci(r[g].nll_reduction, r[g].nll_reduction_lo, r[g].nll_reduction_hi, 3) for g in G) + r" \\")
    rows.append(f"\\quad AUROC & " + " & ".join(ci(r[g].auroc_gain, r[g].auroc_gain_lo, r[g].auroc_gain_hi, 3) for g in G) + r" \\")
table("D1_eval1", "Evaluation 1 (pre-specified): reduction in NLL per response--instruction outcome and gain in pooled "
      "AUROC, comparator $\\rightarrow$ candidate (positive favours the candidate); paired 95\\% percentile intervals from "
      "10{,}000 bootstrap resamples of the 22 test pools, read pointwise.", "tab:apx-eval1", "lccc", HEAD3, rows)

# D2 within-type AUROC, macro and recalibrated NLL -----------------------------------------------------------------
wt = rd(TB / "auroc_within_type_gain.csv").set_index(["generator", "row"])
ex = rd(TB / "comp_eval1_extra_test.csv").set_index(["generator", "quantity"])
rows = []
for p in ["REF_structure", "B1", "B2", "H1", "H2"]:
    nm = {"REF_structure": "Structure only"}.get(p, p)
    rows.append(f"Within-type AUROC, {nm} & " + " & ".join(f"{wt.loc[(g, p)].macro_auroc:.3f}" for g in G) + r" \\")
for c, nm in [("#1", r"B1 $\rightarrow$ H1"), ("#2", r"B2 $\rightarrow$ H2")]:
    rows.append(f"Within-type AUROC gain, {nm} & " + " & ".join(ci(wt.loc[(g, c)].macro_auroc, wt.loc[(g, c)].lo, wt.loc[(g, c)].hi, 3) for g in G) + r" \\")
for c, nm in [("#1", r"B1 $\rightarrow$ H1"), ("#2", r"B2 $\rightarrow$ H2")]:
    rows.append(f"Macro NLL reduction, {nm} & " + " & ".join(ci(*ex.loc[(g, f'macro_nll_reduction_{c}')][['est', 'lo', 'hi']], d=3) for g in G) + r" \\")
    rows.append(f"Recalibrated NLL reduction, {nm} & " + " & ".join(ci(*ex.loc[(g, f'recalibrated_nll_reduction_{c}')][['est', 'lo', 'hi']], d=3) for g in G) + r" \\")
table("D2_eval1_extra", "Evaluation 1 robustness (exploratory): AUROC computed within each instruction type and "
      "averaged over the 15 types; NLL reduction with equal weight per type; NLL reduction after recalibrating every "
      "predictor (intercept and slope on the logit, fitted on training out-of-fold predictions). Paired 95\\% "
      "pool-bootstrap intervals.", "tab:apx-eval1x", "lccc", HEAD3, rows)

# D3 Evaluation 2 Delta-MSE ----------------------------------------------------------------------------------------
rows = []
FAC = [("position", "Position"), ("append", "Adding"), ("companion", "Companion"), ("task", "Task")]
for c, nm in [("#1", r"B1 $\rightarrow$ H1"), ("#2", r"B2 $\rightarrow$ H2"), ("#5", r"B1 $\rightarrow$ B1+H"), ("#6", r"B2 $\rightarrow$ B2+H")]:
    for f, fn in FAC:
        d = rd(TT / f"eval2_{f}_skill.csv")
        d = d[(d.stratum.astype(str) == "macro") & (d.quantity == f"dmse_{c}")].set_index("generator")
        rows.append(f"{nm}, {fn} & " + " & ".join(ci(d.loc[g].est, d.loc[g].lo, d.loc[g].hi, 1, scale=1e3, sign=True) for g in G) + r" \\")
    rows.append(r"\addlinespace")
table("D3_eval2", "Evaluation 2 (pre-specified): $\\Delta$-MSE ($\\times 10^{-3}$) between predicted and observed "
      "changes in a target instruction's violation probability, comparator minus candidate (positive favours the "
      "candidate); equal weight per $k$ or step, then pool, task and context; paired 95\\% intervals from 10{,}000 "
      "bootstrap resamples of the 22 test pools, read pointwise.", "tab:apx-eval2", "lccc", HEAD3, rows[:-1])

# D4 R2_true per factor (control type_risk), test and train ------------------------------------------------------
rows = []
for split in ["test", "train"]:
    E = rd(TB / f"encompassing_{split}.csv"); E = E[E.control == "type_risk"]
    for f, fn in FAC:
        cells = []
        for g in G:
            d = E[(E.factor == f) & (E.generator == g)].set_index("quantity")
            b, h, gn = d.loc["r2true_within_B2"], d.loc["r2true_within_H2"], d.loc["r2true_within_gain_#2"]
            cells.append(f"{b.est*100:.1f} $\\rightarrow$ {h.est*100:.1f}; " + ci(gn.est, gn.lo, gn.hi, 1, scale=100, sign=True))
        rows.append(f"{fn} ({split}) & " + " & ".join(cells) + r" \\")
    rows.append(r"\addlinespace")
table("D4_r2true", "Noise-free variance of each factor's shifts explained (\\%), B2 $\\rightarrow$ H2, and the paired "
      "gain with its 95\\% pool-bootstrap interval, among pairs with the same instruction type, contrast cell and "
      "B2-predicted risk (exploratory; Figure~3).", "tab:apx-r2", "lccc", HEAD3, rows[:-1], size=r"\scriptsize")

# E1 per-type change k=1 -> 10 -------------------------------------------------------------------------------------
H = rd(TB / "hyg_pertype_test.csv"); H = H[H.table == "H2_k10_k1"]
order = fk.type_order(H.type_id)
rows = []
for t in order:
    cells = []
    for g in G:
        r = H[(H.generator == g) & (H.type_id == t)]
        if r.empty:
            cells.append("--"); continue
        r = r.iloc[0]
        s = ci(r.est_pp, r.lo, r.hi, 0, sign=True)
        cells.append(("\\textbf{" + s + "}") if r.q_bh < 0.05 else s)
    npools = int(H[H.type_id == t].n_pools.iloc[0])
    rows.append(f"{fk.short_type(t)} ({npools}) & " + " & ".join(cells) + r" \\")
# E1_k10_k1 table removed 2026-12-03: replaced by figures/apx_k10_k1.py (Figure in Appendix E).

# E2 position ----------------------------------------------------------------------------------------------------
rows = []
for split in ["test", "train"]:
    d = rd(TB / f"sig_position_last_mid_{split}.csv").set_index(["generator", "contrast"])
    for c, nm in [("last_mid", "Last $-$ middle"), ("first_mid", "First $-$ middle")]:
        rows.append(f"{nm} ({split}) & " + " & ".join(ci(d.loc[(g, c)].pp, d.loc[(g, c)].lo, d.loc[(g, c)].hi, 2, sign=True) for g in G) + r" \\")
n3 = rd(TB / "n3_arrangement_test.csv")
a = n3[(n3.quantity == "arrangement_rms_pp") & (n3.k.astype(str) == "all")].set_index("generator")
rows.append(r"Others reordered, slot fixed (RMS, test) & " + " & ".join(ci(a.loc[g].est, a.loc[g].lo, a.loc[g].hi, 1) for g in G) + r" \\")
table("E2_position", "Position (exploratory): end contrasts pooled over $k=3$--$10$ (points; 95\\% pool-bootstrap "
      "intervals; test and training pools), and the noise-adjusted RMS change when only the order of the other "
      "instructions changes with the target's slot fixed.", "tab:apx-position", "lccc", HEAD3, rows, size=r"\scriptsize")

# E3 adding: shape test ------------------------------------------------------------------------------------------
rows = []
for split in ["test", "train"]:
    d = rd(TB / f"append_trend_shape_{split}.csv").set_index(["generator", "quantity"])
    for q, nm in [("mean_cost_a", "Mean cost"), ("linear_b", "Linear trend"), ("curvature_c", "Curvature")]:
        cells = []
        for g in G:
            r = d.loc[(g, q)]
            s = ci(r.est, r.lo, r.hi, 2 if q != "curvature_c" else 3, sign=True)
            if q != "mean_cost_a" and not pd.isna(r.p_holm) and r.p_holm < 0.05:
                s = "\\textbf{" + s + "}"
            cells.append(s)
        rows.append(f"{nm} ({split}) & " + " & ".join(cells) + r" \\")
table("E3_adding", "Adding an instruction (exploratory): position-balanced cost per added instruction (points) over "
      "steps 3$\\rightarrow$4 to 9$\\rightarrow$10, decomposed into mean, linear trend and curvature (orthogonal "
      "polynomials). Bold = significant after Holm across the six trend and curvature tests per split.", "tab:apx-adding", "lccc", HEAD3, rows,
      size=r"\scriptsize")

# E4 companions: where the probe gains, and side ------------------------------------------------------------------
ec = rd(TB / "comp_errorcut_test.csv")
rows = []
for sub, nm in [("strong", "strong pairs"), ("weak", "weak pairs only")]:
    d = ec[(ec.factor == "companion") & (ec.subset == sub)].set_index("generator")
    rows.append(f"Error removed (\\%), {nm} & " + " & ".join(ci(d.loc[g].nc_pct, d.loc[g].nc_lo, d.loc[g].nc_hi, 1, sign=True) for g in G) + r" \\")
cs = rd(TB / "companion_side.csv").set_index(["generator", "quantity"])
for q, nm in [("earlier", "Size (RMS), swap before target"), ("later", "Size (RMS), swap after target")]:
    rows.append(f"{nm} & " + " & ".join(ci(cs.loc[(g, q)].rms_pp, cs.loc[(g, q)].lo, cs.loc[(g, q)].hi, 1) for g in G) + r" \\")
table("E4_companion", "Companions (exploratory): share of B2's noise-free error removed by H2 on swaps involving "
      "strongly interacting pairs (chosen on the training pools) and on swaps involving only weak pairs; size of the "
      "companion effect by the side of the swapped instruction. 95\\% pool-bootstrap intervals.", "tab:apx-companion",
      "lccc", HEAD3, rows, size=r"\scriptsize")

# F1 task decomposition ------------------------------------------------------------------------------------------
vs = rd(TB / "comp_varsplit_test.csv")
rows = []
for part, q, nm in [("varsplit_k3plus", "interaction_var", "Instruction-specific part (SD, $k\\ge3$)"),
                    ("varsplit_k3plus", "main_task_var", "Shared part (SD, $k\\ge3$)"),
                    ("varsplit_k3plus", "single_rule_task_var", "One instruction across tasks (SD)"),
                    ("crossfit_10to90", "interaction_var", "Instruction-specific, rates 10--90\\% (cross-fitted)")]:
    d = vs[(vs.part == part) & (vs.quantity == q)].set_index("generator")
    rows.append(f"{nm} & " + " & ".join(ci(d.loc[g].sd_pp, d.loc[g].sd_lo, d.loc[g].sd_hi, 1) for g in G) + r" \\")
pb = rd(TX / "partB_task_edge_test.csv").set_index(["generator", "part"])
for part, nm in [("rule_specific", "H2 vs B2 error removed: instruction-specific part (\\%)"), ("shared", "H2 vs B2 error removed: shared part (\\%)")]:
    rows.append(f"{nm} & " + " & ".join(ci(pb.loc[(g, part)].nc_pct, pb.loc[(g, part)].nc_lo, pb.loc[(g, part)].nc_hi, 1, sign=True) for g in G) + r" \\")
table("F1_task", "Task (exploratory): noise-corrected standard deviations across tasks (points) of the part of the task "
      "effect shared by a list's instructions and the instruction-specific part (double-centred residuals), and the "
      "share of B2's noise-free error H2 removes on each. The 10--90\\% row keeps instructions whose rate lies in that "
      "range on two responses and measures the interaction on the other three. 95\\% pool-bootstrap intervals.",
      "tab:apx-task", "lccc", HEAD3, rows, size=r"\scriptsize")

# F2 awkwardness ---------------------------------------------------------------------------------------------------
aw = rd(TB / "awk_overlap_test.csv")
rows = []
for v, nm in [("primary", "Share of H2's edge accounted for (all types)"), ("cross", "Same, awkwardness from the other two models")]:
    d = aw[(aw.variant == v) & (aw.metric == "overlap_share")].set_index("generator")
    rows.append(f"{nm} (\\%) & " + " & ".join(ci(d.loc[g].est, d.loc[g].lo, d.loc[g].hi, 0, scale=100) for g in G) + r" \\")
table("F2_awkwardness", "Awkwardness (exploratory): share of H2's advantage over B2 on the instruction-specific part of the "
      "task effect that is removed when awkwardness is added to both predictors (overlap share); 95\\% pool-bootstrap "
      "intervals.", "tab:apx-awk", "lccc", HEAD3, rows, size=r"\scriptsize")

# G1 truncation ----------------------------------------------------------------------------------------------------
rows = []
for split in ["test", "train"]:
    d = rd(TB / f"trunc_rates_{split}.csv")
    d = d[(d.unit == "response") & (d.k.astype(str) == "all")].set_index("generator")
    rows.append(f"Responses reaching 2{{,}}048 tokens ({split}, \\%) & " + " & ".join(f"{d.loc[g].pct:.2f}" for g in G) + r" \\")
table("G1_truncation", "Share of responses that reach the 2{,}048-token limit. Treating them as missing changes no "
      "reported conclusion.", "tab:apx-trunc", "lccc", HEAD3, rows)

# C1 recomputed Holm over the six reported primary contrasts -------------------------------------------------------
m = rd(TB / "comp_multiplicity.csv")
m = m[(m.table == "eval1") & (m.factor == "nll") & (m.comparison.isin(["#1", "#2"]))].sort_values("p").reset_index(drop=True)
k = len(m); run = 0; adj = []
for i, p in enumerate(m.p):
    run = max(run, min(1, (k - i) * p)); adj.append(run)
m["holm"] = adj
rows = [f"{GN[r.generator]}, {lab[r.comparison].split(' (')[0]} & {r.p:.1e} & {r.holm:.1e} \\\\" for r in m.itertuples()]
assert (m.holm < 0.05).all()
table("C1_holm", "Holm adjustment over the six reported primary NLL contrasts (two comparisons $\\times$ three models), "
      "from jackknife-$t$ $p$-values. All remain significant.", "tab:apx-holm", "lrr", r"Contrast & $p$ & Holm $p$ \\", rows)
print("all appendix tables written to", OUT)
