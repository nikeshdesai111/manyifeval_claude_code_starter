"""Page update for PRESPEC_completion.md part A: noise-corrected error cuts (F1), interaction k >= 3 (F2 rows),
per-type sizes with jackknife-t + BH (F3), and Evaluation 1/2 multiplicity notes (F4)."""
import re, pandas as pd, numpy as np
from pathlib import Path
D = Path(__file__).parent
H = D / "page/index.html"
h = H.read_text()
assert "noise-free error removed" not in h, "already applied"
G = ["llama", "gemma2b", "gemma9b"]
E = {s: pd.read_csv(D / f"tables/comp_errorcut_{s}.csv").set_index(["generator", "factor", "subset"]) for s in ("test", "train")}
Dd = {s: pd.read_csv(D / f"tables/comp_errorcut_diff_{s}.csv").set_index(["generator", "factor", "contrast"]) for s in ("test", "train")}
Z = {s: pd.read_csv(D / f"tables/comp_sizes_{s}.csv") for s in ("test", "train")}
MU = pd.read_csv(D / "tables/comp_multiplicity.csv")
def rep(old, new):
    global h
    assert old in h, old[:90]
    h = h.replace(old, new, 1)
def span(e, lo, hi, f="{:+.1f}"):
    c = "pos" if lo > 0 else ("neg" if hi < 0 else "")
    return f'<span class="{c}">{f.format(e)}</span> <span class="iv">[{f.format(lo)}, {f.format(hi)}]</span>%'
def cell_sub(factor, subset):
    out = []
    for g in G:
        parts = []
        for s in ("test", "train"):
            r = E[s].loc[(g, factor, subset)]
            lab = "" if s == "test" else ('<span class="iv">train, cross-fitted </span>' if factor in ("companion", "task") and subset != "all" else '<span class="iv">train </span>')
            parts.append(lab + span(r.nc_pct, r.nc_lo, r.nc_hi) + f' <span class="iv">(raw {r.raw_pct:+.1f})</span>')
        out.append("<td class=n>" + "<br>".join(parts) + "</td>")
    return "".join(out)
def cell_diff(factor, contrast):
    out = []
    for g in G:
        parts = []
        for s in ("test", "train"):
            r = Dd[s].loc[(g, factor, contrast)]
            lab = "" if s == "test" else '<span class="iv">train, cross-fitted </span>'
            parts.append(lab + span(r.nc_diff, r.nc_lo, r.nc_hi))
        out.append("<td class=n>" + "<br>".join(parts) + "</td>")
    return "".join(out)
ROWS = {
 "(a) Error cut on pairs <b>with</b> the last slot": ("position", "with_last_slot"),
 "(a) Error cut on pairs <b>without</b> the last slot": ("position", "without_last_slot"),
 "(a) Error cut, the other rules": ("append", "other_rules"),
 "(a) Error cut, the rule that was last": ("append", "former_last"),
 "(a) Error cut, other rules, early steps (2→3 … 5→6)": ("append", "other_early"),
 "(a) Error cut, other rules, late steps (5→6 … 8→9)": ("append", "other_late"),
 "(a) Error cut on swaps involving <b>strong</b> pairs": ("companion", "strong"),
 "(a) Error cut on swaps involving only <b>weak</b> pairs": ("companion", "weak"),
 "(a) Error cut, all task swaps": ("task", "all"),
 "(a) Error cut, <b>high</b> task-sensitivity rule types": ("task", "high"),
 "(a) Error cut, <b>low</b> task-sensitivity rule types": ("task", "low"),
}
for lab, (f, s) in ROWS.items():
    i = h.find(f"<tr><td>{lab}</td>"); assert i > 0, lab
    e = h.find("</tr>", i) + 5
    h = h[:i] + f"<tr><td>{lab.replace('Error cut', 'Noise-free error removed')}</td>{cell_sub(f, s)}</tr>" + h[e:]
for lab, (f, c) in {"(a) Difference, strong − weak": ("companion", "strong_minus_weak"), "(a) Difference, high − low": ("task", "high_minus_low")}.items():
    i = h.find(f"<tr><td>{lab}</td>"); assert i > 0, lab
    e = h.find("</tr>", i) + 5
    h = h[:i] + f"<tr><td>{lab} (noise-free error removed)</td>{cell_diff(f, c)}</tr>" + h[e:]
# interaction row (k >= 3)
lab = "(c) Error cut on the interaction"
i = h.find(f"<tr><td>{lab}</td>"); assert i > 0
e = h.find("</tr>", i) + 5
h = h[:i] + f"<tr><td>(c) Noise-free error removed on the interaction (k ≥ 3)</td>{cell_sub('task_interaction_k3plus', 'all')}</tr>" + h[e:]
# matched pairs table rows
lab = "Error cut, H2 vs B2 (%), k = 3–7"
i = h.find(f"<tr><td>{lab}</td>"); assert i > 0
e = h.find("</tr>", i) + 5
h = h[:i] + f"<tr><td>Noise-free error removed, H2 vs B2 (%), k = 3–7</td>{cell_sub('position_matched', 'all')}</tr>" + h[e:]
lab = "Error cut, H2 vs B2 (%), k = 5–7 first ↔ last"
i = h.find(f"<tr><td>{lab}</td>")
if i > 0:
    e = h.find("</tr>", i) + 5; h = h[:i] + h[e:]
# the "where" note
rep('<p class="note"><b>Where the probe wins.</b> Error cut = percent reduction of the baseline\'s mean squared error of predicted vs observed shifts, by subset.',
    '<p class="note"><b>Where the probe wins.</b> Noise-free error removed = the probe\'s reduction of the baseline\'s squared error, as a share of the '
    'baseline\'s error <i>after removing binomial sampling noise</i> (which no predictor can remove); the raw share (noise left in the denominator, as shown '
    'before 2026-12-02) is in brackets. The raw share understates the probe and is not comparable across subsets with different noise levels; differences '
    'between subsets use the noise-free version (<code>PRESPEC_completion.md</code> F1).')
# say-text corrections
dtask = {g: Dd["test"].loc[(g, "task", "high_minus_low")] for g in G}
rep("16.5% / 13.3% / 19.5%. <b>The interaction:</b>",
    "for Gemma-9B the gain is concentrated in the rule types whose risk depends most on the task (noise-free difference high − low "
    f"{dtask['gemma9b'].nc_diff:+.0f} pts on test); for Llama and Gemma-2B the probe removes a similar share in both groups on test "
    f"({dtask['llama'].nc_diff:+.0f} and {dtask['gemma2b'].nc_diff:+.0f}, not significant), although the difference is significant on train. <b>The interaction:</b>")
rep("swaps by 14.8% / 8.5% / 13.0% (Llama / Gemma-2B / Gemma-9B), most on the rule types whose risk depends most on the task (types picked on the "
    "training data, train column cross-fitted): ",
    "swaps by " + " / ".join(f"{E['test'].loc[(g, 'task', 'all')].nc_pct:.0f}%" for g in G) + " of the noise-free error (Llama / Gemma-2B / Gemma-9B; types picked on the training data, train column cross-fitted); ")
ia = " / ".join(f"{E['test'].loc[(g, 'task_interaction_k3plus', 'all')].nc_pct:.0f}%" for g in G)
rep("(error cut 14.7% / 10.0% / 14.1%, all above 0, same on train)", f"(noise-free error removed {ia} on configurations with k ≥ 3, all above 0, same on train)")
cs = {g: E["test"].loc[(g, "companion", "strong")] for g in G}; cw = {g: E["test"].loc[(g, "companion", "weak")] for g in G}
old = re.search(r"On swaps involving a strong pair the hidden-state probe cuts the baseline's error by 7\.0% / 8\.1% / 10\.5%; on swaps involving only weak pairs.*?because there is little to predict there\.", h, re.S).group(0)
h = h.replace(old, "On swaps involving a strong pair the hidden-state probe removes " + " / ".join(f"{cs[g].nc_pct:.0f}%" for g in G)
              + " of the baseline's noise-free error; on swaps involving only weak pairs it is slightly <i>worse</i> than the baseline ("
              + " / ".join(f"{cw[g].nc_pct:+.1f}%" for g in G) + "; below 0 for Llama and Gemma-2B), so the gain is concentrated in pairs that interact "
              "(noise-free difference strong − weak " + " / ".join(f"{Dd['test'].loc[(g, 'companion', 'strong_minus_weak')].nc_diff:+.0f}" for g in G)
              + " pts, all above 0 on test and train).", 1)
pw = {g: E["test"].loc[(g, "position", "without_last_slot")] for g in G}
rep("<b>It is not the last slot:</b> the probe cuts the baseline's error by about the same amount on slot pairs that involve the last slot as on pairs that don't (table below).",
    "<b>It is not the last slot:</b> on slot pairs that do not involve the last slot the probe still removes " + " / ".join(f"{pw[g].nc_pct:.0f}%" for g in G)
    + " of the baseline's noise-free error, as much as or more than on pairs with the last slot (table below).")
ao = " / ".join(f"{E['test'].loc[(g, 'append', 'other_rules')].nc_pct:.0f}%" for g in G)
rep("the hidden-state probe cuts the baseline's error by 4.5% / 2.6% / 6.1% on the other rules (Llama / Gemma-2B / Gemma-9B; position: 9–12%), about the same on the rule that was last, and on early and late steps.",
    f"the hidden-state probe removes {ao} of the baseline's noise-free error on the other rules (Llama / Gemma-2B / Gemma-9B; position: 16–19%), less on the rule that was last, and the same on early and late steps (no difference).")
# per-type size counts (F3)
cnt = lambda s, f: {g: int(((Z[s].factor == f) & (Z[s].generator == g) & (Z[s].q_bh < .05)).sum()) for g in G}
def miss(f):
    x = Z["test"]; x = x[(x.factor == f) & (x.q_bh >= .05)]
    return "; ".join(f"{ {'llama':'Llama','gemma2b':'Gemma-2B','gemma9b':'Gemma-9B'}[g]}: " + ", ".join(t.split(':')[1].replace('_', ' ') for t in x[x.generator == g].type_id) for g in G if (x.generator == g).any())
c_te, c_tr = cnt("test", "companion"), cnt("train", "companion")
t_te, t_tr = cnt("test", "task"), cnt("train", "task")
p_te, p_tr = cnt("test", "position"), cnt("train", "position")
fmt = lambda c: " / ".join(str(c[g]) for g in G)
rep("The effect is significant for 15 of 15 types (Llama), 15 of 15 types (Gemma-2B), 15 of 15 types (Gemma-9B). It is significant at every k",
    f"A size above 0 is detectable for {fmt(c_te)} of 15 types (jackknife-t on the pools, BH across 45; train {fmt(c_tr)}); not detectable: {miss('companion')}. It is significant at every k")
rep("and the effect is significant for 15 of 15 types (Llama), 15 of 15 types (Gemma-2B), 15 of 15 types (Gemma-9B).",
    f"and a size above 0 is detectable for {fmt(t_te)} of 15 types (jackknife-t, BH across 45; train {fmt(t_tr)}); not detectable: {miss('task')}.")
rep("A real per-type effect (permutation test, BH q &lt; 0.05) for 13 / 13 / 11 of 15 types.",
    f"A position effect of detectable size for {fmt(p_te)} of 15 types (jackknife-t on the pools, BH across 45; train {fmt(p_tr)}).")
rep("Almost every type. Largest for all three", f"{fmt(c_te)} of 15 types detectably above 0. Largest for all three")
rep("All 15 types in every model (permutation test), though tiny", f"{fmt(t_te)} of 15 types detectably above 0 (jackknife-t, BH), though tiny")
pm = "This within-context permutation test is conditional on these contexts and every type sits at its floor (p = 0.001), so it cannot rank types; the type counts on this page use the pool-level size intervals instead (jackknife-t, BH)."
h = h.replace("and on train (15 / 15 / 15 of 15). Exploratory; spec <code>PRESPEC_companion_decomposition.md</code>.", "and on train (15 / 15 / 15 of 15). " + pm + " Exploratory; spec <code>PRESPEC_companion_decomposition.md</code>.", 1)
h = h.replace("and on train (15 / 15 / 15 of 15). Exploratory; spec <code>PRESPEC_task_decomposition.md</code>.", "and on train (15 / 15 / 15 of 15). " + pm + " Exploratory; spec <code>PRESPEC_task_decomposition.md</code>.", 1)
h = h.replace("Significant: Llama 13 of 15, Gemma-2B 13 of 15, Gemma-9B 11 of 15.", f"Significant: Llama 13 of 15, Gemma-2B 13 of 15, Gemma-9B 11 of 15 (a check only; the pool-level size counts are {fmt(p_te)}).", 1)
for old in ("(95% interval). Filled: a real position effect (permutation test, Benjamini–Hochberg q &lt; 0.05); open: not significant.",
            "(95% interval). Filled: a real position effect (permutation test, Benjamini–Hochberg q &amp;lt; 0.05); open: not significant.",
            "(95% interval). Filled: significant by the permutation test (BH q &lt; 0.05).", "(95% interval). Filled: significant by the permutation test (BH q &amp;lt; 0.05).",
            "by rule type (95% interval; filled = significant)."):
    h = h.replace(old, "(95% jackknife-t interval on the pools). Filled: size detectably above 0 after Benjamini–Hochberg across the 45 type × model tests; open: not.")
# F4 notes on Evaluation 1 and 2
e2 = MU[MU.table == "eval2"]; e1 = MU[MU.table == "eval1"]
e2_pw = int(((e2.t_lo > 0) | (e2.t_hi < 0)).sum()); e2_bh = int((e2.q_bh_table < .05).sum()); e2_holm = int((e2.p_holm_primary < .05).sum())
e2_pp = int((e2.primary & ((e2.t_lo > 0) | (e2.t_hi < 0))).sum())
lost = e2[e2.primary & ((e2.t_lo > 0) | (e2.t_hi < 0)) & (e2.p_holm_primary >= .05)]
lostt = "; ".join(f"{ {'llama':'Llama','gemma2b':'Gemma-2B','gemma9b':'Gemma-9B'}[r.generator]} {r.factor} {r.comparison}" for r in lost.itertuples())
rep("Green = candidate significantly better; red = significantly worse; grey = interval includes 0.</p>",
    "Green = candidate significantly better; red = significantly worse; grey = interval includes 0. <b>Multiplicity:</b> the frozen pre-specification reads these "
    f"intervals pointwise. As a sensitivity check (jackknife-t p-values): all {e2_pw} pointwise-significant cells of the 96 survive Benjamini–Hochberg across the "
    f"table ({e2_bh}); of the {e2_pp} significant primary cells (#1–#4), {e2_holm} survive Holm across all 48 primary cells. Those that do not: {lostt}.</p>")
e1_pp = int((e1.primary & ((e1.t_lo > 0) | (e1.t_hi < 0))).sum()); e1_holm = int((e1.p_holm_primary < .05).sum())
lost1 = e1[e1.primary & ((e1.t_lo > 0) | (e1.t_hi < 0)) & (e1.p_holm_primary >= .05)]
rep("Predictors were selected on the 50 training groups and frozen before the test set was scored.",
    "Predictors were selected on the 50 training groups and frozen before the test set was scored. <b>Multiplicity:</b> pointwise as pre-specified; as a "
    f"sensitivity check, {e1_holm} of the {e1_pp} significant primary NLL contrasts survive Holm across the 12 primary contrasts"
    + (f" (not: {', '.join(r.generator + ' ' + r.comparison for r in lost1.itertuples())})" if len(lost1) else "")
    + f", and {int((e1.q_bh_table < .05).sum())} of 24 contrasts survive Benjamini–Hochberg.")
H.write_text(h)
print("ok", fmt(c_te), fmt(t_te), fmt(p_te), e2_pw, e2_bh, e2_pp, e2_holm, lostt, e1_pp, e1_holm)
