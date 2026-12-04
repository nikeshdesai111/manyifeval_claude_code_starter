# Paper figures (NeurIPS style) — draft captions

Built by `make_figures.py` from saved tables only (`results/k10_paper/test/tables/`, `pilots/results_page_v2/tables/`).
Vector PDFs for the paper; PNGs for review. Width 5.5 in (full text width), 7 pt base font, Type-42 fonts embedded.
Colours: Llama-3.1-8B blue, Gemma-2-2B teal, Gemma-2-9B purple (colour-blind safe; no red/green coding).
All intervals are 95%, from resampling the 22 held-out test pools unless stated.

**Figure 1 (fig1_design).** Design. Each prompt is one task followed by k automatically verifiable rules; the outcome
for a target rule is its violation rate over five sampled responses. Four matched contrasts each change exactly one
thing: (A) the target's slot, (B) appending a rule (scoring the rules already present), (C) one companion rule, (D) the
task. Before any response is generated, a text baseline (B2: prompt and rule embeddings + structure) and a probe on the
model's final prompt-token hidden state (H2: hidden state + rule embedding + structure) predict each rule's risk.

**Figure 2 (fig2_failure).** More rules, more violations. (A) Per-rule violation rate rises with k in every model.
(B) The share of responses that follow every rule collapses. (C) Change from alone (k = 1) to among 10 rules, per rule
type, with delete-one-pool jackknife-t intervals; filled = significant after Benjamini–Hochberg across 45 type × model
tests. Dashed line separates parameter-free from parameterised rule types.

**Figure 3 (fig3_position).** Position. (A) Risk at each slot minus the context mean, k = 10. (B) Last minus middle
slots by k; the last rule is riskier in every model (pooled over k = 3–10: +1.7 / +2.1 / +1.3 pts, sign-flip test,
Holm across models). (C) Per rule type, pooled over k (jackknife-t; filled = BH q < 0.05): mostly positive, with strong
model-specific exceptions (quotation, title, no comma; confirmed by paired between-model tests).

**Figure 4 (fig4_increasing_k).** Adding a rule raises the risk of the rules already there, at every step, in every
model (position-balanced measure: each rule's risk averaged over orderings that put it in a middle slot). Solid: test
with 95% band; dashed: training groups. Linear trend from one pre-specified shape test (Holm across six tests per
split): grows for Llama, shrinks for Gemma-2B (both splits), not detectable for Gemma-9B on test.

**Figure 5 (fig5_probes).** The hidden-state probe beats the matched text baseline. (A) Who breaks which rule: NLL
reduction for the four comparisons (all intervals above 0; pre-specified). (B) How risk shifts under each matched
contrast: share of the baseline's noise-free squared error removed by H2 (the pre-specified Δ-MSE is in Table X).
(C) Encompassing regression: weight on H2's predicted shift with B2's in the same model, comparing only shifts of the
same rule type, cell and B2-predicted risk; all intervals above 0 (pre-registered reading rule). (D) Share of the
noise-free variance in shifts explained, B2 (open) to H2 (filled), same control.

**Figure 6 (fig6_order_choice).** Using the probe to choose the rule order. Every rule set was answered under several
orderings, so choosing one can be evaluated exactly on observed outcomes. (A) Reduction in per-rule violation rate when
each predictor picks the ordering it rates least risky, against a random ordering; the oracle chooses on four responses
and is scored on the held-out fifth. (B) Share of the oracle gain captured by B2 (open) and H2 (filled).

## Appendix candidates (already on the results page, after the 2026-12-02 fixes)
Per-type size plots (A/C/D_*_sensitivity_*.png, jackknife-t + BH), the additive companion heatmaps (C_heat_*.png), the
last − middle type × k heatmap (pointwise; label as such), the strict append curve (B_load_curve.png), the full slot
curves (A_slot_curves.png), task dots (D_task_dots.png). Before submission: re-export these in the same style (7 pt,
vector, one rule-type order) by porting them into make_figures.py.
