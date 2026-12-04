# Addendum to PRESPEC_task_explanation.md: corrected scaling of explanatory features (POST HOC)

Written 2026-12-03, after the held-out run of the frozen specification and after its results were seen. Hashed before
the corrected held-out run. Requested by the owner on 2026-12-03 ("Yes, write the addendum and run it").

## Why

Primary statement P3 (the four properties jointly overlap with the persistent edge) did not replicate on Llama's
held-out pools. A diagnosis after the run traced this to a numerical fault, not to the behaviour being measured: for
the all-capitals instruction, Llama's single-instruction distance feature is almost constant on the training cells
(standard deviation 0.005), so standardising by it sends two held-out cells to about 86 standard deviations and their
predictions explode (`research_master/METHODOLOGY.md` 3.10; `tables/explain_g_diag_allcaps.csv`).

## What does not change

- The frozen specification, its outcome and its tables. P3 remains "replicates in two of three models". Nothing in
  `explain_g.py`, its coefficient files or its tables is edited.
- The B2 and H2 predictors, the four controlled-factor evaluations, the five-part split (`explain_b2.py`) and the
  task-by-factor interactions (`explain_b1.py`). They use no standardised explanatory feature. P1, P2 and P4 are
  unaffected and are not rerun.
- No instruction type is removed. All-capitals stays in the evaluation.

## The correction (two rules, neither with a tuned parameter)

1. **Reliability gate for the single-instruction features.** The rule already applied to natural propensity is
   applied to them: a (model, instruction type, feature) is used only if its split-half reliability on the training
   cells is at least 0.70; otherwise it is set to zero. Reliability = Spearman-Brown 2r/(1+r) of the correlation
   between the 2-response and 3-response halves, as already saved in `tables/g2_feature_reliability.csv` (computed
   before any held-out run). An undefined reliability counts as below the gate. The shrunken violation rate uses the
   reliability of the raw rate. The 0.70 threshold is the existing one.
2. **No extrapolation.** Every standardised feature value, in every block (length, organisation, propensity,
   single-instruction, and the archived awkwardness block), is clipped to the range that feature takes on the training
   pools for that instruction type (task-level features: over the training tasks). On the training pools this is a
   no-op; on held-out pools it prevents a value outside anything the fit has seen.

Both rules apply to all three models and all instruction types. They were chosen because they need no number picked
after seeing the held-out result: the first is an existing rule that had not been applied to this block, the second
has no parameter.

## Procedure

- `explain_g_corrected.py` (a copy of `explain_g.py` differing only in the two rules). Coefficients refitted on the
  50 training pools, out of fold for the training tables and on all training pools for the held-out application;
  written to `results/k10_paper/explain/coefs/g_coefs_<model>_corrected.json`.
- One held-out run. Tables `explain_g_{train,test}_corrected.csv`, `explain_g_by_type_*_corrected.csv`; the gate's
  decisions in `explain_g_corrected_gate.csv`.
- Same support, weighting, per-type recalibration, response split, folds and bootstrap as the frozen specification.

## Reporting (fixed now)

- The original and the corrected results are shown side by side wherever the four-property analysis is reported, the
  corrected one labelled "post-hoc correction".
- For P3 the corrected joint share is reported with its interval and one-sided bootstrap p-value, and with the Holm
  adjustment recomputed using the unchanged P1, P2 and P4 p-values. It is described as "corrected, post hoc", never
  as the outcome of the frozen specification.
- If the corrected analysis still fails on Llama, that is reported as it is. If the gate lowers the overlap on other
  models, that is reported as it is.
- The limitation is stated with the result: the correction was designed after the held-out pools had been seen for
  this analysis.
