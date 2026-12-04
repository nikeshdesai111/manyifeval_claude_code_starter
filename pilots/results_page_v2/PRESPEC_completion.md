# Completion pass: every remaining test on the page (exploratory fixes, written 2026-12-02 before any of them is run)

Closes the review items not covered by steps 1–8 (`results/k10_paper/STATISTICAL_REVIEW_2026-12-01.md`): W4 for the
"where" rows, D2, D4, X1 for per-type sizes and Evaluation 2, X2 for Evaluation 1 and 2, X5, X7, E1, E2, A3, and the
missing TEST subset differences. TRAIN first, then TEST; pool bootstrap 10,000 draws, seed 20261203; jackknife-t where
stated. Nothing frozen changes; pre-specified tables keep their numbers and gain columns.

## F1. Noise-corrected error cuts for every "where" row (W4)
For each row the page shows as "error cut %" (position with / without the last slot; append other rules, the former
last rule, early 2→3…5→6 and late 5→6…8→9 steps; companion strong / weak; task all / high / low; matched pairs):
- ΔMSE = mean w(e_B² − e_H²) is already free of binomial noise (it cancels);
- **noise-corrected error cut = ΔMSE / (mean w e_B² − mean w V)**, the share of the baseline's noise-free error that
  the probe removes. The raw % is reported beside it.
Rows: the step-1 comparison rows (y, V, predicted shifts, Evaluation 2 hierarchy weights). Subsets: TEST uses the
TRAIN-chosen strong pairs / high types; TRAIN uses the cross-fitted ones (`PRESPEC_crossfit_splits.md`).
**Subset differences** (strong − weak, high − low) of the noise-corrected cut, paired bootstrap, **on TEST and TRAIN**.
Reading: the page's "concentrated where the effect is" wording stays only if the noise-corrected difference has its
TEST interval above 0; otherwise it says the probe removes a similar share of the noise-free error in both subsets.

## F2. Task x rule interaction with k ≥ 3 (D4) and the direct variance split (D2)
- Interaction rows (task card and the probe's interaction error cut) are recomputed on configurations with k ≥ 3.
- Variance decomposition per model: noise-corrected main task variance (the task means across a configuration's rules)
  and interaction variance, each with a pool-bootstrap interval, and their ratio.
- The 10–90% subset is chosen on responses 1–2 and measured on responses 3–5 (cross-fitted), replacing the selection
  on the same outcomes.

## F3. Per-type sizes with jackknife-t (X1) and sizes first (X5)
Per factor, model and type: noise-corrected mean square of the shift with a delete-one-pool jackknife-t interval
(pools − 1 df), reported as RMS (lower end clipped at 0). A type "has a detectable effect" if the lower end of the
mean-square interval is above 0, with BH across the 45 type x model tests per factor (one-sided t p-values). The
per-type permutation test stays as a check only; type counts on the page use this rule.

## F4. Evaluation 2 and Evaluation 1 multiplicity (X2)
- Evaluation 2 (pre-specified macro cells): two-sided p from the saved jackknife-t interval (t_lo, t_hi, t_df); BH
  across every comparison x factor x model cell shown; Holm across the four primary comparisons x 4 factors x 3 models.
- Evaluation 1: Holm across the 12 primary contrasts and BH across all 24, from the saved jackknife-t intervals.

## F5. Evaluation 1 additions (E1, E2)
- Macro NLL reduction: per-type NLL reduction averaged with equal weight per type, pool bootstrap.
- Recalibration check: for each predictor, a logistic recalibration (intercept + slope on the logit) fitted on TRAIN
  out-of-fold predictions, applied to TEST; NLL reductions recomputed. The gain that remains is ranking, not calibration.

## F6. Leave-type-out (A3)
The equal-weight-over-types last − middle with the largest one / two types removed, with bootstrap intervals.

## F7. Truncation sensitivity (X7)
Responses with `hit_max_tokens` treated as missing: per-rule violation by k, k10 − k1 per type for the length types,
and pooled last − middle recomputed; reported next to the main values.

## F8. Model-difference caveat (X6)
Decoding settings per model are stated on the page next to model comparisons; "general" claims rest on all three
models passing, and model differences only on the paired tests of `PRESPEC_inference_hygiene.md`.

## Reporting
Every page row these touch is replaced by its corrected version; captions name the interval method and the multiplicity
family. A paper-readiness ledger on the page lists every exhibit, its test, spec, splits and status.
