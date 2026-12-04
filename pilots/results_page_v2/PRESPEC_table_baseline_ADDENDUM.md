# Table-augmented baseline on the held-out pools (POST HOC addendum)

Written 2026-12-04 at the owner's request ("Yes, side by side"), after K10 TEST had been opened and after the TRAIN
out-of-fold version of this analysis had been seen (`tables/explain_e1_train.csv`). Hashed before any table-augmented
predictor is scored on the held-out pools. It does not change any pre-specified or frozen result: the comparison
B2 -> H2 of `results/k10_paper/prespec/K10_TEST_PRESPEC.md` remains the registered one. This adds a second comparison
beside it.

## Why

B2's structure block gives the target's position as one linear number and contains no explicit information about
which instruction is last or which instruction types surround the target. Part of H2's advantage on position,
appending and companions could therefore be structural information the text embedding lacks. On TRAIN, giving both
predictors an explicit table closes 20-70% of the gap on those three factors and none of it on task.

## Predictors (defined in PRESPEC_explain_gain_DRAFT.md before any fit; unchanged)

- **T block** (type-level only): slot indicators by k; first-slot and last-slot indicators; the type of the instruction
  in the last slot; the types of the instructions immediately before and after the target; for each companion type,
  whether it sits before or after the target.
- **B2+T** = B2 plus the T block; **H2+T** = H2 plus the T block; **T** = structure plus the T block.
- The T block takes the fixed structure penalty (10). B2 and H2 keep their CV-selected penalties and H2 its selected
  layer. No tuning, no layer search.

## Procedure

1. Each predictor is fitted once on all 50 TRAIN pools with the recorded K10 recipe (per-type heads, sparse-head
   fallback as in the recipe) by `explain_fit_test.py`, and applied to the 22 held-out pools. Weights are written under
   `results/k10_paper/explain/models/`, predictions under `results/k10_paper/explain/predictions_test/`. The frozen
   `results/k10_paper/v2` tree is not written.
2. Path check, required before anything is scored: the structure-only predictor refitted through this path must
   reproduce the saved held-out REF_structure predictions (maximum absolute difference below 1e-6).
3. `explain_e1.py` with `MIFE_K10_SPLIT=test`: the encompassing engine unchanged (same contrasts, weights, noise
   correction, controls, 10,000 pool-bootstrap draws) with the predictor list REF_structure, T, B2, B2+T, H2, H2+T.

## Reported, per model and factor (position, position with only the target moving, appending, companions, task)

- Share of the noise-free shift explained (R2_true), raw and within `type` and `type_risk`, for every predictor.
- The gap with the table, R2_true(H2+T) - R2_true(B2+T), with its interval, beside the original gap
  R2_true(H2) - R2_true(B2).
- Closing share = 1 - gap with the table / original gap (control `type`).
- Evaluation 1: pooled negative log-likelihood of every predictor and the differences H2 - B2 and H2+T - B2+T.

## Reading (fixed now)

- "The probe's advantage survives the table" for a factor and model if the interval of the gap with the table
  (control `type`) excludes zero. Reported per cell, pointwise; no multiplicity correction is claimed.
- Whatever the outcome, the original and the table-augmented comparisons are shown side by side, the latter labelled
  "post hoc, stronger baseline". If the table closes the whole gap for a factor, the paper says so.
- Task analyses are not rerun: on TRAIN the table changes neither predictor on task (closing share 0.02 / -0.04 /
  -0.02).

## Limits

Post hoc. Swapped-hidden-state predictors are not part of this addendum. Heads that do not converge are listed with
the result.
