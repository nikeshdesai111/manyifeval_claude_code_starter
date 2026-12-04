# Encompassing regression for the "why do probes win" boxes (exploratory, written 2026-12-02 before it is run)

Replaces, as the primary analysis for the four "why" boxes, the demean-then-compare design (review
`results/k10_paper/STATISTICAL_REVIEW_2026-12-01.md`, Part 1; issues W1, W2, W4, W5, B4). The old tables stay as they
are and are shown as the earlier version.

## Contrasts (unchanged matches, built from metadata before outcomes were read)
- Position: Evaluation 2 ordering-averaged slot pairs (all k), plus matched pairs (only the target moves; k = 3–7).
- Append: strict append pairs, retained rules except the former-last rule.
- Companion: strict one-companion swaps.
- Task: the same configuration and target under two of the pool's tasks.
Observed shift y = rate(b) − rate(a) for the target. Predicted shift x_P = prediction_P(b) − prediction_P(a).
Binomial noise variance V = Σ p̂(1−p̂)/(n−1) over the prompts in the shift (slot weights a² for averaged slots).

## Controls (cell fixed effects; risk is outcome-independent)
- `type`: position (type, k, i, j); append (type, transition, slot); companion (type, k, target slot, replacement
  slot); task (type, k, slot).
- `type_risk`: `type` × decile of the **B2-predicted** mean risk of the two prompts (B2 predictions are frozen before
  TEST and on TRAIN are out-of-fold, so the control does not use the outcomes).
- `strict` (where the old box had one): append + appended rule type; companion + the two swapped companion types;
  task + the two task families. Applied on top of `type_risk`.

## Quantities (per generator, factor, control; TRAIN first, then TEST)
1. **Encompassing** for comparisons #1 B1→H1, #2 B2→H2, #3 B2→A2, #4 H2→A2: weighted least squares of y on
   (x_comparator, x_candidate) with the cell fixed effects (within-cell demeaning). β_candidate > 0 means the
   candidate adds information about the shift beyond the comparator and the controls. β_comparator is reported too.
2. **Calibration slope** of each predictor alone (y on x_P with fixed effects). 1 = right size, < 1 = too large.
3. **R²_true** (share of the noise-free variation in shifts explained), per predictor, raw and within cells:
   R²_true = 1 − (MSE − V̄) / (Var(y) − V̄), where within cells the variances and V̄ are computed after
   demeaning (V̄ within cells = Σ wV − Σ w²V / W per cell).
4. **Disattenuated correlation** within cells: cov(x, y) / √(var(x) · (var(y) − V̄)).
5. Differences candidate − comparator for 3 and 4 (#2 and #3).

## Weights and inference
Row weights follow the frozen Evaluation 2 hierarchy (equal per k or transition, then pool, then the factor's levels:
position task → context → pair; append task → prompt pair → target; companion task → context → swap; task
configuration-target → swap), computed once on the full split. Paired pool bootstrap, 10,000 draws, seed 20261203:
each replicate multiplies row weights by the pool's draw count and re-solves everything (the fixed effects are
re-estimated in every replicate). Percentile 95% intervals, pointwise. TRAIN uses out-of-fold predictions and TEST
uses the frozen refits.

## Reading rule (fixed now)
A "beyond type and risk" claim for the hidden-state probe is kept for a factor in a model if β_H2 in #2 under
`type_risk` has its interval above 0 on TEST and its point estimate is positive on TRAIN. Otherwise the page says the
probe's advantage there is explained by type and risk level.

## Not done here
Cross-fitted observed risk (needs per-response outcomes). The outcome-independent predicted-risk control is the primary
version.
