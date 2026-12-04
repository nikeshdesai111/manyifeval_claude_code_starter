# Pre-specification: last-slot shift test (exploratory)

Written 2026-11-29 (ET), before the analysis was run on TRAIN or TEST. Requested by Nicky (16:34 and 16:44 ET). This is
an exploratory addition after K10 TEST was unsealed. It is not part of the frozen TEST pre-specification
(`results/k10_paper/prespec/K10_TEST_PRESPEC.md`) and is logged in that folder's `CHANGES.md`. The sha256 of this file
is recorded in `PRESPEC_last_slot_shift.sha256` before any run.

## Question

Do the probes predict the last-slot shift better than the baselines? The last-slot shift is how much a rule's
violation risk changes when it is placed last instead of in the middle of the list.

## Quantity (one analysis, no strata)

- **Context:** one (pool, task, rule subset, target rule) with k ≥ 3, as in the existing position matches
  (`results/k10_paper{,/test}/matches/position_cells.parquet`).
- **Slot risk:** the target's observed violation rate averaged over the orders that put it in that slot (balanced
  orders, as in card A). Predicted slot risk is the same average of a predictor's predicted probabilities.
- **Observed shift:** risk at slot k minus the mean risk over slots 2 to k−1 (first and last excluded).
- **Predicted shift:** the same, from each predictor's predictions.

## Score

- **Metric:** Δ-MSE skill. MSE(comparator) − MSE(candidate) of (predicted shift − observed shift). Positive means the
  candidate tracks the shift better. Reported ×10⁻³, as in Evaluation 2.
- **Weights:** equal per k (3–10), then equal per pool, task and context (`stats.group_table` with strata `k` and
  levels `task_key`, `ctx`). This is the paper's Evaluation 2 hierarchy.
- **Uncertainty:** a paired cluster bootstrap over pools (TEST 22, TRAIN 50), B = 10,000, seed 20261203, with
  percentile 95% intervals that are pointwise and unadjusted.
- **Comparisons:**
  - Primary: #1 B1 → H1, #2 B2 → H2, #3 B2 → A2, #4 H2 → A2.
  - Also reported: #5–#8.
- **Predictions:**
  - TRAIN: the 50-group grouped-CV out-of-fold predictions (selected settings).
  - TEST: the frozen 50-group refits, the same predictions scored in Evaluation 1 and 2.
- **Also reported, for reference:** the observed mean shift (pts), which should match card A's last − middle.

## Order and decision rule

1. Run on TRAIN, then TEST, with no change in between. Report both.
2. A comparison counts as a win for the candidate on a split when its 95% interval lies above 0.

## Code

`pilots/results_page_v2/last_slot_shift.py`. It reuses `mife.k10paper.ev` (data, matches, stats, eval2.skill)
unchanged.
