# Pre-specification: where and how the probes win on position (exploratory)

Written 2026-11-29 (ET), before the analysis was run on TRAIN or TEST. Requested by Nicky (17:39 ET). This is an
exploratory follow-up to the last-slot shift test (`PRESPEC_last_slot_shift.md`) and is logged in
`results/k10_paper/prespec/CHANGES.md`. The sha256 of this file is recorded in
`PRESPEC_position_decomposition.sha256` before any run.

## Questions

- **(a) Where:** is the probes' advantage on position concentrated in slot pairs that involve the last slot, or also
  present in pairs that don't?
- **(b) Size or direction:** after removing each rule type's average shift for each (k, slot pair), does the probe
  still predict the remaining, context-specific shifts better, including their direction?

## Data

- The existing Evaluation 2 position pairs (`matches/position_pairs.parquet`), restricted to k ≥ 3 so that both
  subsets exist at every k.
- **Slot risk:** the balanced-order mean, as in Evaluation 2.
- **Pair shift:** risk at slot j − risk at slot i (i < j), observed and from each predictor.
- **Subsets:**
  - all pairs;
  - last-slot pairs (j = k);
  - other pairs (j < k).
- **Versions:**
  - raw;
  - demeaned. From the observed shift and from each predictor's shift, subtract that quantity's own mean over all
    pairs in the same (rule type, k, i, j) cell, computed once on the whole split.

## Metrics (per subset × version, comparisons #1–#8)

- **Δ-MSE** = MSE(comparator) − MSE(candidate) of (predicted − observed shift), reported ×10⁻³ (as in Evaluation 2).
- **% error reduction** = Δ-MSE / MSE(comparator), computed per k and then averaged over k.
- **Demeaned version only, the direction test:** the Pearson correlation between predicted and observed demeaned
  shifts, for the candidate and the comparator, and their difference (candidate − comparator). Computed per k from
  weighted moments, then averaged over k.
- **Shared settings:**
  - Weights: equal per k, then pool, task, context and pair (`stats.group_table`; strata `k`; levels `task_key`,
    `ctx`, `pair_id`).
  - Uncertainty: a paired pool bootstrap (TEST 22, TRAIN 50 pools), B = 10,000, seed 20261203, with percentile 95%
    intervals. The demeaning is fixed, not re-estimated within replicates.
- **Primary:** comparison #2 (B2 → H2). Also reported: #1, #3 and #4, with #5–#8 as secondary.

## Interpretation rules (fixed in advance)

- **(a)** If Δ-MSE for #2 has its interval above 0 on last-slot pairs and includes 0 on other pairs, in all three
  models, the probe's position advantage is "concentrated at the last slot". If both are above 0, it is "broader than
  the last slot".
- **(b)** If the correlation difference for #2 on demeaned shifts has its interval above 0, the probe predicts the
  direction of context-specific position shifts beyond the rule-type average. If not, the position gain is attributed
  mainly to better risk levels.
- Run on TRAIN, then TEST, with no change in between. A claim is general only if it holds in all three models.

## Code

`pilots/results_page_v2/position_decomposition.py`. It reuses `mife.k10paper.ev` (data, matches, eval2._rates,
stats) unchanged.
