# Pre-specification: append effect, clean load curve, and where probes win (exploratory)

Written 2026-11-29 (ET), before the analysis was run on TRAIN or TEST. Requested by Nicky (20:19–20:30 ET). This is an
exploratory addition after K10 TEST was unsealed. It was motivated by a reading of saved TEST tables (per-slot append
effects), and it is logged in `results/k10_paper/prespec/CHANGES.md`. The sha256 of this file is recorded in
`PRESPEC_append_decomposition.sha256` before any run.

## Background

In a strict append k → k+1, the retained rule in slot k (the "former-last" rule) also moves from last to
second-to-last. Its change therefore mixes the load of one more rule with losing the last-slot penalty (card A). It is
1 of the k retained rules, so its share falls as 1/k, and averaging over all retained rules can make a constant load
effect look like a rise then a plateau.

## Data

- The existing append matches (`matches/append.parquet`): every retained rule in every strict prefix pair.
- Shift = the rule's violation rate after − before, observed and from each predictor.
- **former_last** = retained rule with slot = k_before. **rest** = retained rules with slot < k_before; these exist
  from 2 → 3.

## Part 1: observed effect (no predictors)

- Per transition, the mean shift (pts) for (i) all retained rules (the current card B curve), (ii) rest and
  (iii) former_last.
- Weights: equal per pool, task and prompt pair; retained rules within a pair weighted equally (as in Evaluation 2).
- 95% intervals from the 22-pool (TEST) or 50-pool (TRAIN) bootstrap, B = 10,000, seed 20261203.
- **Shape of the clean load curve** (rest, transitions 2 → 3 … 8 → 9, x = 2..8): OLS slopes over the same bootstrap
  replicates.
  - overall slope (x = 2..8);
  - early slope (2 → 3 … 5 → 6, x = 2..5);
  - late slope (5 → 6 … 8 → 9, x = 5..8);
  - early − late;
  - two-sided bootstrap p-values.
- **Interpretation:**
  - overall slope > 0 means the per-rule cost grows with k;
  - ≈ 0 means a constant cost per added rule;
  - "rise then plateau" requires early > 0, late ≈ 0 and early − late > 0.

## Part 2: probes vs baselines, where

- Δ-MSE (×10⁻³) and % error reduction (= Δ-MSE / comparator MSE, per transition, then averaged over transitions),
  comparisons #1–#8.
- Subsets:
  - all;
  - former_last;
  - rest;
  - rest_early (2 → 3 … 5 → 6);
  - rest_late (5 → 6 … 8 → 9).
- Strata: transition. Levels: task, prompt pair. Bootstrap as above.

## Part 3: probes vs baselines, beyond the easy stuff (rest only)

- Shifts are demeaned (observed and each predictor's, each by its own cell mean, computed once per split) within:
  - `type`: (retained rule type, transition, slot);
  - `type_risk`: the same plus the rule's risk decile. Risk is the mean of the before and after observed rates of
    that rule in that pair, cut into deciles over the split, with ties merged;
  - `type_added_risk`: the same plus the appended rule's type.
- Metrics: Δ-MSE, % error reduction, and the correlation of predicted vs observed demeaned shifts for the candidate
  and the comparator, plus their difference. Correlations are computed per transition from weighted moments, then
  averaged.

## Primary quantities and decision rules (fixed in advance)

- **Effect shape:** the overall, early and late slopes of the rest curve, per model. A claim is general only if it
  holds in all three models.
- **Probe, primary comparison #2 (B2 → H2):**
  - (a) % error reduction on former_last vs rest;
  - (b) the correlation difference in `type_risk`;
  - (c) the correlation difference in `type_added_risk`.
- **(b):** if the interval is above 0 in all three models, the probe predicts which retained rules are hurt more by
  an append, beyond rule type, slot and risk level.
- **(c) vs (b):**
  - if the gain stays (interval above 0, with a drop of less than about half), the advantage is not mainly about which
    rule was appended;
  - if it collapses, the advantage is mainly about interactions between rule types.
- Run on TRAIN, then TEST, with no change in between.

## Synthetic check (test only, before any real run)

With a constant +2.8-pt load on the rest rules and an unchanged former-last rule, the script reproduces the
all-retained curve 0, 1.4, 1.87 … 2.45 (rise then plateau) and a flat rest curve at 2.8 with all slopes 0.

## Code

`pilots/results_page_v2/append_decomposition.py`, which is self-contained and reuses `mife.k10paper.ev` unchanged.
