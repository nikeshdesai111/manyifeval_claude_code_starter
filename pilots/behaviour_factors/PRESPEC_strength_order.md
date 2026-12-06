# Pre-specification: interaction strength and ordering sensitivity (held-out validation)

Written 2026-12-06 on the 50 training pools only (`pilots/behaviour_factors/`). Approved by the owner on 2026-12-06. No
held-out outcome was read to write it. Exploratory analysis under a frozen specification (evidence level B); the K10
held-out pools were opened on 2026-11-27 for other work. No predictor, feature or frozen result is changed.

## 1. Question

Are instruction-type pairs that interact more strongly also more sensitive to their relative order; does this hold
beyond the quotation instruction; does the probe's predictive advantage on ordering effects increase with a pair's
ordering sensitivity; and is the relationship one between targets, within targets, or both?

## 2. Data and units

22 held-out pools; three models. Primary support: the full held-out design (every subset of a pool's ten instructions),
because with 22 pools the original chain lists leave most type pairs in too few pools; secondary: original chain lists.
Rates are averaged over the pool's three tasks. Predictors: the registered pair (text B2, probe H2; saved held-out
predictions). Ordered type pair (target A, companion B), A != B, kept if A and B occur together in at least 8 of the 22
pools (training pools: 16 of 50).

## 3. Measures (per pool and pair)

- **Interaction strength P (order-free).** From the registered companion swaps with the registered weights: the
  target's shift when B replaces another companion in the same slot (weighted mean, B entering minus B leaving), averaged
  with equal weight over the two sides (B before / after the target), centred over the target's companions.
- **Ordering sensitivity D.** Lists of three or more, target slot fixed: inside every cell (pool, instruction set,
  target, target slot) that contains both, the target's rate with B before it minus with B after it; mean over cells.
  The same for each predictor's probabilities.
- **Squared effects without shared noise.** The pools are split at random into four groups. Strength^2 = product of the
  group-1 and group-2 means of P; ordering^2 = product of the group-3 and group-4 means of D (and of groups 1 and 2,
  used against the advantage); squared error of a predictor on ordering = product over groups 3 and 4 of (D observed -
  D predicted); probe's advantage = text's squared error minus the probe's. Products of disjoint groups are unbiased for
  the squared type-level effect, share no pool, and are task-general. 200 random splits averaged.
- **Statistics.** Spearman rank correlation across pairs; "within target" = ranks taken inside each target type;
  "between targets" = rank correlation of target means (descriptive). Thirds of strength (descriptive).

## 4. Registered tests (per model; one-sided, alternative "> 0"; probability scale; full design)

| Id | Statistic | Pairs |
|---|---|---|
| R1 | rank correlation of strength^2 and ordering^2 | all |
| R2 | the same | without quotation targets |
| R3 | rank correlation of ordering^2 (groups 1, 2) and the probe's advantage on ordering (groups 3, 4) | all |
| R4 | the same | without quotation targets |
| R5 | R1 within target | all |
| R6 | R4 within target | without quotation targets |

- **Uncertainty.** 1,000 resamples of the 22 pools (seed 20261205), 40 random four-way splits inside each; intervals 2.5
  and 97.5 percentiles; p = share of resamples <= 0, floored at 1/1,000. Holm over the six tests within each model.
- **Per model:** a statement holds if its estimate is positive and its adjusted p < 0.05.
- **Across models:** counted (three, two naming the third, one, none); no pooled test.
- **Between versus within targets.** R1/R3 are overall relationships, R5/R6 the within-target ones; the between-target
  correlations of target means are reported with intervals. The relationship is described as "mainly between targets"
  if R1 holds and R5 does not, or if the between-target correlation exceeds the within-target one with non-overlapping
  intervals; as "also within targets" if R5 holds.

## 5. Sensitivity analyses (reported with intervals; no claims rest on them)

1. **Log-odds scale:** every per-pool effect divided by m(1 - m), m = the target type's mean violation rate in that
   pool (lists of three or more), clipped to [0.02, 0.98]. All six statistics. If a registered statement holds on the
   probability scale and its log-odds counterpart has an interval including zero, that is stated beside it.
2. Original chain lists (pairs in at least 8 pools).
3. Without quotation on either side; pairs present in at least 20 pools.
4. Thirds of strength: root-mean-square ordering effect, each predictor's error, the probe's advantage.

## 6. Limits fixed in advance

Type level only (exact instructions and parameters are not identifiable). Strength is relative to a target's typical
companion. With 22 pools each of the four groups has five or six pools, so the products are noisy and the test has
less power than on the 50 training pools; a miss is weak evidence against a statement. Predictive association only.

## 7. Procedure

1. Freeze: saved as `PRESPEC_strength_order.md`; the `.sha256` file records its hash and those of `bf_guard2.py`,
   `bf_build_test.py`, `bf_strength_order.py`, `bf_lib.py` and the held-out companion contrast caches built under
   PRESPEC_ordered_relationships (`cache/reg_<model>_companion_test*.npz`). Logged in
   `results/k10_paper/prespec/CHANGES.md`.
2. `MIFE_K10_SPLIT=test bf_build_test.py`; `MIFE_K10_SPLIT=test bf_strength_order.py` (full design), with
   `MIFE_BF_LOGODDS=1`, with `MIFE_EXPLAIN_LISTS=original`, and both.
3. A first-execution error is fixed without looking at any result and logged. Every row is reported.

## 8. Training-pool reference (Llama / Gemma-2B / Gemma-9B)

R1 0.28 / 0.31 / 0.28; R2 0.27 / 0.23 / 0.13; R3 0.40 / 0.48 / 0.36; R4 0.39 / 0.35 / 0.21; R5 0.13 / 0.08 / 0.06;
R6 0.30 / 0.26 / 0.20. Between targets: strength-ordering 0.66 / 0.66 / 0.46. Log-odds: R1 0.22 / 0.26 / 0.19;
R2 0.22 / 0.22 / 0.08. Table: `tables/strength_order_train.csv`.
