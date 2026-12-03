# Addendum to PRESPEC_awkwardness.md: the overlap share, measurable-type scope, and a sign check (exploratory)

Written 2026-12-02 (ET), after the original awkwardness results (TRAIN and TEST, `tables/awk_scores_*.csv`) were seen
and before any part of this addendum was run. Requested by Nicky in the 2026-12-02 review of the awkwardness analysis.
It is exploratory. The sha256 of this file is recorded in `PRESPEC_awkwardness_overlap.sha256` before any run, and the
addition is logged in `results/k10_paper/prespec/CHANGES.md`. Nothing in `PRESPEC_awkwardness.md` changes; its tables
stay as they are and are reported alongside this addendum.

## Why

The original primary quantity, share = 1 − gap_A / gap with gap_A = MSE(B2+A) − MSE(H2c), adds awkwardness A to the
baseline only. It therefore credits to "explaining the probe's edge" any predictive value of A that the probe also
lacks (adding A to H2 still improves it: quantity 4 of the original spec), and it can exceed 1. The question "how much
of the probe's task edge is awkwardness?" is the part of the edge that A and the probe share. Two further points from
the review: A is constant (no signal) for title and quotation, which have no continuous measure and are almost never
followed in rule-free responses; and for capital-word frequency the probe's residuals correlate negatively with A
while the observed residuals correlate positively.

## Quantities (all from the existing data and code; no new generation)

Same cells, residuals, stacked predictors, folds, weights and bootstrap as `PRESPEC_awkwardness.md` (TRAIN out of fold
with the 5 K10 folds; TEST with the per-type coefficients fitted on all 50 TRAIN pools, `tables/awk_coefs_train.csv`,
applied unchanged; `group_table` with strata k, levels configuration and task|rule cell; pool bootstrap B = 10,000,
seed 20261203, 95% percentile intervals; components averaged over k before any ratio).

1. **Overlap share (primary of this addendum)** = 1 − [MSE(B2+A) − MSE(H2+A)] / [MSE(B2c) − MSE(H2c)]: the share of the
   probe's edge that disappears when A is added to both predictors.
2. **A's value beyond the probe** = MSE(H2c) − MSE(H2+A), and **A's value beyond the baseline** =
   MSE(B2c) − MSE(B2+A) (×10⁻³), with intervals, so the original share can be read as overlap plus A's own value.
3. The original share is recomputed in the same run as a consistency check (it must equal the saved value).

Variants: **primary** (all 15 types; title and quotation enter with their constant binary A) and **continuous** (only
the 13 types with a continuous measure, residuals recomputed on that set: the measurable-type scope), plus **cross**
(the mean of the other two generators' A) as a robustness check. The binary variant is not repeated.

4. **Per type (descriptive, point estimates):** for each rule type, the gap, the overlap share and A's value beyond
   the probe, from the same stacked predictions (so the per-type numbers use the same fitted coefficients).
5. **Capital-word-frequency sign check (descriptive):** for change_case:capital_word_frequency only, split by relation
   ("at least" vs "less than"): the correlations of r_A with r_obs, r_B2 and r_H2, and the per-type stacking
   coefficient on r_A in B2+A and H2+A (TRAIN fit). This asks whether the opposite signs come from mixing the two
   relations; it is reported, not tested.

## Reading rules (fixed now)

- **Awkwardness accounts for part of the probe's task edge** in a model: overlap-share interval above 0 on TEST and
  positive on TRAIN. A general claim needs all three models.
- **Most of the edge is not awkwardness:** overlap-share interval upper bound below 50%.
- The size quoted in the paper is the overlap share (with its interval), with the original share reported as
  "overlap plus awkwardness's own predictive value". Claims are scoped to the measurable types when the continuous
  variant differs from the primary by more than 10 points.
- Test c (decoding A from the hidden state) is not part of this addendum.

## Procedure

`code/overlap.py`, run on the Mac with `MIFE_K10_SPLIT=train`, then `MIFE_K10_SPLIT=test`, with no code change in
between; the TEST run refuses to start unless the TRAIN output exists and both spec files match their recorded
sha256. Outputs: `tables/awk_overlap_{split}.csv`, `tables/awk_overlap_by_type_{split}.csv`,
`tables/awk_capword_check_{split}.csv`. Every reported number comes from these tables.
