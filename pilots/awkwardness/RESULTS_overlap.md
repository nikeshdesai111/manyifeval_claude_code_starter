# Awkwardness: how much of the probe's task edge does it account for? (results of the overlap addendum, 2026-12-02)

Spec: `PRESPEC_awkwardness_overlap.md` (sha256 14b5c378…, recorded before the run). Exploratory. Code
`code/overlap.py`; numbers from `tables/awk_overlap_{train,test}.csv`, `awk_overlap_by_type_{train,test}.csv`,
`awk_capword_check_{train,test}.csv`. Triplets are Llama-3.1-8B / Gemma-2-2B / Gemma-2-9B; brackets are 95%
pool-bootstrap intervals (22 test / 50 train pools, 10,000 draws). The run recomputed the original share and matched the
saved values exactly.

## Question

The probe (H2) predicts the task × rule interaction (which tasks hurt which rules) better than the text baseline (B2).
Awkwardness A = how far a rule is from what the model writes for that task with no rules (20 rule-free responses per
task and model). The **overlap share** is the part of the probe's edge that disappears when A is added to both
predictors, i.e. the part of the edge that awkwardness and the probe share.

## Results (TEST; TRAIN in brackets after)

| Variant | Overlap share (primary of the addendum) | Original share (A added to B2 only) | A's own value beyond H2 (×10⁻³) |
|---|---|---|---|
| All types | 0.16 [0.06, 0.27] / 0.25 [−0.02, 0.45] / 0.16 [−0.03, 0.34]; train 0.01 / 0.27 / 0.15 | 0.41 / 0.71 / 0.36 | 0.62 / 1.00 / 0.66, all above 0 |
| Measurable types only (13 types; no title, quotation) | 0.24 [0.08, 0.43] / 0.35 [0.02, 0.57] / 0.18 [−0.06, 0.41]; train 0.11 / 0.38 / 0.18 | 0.65 / 0.96 / 0.40 | 0.72 / 1.14 / 0.73, all above 0 |
| Cross-model A (from the other two models) | 0.17 [0.04, 0.31] / 0.25 [0.01, 0.46] / 0.31 [0.17, 0.43]; train 0.05 / 0.38 / 0.22 | 0.45 / 0.76 / 0.50 | 0.67 / 1.11 / 0.63, all above 0 |

Reading rules (fixed in the spec):

- **Awkwardness accounts for part of the probe's task edge** (test interval above 0, train positive):
  - cross-model A: met in all three models;
  - measurable types: met for Llama and Gemma-2B, not Gemma-9B;
  - all types: met for Llama only.
  So the claim holds in all three models only for the cross-model measure; it is modest and not robust across
  variants.
- **Most of the edge is not awkwardness** (upper bound below 50%): met in all three models for all types and for
  cross-model A; for measurable types, Gemma-2B's upper bound is 0.57.
- **Scope:** the measurable-type estimate differs from the all-type one by at most 10 points, so claims need not be
  restricted, but see the per-type note on quotation.
- **The original share overstates the overlap.** The original 0.36–0.71 is mostly awkwardness's own predictive value,
  which the probe also lacks: adding A to H2 still improves it in every model and variant on test.

## Per type (TEST, point estimates, all types)

- Where the probe's edge is large, the overlap varies:
  - number sentences: 0.87 / 0.54 / 0.55;
  - number placeholders: 0.26 / 0.22 / 0.16;
  - bullet lists: 0.13 / 0.18 / 0.11.
- **Quotation** is a large part of the edge (gap 3.5 / 5.1 / 4.5 ×10⁻³) with an overlap of 0. A has no signal there:
  rule-free responses almost never wrap the text in quotes, and the type has no continuous measure.
- **Title** is similar: overlap 0.00 / 0.10 / 0.09.
- Per-type shares are unstable where the gap is near 0 or negative (capital-word frequency, keyword frequency,
  existence, paragraphs); read those as undefined.

## Capital-word-frequency sign check (descriptive)

For this type the probe has no edge: the gap is −2.1 / −3.2 / 0.05 ×10⁻³ on test, so the text baseline does better
for Llama and Gemma-2B. Both predictors' residuals move against awkwardness:

- correlation of A with the H2 residual: −0.25 / −0.34 / −0.49 on test;
- correlation of A with the observed residual: +0.09 / +0.44 / +0.12 on test, +0.38 / +0.53 / +0.39 on train.

Splitting by relation does not remove it: on test the H2 residual moves against A within "at least" rules in all three
models (−0.36 / −0.33 / −0.52) and within "less than" rules for both Gemmas (−0.49 / −0.23; Llama +0.07). So mixing the
two relations is not the cause. It is a failure of both predictors on this type, not an error in the awkwardness
measure; awkwardness carries information here that neither predictor has. Train and test differ in their mix of
relations (train mostly "less than", test mostly "at least"), and on train the within-relation signs are less
consistent.

## What can be said in the paper

Awkwardness, meaning how far a rule is from what the model writes for that task anyway, accounts for a modest part of
the probe's advantage on the task × rule interaction:

- about 16–25% for the main measure;
- 17–31% for the cross-model measure, the only version whose interval excludes 0 in all three models.

Most of the advantage is not explained by it; quotation, a large share of the advantage, is not covered by the
measure; and awkwardness also predicts the interaction beyond the probe. The original "share closed" (36–71%) should
not be quoted as the share explained. All of this is exploratory and can be confirmed on the difficulty dataset only if
a dated amendment adds it to the confirmation specification before that test set is opened. Test c (decoding A from
the hidden state) was not run.
