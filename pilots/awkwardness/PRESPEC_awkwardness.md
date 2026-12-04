# Pre-specification: is the probe's task advantage explained by rule–task awkwardness? (exploratory)

Written 2026-12-01 (ET), before any rule-free response was generated and before any part of this analysis was run on
TRAIN or TEST. Requested by Nicky (2026-12-01 13:35–13:50 ET). It was written after the K10 TEST task results
(`PRESPEC_task_decomposition.md`, parts B and C) were seen, so it is exploratory. The sha256 of this file is recorded
in `PRESPEC_awkwardness.sha256` before any run, and the addition is logged in `results/k10_paper/prespec/CHANGES.md`.

## Question and hypothesis

On K10, the hidden-state probe (H2) beats the text baseline (B2) most on task: it predicts which tasks hurt which
rules (the double-centred task x rule interaction residuals) better than B2 in all three models, on TRAIN and TEST.

Hypothesis: the probe wins because the model's state encodes how **awkward** a rule is for the task, i.e. how far
following the rule is from what the model would write for that task anyway. Difficulty is a main effect (a task that
is hard for every rule, a rule that is hard for every task); awkwardness is the task x rule interaction.

## Definition of awkwardness (behavioural, model-specific)

- **Rule-free responses.** For each of the 216 K10 tasks and each generator (llama, gemma2b, gemma9b), N = 20
  responses to the task text alone (no rule header, no rules), rendered with the same chat template, the same pinned
  weights and the same decoding as K10 (temperature 0.6, top-p 0.9, max 2,048 new tokens; vLLM, BF16). Gemma's
  `<end_of_turn>` (107) is a stop token for both Gemmas, and, as in K10 verification, every response is scored on the
  text before the first literal `<end_of_turn>`.
- **Binary natural compliance.** For every task and every one of the 10 exact rules of its pool, the official
  ManyIFEval verifier (`mife.verifier.verify`, with the task text) is run on each rule-free response.
  c = (passes + 0.5) / (N + 1); binary awkwardness a_bin = logit(1 − c).
- **Continuous distance to compliance** (`code/measures.py`), averaged over the N responses. A larger value means the
  natural response is further from compliance; it is continuous across the pass/fail boundary.
  - Count rules with "at least N" (words, sentences, keyword frequency, letter frequency, capital-word frequency,
    placeholders): log(N + 0.5) − log(q + 0.5), q = the count as the verifier counts it.
  - Count rules with "less than N": log(q + 0.5) − log(N).
  - Exact-count rules: bullets |log((q + 0.5)/(N + 0.5))| with q = verifier bullet count; paragraphs, the same with q =
    the number of blank-line-separated blocks (the verifier's `***` divider almost never occurs naturally).
  - Keyword existence: the fraction of required keywords missing. Forbidden words: the fraction present.
  - All capitals: the share of cased letters that are lowercase. All lowercase: the share that are uppercase.
  - No comma: log(1 + number of commas).
  - Title and quotation have no continuous measure (they are absent or present); they use a_bin.
- **Primary awkwardness A** = per type, the continuous distance where defined, else a_bin; z-scored within rule type
  using TRAIN cells only (mean and SD over all TRAIN (task, exact rule) cells of that type), and the same TRAIN
  constants are applied to TEST.
- **Secondary versions:** binary only (a_bin for all types, z-scored the same way); continuous only (types with a
  measure); cross-model A (the mean of the other two generators' A, a version not built from the scored model's own
  samples).

Awkwardness depends only on (generator, task, exact rule); it uses no K10 rule-bearing response and no label.

## Data and residuals

As in `PRESPEC_task_decomposition.md` part C: cells are (pool, configuration, task, rule) from `task_pairs`, with the
observed rate p and each predictor's predicted rate q, restricted to configurations with all 3 tasks. Within each
(pool, configuration) the observed rates, every prediction and A are double-centred
(value − task mean − rule mean + grand mean): r_obs, r_B2, r_H2, r_A. Because A is the same for a (task, rule) pair in
every configuration, double-centring removes any rule-level constant (difficulty of the rule, its threshold) and any
task-level constant.

## Tests

All metrics are computed with the K10 machinery (`group_table` with strata k and levels configuration and
task|rule cell, equal weight per k, pool bootstrap B = 10,000, seed 20261203, 95% percentile intervals).

**0. Reliability (no outcomes).** Split each task's N responses into two halves of 10 (by sample index, even/odd),
compute A on each half, double-centre both within (pool, configuration) on the TRAIN cells, and report their
correlation per type and pooled, with the Spearman–Brown full-length reliability. Attenuation of tests a and b is
read against this.

**a. Does awkwardness track the interaction?** Correlation of r_A with r_obs (pooled; and per type, descriptive).

**b. Does awkwardness explain the probe's edge? (primary)** Stacked linear predictors of r_obs, fitted per rule type
by least squares with no intercept (residuals are centred):

| predictor | model of r_obs |
|---|---|
| B2c | β · r_B2 |
| H2c | β · r_H2 |
| B2+A | β1 · r_B2 + β2 · r_A |
| H2+A | β1 · r_H2 + β2 · r_A |
| A only | β · r_A |

- TRAIN: coefficients are fitted out of fold with the 5 K10 CV folds (`results/cv_s3/folds.json`, whole pools held
  out); every TRAIN cell is scored by a fit that excluded its pool.
- TEST: coefficients are fitted on all 50 TRAIN pools and applied unchanged to TEST.
- Recalibrating B2 and H2 the same way (B2c, H2c) keeps the comparison fair: B2+A is compared with B2c, not with raw B2.

Quantities (MSE of the stacked prediction against r_obs; correlation as a secondary scale):

1. probe edge: gap = MSE(B2c) − MSE(H2c);
2. edge left after adding awkwardness to the baseline: gap_A = MSE(B2+A) − MSE(H2c);
3. **share of the edge explained = 1 − gap_A / gap** (primary), with its pool-bootstrap interval; gap and gap_A are
   each averaged over k (equal weight per k) before the ratio is taken, because a per-k ratio is unstable where the
   gap is small. The other quantities follow the K10 convention (computed per k, then averaged over k);
4. does awkwardness add beyond the probe: % error cut of H2+A vs H2c;
5. does the probe add beyond awkwardness: % error cut of H2+A vs B2+A;
6. A only vs B2c (descriptive).

## Decision rules (TRAIN first; a claim is general only if it holds in all three models, on TEST)

- **Awkwardness explains most of the probe's task edge:** share ≥ 50% with the interval's lower bound > 0.
- **Explains part of it:** share interval above 0 but point estimate < 50%.
- **Does not explain it:** share interval includes 0.
- **The probe carries task information beyond awkwardness:** quantity 5 has its interval above 0.
- **The probe already encodes awkwardness:** quantity 4's interval includes 0 or its point estimate is below 1%.
- Reported for the primary A; the binary, continuous and cross-model versions are robustness checks. A conclusion
  that flips between the primary and the cross-model version is reported as model-specific.

## Not in this pre-specification

Whether A is linearly decodable from the hidden state (test c in the running log) needs the feature store and is left
for a separate spec. The difficulty-controlled dataset will be used to test the same prediction under a frozen,
non-exploratory spec written from these TRAIN results.

## Procedure

1. Build rule-free inputs (`code/build.py`, Mac), generate on Betty (`code/awk.sbatch`), fetch, score
   (`code/score.py`, Mac) for all 216 tasks; the score step reads no K10 response or label.
2. Run `code/analysis.py` with `MIFE_K10_SPLIT=train`, then `MIFE_K10_SPLIT=test`, with no code change between them.
   The TEST run refuses to start unless the TRAIN tables exist and this file still matches its recorded sha256.
3. Every reported number comes from the saved tables in `pilots/awkwardness/tables/`.
