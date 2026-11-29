# Pre-specification: does the probe's lead over B2 peak at medium rule x task difficulty? (2026-11-26)

Written before any probe-vs-baseline gap was computed for this pilot. Only the distribution of the difficulty
scores (band counts) had been looked at, to check the bands are not empty.

## Hypothesis (Nicky)
Probes beat the text baseline mainly where failure is genuinely uncertain: prompt x rule pairs of medium difficulty.

## Data
S3 TRAIN only, 50 groups, 153,900 prompt-rule rows per model. Saved grouped-CV out-of-fold predictions
(`results/v2_s3/predictions/<model>/obj1/{B2,H2,RCAP,REF_structure}.parquet`, column `selected`). Labels v of n=20.
TEST rows dropped on read. Within-model only: nothing compares Llama with Qwen.

## Difficulty scores (none uses the evaluated pair's own labels)
- **D1 (primary)**: violation rate of the *same rule on the same task* over the other ~170 configurations of that
  group (leave this prompt out). This is the direct "rule x task difficulty" the hypothesis is about. It is neutral:
  defined by neither predictor.
- D2: violation rate of rule type x task family (6 families) estimated on the other 4 CV folds only.
- D3: B2's own OOF prediction. Caveat: banding on the comparator restricts B2's range more than the probe's, which
  mechanically favours the probe inside a band. Reported for completeness only.
- D4: (B2 + H2) / 2, a symmetric predictor-defined score. Also caveated (selection on predictions).

## Bands
Curve: <2%, 2-10%, 10-30%, 30-70%, 70-90%, >=90%. Primary split: **medium = 10% <= D < 90%**, outside = rest
(easy < 10%, hard >= 90%, also reported separately).

## Metrics (probe minus B2, positive = probe better)
- **Primary: within-type AUROC gap** (per-type AUROC inside the band, weighted by violation x pass pairs), so a
  band cannot win by mixing rule types of different base rates.
- Secondary: pooled AUROC gap, relative NLL gain (B2 NLL - probe NLL) / B2 NLL, relative Brier gain. Raw NLL/Brier
  gaps are reported but not interpreted, since they scale with the band's base rate (Bernoulli variance peaks at 0.5).
- Probes: H2 (primary), RCAP / A2 (secondary).

## Test statistic and decision rule (per model)
Contrast = gap(medium) - gap(outside), 95% percentile CI from a cluster bootstrap over the 50 groups (B = 1,000,
seed 20261126), recomputing D-bands only once (bands are fixed; rows are re-weighted).
- **Supported on TRAIN** for a model if the primary contrast (D1, H2, within-type AUROC) has CI > 0 *and* the
  relative-NLL contrast is > 0.
- **Reversed** if CI < 0. Otherwise **no detectable difference**.
- A consistent finding needs the same verdict in both models.

## TEST
Only if TRAIN is "supported" in at least one model, and only after Nicky says go: the same statistic on the frozen
eval_s3 TEST predictions, D1 computed from TEST labels of other configurations (still never the pair's own),
with this file unchanged.
