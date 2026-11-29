# Pre-specified TEST check: is Llama's rule x task edge larger in the medium band than the easy band? (2026-11-26)

Written after the post hoc TRAIN results (`tables/train_rti_by_band.csv`, README "Follow-up A") and before any TEST
file for this pilot was staged or read. Authorised by Nicky ("yes", 05:26 UTC, relayed with the message attached).

## Claim under test (Llama, primary)
Within a stratum (same rule, same configuration, the group's 3 tasks), H2's advantage over B2 at telling which task
fails is larger in medium-difficulty strata than in easy strata.

## Data
S3 TEST, all 22 groups, original + expansion prompts (`data/evaluation_expansion_s3/`), labels from
`verification/<model>/main` (originals, sha-checked) and `expansion_s3_20261123`. Predictions: frozen S3 TRAIN refits
applied to TEST (`data/eval_s3/predictions/<model>_obj1.parquet`). All 15 rule types. Nothing is refitted on TEST.

## Bands (same definition as TRAIN)
Stratum difficulty = violation rate of the same rule over the group's other configurations on TEST (never the
stratum's own labels). Easy < 10%, medium 10-90%, hard >= 90% (hard is reported only; too few informative strata).

## Primary statistic
C = [AUROC(H2) - AUROC(B2)]_medium - [AUROC(H2) - AUROC(B2)]_easy, where AUROC is the within-stratum cross-task
AUROC (pairs of a failing response on one task vs a passing response on another task of the same stratum).
95% percentile interval from a paired cluster bootstrap over the 22 TEST groups (the same group draws for both bands;
10,000 draws, seed 20261126).
**Confirmed if the interval is above 0.** Reversed if below 0. Otherwise not confirmed.

AUROC is primary because the conditional NLL per stratum scales with how many violations a band has, so NLL gaps
are not comparable across bands.

## Secondary (reported whatever the primary shows)
- Per band: ΔNLL (beta per predictor frozen from all TRAIN strata of that band), cross-task AUROC, Brier, ECE,
  B2 -> H2 and B2 -> A2 (RCAP).
- The medium-band H2 - B2 AUROC gap on its own (CI > 0?).
- The same contrast C for A2, and the ΔNLL contrast medium - easy (descriptive).
- Qwen: everything above, as a secondary check (Qwen did not show the pattern on TRAIN).
