# Pre-specified TEST check: is the probe's letter_frequency gain just better rule reading?

Written 2026-11-25 21:14 UTC, after the TRAIN grouped-CV run and **before any TEST label or TEST prediction for letter_frequency was read** in this pilot. Authorised by Nicky in the project chat ("Yes, do 1 to 3 side by side. Go."), including the TEST run. The only TEST information looked at so far is the manifest (12 TEST groups have a letter_frequency rule: 4 "at least", 8 "less than"; letters include f, n, w, x, z, which no TRAIN rule uses).

## What is compared (within each model separately; no Llama-vs-Qwen comparison)

- **Data.** S3 TEST, every prompt–rule row of type `keywords:letter_frequency` (original and expansion prompts), labels from the frozen verifier (main + expansion_s3_20261123), scores from the frozen S3 TRAIN refits applied to TEST (`data/eval_s3/predictions/{model}_obj1.parquet`). No project head is refitted.
- **Explicit rule features** (from the prompt only): relation (less than / at least), log N, log natural count of the letter, r = log(natural / N), and r × relation. The natural count is `nat_corpus`: the same model's mean count of that letter per S3-TRAIN response (responses whose prompt has no letter_frequency rule on that letter). It uses TRAIN responses only.
- **Stackers.** L2 logistic regression (C = 1, standardised inputs, binomial weights), fitted once on all S3-TRAIN letter_frequency rows using the TRAIN out-of-fold scores, then applied unchanged to TEST. Nothing is tuned on TEST.
  - `AUG_B2` = logit(B2) + explicit features (the augmented text baseline).
  - `AUG_RCAP` = logit(RCAP, i.e. A2) + the same explicit features. `AUG_H2` likewise.
  - `EXPL` = explicit features only.
  - Secondary "oracle" versions `AUGT_*` / `EXPLT` add the task-level natural count from the same split's generations (mean count and share of no-rule responses to the same task that already satisfy the rule). These use generated responses, so they are not pre-generation features; they are reported as an upper bound on how much rule-plus-task knowledge explains.

## Primary

Per model: NLL(AUG_B2) − NLL(AUG_RCAP) over response × rule outcomes, all letter_frequency rows.
Also on record for the same rows: the raw gap NLL(B2) − NLL(RCAP).

## Decision rule (per model)

- **Genuine probe gain** if the primary gap's 95% CI is above zero **and** the point estimate is at least half of the raw B2 → RCAP gap.
- **Explained by rule reading** if the primary point estimate is below half of the raw gap (or the raw gap itself is not positive).
- **Partly explained** otherwise.

The TRAIN run gives, for reference: Llama raw +0.088, augmented +0.032 [−0.004, +0.083] (36% of raw); Qwen raw +0.160, augmented +0.018 [+0.001, +0.043] (11% of raw). Both would be "explained" on TRAIN.

## Secondary (reported, no decision attached)

- Same comparison for H2 (AUG_B2 → AUG_H2) and against explicit features alone (EXPL → AUG_RCAP, EXPL → AUG_H2: does the probe add anything beyond the rule features?).
- AUROC, Brier, ECE (10 quantile bins), calibration slope/intercept and within-rule AUROC (mean of per-rule AUROCs) for every arm.
- Each metric separately for "at least" (mostly feasible) and "less than" (mostly near-impossible) rules. On TEST the "less than" set includes rare letters (x, z) where "less than N" can be feasible, so the per-relation split is descriptive.
- Oracle arms AUGT_B2 → AUGT_RCAP / AUGT_H2.

## Uncertainty

Paired cluster bootstrap over TEST groups that contain a letter_frequency rule (12 groups; B = 10,000, seed 20261125), percentile 95% intervals, two-sided bootstrap p. With 12 rules (4 and 8 per relation), the per-relation intervals will be wide.
