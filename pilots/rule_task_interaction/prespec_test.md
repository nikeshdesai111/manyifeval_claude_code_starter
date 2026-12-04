# Rule × task interaction: pre-specified TEST check (Step 3)

Written 2026-11-25 21:11 UTC, after the TRAIN results in `tables/step2_train_*.csv` and before any TEST number was computed in this pilot. Authorised by Nicky ("Yes, do 1 to 3 side by side. Go."), as relayed with Nicky's message attached.

## Which model
Per `prespec_train.md`, Step 3 runs only where Step 2 held. **Llama held** (primary ΔNLL +0.82 per stratum [+0.25, +1.34], permutation p = 0.0025). **Qwen did not** (+0.31 [−0.08, +0.74]), so Qwen is not tested on TEST.

## Data
S3 TEST, Llama: every prompt–rule row of the 10 rule types selected for Llama in Step 1 (`tables/step1_type_selection.csv`), original and expansion prompts (`data/evaluation_expansion_s3/`), labels from `data/verification/llama/main` (originals, sha-checked) and `.../expansion_s3_20261123` (expansion). Predictions are the frozen S3 TRAIN refits applied to TEST (`data/eval_s3/predictions/llama_obj1.parquet`). Nothing is refitted, re-selected or tuned on TEST.
Stratum = (config_id, rule_id): same rule, same ordered configuration, the group's three tasks.

## Primary
ΔNLL = conditional NLL(B2) − conditional NLL(H2), mean per informative stratum, with each predictor's scale β fixed at its value fitted on all TRAIN strata (B2 0.0645, H2 0.6231; `tables/step2_train_levels.csv`).
**Confirmed if the 95% paired cluster-bootstrap interval (TEST groups, 10,000 draws, seed 20261125) is above 0.** Anything else is reported as not confirmed.

## Secondary (reported whatever the primary shows)
Within-stratum cross-task AUROC for B2, H2, A2 and REF_structure; task-component Brier and ECE gaps; ΔNLL with raw β = 1; the same set for A2 (RCAP, β = 0.4643); H2 added to B2 and the interaction-only version (task difficulty from the same task's other rules as a covariate), both with coefficients fitted on all TRAIN; calibration slope β refitted on TEST (for description only); per-type breakdown (descriptive). Paired permutation p swapping B2 and H2 within whole TEST groups (10,000 draws).
