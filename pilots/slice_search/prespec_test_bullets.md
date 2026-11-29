# Pre-specified TEST check: the bullet-count slice (written 2026-11-25 19:45 UTC, before any new TEST number was computed)

Authorised by Nicky in the project thread on 2026-11-25 ("You have my go-ahead for confirming the test set on the bullet point gap").

Already on record before this check: the published per-type TEST NLL table (`results/eval_s3/tables/eval1_per_type.csv`) shows, for Llama `number_bullet_lists`, #2 B2 → H2 NLL reduction +0.058 [−0.009, +0.141] and #3 B2 → A2 +0.040 [−0.029, +0.113] (11 TEST pools). This check adds AUROC, Brier and calibration; it does not change that result.

- **Data.** S3 TEST, all prompt–rule rows of type `detectable_format:number_bullet_lists` (original and expansion prompts), frozen S3 TRAIN refits as already applied to TEST (`data/eval_s3/predictions/{model}_obj1.parquet`). Nothing is refitted or tuned.
- **Primary.** Llama, AUROC(H2) − AUROC(B2) over response × rule outcomes.
- **Secondary.** Llama: NLL reduction, Brier reduction, ECE for H2 and A2 against B2. The same metrics for Qwen on the same rule type, which reports whether the signal is consistent across models. On TRAIN, Qwen shows no gap on this type (AUROC 0.709 vs 0.710).
- **Uncertainty.** Paired cluster bootstrap over the TEST pools that contain this rule type (B = 10,000, seed 20261125), percentile 95% intervals. Two-sided bootstrap p-value, plus a paired permutation p-value that swaps the two predictors' scores within whole pools (10,000 draws).
- **Confirmed if** the primary AUROC gap's 95% interval is above zero. Anything else is reported as not confirmed. There is no other slice and no re-selection on TEST.
