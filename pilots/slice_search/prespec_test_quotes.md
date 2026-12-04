# Pre-specified TEST check: the quotes slice (written 2026-11-25 20:07 UTC, before any new TEST number was computed)

Authorised by Nicky in the project thread on 2026-11-25 ("Sure, go ahead and do this").

Already on record before this check: the published per-type TEST NLL table (`results/eval_s3/tables/eval1_per_type.csv`) shows, for Qwen `startend:quotation`, #3 B2 → A2 NLL reduction +0.014 [+0.005, +0.026]. That table has the H2 row as well, which I have not opened for this rule. This check adds AUROC, Brier and calibration for H2 and A2.

- **Data.** S3 TEST, every prompt–rule row of type `startend:quotation` (original and expansion prompts), with the frozen S3 TRAIN refits already applied to TEST (`data/eval_s3/predictions/{model}_obj1.parquet`). Nothing is refitted or tuned.
- **Primary.** Qwen, AUROC(H2) − AUROC(B2) over response × rule outcomes.
- **Secondary.** Qwen: NLL, Brier and ECE gaps for H2, and all four for A2, each against B2. The same set for Llama on the same rule type, a within-model check of whether the signal is consistent. On TRAIN, Llama shows no gap on this type (AUROC −0.002).
- **Uncertainty.** Paired cluster bootstrap over the TEST pools that contain this rule type (B = 10,000, seed 20261125), with percentile 95% intervals and a two-sided bootstrap p-value. Also a paired permutation p-value that swaps the two predictors' scores within whole pools (10,000 draws).
- **Confirmed if** the 95% interval of the primary AUROC gap is above zero. Anything else is reported as not confirmed. No other slice is examined and nothing is re-selected on TEST.
