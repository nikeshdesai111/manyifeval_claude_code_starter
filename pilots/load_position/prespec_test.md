# Pre-specified TEST check: does the probe's lead over the text baseline grow with load? (written 2026-11-25 21:09 UTC, after the TRAIN analysis and before any TEST data in this pilot was loaded)

Authorised by Nicky in the project chat on 2026-11-25 ("Yes, do 1 to 3 side by side. Go.").

- **Data.** S3 TEST, all 22 pools, every prompt–rule row (original and expansion prompts: 30,096 prompts, 115,236 rows; this is the set scored in `results/eval_s3`), scored with the frozen S3 TRAIN refits already applied to TEST (`data/eval_s3/predictions/{model}_obj1.parquet`). Nothing is refitted, tuned or re-selected. Same code as TRAIN (`code/run.py test 2000`).
- **Gap.** H2 minus B2 (positive = probe better), pooled over response × rule outcomes inside each slice.
- **Primary, per model, within that model.** (P1) The OLS slope of the H2 − B2 **AUROC** gap across k = 1..5, all rules. (P2) The position slope of the same gap, estimated over the (k, position) cells with k ≥ 2 and a separate intercept per k (so position is not confused with k).
- **Secondary.** NLL, Brier and ECE versions of P1 and P2; A2 (RCAP) instead of H2; the format-rule subset (title, number_bullet_lists, number_placeholders, quotation); all rules except letter_frequency; the slope over positions at k = 5 only; k = 5 minus k = 1.
- **Uncertainty.** Cluster bootstrap over the 22 TEST pools (B = 2,000, seed 20261125), percentile 95% intervals, two-sided bootstrap p-values.
- **Decision rule.** For each model and each of P1 and P2: **"grows" (hypothesis confirmed)** if the 95% interval is above zero; **"shrinks"** if it is below zero; otherwise **"no detectable trend"**. The load hypothesis is supported as a general result only if a primary is "grows" in both models.
- **Expectation recorded from TRAIN (grouped CV).** P1 AUROC slope: Llama −0.0024 [−0.0059, +0.0013], Qwen +0.0056 [−0.0025, +0.0128]. P2: Llama −0.0029 [−0.0047, −0.0010], Qwen −0.0030 [−0.0062, +0.0002]. Format rules, Llama P1 −0.0124 [−0.0199, −0.0055]. So TRAIN predicts "no detectable trend" or "shrinks", not "grows".
