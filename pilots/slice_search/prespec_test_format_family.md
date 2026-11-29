# Pre-specified TEST check: format rules as a group (written 2026-11-25 20:49 UTC, before any family-level TEST number was computed)

Authorised by Nicky in the project thread on 2026-11-25: first establish whether format rules as a group show a real probe-over-baseline signal on TEST.

- **Group.** Defined by ManyIFEval's own rule categories, not by our results. The group is `formatting` + `beginning_ending`: title, number_bullet_lists, number_placeholders and quotation. Every other type is in **other**. Paragraph count is in ManyIFEval's `length_counts` category, so it stays in **other**. A sensitivity version moves it into the format group.
- **Data.** S3 TEST, every prompt–rule row (original and expansion prompts), scored with the frozen S3 TRAIN refits (`data/eval_s3/predictions/{model}_obj1.parquet`). Nothing is refitted.
- **Primary, run once per model, within that model.** The AUROC of H2 minus the AUROC of B2, pooled over all format-group rows.
- **Secondary.** NLL, Brier and ECE gaps for H2 against B2. All four measures for A2 against B2. The same quantities for the other group. The difference in the H2 − B2 AUROC gap between the format group and the other group.
- **Uncertainty.** Paired cluster bootstrap over TEST pools (B = 10,000, seed 20261125), percentile 95% intervals, two-sided bootstrap p-values. For the primary contrast, also a paired permutation that swaps the two predictors' scores within whole pools (10,000 draws).
- **Confirmed for a model if** the primary 95% interval is above zero. **Confirmed as a general result if** that holds for both models. Anything else is reported as not confirmed.
- **Caveat recorded in advance.** Interest in this group came partly from the quotes and bullets slices found on TRAIN. The quotes TEST result (already run) sits inside this group.
