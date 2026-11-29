# Rule × task interaction: pre-specified plan (TRAIN, Steps 1 and 2)

Written 2026-11-25 21:01 UTC, before any prediction file was opened in this pilot. Authorised by Nicky in the project chat ("Yes, do 1 to 3 side by side. Go.").
Disclosure: earlier exploratory pilots (pilots/slice_search/) already reported that Llama's bullet-count violations range from 0% to 98% across tasks and that the probe beats B2 on that type. The criterion below is mechanical and is applied to every rule type, so that earlier knowledge cannot steer which types enter.

## Data
S3 TRAIN only: 50 groups, 150 tasks, 36,900 prompts, 20 responses per prompt, each model separately. Labels: `data/verification/<model>/main/labels_prompt_rule.parquet` (v of n). Predictions: the saved grouped-CV out-of-fold predictions `results/v2_s3/predictions/<model>/obj1/<P>.parquet`, column `selected` (folds `results/cv_s3/folds.json`; each fold model never saw the held-out group's tasks). Nothing is refitted except the one-parameter scale below. TEST groups are asserted absent.

## Step 1. Which rule types (labels only, no predictions)
Within a group the exact rule is fixed and the three tasks see the identical 246 rule configurations, so differences between the group's three tasks on the same rule are driven by the task (task main effect plus task × rule interaction), not by rule parameters or configuration.
For model m and rule type T: for each TRAIN group whose pool contains T, compute each task's violation rate on that rule (all its prompts pooled), then the SD of the three task rates (ddof = 1). S(m,T) = root-mean-square of these SDs over groups.
**Select T for model m if S(m,T) ≥ 0.10 (10 points), T has ≥ 1,000 TRAIN violations for m, and T appears in ≥ 10 TRAIN groups.** If fewer than 2 types qualify, take the 2 with the largest S among those meeting the count conditions. Selection is per model and is never revisited after seeing predictions.

## Step 2. Planned test (one per model)
Stratum = (config_id, rule_id): the same rule in the same ordered configuration, for the group's three tasks. Only the task differs. Strata with 0 or all violations carry no task information and drop out.
Conditional model: given the stratum's total violations V, the split of violations over the three tasks follows a (Fisher noncentral) multivariate hypergeometric with log-odds β·logit(p_t), where p_t is the predictor's probability for task t. Anything constant within the stratum (rule, k, position, configuration) cancels, so this scores only the task-driven part.

- **Primary (per model):** ΔNLL = conditional NLL(B2) − conditional NLL(H2), mean per informative stratum, with β cross-fitted (for each CV fold, β is fitted on the other four folds' strata). Positive favours the probe. **"Holds" on TRAIN if the 95% group-bootstrap interval of ΔNLL is above 0.**
- Secondary: (a) within-stratum cross-task AUROC (violations of one task vs passes of another task in the same stratum); (b) task-component Brier: squared error of each task's rate vs its conditional expectation under the cross-fitted model; (c) calibration: β fitted on all TRAIN strata (1 = task contrasts right-sized) and task-component ECE (10 quantile bins); (d) ΔNLL with raw β = 1; (e) does H2 add to B2: two-predictor conditional model vs B2 alone, cross-fitted; (f) interaction only: both models also get the task's general difficulty (logit violation rate on the group's other rules, same task) as a covariate; (g) the same set for A2 (RCAP); (h) per-type breakdown (descriptive). REF_structure is a sanity check: it cannot vary within a stratum, so its AUROC should be 0.5.
- Uncertainty: paired cluster bootstrap over the 50 TRAIN groups (2,000 draws, seed 20261125), percentile 95% intervals, two-sided bootstrap p; paired permutation p swapping B2 and H2 within whole groups (2,000 draws). β is held at its cross-fitted values inside the bootstrap.
- Within-model only. No Llama-vs-Qwen comparison.

## Step 3 (TEST)
Only for a model where Step 2 holds. A separate prespec (prespec_test.md) with the pass criterion will be written and timestamped before any TEST number is computed. The same types and β (fitted on TRAIN) are used; nothing is re-selected on TEST.
