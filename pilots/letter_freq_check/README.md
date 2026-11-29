# Is the probe's letter_frequency gain just better rule reading? (2026-11-25)

**Question.** Most of the attention probe's (A2 = RCAP) gain over the text baseline B2, and part of Qwen's overall gain, comes from `keywords:letter_frequency` rules. B2 reads each rule through a sentence embedding, which handles exact letters and digits poorly. Does the probe still win once the baseline is told the rule explicitly: the letter, the target N, the direction ("at least" / "less than") and how often the model normally writes that letter?

**Answer: no. The gain is rule reading.** The saved heads (B2, H2 and RCAP alike) are badly miscalibrated on letter_frequency for groups they were not trained on. The explicit rule features alone fix most of that: NLL falls from about 0.8 to 0.17–0.33. Once the baseline and the probe both get the same features, almost nothing of the probe's advantage is left. On TEST it keeps 8% of the raw gain for Llama and 3% for Qwen, so both models fall under "explained by rule reading" by the rule written down before TEST was run ([prespec](prespec_test_letter_freq.md), frozen 21:14 UTC). Within a single rule, the probes also don't rank responses better than B2.

## Setup

- **Rows.** Every prompt–rule row of type letter_frequency. TRAIN: S3 TRAIN, 29 groups / 29 rules, 14,877 rows × 20 responses (17 "at least", 12 "less than"). TEST: S3 TEST original + expansion prompts, 12 groups / 12 rules, 10,476 rows (4 "at least", 8 "less than"). Each group has exactly one letter_frequency rule, so the explicit features vary only between groups.
- **Scores.** TRAIN: the saved V2 out-of-fold predictions (`results/v2_s3/predictions/*/obj1`, column `selected`). TEST: the frozen TRAIN refits applied to TEST (`data/eval_s3/predictions`). No project head was refitted.
- **Explicit features** (`code/build.py`): relation, log N, log natural count, r = log(natural / N), r × relation. The natural count (`nat_corpus`) is the same model's mean count of that letter per S3-TRAIN response, over responses whose prompt has no rule on that letter (`tables/nat_corpus_*.json`). It is computed lowercase, as the official checker does.
- **"Oracle" features** (AUGT / EXPLT, secondary): the task-level natural count, plus the share of same-task responses without the rule that already satisfy it. These come from the same split's generations, so they are an upper bound and not a pre-generation baseline.
- **Arms** (`code/analyze.py`). EXPL = explicit features only. AUG_X = logit(X) + explicit features. AUGT_X = AUG_X + oracle features. Each is an L2 logistic stacker (C = 1, standardised inputs, binomial weights), with nothing tuned. TRAIN: out-of-fold over `results/cv_s3/folds.json`. TEST: fitted once on all TRAIN rows, then applied unchanged.
- **Metrics.** NLL, AUROC, Brier and ECE over response × rule outcomes, plus within-rule AUROC (the mean of per-rule AUROCs) and calibration slope/intercept. 95% CIs come from a paired group bootstrap: 1,000 draws over the 29 groups on TRAIN, 10,000 over the 12 groups on TEST. Each model is analysed on its own.

## Main results (NLL; a positive gap means the second arm is better; 95% CI)

| model | split | raw B2 → RCAP | augmented AUG_B2 → AUG_RCAP | share of raw gap left | EXPL alone vs B2 | verdict |
|---|---|---|---|---:|---|---|
| Llama | TRAIN | +0.088 [−0.034, +0.223] | +0.032 [−0.004, +0.083] | 36% | +0.70 (0.870 → 0.168) | explained |
| Llama | **TEST** | **+0.339 [+0.061, +0.642]** | **+0.029 [−0.007, +0.094]** | **8%** | +0.47 [+0.10, +0.92] | **explained** |
| Qwen | TRAIN | +0.160 [+0.003, +0.349] | +0.018 [+0.001, +0.043] | 11% | +0.73 (0.889 → 0.163) | explained |
| Qwen | **TEST** | **+0.203 [+0.066, +0.357]** | **+0.006 [+0.002, +0.011]** | **3%** | +0.43 [+0.18, +0.71] | **explained** |

For Qwen on TEST, the small augmented gap has a CI above zero, but it is far below the half-of-raw-gap threshold, so it counts as "explained". H2 behaves the same way: AUG_B2 → AUG_H2 is +0.010 [−0.004, +0.035] for Llama and −0.010 [−0.025, +0.001] for Qwen on TEST.

**Does the probe add anything beyond the rule features?** Compared with explicit features alone, adding the probe score changes TEST NLL by −0.003 (Llama, RCAP) and +0.006 [−0.000, +0.013] (Qwen, RCAP). Adding B2 changes it by −0.031 (Llama) and −0.000 (Qwen). With the oracle task features, the probe adds +0.007 [+0.001, +0.015] NLL for Qwen (CI just above zero) and nothing for Llama. Every one of these is about 1–3% of the effect of the explicit features.

**AUROC, Brier, calibration (TEST, all letter_frequency rows).**

| model | arm | NLL | AUROC | Brier | ECE | cal. slope | within-rule AUROC |
|---|---|---:|---:|---:|---:|---:|---:|
| Llama | B2 | 0.800 | 0.695 | 0.254 | 0.202 | 0.35 | 0.578 |
| Llama | RCAP | 0.461 | 0.867 | 0.156 | 0.101 | 0.84 | 0.603 |
| Llama | EXPL | 0.329 | 0.940 | 0.091 | 0.084 | 0.69 | — |
| Llama | AUG_B2 | 0.361 | 0.942 | 0.093 | 0.084 | 0.63 | 0.578 |
| Llama | AUG_RCAP | 0.332 | 0.942 | 0.091 | 0.085 | 0.69 | 0.603 |
| Qwen | B2 | 0.601 | 0.733 | 0.215 | 0.158 | 0.60 | 0.484 |
| Qwen | RCAP | 0.398 | 0.898 | 0.131 | 0.075 | 1.00 | 0.636 |
| Qwen | EXPL | 0.171 | 0.977 | 0.054 | 0.027 | 1.23 | — |
| Qwen | AUG_B2 | 0.171 | 0.980 | 0.055 | 0.033 | 1.23 | 0.484 |
| Qwen | AUG_RCAP | 0.165 | 0.979 | 0.053 | 0.012 | 1.11 | 0.636 |

The augmented AUROC gaps are ±0.001 with CIs spanning zero in both models. Brier gaps are below 0.002. The one place the probe looks better is ECE for Qwen (0.033 → 0.012, CI +0.001 to +0.039).

**Within-rule ranking.** On TRAIN, RCAP's within-rule AUROC is *below* B2's for Llama (0.48 vs 0.60) and level for Qwen (0.56 vs 0.56). On TEST, RCAP is higher (Llama 0.60 vs 0.58; Qwen 0.64 vs 0.48), but this rests on 12 rules and is not stable between splits. So the raw gain is almost entirely *between* rules: knowing that "fewer than 5 e's" is hopeless and "at least 4 l's" is trivial.

## Feasible ("at least") vs near-impossible ("less than")

- **"At least"** rules are almost always satisfied. TRAIN violation rates are 4.3% (Llama) and 4.0% (Qwen). On TEST there is **one** violation out of 69,840 outcomes in each model, so TEST AUROC for this subset is meaningless. NLL differences are below 0.002 once the baseline gets the features. On TRAIN, the saved B2 ranks these rules *backwards* (AUROC 0.18 Llama, 0.19 Qwen). RCAP is less wrong (0.40 / 0.30). The explicit features take it to 0.93 / 0.91.
- **"Less than"** carries the whole effect. TRAIN violation rates are 78% (Llama) and 71% (Qwen); TEST is 50% / 50%, because TEST includes rare letters (x, z) where "less than N" is feasible. Raw TEST gaps are B2 → RCAP +0.51 (Llama) and +0.29 (Qwen) NLL. Augmented gaps are +0.043 [−0.011, +0.140] (Llama) and +0.009 [+0.002, +0.015] (Qwen). The explicit features alone cut B2's NLL by 0.69 and 0.61.

## Caveats

- There are only 29 TRAIN rules and 12 TEST rules. The explicit-feature stacker learns from between-rule variation, so these CIs are driven by the small number of rules.
- The TEST stacker is fitted on TRAIN out-of-fold scores but applied to final-refit TEST scores. RCAP's calibration differs between the two (slope 0.33 OOF vs 0.84 TEST for Llama), which may cost the AUG arms a little on TEST. It affects B2 and the probes alike.
- The stacker uses a fixed C = 1 with no tuning. A tuned version could do slightly better for every arm, but cannot recover a gap that is 1–3% of the feature effect.
- Implication for the paper: letter_frequency should be reported separately or excluded from probe-vs-baseline gains, or the baseline should get explicit rule parameters. Per the earlier per-type tables (see project memory), excluding it makes A2's NLL gain over H2 slightly negative.

## Files

- `prespec_test_letter_freq.md`: the TEST decision rule, written before TEST was run (sha256 in `prespec_sha256.txt`).
- `code/count_letters.py`: per-response letter counts. `code/build.py`: letter_frequency tables and features. `code/analyze.py`: stackers, metrics and bootstrap. `code/metrics.py`: metric helpers, copied from `../slice_search`.
- `tables/lf_train.csv`, `tables/lf_test.csv`: every metric and gap, by model × subset (all / at least / less than). `tables/nat_corpus_*.json`: natural letter counts.
- `data/scored_<model>_<split>.parquet`: per-row scores for every arm, with labels and features.
