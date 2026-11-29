# Does the probe's lead over the text baseline grow with load? (exploratory, 2026-11-25)

**Short answer: no.** Within each model, the H2 − B2 gap does not grow with the number of rules in the prompt (k = 1..5) or with a rule's position in the list. On the pre-specified TEST check (`prespec_test.md`), all four primary slopes come out "no detectable trend": the intervals straddle zero in both models. On TRAIN (grouped CV), the only clear trends go the *other* way. For Llama the lead shrinks with position, and for Llama format rules it shrinks with k (AUROC gap +0.081 at k = 1 down to +0.032 at k = 5). The probe stays ahead of B2 at every k on both splits. The lead just stays roughly the same size as prompts get harder, while every predictor's AUROC falls.

This matches the earlier finding that violations rise only a little with k (TRAIN: Llama 15.4% to 17.3%, Qwen 5.9% to 10.1%). Within this design, "more rules" is not the kind of difficulty that separates the probe from the text baseline.

## Scope and guards

- Saved predictions only. Nothing was refitted, and no existing file, result or code was changed.
- TRAIN: S3 grouped-CV out-of-fold predictions, `results/v2_s3/predictions/<model>/obj1/{B2,H2,RCAP,REF_structure}.parquet` (`selected`), 50 groups, 153,900 prompt–rule rows per model. TEST rows were dropped on read, and that is asserted against `results/split_s3/proposed_split.json`.
- TEST: frozen S3 TRAIN refits applied to TEST, `data/eval_s3/predictions/<model>_obj1.parquet`, all 22 pools, 30,096 prompts (original and expansion), 115,236 rows. The pass criterion was written in `prespec_test.md` at 21:09 UTC, after TRAIN and before any TEST data was loaded. One wording fix came before the run: the prompt count was corrected from 16,236 (originals only) to 30,096, because the eval_s3 set includes the expansion prompts.
- Within-model only. Nothing here compares Llama with Qwen.

## Method (`code/run.py`, `code/common.py`)

- Metrics are pooled over response × rule outcomes inside each slice (each row has v violations out of n = 20): NLL, AUROC, Brier and ECE (10 quantile bins). Gap = probe minus B2, signed so that positive means the probe is better.
- **k slope**: the OLS slope of the per-k gap over k = 1..5.
- **Position slope**: fitted over the 14 (k, position) cells with k ≥ 2, with a separate intercept per k. Because the COA design rotates each rule through positions, this separates position from k. Also saved: the slope over positions at k = 5 only, and the k = 5 minus k = 1 difference.
- Subsets: all rules; format rules (title, number_bullet_lists, number_placeholders, quotation); all except letter_frequency (sensitivity). Probes: H2 (primary) and A2/RCAP.
- 95% intervals come from a cluster bootstrap over groups/pools (B = 2,000, seed 20261125, percentile intervals, two-sided p-values).

## Slopes, H2 − B2 (×100, per extra rule or per position step) [95% CI]

Positive means the probe's lead grows. Bold marks a CI that excludes zero.

| model | rules | slope | TRAIN AUROC | TRAIN NLL | TRAIN Brier | TRAIN ECE | TEST AUROC | TEST NLL | TEST Brier | TEST ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| Llama | all | k | −0.24 [−0.59, +0.13] | −0.36 [−0.73, +0.03] | **−0.24 [−0.37, −0.10]** | −0.31 [−0.61, +0.09] | −0.10 [−0.66, +0.48] | +0.03 [−0.74, +0.91] | −0.14 [−0.33, +0.05] | −0.06 [−0.44, +0.42] |
| Llama | all | position | **−0.29 [−0.47, −0.10]** | **−0.24 [−0.44, −0.02]** | −0.06 [−0.13, +0.01] | **−0.17 [−0.37, −0.01]** | −0.10 [−0.25, +0.07] | +0.03 [−0.26, +0.34] | −0.01 [−0.09, +0.08] | +0.10 [−0.19, +0.30] |
| Qwen | all | k | +0.56 [−0.25, +1.28] | +0.31 [−0.06, +0.71] | −0.03 [−0.13, +0.07] | +0.05 [−0.21, +0.34] | −0.02 [−0.64, +0.55] | +0.36 [−0.18, +1.03] | +0.07 [−0.11, +0.28] | +0.31 [−0.18, +0.72] |
| Qwen | all | position | −0.30 [−0.62, +0.02] | −0.28 [−0.58, +0.01] | −0.07 [−0.16, +0.01] | +0.06 [−0.18, +0.25] | +0.00 [−0.29, +0.29] | +0.11 [−0.25, +0.52] | −0.01 [−0.12, +0.11] | +0.18 [−0.08, +0.38] |
| Llama | format | k | **−1.24 [−1.99, −0.55]** | **−1.24 [−1.81, −0.69]** | **−0.49 [−0.71, −0.29]** | −0.30 [−0.96, +0.22] | −0.63 [−2.15, +0.62] | −0.56 [−1.31, +0.18] | −0.17 [−0.42, +0.07] | +0.04 [−0.94, +0.83] |
| Llama | format | position | **−0.49 [−0.94, −0.06]** | −0.29 [−0.70, +0.14] | −0.08 [−0.24, +0.07] | −0.15 [−0.62, +0.13] | −0.08 [−0.45, +0.40] | +0.03 [−0.26, +0.36] | +0.05 [−0.07, +0.19] | −0.16 [−0.63, +0.46] |
| Qwen | format | k | −2.76 [−6.90, +2.03] | **+0.40 [+0.01, +0.83]** | **+0.13 [+0.04, +0.23]** | +0.11 [−0.16, +0.54] | −0.25 [−2.85, +2.75] | +0.10 [−0.29, +0.46] | +0.05 [−0.04, +0.15] | −0.01 [−0.35, +0.32] |
| Qwen | format | position | −0.26 [−1.07, +0.42] | −0.04 [−0.29, +0.19] | +0.02 [−0.04, +0.08] | +0.08 [−0.28, +0.35] | +0.13 [−0.64, +0.88] | +0.17 [−0.11, +0.47] | +0.07 [−0.01, +0.18] | −0.06 [−0.24, +0.29] |

**Pre-specified TEST verdict** (primary = AUROC, all rules): Llama k: no detectable trend; Llama position: no detectable trend; Qwen k: no detectable trend; Qwen position: no detectable trend. **The load hypothesis is not supported.**

The only "grows" signals are Qwen format-rule NLL and Brier on TRAIN. The NLL and Brier gaps scale with the base rate, and Qwen's format violation rate climbs from 1.0% at k = 1 to 7.8% at k = 5, so these signals likely reflect more violations to predict rather than a bigger relative lead. They do not reappear on TEST, and the AUROC slope in the same slice is negative.

## Per-k AUROC, all rules (H2 − B2 gap in brackets)

| model | split | k = 1 | k = 2 | k = 3 | k = 4 | k = 5 |
|---|---|---|---|---|---|---|
| Llama | TRAIN | B2 0.832, H2 0.852 [+0.020] | 0.824, 0.843 [+0.019] | 0.807, 0.827 [+0.020] | 0.796, 0.811 [+0.015] | 0.782, 0.792 [+0.010] |
| Llama | TEST | 0.824, 0.842 [+0.018] | 0.828, 0.847 [+0.019] | 0.824, 0.842 [+0.018] | 0.815, 0.831 [+0.017] | 0.805, 0.818 [+0.014] |
| Qwen | TRAIN | 0.852, 0.871 [+0.019] | 0.830, 0.855 [+0.025] | 0.787, 0.834 [+0.047] | 0.772, 0.817 [+0.045] | 0.766, 0.803 [+0.037] |
| Qwen | TEST | 0.874, 0.888 [+0.014] | 0.818, 0.841 [+0.024] | 0.808, 0.826 [+0.019] | 0.799, 0.816 [+0.017] | 0.791, 0.808 [+0.017] |

Format rules, H2 − B2 AUROC by k. Llama TRAIN: +0.081, +0.067, +0.053, +0.041, +0.032. Llama TEST: +0.059, +0.041, +0.038, +0.035, +0.031. Qwen TRAIN: +0.171, +0.086, +0.055, +0.052, +0.050. Qwen TEST: +0.008, +0.080, +0.046, +0.028, +0.022. At k = 1, Qwen format rules have under 1% violations, so those values are noisy.

## Caveats

- The V2 penalties were chosen on the same TRAIN CV loss, which affects B2 and the probes alike.
- Pooled AUROC within a k slice includes between-type discrimination. The type mix is the same at every k by design, so this does not bias the slope, but it does inflate the absolute AUROC levels.
- k only goes up to 5, and violation rates rise only modestly over that range. A real load effect might only appear at higher k or with distractors (D3/D4 in the pilot plan). This analysis cannot rule that out.

## Files

- `code/common.py` (loaders and metrics), `code/run.py` (`python3 run.py train 2000`, `python3 run.py test 2000`).
- `tables/{train,test}_by_k_position.csv`: metrics and gaps for every predictor, per k, per (k, position) cell and per marginal position.
- `tables/{train,test}_slopes.csv`: every slope statistic (k slope, within-k position slope, k = 5 position slope, k5 − k1) for H2 and RCAP, all four metrics and all three subsets, with CIs.
- `prespec_test.md`: the TEST criterion, written before TEST was loaded.
