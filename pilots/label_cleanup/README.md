# Verifier-quirk label cleanup (TRAIN only, exploratory, 2026-11-25)

**What changed.** Four verifier artifacts were recounted as passes. The frozen labels are untouched; the cleaned labels live only in `data/`.
- **"I" counted as an all-caps word.** Affects all-caps word count "less than N".
- **langdetect rejected correct text.** The text is correctly ALL CAPS or all lowercase, but langdetect says it isn't English.
- **Extra "-" lines in bullet counts.** Exactly N `*` bullets, but extra lines starting with `-` push the official count off.

The original counts were checked to equal the frozen `labels_prompt_rule.parquet` on every row. TEST stays sealed (Nicky chose TRAIN only).

## How much the labels move (violation rate per response × rule)

| model | rule type | original | cleaned |
|---|---|---:|---:|
| Llama | all-caps word count | 27.3% | 15.1% |
| Llama | ALL CAPS response | 14.4% | 14.0% |
| Llama | all lowercase response | 2.2% | 2.2% |
| Llama | bullet count | 28.2% | 27.0% |
| Qwen | all-caps word count | 27.1% | 15.1% |
| Qwen | ALL CAPS response | 14.6% | 8.4% |
| Qwen | all lowercase response | 0.8% | 0.6% |
| Qwen | bullet count | 15.2% | 14.7% |

## Does probe vs. text baseline change? (within each model, 300 group-bootstrap draws)

**A. The project's tuned heads** (`results/v2_s3/predictions`, trained on the original labels), re-scored on each label set. AUROC, H2 minus B2:

| model | rule type | original labels | cleaned labels | change |
|---|---|---|---|---|
| Llama | all-caps word count | −0.020 [−0.114, +0.064] | **−0.089 [−0.150, −0.010]** | −0.070 [−0.151, +0.015] |
| Llama | ALL CAPS response | +0.031 [−0.017, +0.082] | +0.033 [−0.015, +0.084] | +0.001 |
| Llama | all lowercase | +0.043 [−0.015, +0.078] | +0.043 | 0.000 |
| Llama | bullet count | **+0.151 [+0.089, +0.215]** | **+0.148 [+0.088, +0.211]** | −0.003 [−0.012, +0.005] |
| Qwen | all-caps word count | **+0.091 [+0.021, +0.162]** | +0.051 [−0.029, +0.109] | −0.040 [−0.113, +0.017] |
| Qwen | ALL CAPS response | +0.023 [−0.030, +0.077] | +0.022 [−0.045, +0.081] | −0.001 |
| Qwen | all lowercase | −0.005 [−0.031, +0.018] | −0.012 [−0.035, +0.006] | −0.007 |
| Qwen | bullet count | −0.002 [−0.025, +0.017] | −0.004 [−0.028, +0.014] | −0.002 |

Raw AUROCs for all-caps word count:
- **Llama:** B2 0.655 → 0.647 when the labels are cleaned; H2 0.635 → 0.557.
- **Qwen:** B2 0.505 → 0.520; H2 0.595 → 0.571.

**B. Heads refit separately on each label set** (per-type ridge logistic as in `../botched_execution`, 14-value penalty grid). These four rule types are hard to generalise across groups: few groups (5 for all lowercase, 17–18 for the caps rules) and group-specific parameters. In several cells the refit heads score below 0.5 AUROC and below structure alone, with calibration slopes near 0. **Only the bullet rows are usable.**
- **Llama bullets:** HID − TEXT AUROC is +0.122 on both label sets. NLL is −0.031 [−0.070, +0.009] on original labels and −0.043 [−0.070, −0.021] on cleaned ones. Brier is −0.016 and −0.017 (both CIs below 0).
- **Qwen bullets:** no difference on either label set.

Full table: `tables/tables_cleanup.csv`.

## Reading

1. **The bullet-count result is not a verifier artifact.** Llama's probe advantage on bullets is the same with and without the `-` line quirk: +0.15 AUROC on the tuned heads, +0.12 on the refit heads, with better NLL and Brier.
2. **Part of the all-caps-word-count signal was the "I" quirk.** Once "I"-only failures count as passes, the hidden-state probe loses ground in both models. Llama's H2 falls from 0.635 to 0.557 AUROC, now significantly below B2. Qwen's significant +0.09 advantage shrinks to a non-significant +0.05. That fits the probe partly picking up "this response will be written in the first person", which the verifier wrongly counts as a caps violation. Any claim about this rule type should use the cleaned labels.
3. **The case rules (ALL CAPS, lowercase):** cleanup changes Qwen's ALL CAPS label a lot (42% of its violations were langdetect false alarms). But the probe-vs-baseline comparison does not move, and no predictor does well there.

## Caveats and next step

- The tuned heads in (A) were trained on the original labels and only re-scored on the cleaned ones. The proper test retrains the V2 heads (`src/mife/probing/v2`) on the cleaned labels for these four types. That is a CPU ridge fit and runs on the Mac. No new extraction and no Betty time are needed.
- Bug note: the earlier forgotten-vs-attempted refit (`../forgotten_vs_attempted`, section 3) used a coarse 3-value penalty grid. Its conclusions match the tuned-head analysis in that README's section 2, but its refit numbers are less reliable than the later pilots, which use the 14-value grid.
- Exploratory, TRAIN only, no correction for the 8 type × model comparisons.

## Files

- `code/cleanup_refit.py` (run as `<model>`), `code/cleanup_eval.py`. The helpers `refit.py`, `analyze.py` and `botched_eval.py` are the same as in the sibling pilots.
- `data/cleanup_<model>.parquet`: original and cleaned violation counts per prompt × rule for the 4 types, with the refit held-out predictions.
- `tables/tables_cleanup.csv`, `tables/cleanup_C_*.csv`.
