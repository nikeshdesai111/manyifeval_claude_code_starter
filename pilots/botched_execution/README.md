# Do probes catch "botched execution" in general? (exploratory, 2026-11-25)

**Question.** Pool all rule types. The target is a *botched* response: the verifier marks the rule violated and the response is bucketed attempted or near miss. Each botched response is compared with responses that passed. Forgotten, verifier-quirk and unclear responses are dropped. Within each model, does a hidden-state probe beat the text baseline on NLL, Brier, AUROC and calibration?

**Short answer: only partly.** Both models show a small, reliable within-type ranking gain: about +0.03 AUROC with CIs above zero. But the pooled probability gain (NLL, Brier) is reliable only for Llama, and calibration does not improve in either model. The gain sits in 4–5 rule types per model, not across the board, and the types differ between the two models. As a general claim, "probes catch botched execution" is supported weakly. It is strong only in specific rule types.

## Setup

- S3 TRAIN only (50 groups, 36,900 prompts × 20 responses). TEST groups were filtered on every read. No existing file was changed.
- Botched vs pass counts: Llama 361,335 botched / 2,558,988 pass. Qwen 177,628 / 2,790,895. The buckets come from `../forgotten_vs_attempted` (they match the official verifier on 100% of checks).
- **A. Saved V2 heads** (`results/v2_s3/predictions/*/obj1`, B2 / H2 / RCAP; grouped-CV out-of-fold). These are the properly tuned project heads, but they were trained on *any* violation, so they are used for AUROC only.
- **B. Heads refit on the botched target** (`code/refit.py <model> botched`). Per-type ridge-logistic heads. Outer folds are `results/cv_s3/folds.json`. The penalty is chosen on an inner group holdout from a 14-value grid (1e-7 to 1). Feature sets: STRUCT = structure + exact-rule embedding (PCA 32); TEXT = STRUCT + BGE-M3 prompt embedding (PCA 256); HID = STRUCT + generator hidden state (Llama row 12, Qwen row 18; PCA 256); BOTH = TEXT + hidden state.
- Metrics are per response and pooled over all rows. "Within-type AUROC" is the mean of the per-type AUROCs, so the baseline gets no credit for knowing which rule types are hard. CIs come from 300 group-bootstrap draws over the 50 groups. Calibration slope and intercept are point estimates only.

## Pooled results (difference vs the text baseline, 95% CI)

| model | subset | metric | text | probe | probe − text |
|---|---|---|---:|---:|---|
| Llama | all 15 types | within-type AUROC, saved heads (B2 → H2) | 0.626 | 0.650 | **+0.024 [+0.011, +0.040]** |
| Llama | all 15 types | within-type AUROC, saved heads (B2 → RCAP) | 0.626 | 0.658 | **+0.032 [+0.018, +0.047]** |
| Llama | without letter_freq | within-type AUROC, saved (B2 → H2 / RCAP) | 0.621 | 0.647 / 0.652 | **+0.026 [+0.013, +0.043] / +0.031 [+0.015, +0.047]** |
| Llama | without letter_freq | NLL, refit (TEXT → HID) | 0.3072 | 0.2932 | **−0.014 [−0.027, −0.002]** |
| Llama | without letter_freq | Brier, refit | 0.0889 | 0.0839 | **−0.005 [−0.009, −0.001]** |
| Llama | without letter_freq | pooled AUROC, refit | 0.796 | 0.812 | **+0.016 [+0.006, +0.028]** |
| Llama | without letter_freq | ECE, refit | 0.019 | 0.016 | −0.003 [−0.012, +0.005] |
| Llama | all 15 types | NLL, refit (TEXT → HID / BOTH) | 0.3162 | 0.3078 / 0.3062 | −0.008 [−0.022, +0.005] / **−0.010 [−0.019, −0.003]** |
| Qwen | all 15 types | within-type AUROC, saved heads (B2 → H2) | 0.596 | 0.638 | **+0.042 [+0.020, +0.057]** |
| Qwen | all 15 types | within-type AUROC, saved heads (B2 → RCAP) | 0.596 | 0.632 | **+0.036 [+0.022, +0.058]** |
| Qwen | without letter_freq | within-type AUROC, saved (B2 → H2 / RCAP) | 0.598 | 0.637 / 0.626 | **+0.038 [+0.016, +0.051] / +0.028 [+0.013, +0.045]** |
| Qwen | without letter_freq | NLL, refit (TEXT → HID / BOTH) | 0.1738 | 0.1769 / 0.1732 | +0.003 [−0.002, +0.010] / −0.001 [−0.003, +0.002] |
| Qwen | without letter_freq | Brier, refit | 0.0433 | 0.0432 | −0.000 [−0.001, +0.001] |
| Qwen | without letter_freq | pooled AUROC, refit (HID / BOTH) | 0.774 | 0.774 / 0.780 | −0.000 [−0.018, +0.013] / +0.006 [−0.001, +0.012] |
| Qwen | without letter_freq | ECE, refit | 0.015 | 0.014 | −0.001 [−0.004, +0.004] |

**Calibration.** Every refit head is over-confident on held-out groups: slopes are 0.6–0.8 and ECE is 0.01–0.03. The probe does not change this. Llama's slope moves from 0.69 (TEXT) to 0.73 (HID) and 0.77 (BOTH). Qwen's goes from 0.67 to 0.59 (HID) and 0.69 (BOTH).

**Pooled AUROC** (about 0.78–0.81) is high for every predictor, structure alone included (0.76–0.80). That is because rule type alone separates botched from passing responses. The within-type number is the one that tests whether the probe adds anything beyond the rule type.

## Is the gain consistent across rule types? (refit heads, HID vs TEXT, `tables/tables_botched_by_type.csv`)

| model | HID better on AUROC (CI > 0) | HID worse | point estimate better |
|---|---|---|---|
| Llama | bullet count (+0.12), paragraphs (+0.11), no commas (+0.10), all-caps response (+0.07), all-caps word count (+0.23) | none | 12 of 15 types |
| Qwen | wrap in quotes (+0.22), placeholders (+0.06), bullet count (+0.03), forbidden words (+0.03) | title (tiny) | 7 of 15 types |

On NLL, the hidden state is clearly better in 3 Llama types and 1 Qwen type. It is clearly worse on Llama letter_frequency and Qwen capital-word frequency. Bullet count is the only type where the hidden state's AUROC CI is above zero in both models.

## Caveats

- My refit text heads are weaker than the project's tuned B2. Their within-type AUROC is 0.54–0.56, below structure alone (0.58 Llama; similar for Qwen), while B2 reaches 0.60–0.63. The per-type PCA heads are a quick approximation of the V2 recipe, which tunes a separate penalty per feature block. So the refit NLL and Brier comparisons are rough. The saved-head AUROC rows (A) are the more trustworthy evidence.
- A definitive version would rerun the V2 training code (`src/mife/probing/v2`) with the botched target. That runs on the Mac and needs no new extraction.
- This is exploratory. Nothing was chosen on outcomes, but the per-type table is descriptive and not corrected for 15 comparisons.

## Files

- `code/refit.py` (run as `refit.py <model> botched`) and `code/botched_eval.py`. `measure.py`, `classify.py` and `analyze.py` rebuild the buckets and counts (see `../forgotten_vs_attempted`).
- `tables/tables_botched_pooled.csv`, `tables/tables_botched_by_type.csv`, `tables/botched_C_*.csv` (chosen penalties).
- `data/botched_<model>.parquet`: held-out predictions of the refit heads (STRUCT_b, TEXT_b, HID_b, BOTH_b) with counts.
