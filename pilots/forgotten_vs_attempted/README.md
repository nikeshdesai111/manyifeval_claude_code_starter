# Do probes beat the text baseline more on "forgotten" than on "attempted" failures? (exploratory, 2026-11-25)

**Short answer: no.** Within each model, the probes' edge over the text baseline (B2) is about the same for forgotten and attempted failures, and for Qwen it is, if anything, smaller for forgotten. That holds at high k and at late list positions too, and also when the heads are refit to predict "forgotten" directly. The text baseline does not fail on forgotten rules overall (AUROC about 0.62–0.64). I found no clean, replicating "probe wins, baseline fails" slice for forgotten failures that holds in both models. The one candidate is Llama "include keywords" failures where neither keyword appears (B2 0.46, H2 0.70). It replicates on held-out halves, but it rests on 1,139 responses from 15 groups, and it is much weaker for Qwen (+0.07, CI touches 0).

## Scope and guards

- S3 TRAIN only: 50 groups, 36,900 prompts, 20 responses each, both models. TEST groups were filtered out on every read (asserted against `results/split_s3/proposed_split.json`). Nothing in the existing results, data or code was changed. Everything new is in this folder.
- Exploratory pilot, not a pre-registered test. No outcome-based selection is used for the headline numbers. The type-level slices are checked with 20 random group half-splits (choose on half A, score on half B).
- Verifier quirks, near misses and unclear cases are dropped from every comparison. Each comparison is outcome-vs-pass. `letter_frequency` (the near-impossible "fewer than N of letter X" rules) is always reported separately.

## 1. Buckets (rebuilt, `code/measure.py`, `code/classify.py`)

Nicky's classification code was not in the repo, so I rebuilt the buckets from the rules in Failures_Missing.md. Recomputed pass/fail matches the official verifier label on **100% of 6,156,000 rule checks** (all 15 types, both models). Bucket shares of violations come out close to Nicky's:

| model | forgotten | attempted | near miss | quirk | unclear | violations |
|---|---:|---:|---:|---:|---:|---:|
| Llama (Nicky: 20.1 / 37.0 / 32.4 / 3.6 / 6.8) | 19.9 | 37.5 | 32.2 | 3.6 | 6.8 | 519,012 |
| Qwen (Nicky: 23.9 / 33.6 / 27.7 / 9.6 / 5.1) | 23.3 | 33.8 | 28.1 | 9.6 | 5.2 | 287,105 |

Two judgement calls where the write-up was not explicit. (1) Bullets: a response counts as "forgotten" only if it has no bullets of any kind; inline ` * ` bullets and numbered lists count as attempted. (2) Placeholders: the near-miss check comes before the forgotten check. Capital-word counts use NLTK's Treebank tokenizer without punkt sentence splitting. That still reproduces every official label. Per-response buckets: `data/buckets_<model>.parquet`.

## 2. Saved held-out predictions (`code/analyze.py`, `code/boot.py`)

The scores are the saved grouped-CV out-of-fold predictions in `results/v2_s3/predictions/<model>/obj1/*.parquet` (`selected`). These heads were trained on *any* violation. Metric: AUROC for responses with outcome O vs responses that passed. It is computed inside each rule type × k × position cell and averaged with equal cell weight. Only cells with ≥10 forgotten, ≥10 attempted and ≥10 passing responses are used, so both outcomes are scored on the same cells. Intervals: 300 group-bootstrap draws over the 50 groups. Caveat: the V2 penalties were chosen on the same CV loss, which affects B2 and the probes alike.

Gap = probe AUROC − B2 AUROC. "F − A" = forgotten gap − attempted gap (positive would support the hypothesis).

| model | slice | H2 gap, forgotten | H2 gap, attempted | H2: F − A | RCAP: F − A |
|---|---|---|---|---|---|
| Llama | all types except letter | +0.048 [+0.006, +0.086] | +0.032 [+0.013, +0.056] | +0.016 [−0.023, +0.054] | +0.007 [−0.038, +0.046] |
| Llama | k = 4–5 | +0.027 [−0.007, +0.065] | +0.018 [−0.006, +0.049] | +0.009 [−0.028, +0.049] | −0.007 [−0.040, +0.033] |
| Llama | position 4–5 | +0.027 [+0.001, +0.069] | +0.012 [−0.014, +0.040] | +0.016 [−0.018, +0.058] | +0.000 [−0.033, +0.045] |
| Llama | letter_frequency | +0.008 | −0.005 | +0.013 [−0.010, +0.051] | −0.020 [−0.062, +0.020] |
| Qwen | all types except letter | +0.062 [+0.008, +0.101] | +0.092 [+0.031, +0.139] | −0.029 [−0.103, +0.027] | +0.008 [−0.057, +0.050] |
| Qwen | k = 4–5 | +0.048 [−0.007, +0.093] | +0.078 [+0.025, +0.120] | −0.030 [−0.096, +0.032] | +0.012 [−0.054, +0.058] |
| Qwen | position 4–5 | +0.067 [−0.010, +0.104] | +0.071 [+0.006, +0.112] | −0.004 [−0.076, +0.058] | −0.002 [−0.064, +0.043] |
| Qwen | letter_frequency | +0.087 | +0.090 | −0.003 [−0.046, +0.035] | −0.017 [−0.058, +0.027] |

B2 AUROC on forgotten (all types except letter): Llama 0.643, Qwen 0.626. That is the same level as on attempted (0.647, 0.553). The baseline is not at chance on forgotten failures. Full table: `tables/tables_gap_boot.csv`.

## 3. Heads trained on "forgotten" directly (`code/refit.py`, `code/refit_eval.py`)

The section 2 heads were trained on any violation, so they might simply not have learned "forgotten". To rule that out, I fit new per-type ridge-logistic heads on forgotten-vs-pass, and separately on attempted-vs-pass. Outer folds are `results/cv_s3/folds.json`. The penalty was chosen on an inner group holdout inside each training set. Features (all frozen, TRAIN only):

- TEXT = structure + BGE-M3 prompt embedding (PCA 256) + exact-rule embedding (PCA 32).
- HID = the same, with the generator hidden state in place of the prompt embedding: Llama row 12, Qwen row 18 (the V2-selected rows), PCA 256.

PCA is unsupervised and was fitted on all TRAIN prompts. Runtime was about 1 minute per model on CPU.

| model | slice | HID − TEXT, forgotten | HID − TEXT, attempted | F − A |
|---|---|---|---|---|
| Llama | all except letter | +0.071 [+0.014, +0.117] | +0.084 [+0.052, +0.122] | −0.012 [−0.083, +0.045] |
| Llama | k = 4–5 | +0.054 [+0.002, +0.110] | +0.063 [+0.029, +0.112] | −0.009 [−0.076, +0.054] |
| Llama | position 4–5 | +0.063 [+0.001, +0.120] | +0.060 [+0.024, +0.116] | +0.003 [−0.074, +0.056] |
| Qwen | all except letter | +0.028 [−0.041, +0.069] | +0.109 [+0.026, +0.148] | −0.080 [−0.159, +0.011] |
| Qwen | k = 4–5 | +0.034 [−0.050, +0.088] | +0.086 [+0.022, +0.129] | −0.052 [−0.154, +0.017] |
| Qwen | position 4–5 | +0.023 [−0.114, +0.087] | +0.104 [+0.031, +0.143] | −0.080 [−0.212, +0.009] |
| Qwen | letter_frequency | +0.022 [−0.049, +0.102] | −0.088 [−0.197, −0.002] | +0.110 [+0.024, +0.226] |

Same picture. The only positive F − A (Qwen, letter_frequency) comes from the hidden state doing *worse* than text on attempted, not better on forgotten. On forgotten, the text embedding adds almost nothing over structure alone (Llama 0.621 vs 0.634; Qwen 0.572 vs 0.524), and the hidden state adds a little more (0.692 and 0.600). All AUROCs on forgotten stay modest.

## 4. Type-level slices (`code/pertype.py`, `code/halfsplit.py`, `code/slice_ci.py`)

Half-split check over 20 random halvings: pick the rule type with the largest probe − B2 gap (averaged over both models) on half A, then score it on half B. For "forgotten", the held-out gap falls from about +0.13–0.19 on A to +0.03–0.07 on B. Selection on forgotten replicates *worse* than selection on attempted (+0.07–0.09 on B).

Named slices, 1,000 group-bootstrap draws, cell-averaged over k × position:

| model | rule type, outcome | n cases (groups) | B2 | H2 | H2 − B2 [95% CI] | RCAP − B2 [95% CI] |
|---|---|---|---:|---:|---|---|
| Llama | include keywords, forgotten (neither keyword used) | 1,139 (15) | 0.461 | 0.698 | +0.237 [+0.067, +0.329] | +0.199 [−0.038, +0.368] |
| Qwen | include keywords, forgotten | 865 (15) | 0.600 | 0.669 | +0.069 [−0.002, +0.121] | +0.026 [−0.081, +0.098] |
| Llama | all caps, forgotten | 2,036 (18) | 0.529 | 0.747 | +0.218 [−0.122, +0.344] | +0.186 [−0.198, +0.265] |
| Qwen | placeholders, forgotten | 2,010 (27) | 0.525 | 0.700 | +0.175 [−0.027, +0.289] | +0.198 [−0.018, +0.316] |
| Llama | bullet count, attempted | 56,708 (25) | 0.579 | 0.768 | +0.189 [+0.129, +0.260] | +0.179 [+0.122, +0.242] |
| Qwen | wrap in quotes, attempted | 10,176 (22) | 0.647 | 0.826 | +0.180 [+0.095, +0.239] | +0.066 [+0.010, +0.156] |

The best-supported slices (narrow CIs, many cases) are both **attempted** failures: Llama's bullet over-counting and Qwen's broken quotes. These match the slice-search thread. On the forgotten side, the only slice with a CI clear of zero is Llama's missing keywords. It was chosen in 8 of 20 half-splits and its held-out gap was positive every time (+0.19 on average). But it is small, and Qwen does not show it clearly.

## Bottom line for the professor's question

The "forgotten" story (Qwen drops later rules as k grows) does not give a place where the text baseline fails and the probes succeed. Forgotten failures are not especially hard for the text baseline, and the probes' advantage on them is no larger than on attempted failures. The clean "probe wins, baseline fails" cases found so far are execution errors (attempted), not omissions. The one forgotten candidate (Llama, missing keywords) would need confirmation on more data before it carries weight.

## Files

- `code/`: `measure.py` → `classify.py` (buckets, label check); `analyze.py` (joins counts with saved predictions); `boot.py` (section 2); `refit.py` + `refit_eval.py` (section 3); `pertype.py`, `halfsplit.py`, `slice_ci.py` (section 4). The scripts read staged copies of the repo's frozen files (path `U` at the top of each).
- `tables/`: every number above (`tables_gap_boot.csv`, `tables_refit_gap.csv`, `tables_type_level.csv`, `tables_cells_type_k_pos.csv`, `tables_halfsplit.csv`, `tables_named_slices_bootstrap.csv`, `refit_C_*.csv`).
- `data/buckets_<model>.parquet` (bucket for every TRAIN response × rule) and `data/refit_<model>.parquet` (held-out predictions of the targeted heads).
- `_cache/` holds float16 copies of two hidden-state layers, made only so they could be transferred. They can be deleted.
