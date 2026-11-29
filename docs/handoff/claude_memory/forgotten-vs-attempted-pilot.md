---
name: forgotten-vs-attempted-pilot
description: Result of 2026-11-25 pilot on whether probes beat the text baseline more on "forgotten" than "attempted" rule failures
metadata:
  type: project
  modified: 2026-11-25T20:00:27.738Z
---

2026-11-25 exploratory pilot (S3 TRAIN only), files in pilots/forgotten_vs_attempted/ of the working repo copy
(/Users/nickydesai/Documents/manyifeval_claude_code_starter, NOT ~/manyifeval_claude_code_starter which is a stale Nov 21 copy with empty data/).

Result: no. Probe minus B2 AUROC gap is about the same for forgotten and attempted failures in both models, at high k
and late positions too, and also with heads refit on "forgotten" directly. B2 is not at chance on forgotten (~0.63).
Best "probe wins, baseline fails" slices are attempted failures (Llama bullets, Qwen quotes). Only forgotten candidate:
Llama keywords-missing (B2 0.46, H2 0.70, n=1,139, 15 groups), weak for Qwen.

Nicky's failure-classification code was not in the repo; buckets were rebuilt (classify.py) and match official labels 100%.

**Why:** Nicky asked that exploration live in its own pilots/<name>/ folder and that results be read within each model, looking for a signal consistent across both, never as Llama vs Qwen. See [[pilot-working-rules]].
**How to apply:** reuse data/buckets_<model>.parquet instead of re-bucketing; frame results within-model.

Follow-up 2026-11-25 (pilots/botched_execution/): botched (attempted+near miss) vs pass, pooled. Saved V2 heads: within-type
AUROC gain ~+0.03 (H2/RCAP vs B2), CI>0 in both models. Refit heads: NLL/Brier gain only for Llama; no calibration gain;
gains concentrated in 4-5 types per model (bullets is the only type significant in both). My quick PCA refit heads are weaker
than tuned B2; a definitive test should rerun src/mife/probing/v2 with the botched target.

Label cleanup 2026-11-25 (pilots/label_cleanup/, TRAIN only; Nicky chose to keep TEST sealed): quirks->pass halves
capital_word_frequency violation rate (27%->15%) in both models and Qwen english_capital (14.6%->8.4%). Llama bullet
probe gain (+0.15 AUROC) unchanged -> not an artifact. Probe's caps-word-count signal partly tracked the "I" quirk.
