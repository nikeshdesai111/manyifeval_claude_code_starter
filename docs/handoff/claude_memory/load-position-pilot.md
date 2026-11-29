---
name: load-position-pilot
description: 2026-11-25 result: probe-minus-B2 gap does NOT grow with k (1-5) or rule position, TRAIN CV and pre-specified TEST
metadata:
  type: project
---

2026-11-25 pilot in pilots/load_position/ (working repo copy in ~/Documents). Saved predictions only (TRAIN OOF + eval_s3 TEST refits).
TEST prespec (prespec_test.md, written before TEST load): primary = OLS slope of H2-B2 AUROC gap over k, and within-k position slope, all rules.
Result: all 4 TEST primaries "no detectable trend" (CIs straddle 0). TRAIN: Llama lead *shrinks* with position, and for format rules with k
(+0.081 at k=1 -> +0.032 at k=5). Probe stays ahead at every k. Qwen format NLL/Brier "grow" on TRAIN only, likely base-rate scaling.
Note: eval_s3 TEST = 30,096 prompts (originals + expansion), 115,236 rows, not 16,236.

**Why:** tests the professor's "prompts too easy" idea on existing axes; k<=5 load is not the difficulty that separates probe from B2.
**How to apply:** don't re-run k/position slicing; next difficulty tests would need higher k or distractors (new generation). See [[probe-signal-pilots]], [[pilot-working-rules]].
