# Distractor-text pilot: pre-specification (written 2026-11-25, before any generation)

**Question.** Does adding irrelevant distractor text to a prompt raise rule violations, and does the probe's lead over
the text baseline grow, especially for format rules?

**Status.** Exploratory pilot on S3 TRAIN groups only. No TEST group, TEST label or TEST feature is used. Nothing in
`data/`, `results/`, `src/` or `configs/` is changed: every input and output lives in `pilots/distractors/`.
Approved by Nicky on 2026-11-25 (generation on Betty). Feature extraction and analysis wait for the format-rule TEST check.

## Design (fixed before generation)

- **Groups.** 10 S3 TRAIN groups, 2 from each of the 5 CV folds in `results/cv_s3/folds.json`. Eligible groups have
  at least 2 format types in their 6-rule pool. Chosen with seed 20261125 (`code/build.py`).
- **Format rules.** `detectable_format:title`, `detectable_format:number_bullet_lists`,
  `detectable_content:number_placeholders` and `startend:quotation` (ManyIFEval categories formatting and
  beginning_ending). The other 11 types are "other".
- **Tasks and configurations.** 1 of the group's 3 tasks (seeded), with all 246 ordered rule configurations of the
  frozen manifest (k = 1..5, all COA orderings), so the k × position design is intact.
- **Distractor levels.** 0, about 1,000 and about 4,000 tokens (Llama-3.1 tokenizer, whole paragraphs, the first
  paragraph that reaches the target is the last one kept). The 1k passage is a prefix of the 4k passage for the same
  prompt. 3 × 2,460 = 7,380 prompts per model.
- **Placement.** `task text` + `\n\nThe following passage is unrelated to the task.\n\n` + passage + the usual ManyIFEval
  rule header and rule list. At level 0 the prompt is byte-identical to the frozen manifest prompt.
- **Distractor source.** WikiText-103 (raw) validation and test articles, detokenised. A paragraph is kept only if it
  has at least 60 words and contains none of: double or curly quotes, `<`, `>`, `[`, `]`, `{`, `}`, `*`, `#`, `|`,
  `=`, `@`, `***`, an all-caps word of 2+ letters, or any keyword used by a keyword rule in the pilot pools. Each prompt
  draws its own seeded paragraph order.
- **Generation.** Same models, revisions, chat templates, decoding settings and vLLM backend as the S3 expansion
  (`settings_hash` recorded per record), 10 completions per prompt with per-sample seeds. Run name
  `pilot_distractors_20261125`. 73,800 completions per model.

## Analysis (fixed before generation)

All metrics within each model. No Llama-versus-Qwen comparison.

- **Labels.** Official ManyIFEval verifier on every included rule, as in the main run. No outcome-based exclusions;
  responses that hit the token limit are kept and flagged.
- **Heads.** For each pilot group, the V2 recipe (`results/v2_s3/tables/selected_settings.csv`) refit on the 40 S3 TRAIN
  groups outside that group's fold, at distractor level 0 (the frozen features). These heads score the pilot prompts at
  every level, so no pilot group is ever in its own head's training data. Primary probe: H2. Also reported: RCAP (A2).
  Baseline: B2 (S + P + R, frozen BGE-M3) on the full prompt text, distractor included.
- **Features.** One pre-generation forward pass per pilot prompt on the original MPS backend (HF eager, BF16), with
  rule spans re-aligned to the new prompt. Level 0 is re-extracted too.
- **Metrics.** NLL, AUROC, Brier and ECE (10 equal-mass bins) over response × rule outcomes, for format rules and for
  other rules, at each level.
- **Uncertainty.** Group bootstrap over the 10 pilot groups (2,000 draws, seed 20261203), paired across levels
  because the same base prompts appear at every level.

## Pass criterion (fixed before generation)

For each model separately, on format rules:

1. **Manipulation check.** The violation rate at 4k exceeds the rate at 0 (95% CI of the paired difference above 0).
2. **Probe lead grows.** (H2 − B2 AUROC at 4k) − (H2 − B2 AUROC at 0) has a 95% CI above 0, and the matching
   NLL difference points the same way (probe gains more NLL over B2 at 4k than at 0).

**Pass** if both models meet 1 and 2. **Partial** if exactly one model does. **Fail** otherwise. If 1 fails in a model,
the distractor did not make that model's prompts harder and 2 is reported as uninformative for it. The 1k level, other
rules, RCAP, Brier and ECE are reported as context, not as part of the criterion. With 10 groups, the expected CI
half-width on the change in AUROC gap is about 0.04 (a rough guess), so this can detect the lead roughly doubling, not
a small increase.

A secondary analysis refits heads within the pilot (leave-one-fold-out over pilot groups, per level) to separate a
distribution shift of the frozen heads from a real change in signal. It is not part of the criterion.
