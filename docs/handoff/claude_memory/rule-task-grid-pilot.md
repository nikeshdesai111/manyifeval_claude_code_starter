---
name: rule-task-grid-pilot
description: 2026-11-26 draft design: new k=1 rule x task grid dataset (45 rule instances x all allowed tasks) to test where probes beat text baselines
metadata:
  type: project
  modified: 2026-11-26T03:15:08.337Z
---

2026-11-26 03:30 UTC: Nicky asked for a new Betty dataset testing WHERE probes beat the text baseline (rule x task
difficulty); wants it top priority. Draft PRESPEC: pilots/rule_task_grid/PRESPEC.md (project files + Mac repo copy).
Status: APPROVED by Nicky 2026-11-26 04:31 UTC with load arm. QUEUED on Betty: smoke 11258968 (llama, MAXREC=40), Llama full 11258969_[0-7], Qwen full 11258970_[0-7] (nodelocal), both afterok smoke. Built on Mac: 5,979 cells (train 3,302 / tcell 827 / ttask 1,850), 11,958 prompts, 478,320 records/model. Nicky 05:00 UTC: grid first. Small-model 11249097 now Dependency=afterany:11258969:11258970 (auto-starts after grid); if grid smoke fails, clear it with scontrol update JobId=11249097 Dependency= . Distractor jobs already finished. Smoke est start 2026-11-27 09:55 Betty time. No-rule arm added 05:30 UTC (Nicky): 216 bare-task prompts x40 in chunk 7 -> 12,174 prompts, 486,960 records/model; conflict score v0 = verifier on no-rule outputs (PRESPEC 'Mechanism analysis' C1-C3). Inputs re-pushed, jobs unchanged. Next: generate.py check, stage.sh fetch, verify, MPS features.

Design: k=1 single-rule prompts, 45 exact rule instances (12 types, parameter ladders for difficulty) crossed with every
task whose ManyIFEval not_conflict_rules_list allows the type = 5,979 cells, 40 completions each. Optional load arm
(+title +forbidden_words companions, target pos 3) doubles it. Splits: seen tasks = 150 S3 TRAIN tasks (20% held-out
pairs = T-cell), unseen = 66 S3 TEST tasks (T-task). Baselines: ADD (rule FE + task FE), TXT-INT, TXT-CE (fine-tuned
BGE-M3 cross-encoder), B2; best by CV. Key H2: probe recovers a larger SHARE of reducible error at medium difficulty
(raw "wins in the middle" is near-tautological). Compute ~1 GPU-h gen/model (k=1), <=3 GPU-h cross-encoder.

Non-obvious facts: each ManyIFEval task allows exactly 10 of 15 types; 7 types are universal (216 tasks), number_paragraphs
only 57 tasks, english_capital 59. Betty B200 gen ~24k tok/s Llama, ~19k Qwen (docs/pilot_report_betty.md); MPS features
0.19 s/prompt.

**Why:** strongest replicated result is Llama rule x task; old data has only 3 tasks per rule config. See
[[rule-task-interaction-pilot]], [[pilot-working-rules]].
**How to apply:** after approval, write code/build.py, generate.py, sbatch, stage.sh modelled on pilots/distractors/.
