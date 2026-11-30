# Amendment: main-build task writing and judging (2026-11-30, recorded before main writing)

Decided by Nicky / coordinator on 2026-11-30 (deadline: Betty submission by noon ET). Supersedes the GPT-5.5 task-judge
gate of the draft plan (docs/amendment_main_build_2026-11-29.md) for the 32 main seeds only.

## Why
- No cheap judge reproduced GPT-5.5's structural decisions (gate: agreement >= 85% and <= 10% of GPT-5.5 rejects
  accepted): gpt-oss-120b low 57% / 77%, high 56% / 16 of 16 (stopped), DeepSeek V3.2 50% / 75%, Qwen3-235B 52% / 78%;
  local Qwen3-30B few-shot + decomposed 59% / 26% (6 of 18 held-out requests; stopped).
  (results/difficulty/judge_validation_*.json, judge_audit_cost.md, lj_qwen30b_fewdec.json)
- GPT-5.5 judging of everything ($24-38) is beyond the $10 cap.
- The task-strength test found no effect of task level on rule violation for either mechanism
  (results/difficulty/taskstrength_v2_analysis.json), so task level is a designed, reported factor, not a validated one.

## Rule (task_levels_v2m = task_levels_v2b except the gate)
- Writer: Claude Haiku 5.5 (configs/difficulty/openrouter_main.yaml); same prompts, mechanisms, designed counts
  (distractors 0/4/8, reasoning 1/3/5) and 240-word +-10% length band as v2b.
- Gate (code): length band; equal sentence counts across the three distractor versions; keyword screen; the writer's
  own labelled distractor / step lists have exactly the designed count.
- Gate (judge, DeepSeek V3.2): validity checks only, where cheap judges agreed with GPT-5.5 at 88-100%:
  same_concept_and_answer, distractors_do_not_change_answer, no_rules_or_formatting, answerability_unchanged,
  facts_shared_across_levels.
- Recorded, not gated: level_matches_definition, count_correct, steps_dependent_and_not_skippable,
  only_intended_mechanism (the judge's verdicts are kept in every tasks.json).
- Up to 3 rewrites per mechanism with the failure reasons, as before. A seed that still fails is replaced by the
  existing rule (next-ranked candidate, same cell, unused user, cosine < 0.85), logged in
  configs/difficulty/seed_replacements_main.yaml; seeds file data/difficulty/seeds_main.parquet (copy of seeds.parquet).
- Audit (non-blocking): after writing, GPT-5.5 (p4_task_judge_v2b, effort low) re-judges a seeded random 15% of
  accepted seeds; reported as level fidelity per mechanism x level. It does not change the build.
- Pool compatibility judge: DeepSeek V3.2, same prompt (p5) and redraw policy.
- Spend cap: $10 total (account credit at start: $4.34).
