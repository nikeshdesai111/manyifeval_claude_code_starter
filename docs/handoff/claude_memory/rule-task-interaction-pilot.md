---
name: rule-task-interaction-pilot
description: 2026-11-25 planned test: probes capture which tasks make a model fail a rule (Llama confirmed on TEST; Qwen not on TRAIN)
metadata:
  type: project
  modified: 2026-11-25T21:13:38.276Z
---

2026-11-25 planned (pre-registered) pilot, pilots/rule_task_interaction/ in the Documents repo copy and in project files.
Design: stratum = (config_id, rule_id) = same rule + same configuration, only the group's 3 tasks differ; conditional
(noncentral hypergeometric) likelihood scores only the task-driven part. Types chosen on TRAIN labels only (RMS within-group
task SD >= 0.10, >=1,000 violations, >=10 groups): Llama 10 types, Qwen 5.

Results: Llama TRAIN dNLL(B2->H2) +0.82 [+0.25,+1.34]; TEST confirmed +1.05 [+0.20,+2.08] (perm p 0.027). Qwen TRAIN +0.31
[-0.08,+0.74], so no TEST run. B2 has ~no task info on TRAIN (cross-task AUROC 0.51, slope 0.06). Caveats: on TEST raw B2 does
carry task signal (AUROC 0.63); with raw beta the H2 TEST gain crosses 0, A2 (RCAP) is robust under all variants; task-component
calibration (ECE) not better; gain concentrated in bullets, placeholders, no_comma, english_capital.

Round 2 (2026-11-25 22:00 UTC): task-aware text baselines (explicit task x rule interaction, boosted trees) stay near
chance; H2 beats the interaction model on TEST (pre-registered T1, dNLL +1.10 [+0.22,+2.17]). BUT cross-model control: Qwen's
states predict Llama's task-level failures as well as Llama's own, so frame as "LLM reading of task+rule", not self-knowledge.
On TEST no AUROC gap is significant (~+0.03-0.04); T2 (no caps) +0.89 [-0.01,+1.75] not confirmed; T3 Qwen all types not confirmed.
No HF access from the cloud container, so no new LLM/cross-encoder baseline was possible.

Round 4 (2026-11-26, post hoc): Qwen on its 4 highest-variance types (number_words, capital_word_frequency, number_bullet_lists,
english_capital): no NLL/Brier gain anywhere (pooled H2 TRAIN +0.16 [-0.16,+0.55], TEST -0.22). AUROC 'gains' come from B2 ranking
tasks backwards (B2 AUROC 0.40 pooled TEST), probes ~0.5. Code four_rules_qwen.py, table four_rules_qwen.csv.

**Why:** answers Nicky's "do probes capture rule x task interaction better than the baseline" question. See [[probe-signal-pilots]], [[pilot-working-rules]].
**How to apply:** reuse code/cond.py (Strata class, Newton fit) for any within-stratum task analysis; frame within-model.
