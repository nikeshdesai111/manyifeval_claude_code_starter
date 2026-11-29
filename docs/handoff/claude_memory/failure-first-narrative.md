---
name: failure-first-narrative
description: 2026-11-26 doc ranking every pilot direction; Nicky's framing that failure must be shown before probe-vs-baseline tests
metadata:
  type: project
  modified: 2026-11-26T04:52:47.772Z
---

2026-11-26: Nicky (for the professor) wants the project framed "failure first": show where models break rules,
then test probes vs baselines only inside those failure regimes. Ranking doc (Claude Doc):
https://claude.ai/artifact/CCsWqqei2yd6R4JbBWMBo8 ("Failure first: ranking every direction tried").

Ranking given: 1 rule x task grid (queued), 2 rule x task interaction (Llama TEST confirmed), 3 small models, 4 distractors,
5 format family (TEST both, small), 6 named modes (Qwen quotes confirmed, Llama bullets not), 7 botched, 8 medium band,
9 load/position, 10 forgotten vs attempted, 11 label cleanup (check), 12 letter_frequency (artifact).
Format-family TEST numbers: Llama +0.035 [+0.007,+0.068], Qwen +0.027 [+0.005,+0.054] AUROC (pilots/slice_search/tables/test_family.csv).

**Why:** the professor said the project lacks motivation; pooled probe gains are small because most outcomes are fixed.
**How to apply:** when grid/small-model/distractor results land, update the doc's ranking and lead with the failure check.
See [[rule-task-grid-pilot]], [[rule-task-interaction-pilot]], [[probe-signal-pilots]].
