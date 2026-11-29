---
name: difficulty-band-pilot
description: 2026-11-26 result: probe-minus-B2 gain is NOT larger at medium rule x task difficulty (TRAIN, pre-specified; TEST not run)
metadata:
  type: project
  modified: 2026-11-26T03:51:15.966Z
---

pilots/difficulty_band/ (project files + Documents repo copy). PRESPEC.md frozen 03:16 UTC 2026-11-26 before gaps.
Primary difficulty D1 = violation rate of same rule on same task over the group's other configurations (leave prompt out).
Primary stat: H2-B2 within-type AUROC, medium (10-90%) minus outside, group bootstrap.

Result (S3 TRAIN): not supported in either model. Llama +0.039 [-0.002,+0.073]; lead grows monotonically with difficulty
(easy +0.018, medium +0.050, hard +0.065), not inverted-U. Qwen flat (-0.061 [-0.141,+0.019]); Qwen relative-NLL gain is
larger OUTSIDE medium. TEST not run (prespec requires TRAIN support).

Key methodological point: banding on B2's own prediction (or on (B2+H2)/2) manufactures an inverted U (range restriction);
use neutral difficulty measures for the controlled-difficulty dataset design.

**Why:** Nicky's hypothesis that probes win mainly at medium difficulty; previews the new controlled-difficulty dataset.
**How to apply:** don't re-run with predictor-defined bands; see [[load-position-pilot]], [[probe-signal-pilots]], [[pilot-working-rules]].

Post-hoc follow-ups (TRAIN, 2026-11-26): rule x task edge (within-stratum method) is concentrated in the medium band for
Llama (cross-task AUROC +0.109 [+0.065,+0.153] vs easy +0.031 ns), not for Qwen (medium +0.065, easy +0.044). Inside the
medium band the lead SHRINKS with k (Llama H2 -0.026/rule), no position trend, no companion-rule effect (14/216 ~ chance).
TEST (prespec_test_rti_bands.md, Nicky approved): Llama medium-easy rule x task AUROC edge REVERSED -0.113 [-0.205,-0.016]
(easy +0.138, medium +0.025). Qwen secondary medium>easy but B2 below chance there. Don't claim medium-band concentration.
