---
name: letter-freq-check
description: 2026-11-25 validity check of the probe's letter_frequency gain vs a baseline given explicit rule features (pilots/letter_freq_check/)
metadata:
  type: project
  modified: 2026-11-25T21:15:09.847Z
---

Done 2026-11-25 (Nicky approved TRAIN + TEST). Files: pilots/letter_freq_check/ in project files AND in the Documents repo copy.
Pre-spec frozen 21:14 UTC: prespec_test_letter_freq.md (primary = per-model NLL gap AUG_B2 -> AUG_RCAP; "genuine" needs CI>0 and >=50% of raw B2->RCAP gap).

TRAIN finding (S3 grouped CV, 29 rules, one letter_frequency rule per group): the saved heads are badly miscalibrated on
letter_frequency out of group (NLL ~0.87, cal slope ~0.2-0.3; B2 AUROC on "at least" rules 0.18, i.e. inverted).
Explicit features alone (relation, N, natural letter count) give NLL ~0.17, AUROC 0.98. Probe adds little once both get
those features (Llama +0.03 NLL, CI incl 0; Qwen +0.02); within-rule AUROC shows no probe advantage. So the raw A2 gain is
mostly between-rule "reading the rule" from a very poor B2 base. TEST (12 LF groups, 4 at least / 8 less than) CONFIRMED 'explained by rule reading' in both models: raw B2->RCAP NLL +0.34 (Llama) / +0.20 (Qwen), augmented +0.029 [-0.007,+0.094] / +0.006 [+0.002,+0.011] (8% / 3% of raw). TEST 'at least' rules have 1 violation in 69,840 outcomes, so only 'less than' is informative there.

**Why:** coordinator found letter_frequency carries most of the A2-over-B2 gain ([[probe-signal-pilots]]).
**How to apply:** treat letter_frequency gains as rule-reading unless shown otherwise; see TEST result in the pilot README.
