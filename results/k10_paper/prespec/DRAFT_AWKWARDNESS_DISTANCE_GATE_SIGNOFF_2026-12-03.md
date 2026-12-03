# DRAFT — Awkwardness distances and reliability gate: check for sign-off

| | |
|---|---|
| Status | **Signed off by the owner on 2026-12-03 (all three items in section 6).** Applied to the draft prespec (9.3, 9.5, 9.6 W6, 12, 13) and to the code (section 5; 9 synthetic tests pass). Originally a draft for sign-off. Written 2026-12-03, before any rule-free response exists. The rule-free generation jobs (11544865 / 11544867 / 11544870) were still PENDING on Betty at 2026-12-03. Nothing here reads a rule-bearing response, label, feature or prediction. |
| Settles | The two items that section 12 of `DRAFT_DIFFICULTY_TEST_PRESPEC_2026-12-02.md` leaves open "before the rule-free responses are scored": the per-type distances (section 9.3) and the reliability gate (section 9.5). |
| On approval | The accepted text replaces sections 9.3 and 9.5 of the draft prespec. The code changes in section 5 are made and tested **before** `score.py` is run on real rule-free responses. |

---

## 1. What was checked

1. **Each type's distance against its frozen checker**: same quantity, same threshold, the same pass/fail boundary, and how edge cases behave (code: `pilots/difficulty_rulefree/code/measures.py` against `src/mife/difficulty/checkers.py`, difficulty branch).
2. **Whether each distance can carry signal in this design.** Awkwardness enters the analysis only after double-centring within each pool's 3 tasks × 10 rules table. So a rule's awkwardness matters only through how it **differs across the three step levels of one scenario**.
3. **The gate**: its construction (`gate.py`), its threshold, and what happens in edge cases.

## 2. The distances, type by type

The catalog levels are from `configs/difficulty/rule_levels_final.yaml`. "Floor risk" is my expectation of how often rule-free text shows none of the feature at all. It is a judgement, not data; section 3 replaces it with measured values before freezing.

| Type | Checker passes if | Levels (easy / medium / hard) | Distance d | Edge cases (checked in the code) | Floor risk in rule-free text |
|---|---|---|---|---|---|
| `unique_words` | q ≥ n different words | 100 / 160 / 200 | log(n+½) − log(q+½) | none; grows with response length (see 2.3) | low |
| `conjunctions` | q ≥ n different conjunctions | 2 / 4 / 6 | same | none | low |
| `longest_word` | q ≤ n letters | 12 / 9 / 8 | log(q+½) − log(n+½) | empty text: q = 0, passes, as the checker does | low |
| `no_consecutive_initial` | no adjacent pair in scope shares a first letter | first 1 / 2 / 3 sentences | share of adjacent pairs that share a first letter | words are lowercased (as in the checker); one word → 0 (pass); no words → 1 (fail) | low (but the share is small and similar across tasks) |
| `questions` | q ≥ n sentences ending "?" | 1 / 3 / 8 | log form | q = 0 → largest distance | medium |
| `exclamations` | q ≥ n sentences ending "!" | 1 / 3 / 8 | log form | same | high |
| `semicolons` | q ≥ n sentences with ";" | 1 / 3 / 8 | log form | same | high |
| `parentheticals` | q ≥ n asides with a word | 1 / 6 / 9 | log form | nested count, as in the checker | medium–high |
| `distinct_emoji` | q ≥ n different emoji | 2 / 10 / 14 | log form | same | high |
| `markdown_table` | q ≥ n data rows | 4 / 9 / 12 | log form | no table → q = 0 | high |
| `postscript` | last paragraph starts "P.S." and q ≥ n words | 10 / 70 / 100 | log form | no P.S. → q = 0, the same distance as an empty P.S. | high |
| `divider_lines` | every required gap holds a divider | first gap / first two / every paragraph | share of required gaps without a divider | < 2 paragraphs → 1 (fail); first two gaps required but only 1 exists → judged on the gaps that exist, **as the checker does** | high (no dividers → 1) |

### 2.1 Agreement with the checkers: passes
- d ≤ 0 exactly when the checker passes. This holds by construction, and it was confirmed on 320 pool rules × 20 synthetic texts and on 66,472 real TRAIN rule checks (`results/difficulty/rulefree/crosscheck.json`). `score.py` stops on any mismatch, so it is checked again on every rule-free row.
- The divider and initial-letter edge cases follow the checker exactly, including the less obvious ones in the table.

### 2.2 The log scale: keep it
For count rules, going from 0 to 1 occurrence moves d by about 1.1, while going from 13 to 14 moves it by 0.07. That reflects how these features behave (the hard part is producing the feature at all), and z-scoring within type puts all types on one scale. A_bin (logit of the pass rate) stays in W6 as the check that the choice does not matter.

### 2.3 Length-sensitive types: keep, and say so
`unique_words`, and to a lesser degree `conjunctions` and `parentheticals`, depend on response length. Longer step-20 answers sit closer to compliance. After double-centring, only the part specific to the rule remains (for example, "the long task helps `unique_words` more than it helps the other rules"). That is awkwardness as defined (how far the model's natural answer to this task is from this rule), not an artefact. The paper should state it.

### 2.4 The real problem: rules at the floor carry no signal and add noise
For a rare feature (emoji, P.S., tables, dividers, and likely exclamations and semicolons), all 60 rule-free responses of a scenario may lack it. A_cont is then **identical across the scenario's three tasks**.
- **No signal.** Such a rule has no across-task variation, so it cannot tell the probe anything about this rule–task fit. This is K10's quotation problem in another form. The draft's sentence "every type has a continuous measure, so there is no 'measurable types' variant" is therefore too strong: a continuous measure stuck at its floor measures nothing.
- **Noise.** Double-centring does not send a constant row to 0. It sends it to (grand mean − task mean), a copy of the other rules' task deviations. In W1 and in the gate, these cells add a mirrored signal that is not about this rule.

## 3. Proposed rules for floor rules (new; fixed before scoring)

- **F1 Floor instance.** A rule instance is *at floor* in a model if its full-sample A_cont is exactly equal across its pool's three tasks. This happens only when no rule-free response to any of the three tasks moves the quantity. The definition is the same for every type, uses rule-free text only, and needs no threshold.
- **F2 Floor instances contribute nothing.** Their double-centred awkwardness r_A is set to 0, in both halves for the gate and in every awkwardness analysis (W1–W9, 9.7). Double-centring itself is unchanged for the observed rates and the predictors.
- **F3 Report floor shares.** Per model and type: the share of rule-free responses with q = 0 (count rules) or share = 1 (dividers), and the share of TRAIN rule instances at floor. This is computed when the responses are scored, before freezing, and is descriptive.
- **F4 Measurable-type variant restored, as robustness only.** A type is *measurable* in a model if at most half of its TRAIN rule instances are at floor. W6 adds "W1 on measurable types only". The primary W1 stays on all types, with floor instances at 0, so the primary test does not depend on a threshold chosen from data.

## 4. The reliability gate

### 4.1 Construction: correct, with one change
`gate.py` follows section 9.5:
- even/odd halves of each task's 20 responses;
- each half z-scored within type with the full-sample TRAIN constants;
- double-centred within each TRAIN pool's 3 × 10 table;
- the split-half correlation pooled over cells, stepped up by Spearman–Brown to the full 20 responses;
- per model, TRAIN pools only, with per-type values reported beside it.

A negative split-half correlation gives a negative Spearman–Brown value and fails, as it should.

**Change (from F2):** the correlation is computed on non-floor instances only. Otherwise the mirrored floor cells, which have the same structure in both halves, can push the reliability up without any rule-specific signal.

### 4.2 Threshold: keep 0.70, add a minimum size
- **0.70 stays.** At reliability 0.70, a correlation with awkwardness is attenuated by about √0.70 ≈ 0.84, which is acceptable for a test of shared predictive information. K10, with three different tasks per pool, reached 0.94–0.97. Here the three tasks are one scenario at different step counts, so lower reliability is expected and the gate may fail. That is exactly what the gate is for, and its consequence is already fixed: W1 is not tested in that model, which is reported as "not measurable in this design".
- **New minimum:** the gate also requires **at least 60 non-floor TRAIN rule instances** (180 cells, 30% of the 200) in that model. Below that, awkwardness is "not measurable" whatever the correlation, because a reliability on a handful of rules is not informative.

### 4.3 What the gate does not decide
It does not choose types, distances or thresholds after the fact. Per-type reliabilities are reported (W7) but never used to drop a type from the primary W1.

## 5. Code changes if approved (before real scoring)

| File | Change | Test |
|---|---|---|
| `pilots/difficulty_rulefree/code/score.py` | add per-type floor shares to `<model>_score_summary.json` (F3) | synthetic responses with planted absent features |
| `pilots/difficulty_rulefree/code/gate.py` | flag floor instances (F1); correlate non-floor instances only; check the 60-instance minimum; write the floor table | synthetic cells: a planted floor type must not change the reliability; fewer than 60 non-floor instances must fail the gate |
| the future awkwardness analysis module (section 13 of the draft prespec) | r_A = 0 for floor instances (F2); a measurable-type variant (F4) | planted floor type gives β ≈ 0 and leaves W1 unchanged |
| `DRAFT_DIFFICULTY_TEST_PRESPEC_2026-12-02.md` | 9.3: replace "no measurable types variant" with F1–F4; 9.5: the non-floor correlation and the 60-instance minimum; 9.6 W6: add the measurable-type variant; section 12: close the open awkwardness item | — |

## 6. For sign-off

1. The distance table in section 2 as is (log form for counts, share for scope rules, checker-exact edge cases).
2. Floor rules F1–F4.
3. Gate: keep 0.70; correlate non-floor instances; minimum 60 non-floor TRAIN instances.
