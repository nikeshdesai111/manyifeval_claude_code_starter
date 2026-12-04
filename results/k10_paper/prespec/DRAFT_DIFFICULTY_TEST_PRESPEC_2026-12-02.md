# DRAFT — Difficulty dataset: TEST pre-specification (for owner review, not frozen)

| | |
|---|---|
| Status | **Draft for review.** Not frozen, not hashed, unlocks nothing. Written 2026-12-02, before any difficulty TRAIN or TEST label, feature or prediction was read. Revised the same day after a review: precise estimands, two Holm families, results plan, decision tree, TRAIN-first checklist (sections 5, 7, 12–16). Revised 2026-12-03 after the TRAIN run (owner decision): D4 / D6 stacking is one model over all rule types, and D6 is secondary (`DRAFT_STACKING_CHANGE_2026-12-03.md`). Full TRAIN run 2026-12-03 (P1–P12, D1–D7, W1–W7, 9.7, robustness, secondary): `results/difficulty/probe/RESULTS_TRAIN.md` (difficulty branch). |
| Becomes | `results/difficulty/prespec/DIFFICULTY_TEST_PRESPEC.md` in the difficulty worktree (branch `difficulty-dataset`), with its `.sha256`, only on the owner's decision. The TEST loaders refuse until that file exists with a matching hash **and** the owner has said "go". |
| Includes unchanged | `results/k10_paper/prespec/CONFIRMATION_difficulty_2026-12-02.md` (sha256 d3e12631…) and its amendment `CONFIRMATION_difficulty_AMENDMENT_2026-12-02.md`. Nothing in them changes. |
| Decisions | Settled and still-open decisions are listed in section 12. |

---

## 1. What this dataset is for

K10 found that a rule's violation risk depends on its position, the number of rules, its companions and the task, and that a probe on the model's pre-generation hidden state (H2) predicts which rules break, and how risk shifts, better than strong text baselines (B2). Most of those findings were exploratory (chosen after K10's TEST was opened). The difficulty dataset has two jobs:

1. **Confirm.** Re-test K10's general claims, under rules fixed before any data, on new rule types and new tasks.
2. **Explain with difficulty.** Here, unlike K10, both **rule difficulty** (easy / medium / hard within each rule type) and **task difficulty** (2 / 12 / 20 dependent reasoning steps in the same scenario) are designed. That allows questions K10 could not ask:
   - **Q-A Does difficulty change violations?** Rule level, step level, and their interaction.
   - **Q-B Does the probe's advantage vary with difficulty?** Is H2's gain over B2 larger or smaller for hard rules and hard tasks?
   - **Q-C Does the probe's advantage come from knowing difficulty?** If the baseline is told the designed difficulty, how much of the probe's edge disappears?
   - **Q-D Does the probe track what difficulty does?** When only the task's step count changes, does H2 anticipate the change in each rule's risk better than B2? Is that edge in the part shared by all rules (task difficulty) or the rule-specific part (rule–task fit)?
   - **Q-E Does the model's state encode difficulty?** Can the designed level be read from the hidden state better than from the text?
   - **Q-F Awkwardness.** Re-test K10's finding that part of the probe's task advantage is shared with awkwardness (how far a rule is from what the model writes for that task anyway), with the corrected overlap measure fixed in advance, and measure how awkwardness and difficulty share the probe's edge (section 9).

A reminder from K10 that shapes the design: K10's task analyses of the probe used the task × rule interaction, which removes every task's and every rule's average first. **Difficulty could not explain anything there by construction.** Here every step-level analysis of the probe is run on the raw shift **and** separately on its shared part and its rule-specific part (section 7, D5).

---

## 2. The dataset, and how it differs from K10

Facts from `docs/handoff/HANDOFF_difficulty_steps_2026-12-01.md`, `docs/amendment_main_build_steps_2026-12-01.md` and `results/difficulty/main_build_steps/*_design_summary.json` (difficulty branch).

| | K10 | Difficulty dataset |
|---|---|---|
| Groups (pools) | 72: 50 TRAIN / 22 TEST | 32 seed scenarios (8 domains × 4 task types): **20 TRAIN / 12 TEST** |
| Tasks per pool | 3 different tasks from 3 task families | **3 versions of one scenario** at 2 / 12 / 20 dependent steps (`s02`, `s12`, `s20`), same final answer, length within 8.2% |
| Rules | 15 IFEval types; 10 exact rules per pool | 12 new types (catalog `rule_levels_final.yaml`, sha256 339d5b54…), each at **easy / medium / hard**; 10 rules per pool, one instance per type, at most 2 per category; every pool has 3 / 3 / 4 rules across the three levels |
| Rule level vs rule type | — | Within a pool each type appears at one level; across pools the level of a type varies. TEST pools per type × level: 2–4 |
| Prompt structure | 10 cyclic chains + full pool, COA orderings, 2,500 configurations per task | identical |
| Prompts | — | 240,000 main (150,000 TRAIN / 90,000 TEST) + 333,000 TEST expansion (all 1,023 subsets, 2k Williams orders, extra k = 2–8) |
| Models, decoding | Llama-3.1-8B, Gemma-2-2B, Gemma-2-9B; 5 samples; T = 0.6, top-p 0.9; 2,048 new tokens | identical; Gemma stops at token 107 (`<end_of_turn>`) |
| Verification | official ManyIFEval verifiers | frozen checkers `difficulty-checkers-v1`; Gemma text cut at `<end_of_turn>` and flagged |
| Predictors | B1, B2, H1, H2, B1+H, B2+H (attention removed 2026-12-02) | identical recipe (`recipe_difficulty.yaml` = K10 recipe; folds 5 × 4 groups) |

Consequences that the analyses must respect:

- **Step level is the cleanest manipulation**: within a pool, the same rule configuration appears under all three step levels, so every step contrast is paired on the exact configuration.
- **Rule level is randomised across pools within each type**, not within a pool. Rule-level effects are therefore estimated within type, across pools (type fixed effects), and rest on few pools per type × level. No per type × level tests (section 9).
- **12 TEST pools.** The percentile bootstrap undercovers; the primary interval is the delete-one-pool jackknife-t with 11 df (as in the confirmation spec).
- **Step strength is weak.** In the pre-registered step pilot, s20 − s02 = +3.26 pts [90% CI 1.58, 4.67], below the pilot's own 5-pt gate (Llama +6.7, Gemma-9B +3.8, Gemma-2B −1.3; Gemma-2B at the accuracy floor, 1–5% correct). Raw violation s02 → s20 rose more for harder rules (easy 33.4 → 34.3, medium 45.5 → 49.2, hard 49.9 → 55.0). Step claims are therefore reported per model and are not required in all three.

- **What K10 already shows for these analyses** (`pilots/k10_task_extras/RESULTS.md`, 2026-12-02; exploratory, or TRAIN-only pilot):
  - **The probe's task edge is in both parts.** H2 removes about as much of B2's noise-free error on the part shared by all rules (21% / 11% / 15% on K10 TEST) as on the rule-specific part (22% / 14% / 19%). D5a and D5b are therefore both live questions here.
  - **Empirical difficulty (TRAIN-only pilot)** shares about half or more of the probe's edge on the shared part (overlap 0.48 / 0.74 / 0.57) and about a third on who breaks which rule (0.27 / 0.33 / 0.35). Designed difficulty (D6, secondary) is expected to share less, since outcome-based difficulty absorbs everything else that makes a task hard.
  - **Power:** the probe's absolute edge on the shared part is small (about 0.5–0.8 ×10⁻³ MSE on K10 TRAIN), so D5a on 12 pools may be underpowered; its reading stays per model.
  - **Awkwardness from the hidden state** (K10 "test c", the analogue of W8): the hidden state decodes more of it than the text (TEST R² difference +0.08 / +0.04 / +0.06; above 0 for Llama and, just, Gemma-2B). In K10 the ridge penalty grid had to be widened to 10⁹; W8 uses that grid from the start.

---

## 3. Procedure and the sealed TEST set

0. **Awkwardness inputs (section 9).** Rule-free responses are generated and scored for all 96 tasks, and the reliability gate is evaluated, before freezing. This reads no outcome.
1. **TRAIN first.** Every analysis below is implemented and run on the 20 TRAIN pools (out-of-fold predictions, 5 folds of 4 groups) to check code and estimate effect sizes. TRAIN results may inform only code correctness and the wording of expectations, never a test, threshold, control or variant choice after this spec is frozen.
2. **Freeze.** Owner approves this file; it is copied to the difficulty worktree with its sha256; predictors are refitted on all 20 TRAIN pools and frozen (`cv.freeze`, hashes recorded).
3. **"Go".** Only then are TEST features decoded, TEST labels verified (`verifymain --steps --split test`, `--test-expansion`) and TEST analyses run, with no code change between TRAIN and TEST.
4. **Every result is reported**, whatever its outcome, with TRAIN (out of fold) beside TEST. Any later change is a dated deviation in `CHANGES.md` and the difficulty session log.

---

## 4. Predictors

| Predictor | Content | Status |
|---|---|---|
| S | structure (k, position, companion counts per type, token counts, distance to final token) | as K10 |
| B1 = S + P | + frozen BGE-M3 prompt embedding | as K10 |
| B2 = S + P + R | + rule embedding | as K10 |
| H1 = S + H | hidden state replaces the prompt embedding (layer chosen by CV) | as K10 |
| H2 = S + R + H | + rule embedding | as K10 |
| B1+H, B2+H | baseline frozen, hidden state added (incremental rule) | as K10 |
| REF_design | S + one-hot step level + one-hot rule level | already in the carried-over code; a reference, not a comparison |
| **B2c, H2c; B2+D, H2+D** | **Recalibrated, and recalibrated plus designed difficulty**: one logistic regression per model over all rule types, on the predictor's logit (B2c, H2c), plus one-hot step level, one-hot rule level and their product (B2+D, H2+D); fitted out of fold on TRAIN (5 folds), coefficients fitted on all TRAIN pools applied unchanged to TEST (section 7, D4) | **new** (post hoc stacking; no change to the recorded recipe; owner decisions 2026-12-02 and 2026-12-03: per-type stacking, as first specified, was worse out of fold than no stacking in every model, `DRAFT_STACKING_CHANGE_2026-12-03.md`) |
| B2+W, H2+W; B2+D+W, H2+D+W | B2 or H2 plus awkwardness W (and designed difficulty): per-type stacking on the double-centred residuals (section 9.6) and, for Evaluation 1, W as a covariate in the logistic stacking of B2c / H2c (one model over all types; section 9.7) | new; W1 needs the rule-free generation and the reliability gate (section 9) |

Comparisons: **#1 B1 → H1 and #2 B2 → H2 primary; #5 B1 → B1+H and #6 B2 → B2+H secondary** (as amended 2026-12-02). New comparison **#D H2c vs B2+D** (does the probe beat a baseline that knows the designed difficulty? section 7, D4).

The carried-over code still contains the attention predictors (A2, B2+A, B2+H+A, comparisons #3, #4, #7, #8). They are not fitted for reporting and not shown, per the 2026-12-02 owner decision.

---

## 5. Inference conventions (all parts)

- **Resampling unit:** the pool (seed scenario). **Primary interval:** delete-one-pool jackknife-t, 11 df on TEST (19 on TRAIN). The paired pool bootstrap (B = 10,000, seed 20261203, 95% percentile) is reported beside it.
- **Weights:** the frozen K10 hierarchies for each carried-over statistic (equal per k or transition, then pool, task, context). New statistics state their weights below; by default equal per k, then pool, then step level, then configuration.
- **Noise:** binomial sampling noise removed exactly as in the K10 decompositions (σ̂² = p(1 − p)/(n − 1) per rate; noise of a difference = sum of noises).
- **Tests and p-values:** each test statistic T has a jackknife standard error; t = T / SE, compared with t on 11 df (TEST) or 19 df (TRAIN). The **95% interval** is T ± t₀.₉₇₅ · SE. The p-value is always **two-sided**. A directional test (D1, D2, D3, D4, D5a, D5b, W1; and D6, secondary) passes only if its estimate is in the stated direction **and** its (Holm-adjusted) p < 0.05. Unadjusted, that is the same as "95% interval above 0", the rule the confirmation spec uses. D7 has no predicted direction: it passes if its adjusted p < 0.05.
- **Families and multiplicity** (Holm at 0.05 within each family, across tests × models):
  - **Confirmation family** P1–P12 (the primary family of the confirmation spec; section 6 here): unchanged.
  - **Difficulty family M, manipulation checks** D1, D2, D3: 3 tests × 3 models = 9.
  - **Difficulty family E, the probe's edge and difficulty** D4, D5a, D5b, D7 and W1 (section 9.6): 5 tests × 3 models = 15, fewer if W1 is gated out in a model. D6 was moved to secondary on 2026-12-03 (owner decision, after TRAIN; listed in the section 16 change list): on TRAIN the designed levels add no out-of-fold information to B2 or H2, so its share cannot reach its intended reading.
  - Everything else is secondary: unadjusted, labelled pointwise.
  - *Why two families:* they answer different questions (does difficulty change behaviour; does difficulty explain the probe). Holm over all 24 tests would demand t > 4.0 on 11 df for the first rejection, which the K10 effect sizes do not reach for most difficulty tests. The split was fixed before any data; the single 24-test family is reported beside it (section 12, decision 1).
- **Gating** (fixed now; a gated-out test is still computed and reported, labelled "not interpreted", and stays in its Holm family so the correction does not depend on outcomes):
  - D3, D4, D6 and D7 are interpreted in a model only if **D1** passes there (they need rule difficulty to matter).
  - D3 and D5 are interpreted only if **D2** passes there (they need step difficulty to matter).
  - W1 is **tested** in a model only if awkwardness passes its reliability gate there (section 9.5). The gate uses rule-free responses only, so dropping W1 from family E does not depend on outcomes.
- **Wording:** "confirmed" = passes in all three models; "partly confirmed" = one or two. Step-level claims are reported per model (section 2).
- **Predictive, not causal:** the designed levels make the effect of difficulty on violations causal (randomised within type, crossed within scenario). Statements about where the probe's advantage comes from are about what its predictions carry, not about mechanism.

---

## 6. Part I — Carried over unchanged (confirmation of K10)

Run exactly as frozen in the confirmation spec (code reused, only dataset paths changed). Listed here for completeness.

| # | K10 claim re-tested | Statistic | Passes if |
|---|---|---|---|
| P1 | Last rule riskier than the middle rules | last − middle, pooled k = 3..10 | interval above 0 |
| P2 | Probe predicts position shifts beyond baseline, type and risk, only the target moving | encompassing β H2 over B2, matched pairs k = 3..7 | interval above 0 |
| P3 | Same for ordering-averaged position, append, companion, task (here step) contrasts | β H2 over B2, per factor (4 tests) | interval above 0 |
| P4 | Every added rule raises the others' risk | subset-append middle-slot cost, steps 3 → 4 … 9 → 10 | all 7 intervals above 0 |
| P5 | Append trend direction per model | linear trend b | Llama b > 0; Gemma-2B b < 0; Gemma-9B reported |
| P6 | Companion effects mostly additive | share additive (point) | ≥ 0.70 |
| P7 | Task (step) effect is rule-specific | noise-corrected step × rule interaction RMS | interval above 0 |
| P8 | Ordering by the probe lowers violations and beats the baseline's ordering | Gain_H2; Gain_H2 − Gain_B2 | both above 0 |
| P9 | Failures close to independent within a response | variance ratio | 90% interval inside [0.90, 1.10] |
| P10 | The other rules' order is a factor the probe predicts | arrangement RMS; β H2 over B2 | both above 0 |
| P11 | Probe explains more noise-free variation than the baseline | R²true(H2) − R²true(B2), per factor (5) | above 0 |
| P12 | Probe beats the baseline on who breaks which rule | Evaluation 1 NLL reduction, #2 | above 0 |

Secondary, as frozen: S1 (arrangement − slot), S2 (position β with type × level cells), S3 (step dose-response and the (hard − easy) × (s20 − s02) interaction), S5 (share of the oracle gain). S4 was removed by the amendment.

Note on S3 and D3: S3 (frozen, secondary) is the simple interaction as the carried-over code computes it (`ev/levels.py`, `levels_step_matched.csv`): pool-level mean step shift of the hard rules minus that of the easy rules. Within a pool, hard and easy rules are of different types, so S3 mixes "harder" with "a different type". D3 below is the type-adjusted version of the same question and is the primary test. Both are reported. If they disagree in sign, D3 carries the claim and the disagreement is stated.

---

## 7. Part II — New: the difficulty families (primary: M = D1–D3; E = D4–D7 plus W1 in section 9)

For each test: the question, the data, the estimand, the pass rule. All tests are per model, in Holm families M (D1–D3) and E (D4–D7, W1) of section 5.

**Common data rules for D1–D7** (unless a test says otherwise):
- **Main build only.** The TEST expansion (extra subsets, Williams orders, k = 2–8) is not used, so TRAIN and TEST use the same kind of configurations and the same estimand. The expansion is used only where the frozen confirmation code uses it (section 13).
- **Unit:** the per-response, per-rule outcome. Predictions are TRAIN out of fold, and on TEST the frozen TRAIN fit.
- **Step contrasts** use s02 and s20 only (s12 is secondary, D-S11). By design every configuration appears at all three step levels in its pool. The analysis asserts this and drops none.
- **Rule level enters through fixed-effects regressions.** Each pool has one instance of each of its 10 types, at one level, so "hard minus easy" inside a pool compares different types. Every rule-level estimand below therefore holds **rule type fixed** (and pool or configuration fixed), so the level effect is learned from the same type at different levels in different pools. The level is randomised across pools within type, so this is unbiased. When a jackknife replicate leaves a type with no level variation, that type's rows only feed its fixed effect, and the fit stays defined. The analysis asserts that at least 8 types vary in level in every replicate, and reports the minimum.

### D1. Rule-difficulty manipulation check (Q-A; family M)
- **Question:** Is the same rule type broken more often at a harder level?
- **Data:** one value per (pool, rule): the rule's violation rate, averaged with equal weight over k, then configuration, then step level (all three step levels; all k).
- **Estimand:** β_hard in the least-squares fit y_{g,r} = α_type(r) + γ_g + β_med·[medium] + β_hard·[hard], with equal weight per (pool, rule). It is the hard − easy difference within type, in percentage points.
- **Passes if:** β_hard > 0 (section 5). Reported beside it: β_med; the linear trend (the same fit with level coded 0 / 1 / 2); the same fit on k = 1 rows only (the rule alone); and the unadjusted pool-level contrast (`levels_rule_contrast.csv`).

### D2. Task-difficulty (step) manipulation check (Q-A; family M)
- **Question:** Is the same configuration violated more at 20 steps than at 2?
- **Data:** matched task pairs (same pool, same ordered configuration, same target rule; only the step level differs), `ev/matches` task pairs, s20 vs s02.
- **Estimand:** mean of p(s20) − p(s02), equal weight per k, then (configuration, target) cell, then pool. This is the `s20-s02` / `all` row of `levels_step_matched.csv`.
- **Passes if:** > 0. s12 − s02 and s20 − s12 are secondary (the pilot was not monotone).

### D3. Rule level × step level (Q-A; the planned interaction; family M)
- **Question:** Does the longer task hurt hard rules more than easy rules of the same type?
- **Data:** the matched s20 − s02 shifts Δ_{c,r} of D2, one per (configuration, target rule).
- **Estimand:** β_hard in Δ_{c,r} = α_type(r) + δ_c + β_med·[medium] + β_hard·[hard], where δ_c is a fixed effect for each (pool, configuration), so only rules shown together in the same prompts are compared. Weights: equal per k, then configuration, within pool, and equal per pool.
- **Passes if:** β_hard > 0 (pilot direction, unadjusted: easy +0.9, medium +3.7, hard +5.1 pts). S3 is the unadjusted version (section 6 note).

### D4. Does the probe beat a baseline that knows the difficulty? (Q-C; family E)
- **Question:** If only the baseline is told the designed rule and step levels, does the probe still predict better who breaks which rule?
- **Recalibrated predictors** (post hoc stacking, section 4; all fitted by one logistic regression per model over all rule types on the response × rule outcomes, out of fold on TRAIN, with the all-TRAIN fit applied to TEST):
  - **B2c, H2c:** intercept + slope on the predictor's logit (recalibration only, no new information).
  - **B2+D, H2+D:** the same plus one-hot step level (2 terms), one-hot rule level (2 terms) and their product (4 terms).
- **Estimand:** NLL(B2+D) − NLL(H2c) on Evaluation 1, paired per response–rule outcome (> 0: the probe is better). Weights: equal per k, then pool, as for P12. Both sides are recalibrated per type, so the only difference is "probe hidden state" against "designed difficulty".
- **Why it matters:** rule texts state the parameter (for example the unique-word count: 100 easy, 160 medium), so B2 may already read difficulty. This test separates "the probe knows something" from "the probe read the number".
- **Passes if:** > 0. Reported beside it: H2+D vs B2+D, the probe's edge when both know the difficulty (the numerator of D6); and, as the "does the design add information" check, the out-of-fold NLL of B2, B2c, B2+D, H2, H2c and H2+D with the paired differences B2c − B2+D and H2c − H2+D (> 0: the design helps). On TRAIN these were ≤ 0 in every model, so there D4 ≈ B2c − H2c.

### D5. Where is the probe's step-level edge: difficulty or fit? (Q-D; family E)
Data: the matched s20 − s02 shifts of D2, k = 3..10 (as in K10 part A). For configuration c with J = k rules, observed Δ_{c,r} = p(s20, c, r) − p(s02, c, r), and each predictor's predicted shift. Both are split into:
- the **shared part** Δ̄_c = mean of Δ_{c,r} over the J rules of c (how much harder the long task is for every rule: task difficulty), and
- the **rule-specific part** Δ_{c,r} − Δ̄_c (which rules the long task hurts most: rule–task fit).

Binomial noise, with v = p̂(1 − p̂)/(n − 1) per rate, V_{c,r} = v(s20, c, r) + v(s02, c, r) and S_c = Σ_r V_{c,r}, outcomes treated as independent across rules within a response (as in K10; P9 checks it):
- the noise of the shared part is S_c / J²;
- the noise of the rule-specific part is (1 − 2/J)·V_{c,r} + S_c / J².

Statistic: the noise-free error that H2 removes relative to B2 = (MSE_B2 − MSE_H2) / (MSE_B2 − noise) on each part, with weights equal per k, then configuration (rule-specific: then rule), then pool, and components averaged over k before the ratio.
- **D5a (shared part) passes if** > 0.
- **D5b (rule-specific part) passes if** > 0.
- Reported beside them: the raw shift (both parts together), and the absolute MSE differences ×10⁻³ (K10's shared-part edge was small in absolute terms). Encompassing β on the raw shift is P3 (task).

### D6. How much of the probe's edge is designed difficulty? (Q-C; secondary since 2026-12-03)
- **Estimand (overlap share):** 1 − [NLL(B2+D) − NLL(H2+D)] / [NLL(B2c) − NLL(H2c)] on Evaluation 1, each NLL averaged over k (then pool) before the ratio, with the predictors of D4. This is the K10 awkwardness overlap measure. Difficulty is added to **both** predictors, so only the part of the edge that difficulty shares with the probe is counted. Adding it to the baseline only would also count difficulty's own predictive value, and K10's awkwardness analysis showed that this overstates the share.
- **Defined only if** the denominator is > 0 in that model on TRAIN and TEST. If NLL(B2c) ≤ NLL(H2c), D6 is reported as "undefined (no probe edge)", and counts as "no evidence".
- **Reported as** the estimate with its pointwise interval (secondary, no Holm adjustment); "designed difficulty accounts for part of the probe's edge" only if the interval is above 0. If B2c − B2+D and H2c − H2+D are both ≤ 0 (the design adds no information to either predictor, as on TRAIN), D6 is reported with that statement and not interpreted: a share near 0 or below 0 then reflects the design terms' estimation noise, not overlap.
- **Reading, not tested:** "most of the edge" if the point estimate is ≥ 0.50 and the lower bound > 0; "a minor part" if the upper bound is < 0.50. A share above 1 (difficulty makes the probe's remaining edge negative) is reported as is, without truncation. The same quantity on the step shifts is secondary (D-S7).

### D7. Does the probe's advantage vary with rule difficulty? (Q-B; family E)
- **Data:** the paired per-outcome NLL reduction of #2, NLL(B2) − NLL(H2), averaged per (pool, rule) with equal weight over k, then configuration, then step level.
- **Estimand:** β_hard in the D1 fixed-effects fit with this reduction as y: the hard − easy difference in the probe's advantage, within type.
- **Passes if:** two-sided adjusted p < 0.05. The direction is reported. Reported beside it: β_med, the linear trend, and the unadjusted pool-level contrast.

---

## 8. Part III — New, secondary (reported, not in a Holm family)

**Difficulty and the probe**
- **D-S1** Moderation by step level: #2 NLL reduction at s20 minus at s02.
- **D-S2** Encoding (Q-E): decode the designed rule level from the hidden state within each type (ordinal logistic, out of fold), compared with decoding it from the rule-text embedding; decode the step level from the hidden state within scenario, compared with the prompt embedding (task texts are length-matched within 8.2%).
- **D-S3** Dose-response in predictions: the slope of mean predicted risk across rule levels (and step levels) for each predictor, against the observed slope; a predictor whose slope matches the observed one tracks difficulty.
- **D-S4** Probe tracks the step effect: calibration slope of observed raw step shifts on H2's and on B2's predicted shifts, and the mean predicted vs observed step effect.
- **D-S5** Empirical difficulty: the overlap share (D6 form) with difficulty measured from outcomes instead of design. Task difficulty = the task's mean violation in its other configurations; rule difficulty = the rule's mean violation in its other configurations (leave-configuration-out within pool, so no outcome is predicted from itself); scaling constants from TRAIN only. Answers "how much of the edge is how hard the model actually found it".
- **D-S6** Joint attribution of designed difficulty and awkwardness: specified in section 9.7.
- **D-S7** The D6 overlap on raw step shifts and on their two parts.

**Difficulty and the K10 factors**
- **D-S8** Difficulty × crowding: (a) k = 10 − k = 1 change by rule level; (b) subset-append cost by the level of the **added** rule (does adding a hard rule raise the others' risk more than adding an easy one?).
- **D-S9** Difficulty × position: last − middle by rule level.
- **D-S10** Companion difficulty: in strict one-companion swaps, the target's shift against the level difference of the incoming and outgoing companion.
- **D-S11** Step contrasts s12 − s02 and s20 − s12; D3 at s12.

**Descriptive (no tests)**
- **D-S12** Violation by rule type × level and by step level (rates grid), per model.
- **D-S13** Not computed: task accuracy (whether the final answer is correct). The dataset's outcome is whether each rule is followed; task correctness is not analysed (owner decision 2026-12-02). The step manipulation is checked on rule violations (D2).
- **D-S14** Output length and 2,048-token truncation by rule level and step level.
- **D-S15** Step encompassing β with rule level in the cells (section 10, adapted table).

---

## 9. Part IV — Awkwardness (Q-F): re-test of the K10 result, fully specified

### 9.1 What it is and why it is here
K10 found, in an exploratory analysis, that part of the probe's advantage on the task × rule interaction is shared with **awkwardness**: how far following a rule is from what the model writes for that task anyway. With the corrected overlap measure (awkwardness added to both B2 and H2) it accounted for 16% / 25% / 16% of the edge on K10 TEST (17% / 25% / 31% measured from the other two models), most of the edge was not explained by it, and it did not cover quotation or title (`pilots/awkwardness/RESULTS_overlap.md`). This part re-tests that finding under rules fixed in advance, and measures how awkwardness and designed difficulty share the probe's edge.

Awkwardness is a property of a (model, task, exact rule) triple. It is computed only from responses generated **without any rules**, so it uses no rule-bearing response, label, feature or prediction.

### 9.2 Rule-free responses
- For each of the 96 tasks (32 scenarios × 3 step levels) and each model: **20 responses to the task text alone** (no rule header, no rules), with the same chat template, pinned weights and decoding as the main build (temperature 0.6, top-p 0.9, 2,048 new tokens; Gemma stops at token 107, and text is cut at the first literal `<end_of_turn>` exactly as in verification). 1,920 responses per model, 5,760 in all; seeds recorded.
- Generated on Betty (the submission needs the owner's OK) and scored on the Mac, for all 32 scenarios including TEST. Scoring a TEST task's rule-free responses reads no TEST label: the rule-bearing TEST responses stay unverified until "go".
- Must be generated and scored, and the reliability gate (9.5) evaluated, **before** this spec is frozen, so that any measurement problem is known in advance. Nothing in this step uses outcomes.
- **Implemented** on the difficulty branch in `pilots/difficulty_rulefree/` (build, measures, scoring, gate; run order in its README). The inputs are built and checked (`results/difficulty/rulefree_build/`, tasks sha256 50470a60…); generation reuses the main build's generator and Betty job unchanged. The distance agrees with the frozen checker on every one of 320 pool rules × 20 synthetic texts and on 66,472 rule checks of real TRAIN responses (`results/difficulty/rulefree/crosscheck.json`).

### 9.3 The measure, per rule type
For each rule-free response and each of the pool's 10 exact rules, the frozen checker (`difficulty-checkers-v1`) gives pass / fail, and the quantity below gives a **continuous distance to compliance** (larger = further from following the rule; continuous across the pass/fail boundary; 0 or below = compliant). Every quantity is the one the checker itself computes.

| Rule type | Checker passes if | Quantity q (from the checker) | Distance d |
|---|---|---|---|
| `unique_words` | q ≥ n | number of different words | log(n + 0.5) − log(q + 0.5) |
| `conjunctions` | q ≥ n | number of different conjunctions | log(n + 0.5) − log(q + 0.5) |
| `distinct_emoji` | q ≥ n | number of different emoji | log(n + 0.5) − log(q + 0.5) |
| `exclamations` | q ≥ n | sentences ending with "!" | log(n + 0.5) − log(q + 0.5) |
| `questions` | q ≥ n | sentences ending with "?" | log(n + 0.5) − log(q + 0.5) |
| `semicolons` | q ≥ n | sentences containing ";" | log(n + 0.5) − log(q + 0.5) |
| `parentheticals` | q ≥ n | parenthetical asides with a word (nested count) | log(n + 0.5) − log(q + 0.5) |
| `markdown_table` | q ≥ n | data rows of the largest markdown table (0 if none) | log(n + 0.5) − log(q + 0.5) |
| `postscript` | last paragraph starts with P.S. and q ≥ n | words in the P.S. (0 if there is none) | log(n + 0.5) − log(q + 0.5) |
| `longest_word` | q ≤ n | letters in the longest word | log(q + 0.5) − log(n + 0.5) |
| `no_consecutive_initial` | no two adjacent words in the scope share a first letter (fails if the scope has no words) | share of adjacent word pairs in the scope that share a first letter | q (0 if the scope has one word, 1 if it has none, matching the checker) |
| `divider_lines` | every required paragraph gap in the scope holds a divider line | share of required gaps without a divider | q (1 if fewer than 2 paragraphs) |

Per (model, task, exact rule), over the 20 responses:
- **A_cont** = mean distance d (primary); **A_bin** = logit(1 − c) with c = (passes + 0.5) / 21 (secondary).
- Each version is z-scored **within rule type**, using the mean and SD over TRAIN (task, exact rule) cells only; the same constants are applied to TEST.
- **A_cross** = the mean of the other two models' A_cont (robustness: awkwardness not built from the scored model's own samples).

Unlike K10, every type has a continuous measure, so there is no binary-only type. A continuous measure can still sit at its floor, when no rule-free response to any of a scenario's three tasks shows the feature (likely for emoji, P.S., tables and dividers). Floor rules, fixed by the owner's sign-off of 2026-12-03 (`DRAFT_AWKWARDNESS_DISTANCE_GATE_SIGNOFF_2026-12-03.md`):
- **F1** A rule instance is *at floor* in a model if its full-sample A_cont is exactly equal across its pool's three tasks.
- **F2** Floor instances get double-centred awkwardness r_A = 0 in every awkwardness analysis (W1–W9, 9.7) and are left out of the gate's correlation. Otherwise their constant row would copy the other rules' task deviations into these cells.
- **F3** Floor shares are reported per model and type (responses with none of the feature; TRAIN rule instances at floor), when the responses are scored and before freezing.
- **F4** A type is *measurable* in a model if at most half of its TRAIN rule instances are at floor. This is used only for the W6 robustness variant.

### 9.4 Residuals
As in K10 (`PRESPEC_awkwardness.md`): cells are (pool, configuration, step level, rule) for configurations present at all three step levels. Within each (pool, configuration) the observed rates, every predictor's predicted rates and A are **double-centred** (value − step-level mean − rule mean + grand mean). This removes every task-level and rule-level average, so **designed difficulty as a main effect plays no part here**; only the rule level × step level product can. These residuals are the 3-level version of the rule-specific part in D5b.

### 9.5 Reliability gate (fixed now; evaluated on TRAIN before freezing, from rule-free responses only)
The three tasks of a scenario differ only in their number of steps, so their rule-free responses may differ little, and double-centred awkwardness may carry little signal (in K10, three different tasks gave split-half reliability 0.94 / 0.97 / 0.97).
- Split each task's 20 responses into even and odd sample indices, compute A_cont on each half (z-scored within type with the full-sample TRAIN constants), double-centre both within each TRAIN pool's 3 tasks × 10 rules table (awkwardness belongs to a (task, rule) pair, so no configurations are needed), and take their correlation; full-length reliability by Spearman–Brown.
- The correlation is taken over non-floor cells only (F2).
- **Gate** (signed off 2026-12-03): awkwardness is tested in a model only if the pooled full-length reliability is **≥ 0.70** and at least **60 TRAIN rule instances** (of 200) are not at floor. Otherwise its results in that model are reported descriptively as "not measurable in this design", and W1 (below) is not tested for that model. Per-type reliabilities are reported (W7) and never used to drop a type from W1.

### 9.6 Tests
Stacked predictors per rule type, least squares without intercept on the residuals (as K10): B2c = β·r_B2; H2c = β·r_H2; B2+W = β1·r_B2 + β2·r_A; H2+W = β1·r_H2 + β2·r_A; W only = β·r_A. TRAIN out of fold (5 folds); TEST with the coefficients fitted on all 20 TRAIN pools, unchanged. Components averaged over k before any ratio.

**Primary (family E; see sections 5 and 7):** (the residual stacking here is per type, by least squares; its out-of-fold behaviour is checked on TRAIN the same way as for D4 before freezing: stacked must not be worse than unstacked)
- **W1. Awkwardness accounts for part of the probe's edge on the step × rule interaction.** Overlap share = 1 − [MSE(B2+W) − MSE(H2+W)] / [MSE(B2c) − MSE(H2c)]. **Passes if** the interval is above 0. Tested only in models that pass the reliability gate. Undefined, and not passing with p = 1, if MSE(B2c) ≤ MSE(H2c) in that model (the D6 rule).

**Secondary (reported):**
- **W2** Awkwardness tracks the interaction: correlation of r_A with r_obs.
- **W3** Awkwardness's own value beyond each predictor: MSE(H2c) − MSE(H2+W) and MSE(B2c) − MSE(B2+W).
- **W4** The probe carries information beyond awkwardness: % error cut of H2+W vs B2+W.
- **W5** The share in K10's original form, 1 − [MSE(B2+W) − MSE(H2c)] / [MSE(B2c) − MSE(H2c)], reported only for comparison with K10 and labelled "gap closed by adding awkwardness to the baseline only"; never quoted as the share explained.
- **W6** Robustness: W1 with A_cross and with A_bin; W1 leaving out each rule type in turn; W1 on measurable types only (F4).
- **W7** Per rule type (descriptive): gap, overlap share, and the correlations of r_A with r_obs, r_B2 and r_H2. Per-type shares are reported as undefined where the probe's gap is 0 or negative.
- **W8** Does the hidden state encode awkwardness? As K10 test c (`pilots/k10_task_extras/code/decode_awk.py`): per rule type, ridge regression from the hidden state at H2's layer (seeded random projection to 1,024) plus the rule embedding, to the double-centred A, against the same from the prompt and rule embeddings; penalty grid {1 … 10⁹} by pooled out-of-fold R² on TRAIN; TRAIN fit applied to TEST; reported as R² and the paired difference hidden − text.
- **W9** Awkwardness and difficulty together: see 9.7.

**Reading (fixed now):**
- "Awkwardness accounts for part of the probe's edge": W1 passes. "Confirms the K10 finding" if it passes in at least one model with the K10 direction; "confirmed" if in all three models (W1 needs the gate passed).
- "Most of the edge is not awkwardness": the W1 upper bound is below 0.50.
- "The probe does not fully encode awkwardness": the W3 interval for MSE(H2c) − MSE(H2+W) is above 0.

### 9.7 Awkwardness and difficulty: who shares the probe's edge? (secondary)
Overlap shares on the same quantity, reported side by side, each with its interval:
- on the step × rule interaction residuals: designed difficulty alone (its only part that varies here is the rule level × step level product), awkwardness alone, both together;
- on Evaluation 1 (NLL): designed difficulty alone (D6), awkwardness alone (W added as a per-(task, exact rule) covariate in the logistic stacking of section 4), both together.
No order-dependent "unique" shares are reported. The headline sentence has the form: "the named properties together account for X% of the probe's edge; the rest is information not yet named".

## 10. Part V — K10 analyses: what carries over, what is adapted, what is dropped

### Re-run descriptively, same code, for side-by-side comparison with K10
- Violation and all-followed by k (K10 Figure 2A–B) with the independence prediction.
- Factor sizes per type on one axis (K10 Figure 3): position, companion, step.
- Slot profile at k = 10 and last − middle by k (K10 Figure 4A–B).
- Predictor NLL and AUROC levels (K10 Table 2).
- Order choice: gains and share of the oracle (K10 Figure 7).

### Adapted (same question, new version for this design)

| K10 analysis | Difficulty version | Why |
|---|---|---|
| Per-type k = 1 → 10 change (jackknife-t, BH) | by rule **level** (D-S8a); per type descriptive only | 2–4 TEST pools per type × level |
| Fixed vs parameterised types | designed rule level | the catalog has no fixed types |
| Task families | step level | the three tasks of a pool are one scenario at three step counts |
| Task size and task × rule interaction (P7) | the same on step contrasts, **plus** the shared vs rule-specific split (D5) | difficulty is now interpretable as the shared part |
| Encompassing β for task with family fixed | **D-S15:** P3's step β refitted with cells = rule type × rule level × tenths of predicted risk (the `type_risk` control with rule level added), the step counterpart of confirmation S2 | difficulty is designed, so a β that survives holding the level fixed is not just "the probe knows the level" |
| Probe error cut: high vs low task-sensitive types | probe error cut by rule level (D7 is the tested version) | the K10 split selected on rule types and was weak |
| Additive companion model: 10 robust target–companion cells | additivity share only (P6); companion **level** effect (D-S10) | new types; specific pairs do not transfer |
| Awkwardness | section 9: overlap share as the primary measure from the start (W1 in family E); continuous distance for all 12 types; reliability gate; joint attribution with difficulty | the corrected estimand; the new catalog has a continuous quantity for every type |
| Last-slot shift and matched pairs | P2 (matched pairs) as frozen | already in the confirmation |

### Dropped (not run, or run only if needed to explain a difference)

| K10 analysis | Reason |
|---|---|
| Per-type tables for specific types (quotation, title, …) and the companion heatmaps | the types are new; per type × level cells are too thin |
| Within-context permutation tests per type | every type sits at the minimum p in K10; they cannot rank types |
| Strict-prefix append curve and the former-last split | confounded with position; the subset measure (P4, P5) is primary |
| Task-family differences | no families |
| The many "where the probe wins" subset tables | only to explain a result that differs from K10 |
| Uncontrolled R²true per factor (K10 N4 table) | P11 already tests it; the controlled version carries the claim |
| Attention predictors and comparisons #3, #4, #7, #8 | removed by owner decision |

---

## 11. Robustness and sensitivity (reported for every primary test)

1. **Interval method:** jackknife-t vs bootstrap; any disagreement on a primary test is reported.
2. **Leave one rule type out** for D1, D3, D7 (and D6, secondary) (largest change reported); with 12 types, a single type should not carry a difficulty result.
3. **Truncation:** results with responses that hit 2,048 tokens removed (K10 F7 method). Hard rules and long tasks lengthen outputs.
4. **Length control:** D1 with the output length of each response as a covariate (descriptive), to separate "harder" from "longer". (Corrected 2026-12-03 after the TRAIN run: for D3 the length shift belongs to the response, so it is identical for every rule of a rule list and the (pool, rule list) fixed effects absorb it; D3 is length-controlled as estimated and no separate refit is made.)
5. **Gemma `<end_of_turn>` cut:** results with the flagged responses removed.
6. **Rule-free responses:** awkwardness results with rule-free responses that hit 2,048 tokens removed.
7. **Solver cap:** the share of ridge fits that stopped at 200 Newton steps (K10: about 0.3%) is reported per model.
8. **TRAIN vs TEST agreement** for every primary row (TRAIN out of fold).
9. **D5 with k = 2..10**, and D1 and D7 fitted on k = 1 rows only.

---

## 12. Decisions

**Settled (owner, 2026-12-02):**
- **B2+D / H2+D are built by post hoc stacking** (section 4); no recipe change, so selection can run on real data as recorded.
- **The awkwardness rule-free generation goes ahead** (section 9.2): 1,920 responses per model, generated and scored before freezing so that W1 stays primary.
- **Task accuracy is not computed** (D-S13): the outcome of interest is rule compliance.
- **The K10 empirical-difficulty pilot was run** (TRAIN only; `pilots/k10_task_extras/RESULTS.md`, part C); its calibration is in section 2.

**Settled (owner accepted the review's proposals, 2026-12-02):**
- **Rule-level estimands hold rule type fixed** (D1, D3, D7, fixed-effects regressions, section 7). The earlier wording compared hard and easy rules of different types.
- **D4 compares recalibrated predictors on both sides** (H2c vs B2+D), and D6's denominator uses B2c − H2c, so that recalibration itself is never counted as "difficulty".
- **D5 uses k = 3..10** and the noise formulas in section 7, as in K10 part A.
- **Two-sided p-values with direction checks**, so "Holm passes" and "interval above 0" agree when unadjusted.
- **A gated-out test stays in its Holm family**, so the correction does not depend on outcomes. W1 is the exception: its gate uses rule-free data only.

**Settled before any rule-free response was scored (owner sign-off, 2026-12-03):** the per-type distances (9.3), floor rules F1–F4 (9.3), and the gate: 0.70 on non-floor cells with at least 60 non-floor TRAIN instances (9.5). Code: `pilots/difficulty_rulefree/code/gate.py`, `score.py`, `measures.py`, with synthetic tests in `tests/difficulty/test_rulefree.py` (difficulty branch).

**Settled after the TRAIN run (owner, 2026-12-03; `DRAFT_STACKING_CHANGE_2026-12-03.md`):**
- **D4 / D6 stacking is one model per model over all rule types** (variant V2). As first specified (per type), stacking was worse out of fold than no stacking in every model; V2 is the only variant whose recalibration helped in all three. Code: `ev/difficulty_tests.py` (`stack_oof`, default); the comparison: `ev/stacking_compare.py`.
- **D6 is secondary**, not in family E. On TRAIN, adding the designed levels never lowered out-of-fold NLL, for B2 or H2, in any stacking variant. This change was made because of a TRAIN result and is listed as such (section 16, item 6).

**Still open, best settled after the difficulty TRAIN results and before freezing:**

1. **Families.** Proposed: family M (D1–D3, 9 tests) and family E (D4, D5a, D5b, D7 + W1, up to 15 tests), Holm within each (section 5). Alternatives: one family of 24 tests (stricter: first threshold t > 4.0 on 11 df); or family E reduced to D4, D5b, W1 with D5a and D7 secondary (more power where K10 says the signal is). Decide from TRAIN effect sizes and the power estimate (section 16, item 5), not from any TEST value.
2. **Step level s12:** primary contrasts use s02 vs s20; confirm s12 stays secondary.
3. **Expected directions:** D1, D2, D3, D4, D5a, D5b and W1 directional (D6, secondary, also) (estimate > 0); D7 non-directional. Confirm.
4. **W1 stacking check (found on TRAIN, 2026-12-03).** The residual stacking for W1 (per type, least squares) is slightly worse than no stacking for Llama (MSE +0.04 ×10⁻³ for B2c and H2c, intervals include 0) and better for H2 in both Gemmas. By the check added on 2026-12-03 this needs a decision: keep the per-type residual stacking (K10's construction), or use the unstacked residuals for the c predictors. On TRAIN W1 shows no evidence either way, because the probe's edge on the step × rule interaction (W1's denominator) is itself not distinguishable from 0.

---

## 13. Data scope and code map

| Test | Data | Code | Status |
|---|---|---|---|
| P1–P12, S1–S5 | as frozen in the confirmation spec (main build; the TEST expansion only where the frozen code reads it) | carried-over K10 code under `src/mife/difficulty/probe/ev/` | exists; TRAIN run lists which analyses read the expansion (section 16, item 2) |
| D1 | main build, (pool, rule) rates, all k, all step levels | `ev/levels.py` gives the unadjusted contrast; the fixed-effects fit is **to write** (`ev/difficulty_tests.py`) | partly exists |
| D2 | matched task pairs s20 vs s02 | `ev/levels.py` `_step_matched` (`s20-s02`, `all`) | exists |
| D3 | matched shifts, (configuration, target) | unadjusted version in `_step_matched` (= S3); fixed-effects fit **to write** | partly exists |
| D4, D6 | Evaluation 1 outcomes, B2, H2 out of fold / frozen | `ev/difficulty_tests.py` (`stack_oof`: one logistic model over all types, out of fold) | written, TRAIN run 2026-12-03 |
| D5a, D5b | matched shifts, k = 3..10 | **to port** from `pilots/k10_task_extras/code/extras.py` `parts()` (3 tasks there; 2 step levels here, noise formulas in section 7) | to adapt |
| D7 | Evaluation 1 per-outcome NLL reductions | fixed-effects fit as D1 | to write |
| W1–W7, 9.7 | double-centred residuals, configurations at all three step levels; rule-free A | `pilots/awkwardness/code/overlap.py`, `analysis.py`; A from `pilots/difficulty_rulefree/` (r_A via `gate.awkwardness_residual`, which applies F2) | to adapt |
| W8 | hidden state at H2's layer, double-centred A | `pilots/k10_task_extras/code/decode_awk.py` | to adapt |
| Robustness 1–8 | as section 11 | each test's code with a filter flag | to write |

Every new module is tested on synthetic data with a known answer before any real TRAIN run (tests in `tests/difficulty/`). Each test must recover a planted level effect, a planted interaction, a planted overlap share of 0 and of 0.5, and must refuse TEST data while the prespec is absent.

---

## 14. What we report, and how each result will be read

**Outputs** (TEST and TRAIN side by side; every number on the page and in the paper is read from these files):
- `tables/dtest_verdict.csv`: one row per (test, model) for P1–P12, D1–D7 and W1. Columns: estimate, SE, 95% jackknife-t interval, bootstrap interval, two-sided p, Holm-adjusted p within family, passes, gated, TRAIN estimate and interval.
- One table per test with its "reported beside it" rows (for example `dtest_D1.csv` with β_med, trend, k = 1 and unadjusted rows).
- **Figure D-A (manipulation):** violation rate by step level, one line per rule level, per model (`levels.py` figure), with the D1, D2 and D3 estimates and intervals beside it.
- **Figure D-B (the probe and difficulty):** one forest panel per model with D4, D5a, D5b, D7 and W1 (D6 beside them, marked secondary). Filled markers mark tests that pass Holm; gated tests are greyed.
- **Figure D-C (who shares the edge):** overlap shares of designed difficulty, awkwardness and both together, with intervals, on the residuals and on Evaluation 1 (section 9.7).
- Main text vs appendix is the owner's decision after the results.

**Sentence templates, fixed now** (X = estimate [interval], per model; "all three" / "two of three" / "one of three" per section 5):

| Test | Passes | Fails |
|---|---|---|
| D1 | "Within each rule type, the hard version was broken X pts more often than the easy version." | "The designed rule levels did not raise violations within type in model M (X)." Rule-difficulty claims in M are not interpreted. |
| D2 | "The same prompts were violated X pts more often with the 20-step task than with the 2-step task." | "The step manipulation did not raise violations in model M (X)." Step claims in M are not interpreted. |
| D3 | "The longer task raised violations X pts more for hard rules than for easy rules of the same type." | "No evidence that task length hurts hard rules more than easy rules (X)." |
| D4 | "The probe predicted violations better than a baseline told the designed rule and step levels (X)." | "A baseline told the designed difficulty matched the probe (X): the probe's edge in M can be reproduced from the design." |
| D5a / D5b | "The probe removed X% of the baseline's noise-free error on the part of the step shift shared by all rules (D5a) / on which rules the long task hurt most (D5b)." | "No evidence that the probe anticipates the shared (D5a) / rule-specific (D5b) part of the step effect better than the baseline (X)." |
| D6 (secondary) | "Designed difficulty accounts for X of the probe's edge" + "most" / "a minor part" per the reading rule. | "No evidence that designed difficulty accounts for any of the probe's edge (X)." If the design adds no information to either predictor: "The designed levels added no predictive information beyond the baseline or the probe, so their share of the probe's edge is not defined in a useful sense (X)." |
| D7 | "The probe's advantage was larger (smaller) for hard rules than for easy rules of the same type (X)." | "The probe's advantage did not differ detectably between hard and easy rules (X)." |
| W1 | section 9.6 reading | section 9.6 reading |

A test that is not significant is never reported as "no effect". It is reported as "no evidence of" with its interval, and as "equivalent" only where a TOST margin was fixed in advance (none here).

---

## 15. Decision tree after the TEST results

1. **Code or data error found after "go":** fix it, rerun every affected TEST analysis with the same code on TRAIN and TEST, report both versions, and log a dated deviation. No other change is allowed after "go".
2. **Awkwardness gate fails in a model** (known before freezing): W1 is not tested there and is reported as "not measurable in this design". Family E has fewer tests.
3. **D1 fails in a model:** D3, D4, D6 and D7 are reported but not interpreted there. The paper says the rule levels did not work as a manipulation in that model. D-S5 (empirical difficulty) is still reported as secondary.
4. **D2 fails in a model** (plausible for Gemma-2B, at the accuracy floor in the pilot): D3 and D5 are not interpreted there, and D4 and D6 are read as rule-level only. If D2 fails in all three models, the step-difficulty question is reported as unanswered by this design.
5. **D1 and D2 pass:**
   - D4 passes and D6 < 0.50 (upper bound): the probe knows more than the designed difficulty, which is not most of its edge.
   - D4 passes and D6 ≥ 0.50: difficulty is much of the edge, but the probe beats a baseline that is told it.
   - D4 fails and D6's interval is above 0: the probe's edge over B2 can be reproduced from the design. This is a headline negative result and is reported as such.
   - D4 fails and D6 shows no evidence: no probe edge to explain, or the measures are underpowered. Check the D6 denominator rule and report.
   - (D6 is secondary since 2026-12-03; "passes" for D6 above means its pointwise interval is above 0, and it is read only if the design adds information to at least one predictor.)
6. **Confirmation claims fail (P1–P12):** reported as "not confirmed" with intervals. No replacement analysis is added. Any exploratory follow-up is labelled exploratory and dated.
7. **TRAIN and TEST disagree in sign** on a primary test: both are reported. TEST carries the claim, and the disagreement is stated in the text.
8. **Jackknife and bootstrap disagree** on a pass: the jackknife-t carries the claim (section 5), and the disagreement is reported.

---

## 16. TRAIN-first deliverables (before freezing)

1. Every module in section 13 written and tested on synthetic data.
2. The full TRAIN run (out of fold) of P1–P12, D1–D7, W1–W9 and the secondary set, with the verdict table, plus a list of which confirmation analyses read the TEST expansion.
3. The awkwardness reliability per model (section 9.5) and the gate outcome.
4. Diagnostics: the minimum number of types with level variation in any jackknife replicate (D1, D3, D7); configurations dropped (expected 0); the solver-cap share; the D6 denominators; out-of-fold NLL of every stacked predictor against its unstacked version (stacking must not make predictions worse; 2026-12-03).
5. **A power estimate** for each family E test: projected TEST t = TRAIN estimate ÷ (TRAIN SE × √(20/12)), against the Holm critical t on 11 df under each option of decision 1. It informs decision 1 only, never a test's definition.
6. A dated change list of anything in this spec that TRAIN showed to be wrong or unexecutable. Allowed changes: code, wording, and settling the open decisions in section 12. Not allowed: any change of estimand, threshold or family chosen because of the size or sign of a TRAIN result, without saying so in that list.
7. Then: owner review → freeze (copy + sha256 to the difficulty worktree) → refit on all 20 TRAIN pools and `cv.freeze` → "go".

---

## Appendix A — Definitions

- **Noise-free error removed** (candidate C vs comparator R): (MSE_R − MSE_C) / (MSE_R − noise), where noise is the binomial noise of the observed quantity; components averaged over k before the ratio.
- **Overlap share** of a variable Z in the edge of H2 over B2: 1 − [L(B2+Z) − L(H2+Z)] / [L(B2c) − L(H2c)], with L the loss (Evaluation 1 NLL, or the MSE of double-centred residuals); "c" = recalibration only (Evaluation 1: one logistic model over all types, section 4; residuals: per type, as K10) and "+Z" = the same stacking with Z added, out of fold on TRAIN, TRAIN coefficients on TEST. Both sides of each difference are stacked the same way, so the share measures only what Z shares with the probe.
- **Fixed-effects level estimand (D1, D3, D7):** β_hard from least squares with rule-type fixed effects plus pool (D1, D7) or (pool, configuration) (D3) fixed effects; jackknife over pools refits the whole regression.
- **Shared and rule-specific parts** of a step shift: Δ̄_c and Δ_cr − Δ̄_c within configuration c (section 7, D5).
- **Encompassing β:** weight on H2's predicted shift with B2's in the same weighted least-squares regression, cell fixed effects crossed with tenths of predicted risk (K10 `PRESPEC_encompassing.md`).
- **Jackknife-t:** delete-one-pool pseudo-values, t with (pools − 1) df.

## Appendix B — Source specifications reused

`CONFIRMATION_difficulty_2026-12-02.md` (+ amendment); K10 `PRESPEC_encompassing.md`, `PRESPEC_append_trend.md`, `PRESPEC_companion_additive.md`, `PRESPEC_task_decomposition.md`, `PRESPEC_new_claims_N1_N4.md`, `PRESPEC_matched_position.md`, `PRESPEC_completion.md` (F1 noise-free error, F7 truncation); `pilots/awkwardness/PRESPEC_awkwardness.md`, `pilots/awkwardness/PRESPEC_awkwardness_overlap.md`, `pilots/awkwardness/RESULTS_overlap.md`; difficulty `src/mife/difficulty/checkers.py` (the quantities in 9.3); `docs/probe_k10_carryover_2026-12-01.md` (code mapping, `REF_design`, `ev/levels.py`).
