# DRAFT — Difficulty dataset: TEST pre-specification (for owner review, not frozen)

| | |
|---|---|
| Status | **Draft for review.** Not frozen, not hashed, unlocks nothing. Written 2026-12-02, before any difficulty TRAIN or TEST label, feature or prediction was read. |
| Becomes | `results/difficulty/prespec/DIFFICULTY_TEST_PRESPEC.md` in the difficulty worktree (branch `difficulty-dataset`), with its `.sha256`, only on the owner's decision. The TEST loaders refuse until that file exists with a matching hash **and** the owner has said "go". |
| Includes unchanged | `results/k10_paper/prespec/CONFIRMATION_difficulty_2026-12-02.md` (sha256 d3e12631…) and its amendment `CONFIRMATION_difficulty_AMENDMENT_2026-12-02.md`. Nothing in them changes. |
| Open decisions | Marked **[DECIDE]**; collected in section 12. |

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
  - **Empirical difficulty (TRAIN-only pilot)** shares about half or more of the probe's edge on the shared part (overlap 0.48 / 0.74 / 0.57) and about a third on who breaks which rule (0.27 / 0.33 / 0.35). Designed difficulty (D6) is expected to share less, since outcome-based difficulty absorbs everything else that makes a task hard.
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
| **B2+D, H2+D** | **B2 or H2 plus designed difficulty**: per rule type, a logistic recalibration of the predictor's logit with one-hot step level, one-hot rule level and their product; fitted out of fold on TRAIN (5 folds), coefficients fitted on all TRAIN pools applied unchanged to TEST | **new** (post hoc stacking, as in the K10 awkwardness analysis; no change to the recorded recipe) **[DECIDE: stacking vs a refitted block]** |
| B2+W, H2+W; B2+D+W, H2+D+W | B2 or H2 plus awkwardness W (and designed difficulty): per-type stacking on the double-centred residuals (section 9.6) and, for Evaluation 1, W as a covariate in the per-type logistic stacking (section 9.7) | new; W1 needs the rule-free generation and the reliability gate (section 9) |

Comparisons: **#1 B1 → H1 and #2 B2 → H2 primary; #5 B1 → B1+H and #6 B2 → B2+H secondary** (as amended 2026-12-02). New comparison **#D H2 vs B2+D** (does the probe beat a baseline that knows the designed difficulty?).

The carried-over code still contains the attention predictors (A2, B2+A, B2+H+A, comparisons #3, #4, #7, #8). They are not fitted for reporting and not shown, per the 2026-12-02 owner decision.

---

## 5. Inference conventions (all parts)

- **Resampling unit:** the pool (seed scenario). **Primary interval:** delete-one-pool jackknife-t, 11 df on TEST (19 on TRAIN). The paired pool bootstrap (B = 10,000, seed 20261203, 95% percentile) is reported beside it.
- **Weights:** the frozen K10 hierarchies for each carried-over statistic (equal per k or transition, then pool, task, context). New statistics state their weights below; by default equal per k, then pool, then step level, then configuration.
- **Noise:** binomial sampling noise removed exactly as in the K10 decompositions (σ̂² = p(1 − p)/(n − 1) per rate; noise of a difference = sum of noises).
- **Families and multiplicity:**
  - **Confirmation family** P1–P12 (the primary family of the confirmation spec; section 6 here): Holm across all claims × 3 models, unchanged.
  - **Difficulty family** D1–D7 (section 7) and W1 (section 9.6): Holm across all of them × 3 models (24 tests; fewer if W1 is gated out in a model).
  - Everything else is secondary: unadjusted, labelled pointwise.
- **Gating:** D4–D7 claims about rule difficulty are interpreted in a model only if D1 passes in that model; claims about step difficulty only if D2 passes. W1 is tested in a model only if awkwardness passes its reliability gate there (section 9.5). Gated results are still reported.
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

Note: D3 below makes the S3 interaction a primary test of the **difficulty** family. S3 stays reported in the confirmation family as frozen; the two use the same estimand and must agree.

---

## 7. Part II — New: the difficulty family (primary, D1–D7, plus W1 in section 9)

For each test: the question, the estimand, how it is built, the pass rule. All tests per model; Holm across D1–D7 and the awkwardness test W1 (section 9.6), 24 tests in all.

### D1. Rule-difficulty manipulation check (Q-A)
- **Question:** Are harder rules broken more often?
- **Estimand:** for each rule type, mean violation rate of its hard instances minus its easy instances, averaged with equal weight over the 12 types. Pooled over k; k = 1 (the rule alone) reported beside it.
- **Built from:** per-rule violation rates; within type, across the pools where the type is hard vs easy.
- **Passes if:** interval above 0. Linear trend over easy / medium / hard (equal spacing) reported beside it.

### D2. Task-difficulty (step) manipulation check (Q-A)
- **Question:** Does the same configuration get violated more at 20 steps than at 2?
- **Estimand:** mean over configurations of p(s20) − p(s02), paired on the exact configuration within each pool, equal weight per k, pool, configuration.
- **Passes if:** interval above 0. s12 − s02 and s20 − s12 are secondary (the pilot was not monotone).

### D3. Rule level × step level (Q-A; the planned interaction)
- **Question:** Does a harder task hurt hard rules more than easy rules?
- **Estimand:** within each configuration, [mean step shift (s20 − s02) of its hard rules] − [mean step shift of its easy rules]; every configuration with at least one hard and one easy rule; equal weight per k, pool, configuration.
- **Passes if:** interval above 0 (pilot direction: easy +0.9, medium +3.7, hard +5.1 pts).

### D4. Does the probe beat a baseline that knows the difficulty? (Q-C)
- **Question:** If the baseline is told the designed rule and step levels, does H2 still predict who breaks which rule better?
- **Estimand:** Evaluation 1 NLL reduction of H2 over B2+D (comparison #D), per response–rule outcome, paired.
- **Why it matters:** rule texts state the parameter (for example the unique-word count: 100 easy, 160 medium), so B2 can already read difficulty; this test separates "the probe knows something" from "the probe read the number".
- **Passes if:** interval above 0.

### D5. Where is the probe's step-level edge: difficulty or fit? (Q-D)
For each configuration c and rule r in a pool: observed step shift Δ_cr = p(s20, c, r) − p(s02, c, r), and each predictor's predicted shift. Decompose both into
- the **shared part** Δ̄_c = mean of Δ_cr over the rules of c (how much harder the long task is for every rule: task difficulty), and
- the **rule-specific part** Δ_cr − Δ̄_c (which rules the long task hurts most: rule–task fit).

Statistic: noise-free error removed by H2 relative to B2 = (MSE_B2 − MSE_H2) / (MSE_B2 − noise), on each part separately.
- **D5a (shared part) passes if** interval above 0.
- **D5b (rule-specific part) passes if** interval above 0.
- The raw shift (both parts together) is reported beside them; encompassing β on the raw shift is P3 (task).

### D6. How much of the probe's edge is designed difficulty? (Q-C)
- **Estimand (overlap share):** 1 − [NLL(B2+D) − NLL(H2+D)] / [NLL(B2) − NLL(H2)] on Evaluation 1, with each component averaged over k before the ratio. This is the K10-awkwardness overlap measure: difficulty is added to **both** predictors, so only the part of the edge that difficulty shares with the probe is counted. (Adding it to the baseline only would also count difficulty's own predictive value; K10's awkwardness analysis showed that this overstates the share.)
- **Passes if:** interval above 0 ("designed difficulty accounts for part of the probe's edge").
- **Reading, not tested:** "most of the edge" if the point estimate is ≥ 0.50 and the lower bound > 0; "a minor part" if the upper bound is < 0.50. The same quantity on the raw step shifts is secondary.

### D7. Does the probe's advantage vary with rule difficulty? (Q-B)
- **Estimand:** Evaluation 1 NLL reduction of #2 (B2 → H2) among hard rules minus among easy rules (two-sided; no direction predicted).
- **Passes if:** interval excludes 0; the direction is reported. The medium level and the linear trend are reported beside it.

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
- **D-S13** Task accuracy (final answer) by step level and model, if computed by the verifier, as a manipulation check on the task side. **[DECIDE: compute accuracy on the main build?]**
- **D-S14** Output length and 2,048-token truncation by rule level and step level.

---

## 9. Part IV — Awkwardness (Q-F): re-test of the K10 result, fully specified

### 9.1 What it is and why it is here
K10 found, in an exploratory analysis, that part of the probe's advantage on the task × rule interaction is shared with **awkwardness**: how far following a rule is from what the model writes for that task anyway. With the corrected overlap measure (awkwardness added to both B2 and H2) it accounted for 16% / 25% / 16% of the edge on K10 TEST (17% / 25% / 31% measured from the other two models), most of the edge was not explained by it, and it did not cover quotation or title (`pilots/awkwardness/RESULTS_overlap.md`). This part re-tests that finding under rules fixed in advance, and measures how awkwardness and designed difficulty share the probe's edge.

Awkwardness is a property of a (model, task, exact rule) triple. It is computed only from responses generated **without any rules**, so it uses no rule-bearing response, label, feature or prediction.

### 9.2 Rule-free responses
- For each of the 96 tasks (32 scenarios × 3 step levels) and each model: **20 responses to the task text alone** (no rule header, no rules), with the same chat template, pinned weights and decoding as the main build (temperature 0.6, top-p 0.9, 2,048 new tokens; Gemma stops at token 107, and text is cut at the first literal `<end_of_turn>` exactly as in verification). 1,920 responses per model, 5,760 in all; seeds recorded.
- Generated on Betty (the submission needs the owner's OK) and scored on the Mac, for all 32 scenarios including TEST. Scoring a TEST task's rule-free responses reads no TEST label: the rule-bearing TEST responses stay unverified until "go".
- Must be generated and scored, and the reliability gate (9.5) evaluated, **before** this spec is frozen, so that any measurement problem is known in advance. Nothing in this step uses outcomes.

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

Unlike K10, every type has a continuous measure, so there is no binary-only type and no "measurable types" variant.

### 9.4 Residuals
As in K10 (`PRESPEC_awkwardness.md`): cells are (pool, configuration, step level, rule) for configurations present at all three step levels. Within each (pool, configuration) the observed rates, every predictor's predicted rates and A are **double-centred** (value − step-level mean − rule mean + grand mean). This removes every task-level and rule-level average, so **designed difficulty as a main effect plays no part here**; only the rule level × step level product can. These residuals are the 3-level version of the rule-specific part in D5b.

### 9.5 Reliability gate (fixed now; evaluated on TRAIN before freezing, from rule-free responses only)
The three tasks of a scenario differ only in their number of steps, so their rule-free responses may differ little, and double-centred awkwardness may carry little signal (in K10, three different tasks gave split-half reliability 0.94 / 0.97 / 0.97).
- Split each task's 20 responses into even and odd sample indices, compute A_cont on each half, double-centre both within (pool, configuration) on TRAIN cells, and take their correlation; full-length reliability by Spearman–Brown.
- **Gate:** awkwardness is tested in a model only if the pooled full-length reliability is **≥ 0.70**. Below that, its results in that model are reported descriptively as "not measurable in this design", and W1 (below) is not tested for that model.

### 9.6 Tests
Stacked predictors per rule type, least squares without intercept on the residuals (as K10): B2c = β·r_B2; H2c = β·r_H2; B2+W = β1·r_B2 + β2·r_A; H2+W = β1·r_H2 + β2·r_A; W only = β·r_A. TRAIN out of fold (5 folds); TEST with the coefficients fitted on all 20 TRAIN pools, unchanged. Components averaged over k before any ratio.

**Primary (in the difficulty family; see section 7):**
- **W1. Awkwardness accounts for part of the probe's edge on the step × rule interaction.** Overlap share = 1 − [MSE(B2+W) − MSE(H2+W)] / [MSE(B2c) − MSE(H2c)]. **Passes if** the interval is above 0. Tested only in models that pass the reliability gate.

**Secondary (reported):**
- **W2** Awkwardness tracks the interaction: correlation of r_A with r_obs.
- **W3** Awkwardness's own value beyond each predictor: MSE(H2c) − MSE(H2+W) and MSE(B2c) − MSE(B2+W).
- **W4** The probe carries information beyond awkwardness: % error cut of H2+W vs B2+W.
- **W5** The share in K10's original form, 1 − [MSE(B2+W) − MSE(H2c)] / [MSE(B2c) − MSE(H2c)], reported only for comparison with K10 and labelled "gap closed by adding awkwardness to the baseline only"; never quoted as the share explained.
- **W6** Robustness: W1 with A_cross and with A_bin; W1 leaving out each rule type in turn.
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
- on Evaluation 1 (NLL): designed difficulty alone (D6), awkwardness alone (W added as a per-(task, exact rule) covariate in the per-type logistic stacking), both together.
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
| Encompassing β for task with family fixed | β with **rule level** in the cells (confirmation S2 for position; same control for steps) | difficulty is designed |
| Probe error cut: high vs low task-sensitive types | probe error cut by rule level (D7 is the tested version) | the K10 split selected on rule types and was weak |
| Additive companion model: 10 robust target–companion cells | additivity share only (P6); companion **level** effect (D-S10) | new types; specific pairs do not transfer |
| Awkwardness | section 9: overlap share as the primary measure from the start (W1 in the difficulty family); continuous distance for all 12 types; reliability gate; joint attribution with difficulty | the corrected estimand; the new catalog has a continuous quantity for every type |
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
2. **Leave one rule type out** for D1, D3, D6 and D7 (largest change reported); with 12 types, a single type should not carry a difficulty result.
3. **Truncation:** results with responses that hit 2,048 tokens removed (K10 F7 method). Hard rules and long tasks lengthen outputs.
4. **Length control:** D1 and D3 with the output length of each response as a covariate (descriptive), to separate "harder" from "longer".
5. **Gemma `<end_of_turn>` cut:** results with the flagged responses removed.
6. **Rule-free responses:** awkwardness results with rule-free responses that hit 2,048 tokens removed.
7. **Solver cap:** the share of ridge fits that stopped at 200 Newton steps (K10: about 0.3%) is reported per model.
8. **TRAIN vs TEST agreement** for every primary row (TRAIN out of fold).

---

## 12. Decisions needed before freezing

1. **The difficulty family (D1–D7 and W1)** as the primary set, with Holm across 24 tests and the gating rules (sections 5 and 9.5). Alternative: a smaller primary set (D1, D2, D3, D5, D6, W1) with D4 and D7 secondary.
2. **B2+D / H2+D as post hoc stacking** (no recipe change) or as refitted predictor blocks (needs a recipe amendment before selection is first run on real data).
3. **Awkwardness (section 9):** approve the rule-free generation (a Betty submission, 1,920 responses per model), the per-type distances in 9.3, and the reliability gate of 0.70 in 9.5. W1 stays in the primary family only if the generation runs before freezing.
4. **Task accuracy** on the main build (D-S13): compute it or not.
5. **Optional K10 pilot, TRAIN only:** run the empirical-difficulty versions of D5 and D-S5 on K10's 50 TRAIN pools to check code and calibrate expectations, with no K10 claim about difficulty.
6. **Step level s12:** primary contrasts use s02 vs s20; confirm s12 stays secondary.
7. **Expected directions:** D1, D2, D3 one-sided in the stated direction (pass = interval above 0); D7 two-sided. Confirm.

---

## Appendix A — Definitions

- **Noise-free error removed** (candidate C vs comparator R): (MSE_R − MSE_C) / (MSE_R − noise), where noise is the binomial noise of the observed quantity; components averaged over k before the ratio.
- **Overlap share** of a variable Z in the edge of H2 over B2: 1 − [L(B2+Z) − L(H2+Z)] / [L(B2) − L(H2)], with L the loss (Evaluation 1 NLL, or the noise-free MSE of shifts); "+Z" = per-type stacking with Z, out of fold on TRAIN, TRAIN coefficients on TEST.
- **Shared and rule-specific parts** of a step shift: Δ̄_c and Δ_cr − Δ̄_c within configuration c (section 7, D5).
- **Encompassing β:** weight on H2's predicted shift with B2's in the same weighted least-squares regression, cell fixed effects crossed with tenths of predicted risk (K10 `PRESPEC_encompassing.md`).
- **Jackknife-t:** delete-one-pool pseudo-values, t with (pools − 1) df.

## Appendix B — Source specifications reused

`CONFIRMATION_difficulty_2026-12-02.md` (+ amendment); K10 `PRESPEC_encompassing.md`, `PRESPEC_append_trend.md`, `PRESPEC_companion_additive.md`, `PRESPEC_task_decomposition.md`, `PRESPEC_new_claims_N1_N4.md`, `PRESPEC_matched_position.md`, `PRESPEC_completion.md` (F1 noise-free error, F7 truncation); `pilots/awkwardness/PRESPEC_awkwardness.md`, `pilots/awkwardness/PRESPEC_awkwardness_overlap.md`, `pilots/awkwardness/RESULTS_overlap.md`; difficulty `src/mife/difficulty/checkers.py` (the quantities in 9.3); `docs/probe_k10_carryover_2026-12-01.md` (code mapping, `REF_design`, `ev/levels.py`).
