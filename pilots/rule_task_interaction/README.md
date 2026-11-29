# Do the probes capture rule × task interaction better than the text baseline? (planned test, 2026-11-25)

**Short answer.** For **Llama, yes, and it holds on TEST.** The text baseline (B2) carries almost no information about *which of a group's tasks* make Llama fail a given rule; the hidden-state probe (H2) does. The pre-registered TEST check is **confirmed** (ΔNLL +1.05 per stratum [+0.20, +2.08], permutation p = 0.027). For **Qwen, not shown**: the TRAIN test did not hold (+0.31 [−0.08, +0.74]), so per the plan Qwen was not tested on TEST. Within-model only; no Llama-vs-Qwen comparison is made.

Plans written before the numbers they govern: `prespec_train.md` (21:01 UTC, before any prediction file was opened) and `prespec_test.md` (21:11 UTC, before any TEST number). Nothing in the existing code, data or results was changed.

## Design
- **Why within a group.** In a group the exact rule is fixed and the three tasks see the identical 246 rule configurations. So a *stratum* = (configuration, rule) holds rule, parameters, k, position and co-rules fixed; only the task differs. Anything a predictor knows about the rule or the configuration cancels.
- **Step 1 (labels only).** Per model and rule type, the RMS over groups of the SD of the three tasks' violation rates (S). Selected if S ≥ 0.10, ≥ 1,000 violations, ≥ 10 groups. Llama: 10 types; Qwen: 5 (`tables/step1_type_selection.csv`). Binomial noise SD is about 0.005, so S is real task spread.
- **Step 2 (TRAIN, saved grouped-CV out-of-fold predictions).** Conditional likelihood: given a stratum's total violations, how they split over the three tasks (Fisher noncentral hypergeometric, log-odds β·logit p). Primary = ΔNLL(B2 − H2) per informative stratum, β cross-fitted over the 5 CV folds. Group bootstrap over 50 groups and within-group permutation.
- **Step 3 (TEST, Llama only).** Same types, β frozen from TRAIN, frozen S3 refits applied to TEST (22 groups, 18,867 informative strata).

## Results (positive = probe better)

| | Llama TRAIN | Llama TEST | Qwen TRAIN |
|---|---|---|---|
| **Primary ΔNLL, B2 → H2** | **+0.82 [+0.25, +1.34]**, perm p 0.003 | **+1.05 [+0.20, +2.08]**, perm p 0.027 — **confirmed** | +0.31 [−0.08, +0.74], perm p 0.14 — not holding |
| ΔNLL, B2 → A2 (RCAP) | +0.48 [+0.10, +0.81] | +1.04 [+0.54, +1.68] | +0.14 [−0.06, +0.34] |
| ΔNLL, raw β = 1 (H2 / A2) | +1.27 [+0.45, +2.02] / +0.65 [+0.03, +1.29] | +0.63 [−0.43, +1.50] / +0.89 [+0.05, +1.65] | +0.13 [−0.55, +0.81] / −0.37 [−1.03, +0.31] |
| H2 added to B2 | +0.91 [+0.34, +1.43] | +0.75 [−0.25, +1.78] | +0.27 [−0.19, +0.71] |
| Interaction only (task's general difficulty controlled), H2 | +0.84 [+0.29, +1.35] | +0.93 [+0.16, +1.83] | +0.42 [+0.02, +0.83] |
| Within-stratum cross-task AUROC, B2 → H2 | 0.510 → 0.627, +0.117 [+0.074, +0.159] | 0.626 → 0.661, +0.034 [−0.022, +0.076] | 0.512 → 0.572, +0.060 [−0.019, +0.145] |
| Same, B2 → A2 | +0.090 [+0.050, +0.127] | +0.060 [−0.002, +0.110] | +0.028 [−0.044, +0.107] |
| Task-component Brier gain (H2) | +0.0056 [+0.0014, +0.0095] | +0.0076 [+0.0017, +0.0149] | +0.0025 [−0.0002, +0.0054] |
| Task-component ECE gain (H2) | −0.002 [−0.011, +0.001] | −0.013 [−0.024, −0.006] | −0.002 [−0.014, +0.002] |
| Calibration slope β (1 = right-sized task contrasts) | B2 0.06 [−0.25, 0.38]; H2 0.62 [0.39, 0.85] | (refit on TEST, descriptive) B2 0.79; H2 0.79 | B2 0.28 [−1.22, 1.78]; H2 0.51 [0.13, 0.89] |

NLL is per informative stratum (no-information model: Llama TRAIN 8.86, TEST 8.49; Qwen 10.47). On Llama TRAIN, B2's cross-fitted NLL (8.94) is no better than no information at all; H2 is 8.12.

## Caveats a reader should see
- **The primary leans on B2's TRAIN slope.** On TRAIN, B2's task contrasts were worthless (β ≈ 0.06), so the frozen B2 is near the no-information model on TEST. On TEST, though, B2's raw task contrasts do carry signal (within-stratum AUROC 0.63, and its refit slope is 0.79). With raw β = 1 the H2 gain on TEST is +0.63 with an interval crossing 0, and the within-stratum AUROC gain is +0.034 (not significant). A2 (attention) is the more robust probe on TEST: its gain is positive under every variant. So: "confirmed under the pre-registered metric," with the ranking-only version weaker on TEST than on TRAIN.
- **Calibration of the task component does not improve.** ECE is slightly worse for the probes (significantly on Llama TEST); the gain is in discrimination/likelihood, not calibration.
- **The gain is concentrated by type** (`tables/step2_train_by_type.csv`, `tables/step3_test_by_type.csv`). For Llama it comes from bullets, placeholders, no-comma, English-capital and (TEST) sentence count; on capital-word frequency and letter frequency H2 is worse than no information on both splits. A single pooled β spans types whose contrasts point in different directions.
- **REF_structure varies within strata** (AUROC 0.45 TRAIN, 0.53 TEST, not exactly 0.5), so the structure features include something task-dependent (likely prompt length). It does not affect the B2-vs-probe comparison.
- 11 or fewer TEST groups per type; 22 TEST groups overall.

## Files
`code/common.py` (TRAIN assembly, TEST asserted absent), `code/step1_select.py`, `code/cond.py` (conditional likelihood, checked against brute-force enumeration), `code/step2_train.py`, `code/step3_test.py`; `tables/step1_type_selection.csv`, `tables/step2_train_{gaps,levels,by_type}.csv`, `tables/step3_test_{gaps,levels,by_type}.csv`; logs `step2_train.log`, `step3_test.log`. In the levels tables the row with an empty model name is the no-information (null) model.

---

# Round 2: is the Llama finding solid? (2026-11-25, after Nicky asked for a paper-grade check)

All TRAIN analyses below are exploratory robustness checks on the saved grouped-CV predictions or on new refits (5-fold group CV, `results/cv_s3/folds.json`). The three TEST checks were written down in `prespec_test_round2.md` (21:43 UTC) before any round-2 TEST number was computed. Within-model only.

## Verdict, item by item

| # | Check | Result | Effect on the claim |
|---|---|---|---|
| 1 | Task-aware text baselines (TRAIN) | Explicit task × rule interaction model (TEXTX) and boosted trees (GBM) stay near chance at telling a group's tasks apart (AUROC 0.52 and 0.54). Tuned H2 beats both: ΔNLL +0.74 [+0.11, +1.30] and +0.83 [+0.19, +1.42]; AUROC +0.10 [+0.05, +0.15] and +0.09 [+0.03, +0.15]. | **Strengthens** |
| 1 | Same, TEST (pre-registered T1) | **Confirmed.** H2 vs TEXTX-T: ΔNLL +1.10 [+0.22, +2.17], perm p = 0.025. The AUROC gap is +0.040 [−0.025, +0.090], not significant. On TEST the text model does rank tasks above chance (0.62). | **Strengthens** (likelihood). Ranking only weakly. |
| 2 | Cross-model control (TRAIN) | Qwen's hidden states on the identical prompts predict *Llama's* task-level failures at least as well as Llama's own. Tuned heads: own − other ΔNLL −0.14 [−0.40, +0.14], AUROC −0.003 [−0.026, +0.021]. Refit heads: Qwen's states are better (AUROC −0.035 [−0.067, −0.004]). | **Changes the claim.** The effect is "an LLM's reading of task + rule beats a text embedding", not "Llama knows about itself". |
| 3 | Per-rule-type effects, both models (TRAIN) | Llama: significant NLL gains on bullets, placeholders, no-comma, paragraphs and title. No type is significantly negative on NLL; forbidden-words is negative on AUROC. Qwen: placeholders and letter-frequency are significant, and the rest are mixed around 0. Over all 15 types, Qwen is positive on TRAIN (+0.25 [+0.02, +0.48]). | Llama: **strengthens** (broad but uneven). Qwen: **weak**. |
| 3 | Qwen over all 15 types, TEST (pre-registered T3, post hoc set) | **Not confirmed:** ΔNLL −0.22 [−0.66, +0.16]. | **Weakens** any Qwen claim |
| 4 | Leave-one-rule-type-out (TRAIN, Llama) | AUROC gain stays positive after dropping any one type (+0.08 to +0.13). The NLL interval touches 0 after dropping bullets (+0.38 [−0.06, +0.76]) or placeholders (+0.58 [−0.04, +1.17]). | **Mixed.** Ranking is robust; the likelihood gain leans on two types. |
| 4 | Leave-one-group-out (TRAIN) | Llama ΔNLL ranges 0.74 to 0.96 over the 50 drops (full data 0.82). | **Strengthens** (no single group drives it) |
| 5 | All-caps "I" quirk (TRAIN) | Cleaned labels: +0.78 [+0.27, +1.23]. Caps rules dropped: +1.13 [+0.43, +1.78]. | **Strengthens** (it isn't the quirk) |
| 5 | Caps rules dropped, TEST (pre-registered T2) | **Not confirmed:** ΔNLL +0.89 [−0.01, +1.75], perm p = 0.065. The point estimate is similar to the full set, but the interval just reaches 0. | **Weakens slightly** |

## What a paper can honestly say

1. Within a fixed rule and configuration, which task makes Llama fail is something its pre-generation hidden state predicts and a frozen text embedding does not. This holds on TRAIN against a B2-style baseline, an explicit task × rule interaction model and boosted trees. It is confirmed on TEST in likelihood against both B2 and the interaction model.
2. It is a property of LLM representations of the prompt, not of self-knowledge: another 8B model's states predict Llama's task-level failures just as well. That is still a meaningful result, because the information about which rule–task combination is hard sits in an LLM's reading of the prompt and not in the sentence embedding. But it should be framed that way.
3. On TEST the advantage shows up in NLL, not in ranking. The within-stratum AUROC gap is about +0.03 to +0.04 in every TEST check, and none is significant. Part of the NLL gain comes from the text models' TRAIN-fitted slopes being near 0 while they carry some task signal on TEST.
4. Not shown for Qwen, under the planned test or the post hoc all-types test.

## Not done, and why

- A new LLM, cross-encoder or fine-tuned small LM as a baseline: this cloud container has no access to Hugging Face, and the Mac-side VM has 3 GB RAM. Qwen-on-Llama-prompts (item 2) is the "another LLM reads the full prompt" baseline we have.
- The cross-model control on TEST: no other-model TEST predictions are cached. Building them would mean refitting heads on the TEST hidden-state chunks.

## Round-2 files
`code/xeval.py` (general within-stratum evaluation), `code/robust.py` (items 3–5), `code/refit_baselines.py` + `code/eval_refit.py` (items 1–2 refits, one recipe for every feature set), `code/round2_test.py` (T1–T3). Tables: `tables/robust_{pertype,pooled,loto,logo,clean}.csv`, `tables/refit_{levels,gaps}_{llama,qwen}.csv`, `tables/refit_hp_*.csv`, `tables/round2_test_checks.csv`, `tables/round2_T1_textx_C.csv`. In the refit tables, R_* = refit heads, tuned_* = the project's saved V2 heads.

---

# Round 3: Llama, paragraphs / bullets / placeholders (post hoc, named by Nicky after seeing results)

Same within-stratum method. The 8 comparisons per subset are {NLL, cross-task AUROC, Brier, ECE} × {TRAIN grouped CV, TEST}. Positive = probe better; bold = 95% group-bootstrap interval excludes 0 (10,000 draws). β is fitted inside each subset (cross-fitted on TRAIN, frozen from TRAIN for TEST), so per-rule TEST numbers differ slightly from `tables/step3_test_by_type.csv`, which used one pooled β. These subsets were chosen after the results were seen, so read TEST here as descriptive, not as a confirmation.

**B2 -> H2**

| subset | split | ΔNLL | ΔAUROC (B2 → probe) | ΔBrier | ΔECE |
|---|---|---|---|---|---|
| number_paragraphs | TRAIN (grouped CV) | **+0.94 [+0.10, +1.81]** | 0.512 → 0.614, **+0.102 [+0.007, +0.205]** | **+0.007 [+0.001, +0.013]** | -0.007 [-0.021, +0.003] |
| number_paragraphs | TEST (frozen TRAIN beta) | -1.50 [-3.41, +0.06] | 0.436 → 0.455, +0.019 [-0.036, +0.074] | -0.010 [-0.024, +0.001] | **-0.029 [-0.067, -0.004]** |
| number_bullet_lists | TRAIN (grouped CV) | **+4.29 [+1.71, +7.17]** | 0.480 → 0.748, **+0.267 [+0.147, +0.395]** | **+0.032 [+0.013, +0.052]** | -0.004 [-0.023, +0.005] |
| number_bullet_lists | TEST (frozen TRAIN beta) | **+4.72 [+1.98, +7.69]** | 0.714 → 0.772, +0.058 [-0.045, +0.195] | **+0.031 [+0.012, +0.052]** | -0.005 [-0.023, +0.005] |
| number_placeholders | TRAIN (grouped CV) | **+1.77 [+0.68, +2.89]** | 0.595 → 0.715, **+0.120 [+0.054, +0.190]** | **+0.010 [+0.004, +0.017]** | +0.010 [-0.009, +0.017] |
| number_placeholders | TEST (frozen TRAIN beta) | +1.00 [-0.27, +2.23] | 0.708 → 0.734, +0.025 [-0.097, +0.207] | +0.004 [-0.003, +0.010] | +0.010 [-0.006, +0.026] |
| pooled (3 rules) | TRAIN (grouped CV) | **+2.45 [+1.45, +3.60]** | 0.527 → 0.702, **+0.176 [+0.115, +0.242]** | **+0.017 [+0.010, +0.025]** | -0.003 [-0.014, +0.002] |
| pooled (3 rules) | TEST (frozen TRAIN beta) | +1.35 [-0.05, +2.81] | 0.622 → 0.658, +0.036 [-0.018, +0.101] | +0.007 [-0.002, +0.017] | +0.000 [-0.019, +0.005] |

**B2 -> A2**

| subset | split | ΔNLL | ΔAUROC (B2 → probe) | ΔBrier | ΔECE |
|---|---|---|---|---|---|
| number_paragraphs | TRAIN (grouped CV) | **+1.01 [+0.44, +1.54]** | 0.512 → 0.631, **+0.120 [+0.031, +0.218]** | **+0.007 [+0.003, +0.011]** | -0.001 [-0.011, +0.005] |
| number_paragraphs | TEST (frozen TRAIN beta) | +0.35 [-0.89, +1.78] | 0.436 → 0.573, **+0.137 [+0.013, +0.253]** | +0.003 [-0.006, +0.014] | **-0.010 [-0.024, -0.003]** |
| number_bullet_lists | TRAIN (grouped CV) | **+3.50 [+1.18, +6.11]** | 0.480 → 0.716, **+0.235 [+0.125, +0.360]** | **+0.026 [+0.010, +0.045]** | -0.001 [-0.018, +0.008] |
| number_bullet_lists | TEST (frozen TRAIN beta) | **+3.35 [+0.24, +6.38]** | 0.714 → 0.751, +0.037 [-0.077, +0.180] | **+0.024 [+0.004, +0.044]** | **-0.011 [-0.036, -0.005]** |
| number_placeholders | TRAIN (grouped CV) | **+0.78 [+0.09, +1.53]** | 0.595 → 0.658, +0.062 [-0.001, +0.128] | **+0.005 [+0.001, +0.010]** | +0.008 [-0.004, +0.016] |
| number_placeholders | TEST (frozen TRAIN beta) | +0.95 [-0.12, +2.01] | 0.708 → 0.746, +0.037 [-0.067, +0.200] | +0.004 [-0.002, +0.010] | +0.009 [-0.004, +0.023] |
| pooled (3 rules) | TRAIN (grouped CV) | **+1.78 [+0.99, +2.73]** | 0.527 → 0.675, **+0.148 [+0.090, +0.214]** | **+0.013 [+0.007, +0.020]** | -0.006 [-0.013, +0.001] |
| pooled (3 rules) | TEST (frozen TRAIN beta) | **+1.41 [+0.36, +2.61]** | 0.622 → 0.692, **+0.070 [+0.016, +0.131]** | **+0.009 [+0.002, +0.017]** | -0.001 [-0.013, +0.003] |


---

# Round 4: Qwen, its four highest-variance rule types (post hoc, 2026-11-26)

Same method and the same 8 comparisons as Round 3, for Qwen. The subsets were chosen after the earlier results were seen: Qwen's four rule types with the largest share of TRAIN prompt × rule pairs in the 0.2–0.8 violation band (`pilots/slice_search/tables/viol_summary.csv`: number_words 0.23, capital_word_frequency 0.22, english_capital 0.18, number_bullet_lists 0.17). Read every number here, TRAIN and TEST, as descriptive. Code `code/four_rules_qwen.py` (a copy of `three_rules.py` with the model and subsets changed); table `tables/four_rules_qwen.csv`; log `four_rules_qwen.log`. Positive = probe better; bold = 95% group-bootstrap interval excludes 0 (10,000 draws).

**Short answer: the Llama pattern does not appear for Qwen on these rules.** No ΔNLL or ΔBrier interval excludes 0 for any rule or the pool, on either split, for H2 or A2. Pooled H2: TRAIN ΔNLL +0.16 [−0.16, +0.55], TEST −0.22 [−0.64, +0.11].

**One thing to read carefully: the AUROC gains come from the baseline ranking tasks backwards, not from the probe ranking them well.** B2's within-stratum cross-task AUROC is below 0.5 in most cells (pooled TEST 0.40; capital_word_frequency TEST 0.21), while the probes sit near 0.5 (H2 pooled TEST 0.50, A2 0.54). So the significant AUROC "gains" (A2 pooled TEST +0.14, capital_word_frequency TEST +0.22/+0.23, english_capital A2 TEST +0.21) mostly mean that B2 is anti-informative about which task fails, while the probes are close to uninformative. Only A2 on number_bullet_lists TRAIN (0.555) and english_capital TEST (0.64) put the probe itself clearly above 0.5. With 6–11 TEST groups per rule, these per-rule intervals are wide.

**B2 -> H2**

| subset | split | ΔNLL | ΔAUROC (B2 → probe) | ΔBrier | ΔECE |
|---|---|---|---|---|---|
| number_words | TRAIN (grouped CV) | +0.05 [-0.47, +0.71] | 0.365 → 0.510, +0.145 [-0.021, +0.340] | -0.001 [-0.003, +0.002] | +0.005 [-0.003, +0.025] |
| number_words | TEST (frozen TRAIN beta) | +0.06 [-0.36, +0.68] | 0.418 → 0.393, -0.025 [-0.178, +0.029] | -0.000 [-0.003, +0.003] | **+0.008 [+0.006, +0.012]** |
| capital_word_frequency | TRAIN (grouped CV) | +1.67 [-0.31, +3.80] | 0.499 → 0.558, +0.059 [-0.069, +0.185] | +0.012 [-0.002, +0.027] | +0.022 [-0.013, +0.047] |
| capital_word_frequency | TEST (frozen TRAIN beta) | -1.73 [-4.28, +0.74] | 0.207 → 0.425, **+0.218 [+0.038, +0.369]** | -0.007 [-0.020, +0.007] | **-0.033 [-0.069, -0.010]** |
| number_bullet_lists | TRAIN (grouped CV) | -0.11 [-0.28, +0.04] | 0.468 → 0.506, +0.038 [-0.070, +0.130] | -0.001 [-0.002, +0.000] | +0.001 [-0.001, +0.007] |
| number_bullet_lists | TEST (frozen TRAIN beta) | +0.24 [-0.08, +0.59] | 0.510 → 0.483, -0.027 [-0.154, +0.102] | +0.001 [-0.001, +0.004] | **+0.006 [+0.001, +0.012]** |
| english_capital | TRAIN (grouped CV) | +0.10 [-0.13, +0.39] | 0.542 → 0.546, +0.004 [-0.136, +0.139] | +0.001 [-0.001, +0.003] | -0.001 [-0.003, +0.004] |
| english_capital | TEST (frozen TRAIN beta) | +0.20 [-0.09, +0.55] | 0.433 → 0.641, +0.209 [-0.085, +0.416] | +0.001 [-0.000, +0.003] | -0.002 [-0.005, +0.002] |
| pooled (4 rules) | TRAIN (grouped CV) | +0.16 [-0.16, +0.55] | 0.478 → 0.531, +0.054 [-0.013, +0.122] | +0.001 [-0.001, +0.004] | +0.001 [-0.003, +0.003] |
| pooled (4 rules) | TEST (frozen TRAIN beta) | -0.22 [-0.64, +0.11] | 0.402 → 0.500, +0.098 [-0.024, +0.191] | -0.001 [-0.004, +0.001] | -0.002 [-0.007, +0.001] |

**B2 -> A2**

| subset | split | ΔNLL | ΔAUROC (B2 → probe) | ΔBrier | ΔECE |
|---|---|---|---|---|---|
| number_words | TRAIN (grouped CV) | +0.14 [-0.32, +0.84] | 0.365 → 0.456, **+0.091 [+0.003, +0.164]** | +0.000 [-0.002, +0.003] | +0.007 [-0.001, +0.026] |
| number_words | TEST (frozen TRAIN beta) | +0.06 [-0.28, +0.58] | 0.418 → 0.472, +0.054 [-0.010, +0.122] | -0.000 [-0.002, +0.003] | **+0.005 [+0.001, +0.011]** |
| capital_word_frequency | TRAIN (grouped CV) | +1.02 [-0.05, +2.21] | 0.499 → 0.502, +0.002 [-0.126, +0.112] | +0.007 [-0.000, +0.016] | **+0.034 [+0.002, +0.085]** |
| capital_word_frequency | TEST (frozen TRAIN beta) | -0.08 [-0.67, +0.45] | 0.207 → 0.438, **+0.231 [+0.091, +0.346]** | -0.000 [-0.004, +0.003] | -0.002 [-0.010, +0.001] |
| number_bullet_lists | TRAIN (grouped CV) | +0.05 [-0.40, +0.49] | 0.468 → 0.555, **+0.086 [+0.020, +0.154]** | +0.000 [-0.003, +0.003] | -0.003 [-0.008, +0.003] |
| number_bullet_lists | TEST (frozen TRAIN beta) | +0.42 [-0.03, +0.84] | 0.510 → 0.568, +0.058 [-0.026, +0.151] | +0.003 [-0.000, +0.005] | +0.003 [-0.004, +0.008] |
| english_capital | TRAIN (grouped CV) | +0.12 [-0.14, +0.44] | 0.542 → 0.537, -0.005 [-0.157, +0.136] | +0.001 [-0.001, +0.003] | -0.004 [-0.007, +0.003] |
| english_capital | TEST (frozen TRAIN beta) | +0.25 [-0.14, +0.69] | 0.433 → 0.640, **+0.207 [+0.003, +0.348]** | +0.001 [-0.001, +0.004] | -0.002 [-0.006, +0.002] |
| pooled (4 rules) | TRAIN (grouped CV) | +0.08 [-0.15, +0.34] | 0.478 → 0.518, +0.041 [-0.017, +0.095] | +0.000 [-0.001, +0.002] | +0.001 [-0.003, +0.008] |
| pooled (4 rules) | TEST (frozen TRAIN beta) | -0.02 [-0.28, +0.20] | 0.402 → 0.543, **+0.141 [+0.054, +0.207]** | -0.000 [-0.002, +0.001] | +0.001 [-0.002, +0.003] |
