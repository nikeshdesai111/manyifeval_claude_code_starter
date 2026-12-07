# Master methodology (K10)

Authoritative methods reference for the K10 investigation. Created 2026-12-03. Experiment ids are those of
`experiments.yaml`; claim ids those of `claims.yaml`. Paths are relative to the starter checkout; `P` =
`pilots/results_page_v2`, `T` = `P/tables`, `RT` = `results/k10_paper/test/tables`.

For the analyses reported on the earlier results page (evidence levels A and B), this file states the definitions
and points to the frozen specification and to the section of `P/METHODS_EXPLAINED.md` that walks through every
number. For the analyses of 3 December (levels C, D, E), which have no other write-up, this file is the full
reference.

Template for a new experiment: motivation and hypothesis; data and support; unit; inclusion and exclusion; controls;
target; features; predictors; weighting; noise correction; inference; multiplicity; sensitivity; limitations; paths.

---

## 0. Common framework

### 0.1 Data

- **Source.** ManyIFEval: 216 writing tasks, 15 instruction types in six categories, with the released templates,
  parameter generators and checkers. K10 extends the lists to ten instructions.
- **Pools.** 72 pools. A pool has 3 tasks and 10 exact instructions of 10 distinct types. Every instruction list of a
  pool is used with all 3 of its tasks.
- **Lists.** For counts k = 2..9: 10 instruction sets per count (consecutive runs of a cyclic chain), each in k(k-1)
  orderings chosen so that every ordered pair of positions is balanced. k = 1: 10 single-instruction prompts. k = 10:
  one set in 90 orderings. A (task, instruction) cell therefore appears in k sets at count k and, from k = 3, in k-1
  orderings for every (set, target slot).
- **Size.** 2,500 prompts per task. TRAIN: 50 pools, 150 tasks, 375,000 prompts. TEST: 22 pools, 66 tasks, 775,500
  prompts (three models' worth of held-out prompts are identical in text).
- **Responses.** 5 sampled responses per prompt and model (temperature 0.6, top-p 0.9), every included instruction
  checked by the released checker. Models: Llama-3.1-8B-Instruct, Gemma-2-2B-it, Gemma-2-9B-it.
- **Rule-free responses.** 20 responses per task and model to the task with no instruction
  (`pilots/awkwardness/`). Used only to build natural-response features.

### 0.2 Units and independence

The pool is the independent unit. Tasks, instructions and lists inside a pool share material; pools share nothing.
All intervals resample pools. The five responses of a prompt are independent draws given the prompt.

### 0.3 Split discipline

- All fitting, layer selection and tuning use TRAIN with 5-fold cross-validation over pools
  (`mife.k10paper.kdata.fold_of_group`); a TRAIN pool is always scored by a fit that excluded its fold
  ("out-of-fold").
- K10 TEST was opened on 2026-11-27 under `results/k10_paper/prespec/K10_TEST_PRESPEC.md`. Anything specified after
  that date is exploratory even when run on TEST.
- The five-part split (3.2), the four-property ledger (3.3) and the task-by-factor interactions (3.8) were run once on
  TEST on 2026-12-03 under `P/PRESPEC_task_explanation.md` (frozen 2026-12-04T03:27:24Z UTC, before the run); see 3.10.
  Their scripts refuse a TEST run unless that file's hash matches. All other level-C/D/E analyses are TRAIN only.
- The difficulty dataset's TEST groups are sealed and are not read by any code referenced here.

### 0.4 Predictors

| Name | Inputs | Head |
|---|---|---|
| REF_structure | count, slot, instruction type indicators | logistic, one per type |
| B1 / B2 (text) | structure + frozen BGE-M3 embedding of the prompt (+ of the instruction for B2) | same |
| H1 / H2 (probe) | structure + final-prompt-token hidden state (+ instruction embedding for H2) | same |

One layer per model, chosen on TRAIN (rows 16 / 27 / 21). Primary comparison: B2 -> H2 (#2); #1 B1 -> H1 also
primary; B -> B+H secondary. Attention-based predictors were removed on 2026-12-02. Full definitions:
`METHODS_EXPLAINED.md` Part 2.

### 0.5 Noise

For a prompt and instruction, the observed rate p_obs is the mean of n = 5 Bernoulli outcomes.

- **Exact correction.** The sampling variance of p_obs is estimated without bias by p_obs(1 - p_obs)/(n - 1). For a
  difference of two prompts the variances add. Used by the encompassing engine and all "noise-free R2" quantities.
- **Split-sample products.** Let y_a be computed from responses {0, 1} and y_b from responses {2, 3, 4} of the same
  prompts. Their noise is independent, so for any fixed prediction p,
  E[(y_a - p)(y_b - p)] = (mu - p)^2 where mu is the true value. With p = 0 this gives the noise-free variance. Any
  linear summary of y (a group mean, a double-centred residual) inherits the property. Used by every level-C
  decomposition.
- Differences of two predictors' squared errors on the same target are unbiased for the difference of their true
  errors without any correction, because the noise term is common.

### 0.6 Three kinds of share

1. **Share of the real effect:** a part's noise-free variance over the total noise-free variance. Behaviour only.
2. **Share of the probe's edge:** the part's (text error - probe error) over the total (text error - probe error).
3. **Share of the edge removed by a block Z:** [edge - edge after both predictors get Z] / edge. Equals
   (gain of text from Z - gain of probe from Z) / edge. Predictive overlap; symmetric; not causal.

They have different denominators and are never tabulated in one column.

### 0.7 Weighting and aggregation

- Evaluation 2 and the encompassing analyses: hierarchical equal weights (stratum, then pool, then context, then
  pair), frozen in the pre-specification (`METHODS_EXPLAINED.md` 3.3).
- Level-C task analyses: every quantity is a mean over rows **within each count k, then an equal-weight average over
  k**. Rows within a count are equally weighted. This matches the K10 convention and prevents the far more numerous
  long lists from dominating. Section 3.4 shows what changes under row weighting.

### 0.8 Inference

- Paired pool bootstrap: resample pools with replacement; recompute every quantity, including ratios, in each draw;
  2.5 and 97.5 percentiles. 10,000 draws for A/B analyses and the encompassing engine, 2,000 for the level-C stacks.
  Seed 20261203 for level C.
- Stacking coefficients are fitted out of fold once and held fixed across bootstrap draws (the bootstrap covers
  evaluation, not refitting), except in the encompassing engine, where fixed effects are re-solved in every draw.
- Per-type claims on TEST use jackknife-t intervals because some types occur in only 6-8 of the 22 pools.

### 0.9 Multiplicity

- Level A: read pointwise as pre-specified; Holm (primary cells) and Benjamini-Hochberg reported as sensitivity
  (`T/comp_multiplicity_noattn.csv`).
- Level B: family and correction fixed in each specification (Holm across models or steps; BH within per-type
  tables).
- Level C/D/E: no correction applied and none claimed. These are many related analyses run after seeing earlier
  results. They are to be read as estimates with intervals, and nothing in them is called "significant". The frozen
  specification that precedes their TEST run must name a small primary family.

### 0.10 Two decompositions that must not be confused, and two estimators of the first

**Decomposition A: task-general against task-specific contextual effects** (Question 2; position, appending,
companions). Object: the shift y of one target instruction under a controlled change of its list (a move, an append, a
swap), for the pool's three tasks j = 1..3 with identical lists (a triplet). y_j = g + s_j, where g is what the change
does whatever the task and s_j is what it does for task j in particular (mean zero over tasks).

- *Exact sample split (sections 2.7, C2.13; "task-averaged" / "task-dependent").* ybar = mean_j y_j and y_j - ybar.
  Squared error splits exactly: sum w (y - x)^2 = sum_t W_t (ybar - xbar)^2 + sum w ((y - ybar) - (x - xbar))^2.
  An identity of the sample; but with three tasks ybar still contains mean_j s_j.
- *Corrected, population-oriented split (section 2.9 onward, C2.14 onward; "task-general" / "task-specific").*
  E[averaged SS] = g^2 + var(s)/3 and E[dependent SS] = 2 var(s)/3, so
  task-specific = 1.5 x task-dependent and task-general = task-averaged - 0.5 x task-dependent. The sum is unchanged.
  Assumes the three tasks' specific parts are independent draws (the pool's tasks come from three different families).
- **Primary estimator (owner's decision, 2026-12-06): the corrected split.** Every claim about task-general or
  task-specific contextual effects leads with it; the exact sample split is a supporting analysis (C2.13), kept because
  it is an identity of the data and needs no independence assumption.
- The two are never tabulated in one column. Terms: "task-averaged / task-dependent" always means the exact sample
  split; "task-general / task-specific" always means the corrected one.

**Decomposition B: context-averaged against context-dependent task-instruction effects** (Question 3). Object: not a
shift but the task-by-instruction interaction r_obs of a list (section 3.1): what a task does to one instruction
beyond what it does to all instructions of the list and beyond what the list does to that instruction under every
task. It is split by how it varies over list contexts: context-averaged (the cell mean over all designed lists,
"persistent" in code) and context-dependent (count, slot, companions, arrangement) (section 3.2).

**How they relate.** A conditions on a contextual change and asks whether its effect depends on the task; B conditions
on a task-instruction pair and asks whether its effect depends on the context. The task-specific part of A and the
context-dependent part of B are two views of the same interaction (task x instruction x context): for position,
A's task-specific shift is B's slot-dependent modulation differenced between two slots (section 3.8 uses exactly A's
task-dependent part). A's task-general part has no counterpart in B (it is removed by B's double-centring), and B's
context-averaged part has no counterpart in A (it cancels in every within-list shift). Numbers from A and B have
different denominators and are never added or compared as shares.

---

## 1. Question 1: prediction

| Experiment | Target and metric | Support | Inference | Spec / detail |
|---|---|---|---|---|
| `failure_by_k` | violation rate per instruction; share of responses with zero violations; by k | TEST | pool bootstrap | K10_TEST_PRESPEC; ME 4.3 |
| `clustering` | variance of the number of violations in a response over its value under independence | TEST + TRAIN | pool bootstrap | PRESPEC_new_claims_N1_N4 |
| `truncation` | share of responses at the token limit; all headline rates recomputed without them | TEST + TRAIN | pool bootstrap | PRESPEC_completion F7 |
| `eval1` | per (response, instruction) violation; NLL, Brier, AUROC, ECE; paired contrasts candidate vs comparator | TEST, heads fitted on all TRAIN | pool bootstrap, jackknife-t | K10_TEST_PRESPEC; ME 3.12, 4.9 |
| `eval1_extra` | AUROC within type (macro), macro NLL, NLL after Platt recalibration fitted on TRAIN out-of-fold | TEST + TRAIN | pool bootstrap | PRESPEC_completion F5 |

Limitations: one decoding setting; 15 instruction types with automatic checkers; three open-weight models of 2-9
billion parameters; H1 is worse than B1 for Gemma-2B on some factor contrasts and this is reported.

---

## 2. Question 2: four controlled factors

### 2.1 Matched contrasts (shared by all factor analyses)

A contrast is a pair of prompts from the same pool and task that differ in exactly one factor, evaluated on one
target instruction present in both.

| Factor | Pair | What is held fixed | Table |
|---|---|---|---|
| Position | target in slot i vs slot j, averaged over the orderings of the same set | task, instruction set, count | `position_pairs` (1,372,500 TRAIN rows) |
| Position, matched | only the target moves; the others keep their relative order | as above + companions' order | `P/matched_position.py` |
| Append | list of k vs the same list plus one instruction at the end; target among the first k-1 | task, order of retained instructions | `append` (111,000) |
| Companion | one companion replaced by another in the same slot | task, target, target slot, other companions | `companion_pairs` (564,000) |
| Task | same list, different task of the pool | entire instruction list and order | `task_pairs` (2,746,500) |

Target: y = p_obs(after) - p_obs(before). Noise variance V = sum of the two prompts' variances (0.5). Predicted
shift: the same difference of a predictor's probabilities.

### 2.2 Experiments

| Experiment | Quantity | Controls | Spec / detail |
|---|---|---|---|
| `eval2` | Delta-MSE = MSE(comparator shift) - MSE(candidate shift), macro over strata | matched contrast | K10_TEST_PRESPEC; ME 3.10 |
| `factor_sizes` | noise-corrected RMS of the shift per instruction type; position additionally ordering-corrected | matched contrast | K10_TEST_PRESPEC; PRESPEC_completion; ME 3.9, 8.0 |
| `position_last_mid`, `position_matched`, `last_slot_shift` | last minus middle slot (points); sign-flip permutation over pools; matched-pair replication; Delta-MSE on the last-slot shift | by k; leave-type-out | PRESPEC_inference_hygiene, _matched_position, _last_slot_shift |
| `append_trend`, `append_former_last` | mean cost per added instruction; orthogonal-polynomial shape (level, linear, curvature); equivalence test (+-1 point) for the former-last instruction | subset append (not only strict prefix) | PRESPEC_append_trend, _subset_append, _inference_hygiene |
| `companion_additive` | additive target-type x companion-type effects relative to the median companion | BH within model, >= 6 pools | PRESPEC_companion_additive |
| `task_families`, `task_varsplit` | family means; noise-corrected variance of the task effect split into a part shared by all instructions and an instruction-specific part, k >= 3 | - | K10_TEST_PRESPEC; PRESPEC_completion F2 |
| `arrangement_n3` | RMS effect of reordering companions with the target slot fixed | - | PRESPEC_new_claims_N1_N4 |
| `encompassing` | see 2.3 | type; type + risk decile; + strict factor-specific cells | PRESPEC_encompassing; ME 8.1 |
| `errorcut`, `crossfit` | noise-corrected % of error removed by H2 vs B2 on subsets (with / without last slot; strong / weak pairs; high / low task effect), subsets defined on other pools for TRAIN | - | PRESPEC_completion F1; PRESPEC_crossfit_splits |

### 2.3 Encompassing analysis ("why the probe wins")

- **Hypothesis.** The probe's advantage on a factor's shifts is more than knowledge of the instruction type or of
  the overall risk level.
- **Controls as fixed effects.** Cells are (type, stratum, factor-specific slots) ["type"], plus the decile of the
  mean B2-predicted risk of the two prompts ["type_risk"], plus factor-specific identities (added type, companion
  types, family pair) ["strict"]. Everything is demeaned within cells.
- **Quantities.** R2_true(P) = 1 - (MSE_within(P) - V_within)/(Var_within(y) - V_within): the share of the noise-free
  within-cell shift variance a predictor explains. Encompassing coefficients: regress y on both predictors' shifts
  within cells; a positive coefficient on the candidate with the comparator present means it adds information.
- **Inference.** 10,000 pool-bootstrap draws; fixed effects re-solved in each draw exactly (cells shared by several
  pools are recomputed per draw).
- **Reading rule (frozen).** The claim is on "type_risk"; "type" and "strict" are sensitivity.
- **Limitation.** Risk deciles control risk on the probability scale only coarsely; a shift that is constant on the
  logit scale still produces probability-scale variation within a decile.

### 2.4 Do the standalone factors need more explanatory analysis?

Assessment: no. For position, appending and companions the paper's question is "is the probe's gain more than type
and risk level, and is it confined to an obvious subset?" Both are answered (2.3, `errorcut`). What remained open
was their dependence on the task; that is 3.8. `cross_model_agreement` (level C) asked whether the gain sits on the
part of a shift shared by all models; Llama's shared shares are negative for a reason not yet understood, so it
supports no statement.

Correction (2026-12-04): one further analysis was needed and has been run, 2.5.

### 2.5 Table-augmented baseline (`ladder`, POST HOC) - `P/explain_fit.py`, `P/explain_fit_test.py`, `P/explain_e1.py`

- **Question.** B2 receives the target's position as one linear number and has no explicit information on which
  instruction is last or which types surround the target. Is H2's edge on position, appending and companions just
  that structural information?
- **Predictors.** T block (type-level only): slot indicators by k; first-slot and last-slot indicators; type of the
  instruction in the last slot; types immediately before and after the target; for each companion type, whether it
  sits before or after the target. B2+T, H2+T and T (structure + T block). The T block takes the fixed structure
  penalty; B2 and H2 keep their selected penalties and H2 its selected layer. No tuning.
- **Fits.** TRAIN: out of fold on the S3 folds (`explain_fit.py`). Held-out: one fit on all 50 TRAIN pools applied
  to the 22 TEST pools (`explain_fit_test.py`); weights and predictions under `results/k10_paper/explain/`, the
  frozen `results/k10_paper/v2` tree is not written.
- **Path check.** The structure-only predictor refitted through the same path must reproduce the saved held-out
  REF_structure predictions to below 1e-6 before anything is scored. It did, for all three models
  (`tables/explain_fit_test_convergence.csv`).
- **Scoring.** The encompassing engine of 2.3 unchanged, with the predictor list REF_structure, T, B2, B2+T, H2,
  H2+T. Closing share = 1 - (R2_true(H2+T) - R2_true(B2+T)) / (R2_true(H2) - R2_true(B2)), control `type`. Pooled
  NLL of every predictor and paired differences.
- **Reading rule (fixed in the addendum).** "The probe's advantage survives the table" for a factor and model if the
  interval of the gap with the table excludes zero. Pointwise; no multiplicity correction.
- **Status.** POST HOC. Addendum `P/PRESPEC_table_baseline_ADDENDUM.md` (sha256 ab6af027..., hashed
  2026-12-04T05:29:07Z, before any table-augmented predictor was scored on TEST; logged in
  `results/k10_paper/prespec/CHANGES.md`). The registered B2-to-H2 comparison is unchanged and stays the headline;
  both are reported side by side. Claim C2.8.
- **Adopted as the primary baseline (2026-12-04, owner's decision).** `P/PRESPEC_table_throughout_ADDENDUM.md`
  (POST HOC, sha256 6c1b0f95..., hashed 2026-12-04T16:27:56Z before the held-out runs). `MIFE_EXPLAIN_BASE=table`
  (`P/explain_base.py`) substitutes B2+T and H2+T for B2 and H2 in `explain_b2.py`, `explain_g_corrected.py` and
  `explain_b1.py` (outputs suffixed `_tbl`; coefficients refitted on TRAIN, `coefs/*_tbl.json`) and in the registered
  Evaluation 1 and 2 code, called unchanged by `P/explain_registered_tbl.py` for comparison #2 (outputs under
  `results/k10_paper/explain/registered_tbl/`). Scoring only. Checks: with the switch unset the three scripts
  regenerate their TRAIN tables and coefficient files byte for byte; the frozen `results/k10_paper/tables` and
  `test/tables` trees were not modified by the runs. P1-P4 read with the frozen thresholds and Holm. The registered
  pair is reported beside the table-augmented pair everywhere. Claim C1.0.
- **Extension (2026-12-04).** `P/PRESPEC_table_throughout_EXTENSION.md` (POST HOC, sha256 5e957566..., hashed
  2026-12-04T17:31:37Z). `P/run_tbl.py` runs an existing script unchanged on the new pair and redirects every CSV to
  `<name>_tbl.csv`: `robustness_extra.py` (within-type AUROC, held-out), `completion_a.py` (error cuts), `explain_t0b.py`
  and `explain_reconcile.py` (TRAIN only). In `claims.yaml` every baseline-dependent value now points at the new
  pair and its registered pointer follows as a "registered pair" row; behaviour-only rows are identical under both
  pairs and are left as they were. Page charts default to the new pair (`REG` in `build_master.py`; suffix `_reg`
  draws the registered pair). Not switched: the archived awkwardness analyses, the task-only-state comparison (4.2),
  the static paper figures, and analyses that appear only on the older results page.
- **Limitations.** Designed after TEST had been opened for other work. A few per-type heads did not converge
  (listed in the convergence table); kept as fitted. The closing share is a ratio of two gaps and is unstable where
  the original gap is small.

### 2.6 Candidate explanations for position, appending and companions (level C, TRAIN only, exploratory)

Plan and status: `research_master/PLAN_factor_explanations_2026-12-04.md`. Six candidate properties, two per factor
(owner's framing): placement and order sensitivity (position); load sensitivity and addition-specific interference
(appending); general disruptiveness and pair-specific compatibility (companions). The distinction throughout is
between structural information (facts about the prompt) and behavioural information (how the model responds to
them). Standalone effects only; the task-dependent parts are in 3.8.

- **Coverage (design only)** - `P/explain_ref_coverage.py`. Each TRAIN pool has 10 of the 45 possible
  two-instruction lists (consecutive pairs of its chain), each in both orders, with all three tasks; each TEST pool
  has all 45. On TRAIN no companion swap in lists of three or more has both exact-pair references, and a quarter of
  append contrasts have one. Exact-pair analyses for companions are therefore possible only on TEST (E5, not run).
- **Structural blocks (E1)** - `P/explain_fit_blocks.py`, `P/explain_blocks_eval.py`. The table's columns are added in
  one fixed nested order: first/last indicators; all slot indicators by k; type of the last slot and of the
  neighbours; each companion type before/after. Structure-only heads (S + block) and text heads (B2 + block) refitted
  through the path of 2.5 with the recorded recipe, out of fold; scored with the encompassing engine on the
  registered contrasts (cells `type`), 2,000 pool-bootstrap draws. The probe is not refitted per block. Token distance
  to the end of the prompt is not a block: the structure baseline S already contains it.
- **References (E0)** - `P/explain_ref_build.py`. From k = 1 and k = 2 responses only, rates pooled over a pool's
  three tasks. Per instruction A: a(A) alone; first(A), last(A) in two-instruction lists; placement pi = last - first;
  load v = (first + last)/2 - a. Per ordered pair: interference I(A,B) = mean over orders - a(A); order
  O(A,B) = rate(A | B before) - rate(A | B after); disruptiveness d(B) = mean over partners of I(A,B). Type level:
  the same by instruction type, from the other folds' pools (pair cells shrunk to the additive row + column value
  with weight n/(n+6)). Instruction-specific deviations: gI = I - I_type, gO = O - O_type, and their means per target
  (v_dev, pi_dev) and per companion (d_dev); pair residuals rI (double-centred within pool) and rO = gO - pi_dev.
  Reliability: Spearman-Brown of the 2- vs 3-response halves within type; gate 0.70 per model, type and quantity.
- **Transfer and gap closure (E2, E3)** - `P/explain_ref_eval.py`. Row features for every target in lists of three or
  more: P = pi_dev x [last], pi_dev x relative slot; O = sum over referenced companions of +/- rO/2; L = v_dev x (k-1);
  D = sum over companions of d_dev; G = sum over referenced companions of rI; tALL = the same constructions with the
  type-level tables. A matched contrast differences these automatically (a swap changes D and G, an append changes
  L, D and G, a move changes P and O). Augmented predictor base + X: the base's predicted shift plus a per-type
  linear combination of the block's feature shifts, fitted within the engine's cells to (observed - base), out of
  fold by pool, features centred within cell and fold. Bases: 0 (reference alone), T, B2+T, H2+T, and B2, H2. Scored
  with the encompassing engine on contrasts among lists of three or more (restricted support; the probe's gap is
  reported on the same support). Closure = gap(B2+T, H2+T) - gap(B2+T+X, H2+T+X), in R2 points, with each predictor's
  own gain. Gated (primary) and ungated.
- **Two discarded implementations (not results).** Fitting the combination on prompt-level residuals degraded every
  predictor; fitting on the shift without centring within fold let cross-fitted type tables act as a spurious
  within-cell feature. Neither is saved.
- **Two-instruction strata (E4)**: read from the saved registered evaluation on the table-augmented pair.
- **Limits.** Intervals are conditional on the references and augmentation coefficients. References are
  generation-assisted. A null here is weakly measured (reliability 0.5-0.7; two partners per instruction on TRAIN).

### 2.7 Task-averaged and task-dependent parts of the advantage (`factor_task_split`, level C) - `P/explain_b3.py`

- **Question.** For position, appending and companions, how much of the probe's advantage over text is in the
  average effect of the change across the pool's three tasks, and how much in how the effect differs by task?
- **Decomposition.** Triplet = the same registered contrast under the three tasks (as in 3.8). With the registered
  weights w, observed shift y and predicted shift x: task-averaged part = weighted triplet mean; task-dependent part
  = deviation from it. sum w (y - x)^2 = sum_t W_t (ybar_t - xbar_t)^2 + sum w ((y - ybar_t) - (x - xbar_t))^2 holds
  exactly, and the sampling noise splits the same way (within part: sum wV - sum_t sum w^2 V / W_t). Advantage =
  error(text) - error(probe) per part; the noise cancels in it. Checked against a direct row-level computation
  (`T/explain_b3_reconciliation_train.csv`).
- **Reported** for B2 vs H2 and for B2+T vs H2+T on identical contrasts: total, task-averaged and task-dependent
  advantage (x1e3), the task-dependent share, the part of each that the table closes, each predictor's captured share
  of each part's noise-free variation (uncentred), and the size of each part. Pool bootstrap, 10,000 draws.
- **Relation to 3.8.** The task-dependent advantage is the same quantity as `edge_within` there; 3.8 did not report
  the total or the task-averaged advantage, so the shares are new.
- **Limits.** TRAIN only, no held-out run. Locates the advantage; explains nothing.

### 2.8 Convergence sensitivity and design audit for the next explanations (level C, TRAIN only)

- **Non-converged heads** (`convergence_sensitivity`). Every per-type head of the out-of-fold table-augmented fits
  (T, B2+T, H2+T and the block refits of 2.6) that reached the iteration cap is listed in
  `T/explain_blocks_nonconverged_train.csv`. With `MIFE_EXCL_NONCONV=1`, `P/explain_convfilter.py` drops every
  contrast whose target (instruction type, pool fold) was served by such a head in any of these fits of that model,
  and `P/explain_blocks_eval.py` and `P/explain_b3.py` are rerun unchanged otherwise (outputs suffixed
  `_convcheck`; side-by-side summary `T/explain_convcheck_summary_train.csv`). Every estimate of 2.6 (structure
  steps) and 2.7 (task split) stays inside its original interval. The held-out fits are not covered.
- **Design audit** (`factor_audit_pc`, `P/explain_pc_audit.py`). No predictor is scored and nothing is fitted.
  (A) Task-specific placement references per (pool, task, instruction) from a source set of list lengths: last
  minus first slot, and the slope on the relative slot; task-dependent part = centred over the pool's three tasks.
  (B) Exact-pair companion reference at k = 2: difference in the target's rate between its two partners.
  Reliability for both: responses {0,1} against {2,3,4}, Spearman-Brown; the projection to 20 responses is the
  Spearman-Brown prophecy. (C) Companion-swap design: type combinations, pools per combination, parameter status,
  missing two-instruction lists. (D) Instruction types, exclusive families and parameters. Used only to choose
  designs in `PLAN_position_companions_2026-12-05.md`.

### 2.9 Locator analyses for the remaining advantage (`factor_locator_position`, `factor_locator_companions`, level C)

Scripts `P/explain_l1.py`, `P/explain_l2.py`, shared machinery `P/explain_nested.py`. TRAIN out of fold, existing
predictions (B2+T, H2+T; B2, H2 beside them), registered contrasts and weights, no fitting. Every quantity is a
weighted sum of squares of z in {y, y - x} over cell structures: E_C[z] = sum_c (sum w z)^2 / W_c, with expected
noise N_C = sum_c (sum w^2 V) / W_c. For cells inside one pool these are sums over pools, so a pool-bootstrap
replicate re-solves all cell means exactly (10,000 draws, seed 20261203; one-sided p = share of replicates <= 0).

- **Three-task correction.** For a triplet y_j = g + s_j (s_j task-specific, mean zero, independent over the three
  tasks) the three-task mean is g + mean(s). Hence E[task-averaged SS] = g^2 + var(s)/3 and E[task-dependent SS] =
  2 var(s)/3. Unbiased components: task-specific = 1.5 x task-dependent; task-general = task-averaged - 0.5 x
  task-dependent. Applies to each predictor's error and so to the advantage; the sum is unchanged. Section 2.7 reports
  the uncorrected three-task split; both are kept.
- **L1a, level against sensitivity.** log-odds(prediction) = level + profile. Level = the (task, instruction) mean
  over all lists (mean over k of per-k means; "ti"), or the mean over the orderings of one list ("list"). Hybrid A =
  text's log-odds shifted to the probe's level; hybrid B = the probe's shifted to text's level. For each component:
  level part = mean of [err(text) - err(A)] and [err(B) - err(probe)]; sensitivity part = mean of
  [err(A) - err(probe)] and [err(text) - err(B)]; they sum to the advantage.
- **L1b, recurring against list-specific (position).** P = (pool, task, instruction, k, slot pair), Q = the same
  without task. Recurring task-dependent SS = E_P - E_Q; list-specific = task-dependent - recurring. Checked against a
  row-level computation (`T/explain_l1_reconciliation_train.csv`). At k = 10 a pool has one list.
- **L2, companion levels.** Swaps oriented by instruction type. C1 = (target type, companion types, k, companion
  before/after); C2 = exact swap (pool, target, companions, before/after); T = triplet; P = (C2, task).
  Type level: sum_c W_c (Z_c^2 - sum_g Z_gc^2) / (W_c^2 - sum_g W_gc^2), products across different pools only
  (unbiased for the cell mean, no noise term; verified on synthetic data, `--selftest`). Exact-swap level = E_C2 -
  noise - type level - half of the recurring task-specific SS (E_P - E_C2). Ordering level = E_T - E_C2 minus half of
  the remaining task-dependent SS. Task-specific: 1.5 x (E_P - E_C2) (same in every ordering) and 1.5 x the rest.
  Five parts sum to the total (`T/explain_l2_reconciliation_train.csv`). Subsets: core types, pools per type
  combination, parameter status, target type (2,000 draws). The bootstrap has fewer distinct pools per type
  combination than the data, which shifts replicates from the type to the exact-swap level; jackknife standard errors
  (`jk_se`) are in the table for that reason.
- **Limits.** TRAIN only. Each exact swap exists at one k inside one fixed remainder of the list and each pool has
  one instance of a type, so the exact-swap level confounds exact instructions and parameters with the pool and the
  rest of the list.

### 2.10 Explanations of the task-specific positional advantage (`factor_p2_transfer`, `factor_p1_moderators`, level C)

Script `P/explain_p12.py`. TRAIN out of fold. Target: the task-specific positional component of 2.9 (1.5 x
task-dependent; also its recurring part), text = B2+T, probe = H2+T.

- **Augmentation.** x_aug = x_base + per-type linear combination of features, fitted by weighted least squares to
  (y - x_base) with y, x and features centred within the triplet, out of fold by pool, ridge 1e-4 (features scaled).
  Because features are triplet-centred only the task-dependent part of a prediction changes. Bases: 0 (features
  alone, Level 1), B2+T, H2+T (Level 2). Reported per block: advantage before and after, closed = before - after,
  share closed, share of the total positional advantage, each predictor's own error reduction, captured share alone.
  Pool bootstrap 2,000 draws conditional on the coefficients; one-sided p.
- **V, level control (generation-assisted).** Level of a (task, instruction) = mean over k = 2..9 of logit(rate at k).
  Observed level: smoothed rate (v + 0.5) / (n + 1) from all prompts NOT in the scored prompt's chain of lists. Each
  base's per-prompt log-odds are shifted by (observed level - the base's own level); the feature is that hybrid's
  shift minus the base's shift. This is the control for starting risk and the bounded probability scale.
- **R, P2 reference (generation-assisted).** Per (task, instruction, list): slope of the rate on the relative slot,
  last-slot excess, first-slot excess; averaged per k and over k = 2..4. Features: slope x change in relative slot;
  last excess x (enters/leaves last slot); first excess x (first slot). 0.70 Spearman-Brown gate per (model, type,
  reference) on the task-centred reference (`T/explain_p12_reliability_train.csv`); Ru = ungated. Scored on k >= 5.
  Rall = the same from every other chain at any count (upper bound).
- **L, F, N, S, P1 moderators.** The four properties as in 3.3 / 3.5 / 3.6 (same standardisation, gates, clipping),
  each times (a) the type's mean shift for that (k, slot pair), cross-fitted by pool, and (b) the change in relative
  slot. "Beyond level" = block V+X minus block V. Holm across the four properties per model
  (`T/explain_p12_holm_train.csv`).
- **Supports.** k >= 5 (all blocks; primary) and all k (blocks without R). By instruction type in
  `T/explain_p12_by_type_train.csv` (500 draws).
- **Limits.** TRAIN only; closures of overlapping blocks are not additive; on all k the organisation closure for
  Gemma-9B comes partly from the probe's error rising.
- **Supports and S1.** The task-specific positional advantage is one estimand (1.5 x the task-dependent part of the
  noise-free squared-error reduction, registered contrasts, registered weights: equal weight per count k, then per
  pool, task, list and slot pair). On all counts (k = 2..10, nine strata) it is the C2.14 value; restricted to
  k >= 5 (six strata, re-normalised) it is the "advantage before" of this section. They differ only by the
  support: the advantage grows with the count on Llama and shrinks on Gemma-2B (`T/explain_l1_train.csv`, subsets).
- **Apply mode** (`MIFE_EXPLAIN_APPLY=1`; for `PRESPEC_position_explanations`). On TRAIN: per-type coefficients for
  every block and base fitted on all 50 pools (same estimator), saved with the per-(type, k, slot pair) mean shifts
  to `results/k10_paper/explain/coefs/p12_{coefs,mu}_<model>`, then applied back to TRAIN as a pipeline check
  (`T/explain_p12_train_apply.csv`; the out-of-fold tables are not touched). Held-out: saved coefficients, TRAIN
  z-score constants, TRAIN clipping range and TRAIN reliability gates applied unchanged; features centred within
  held-out triplets; 10,000 draws. `MIFE_EXPLAIN_LISTS=original` (default) keeps the original chain lists only.
  `P/explain_guard.require_named` stops `explain_l1.py`, `explain_p12.py` and `explain_org.py` before any data is
  imported unless the specification's hash matches. Verified 2026-12-05: every saved table is byte-identical after
  the change; apply-mode closures agree with the out-of-fold ones.

### 2.12 Held-out replication of the positional findings (`position_heldout`, level B)

- **Specification.** `P/PRESPEC_position_explanations.md`, frozen 2026-12-05T22:02:14Z (sha256 12a16c8f...), before
  any held-out outcome was read for it; logged in `results/k10_paper/prespec/CHANGES.md`. The .sha256 file also
  lists the hashes of the scripts and of the coefficient files.
- **Run.** `MIFE_K10_SPLIT=test`: `explain_l1.py`; `explain_p12.py` with `MIFE_EXPLAIN_APPLY=1`; `explain_org.py`;
  `explain_pos_spec_summary.py test`. 22 pools, original chain lists only, 10,000 pool-bootstrap draws. Predictions
  are the saved held-out ones; coefficients, type mean shifts, z-score constants, clipping ranges and reliability
  gates come from the training pools. The first execution of the held-out path ran without error. Per-type rows for
  types present in few held-out pools have bootstrap draws without that type; those draws are dropped.
- **Decision rules.** Five statements per model (S1-S5, section 3 of the specification); one-sided bootstrap p; Holm
  across the five; a statement replicates in a model if its estimate is positive, the adjusted p is below 0.05 and
  its side condition holds; general = at least two models, model-specific = one. Table
  `T/explain_pos_spec_summary_test.csv` (training-pool counterpart `..._train.csv`).
- **Secondary runs** (same specification): full held-out design (`MIFE_EXPLAIN_LISTS=all`, tables `*_test_alllists`)
  and non-converged heads dropped (`MIFE_EXCL_NONCONV=1`, tables `*_test_convcheck`).

### 2.11 Natural organisation and placement: behaviour (`factor_org_behaviour`, level C) - `P/explain_org.py`

- **Units.** (pool, task, instruction) for the bullet-list (50 pools) and paragraph (17 pools) instructions; lists
  of three or more. Rates per (k, slot class), mean over k. Measures: first, interior, last; last excess and first
  excess over interior; slope on the relative slot over all slots and over interior slots (k >= 4); the two excesses
  on the log-odds scale (counts pooled over k, +0.5).
- **List-likeness.** F2 of 3.5 (task-level, natural responses). Within-pool rank 1-3, and within-pool regression.
- **Analyses.** Profile by rank; contrast rank 3 minus rank 1 (paired by pool); regression slope, and the slope
  adjusted for the interior rate m and m(1 - m). Pool bootstrap 2,000 draws; two-sided p. F1 and F3 beside F2.
- **What a violation is** (`P/explain_org_text.py`). TRAIN responses only are read. Bullet lines counted line by
  line (first non-blank character '-' or '*' not followed by '*'), paragraphs by the released checker's rule; class
  none / too few / too many; agreement with the stored verifier label in `T/explain_org_text_check_train.csv`.
  Aggregated per (pool, task, instruction, k, slot class); no text is stored.
- **Examples** (`T/explain_org_examples_train.csv`): among the ten pools with the widest spread of list-likeness,
  the three whose contrast is closest to the mean contrast.

### 2.13 Behaviour-first analyses of position, appending and companions (`bf_position_behaviour`, `bf_swap_behaviour`, level C)

Folder `pilots/behaviour_factors/` (BF). Scripts `bf_build.py` (one row per (instruction list, slot), the pool's three
tasks as columns: violation rates in responses {0,1} and {2,3,4}, out-of-fold probabilities of B2, H2, B2+T, H2+T),
`bf_lib.py` (engine), `bf_position.py`, `bf_swap.py`. TRAIN only.

- **Motivation.** The structure table of 2.5 was built before its features had a behavioural basis. These analyses
  first characterise the behaviour without any predictor, then ask which structural property goes with it, and only
  then whether the probe is ahead on that property.
- **Targets** (each a linear summary of rates, computed identically for both response halves and every predictor):
  *placement* = rate at slot s of one instruction set, averaged over the k-1 orderings, minus the mean over slots
  (cell: pool x set x instruction); *arrangement* = rate in one ordering minus the mean over the orderings with the
  same set and the same target slot (cell: pool x set x instruction x slot; lists of 3+); *append shift* and *swap
  shift* = the matched shifts of 2.1 (uncentred; append includes the one-to-two transition and the former-last
  instruction).
- **Descriptions.** Prompt-only, instruction-type-level feature sets (listed in the tables), transformed like the
  target. Position: fitted per target type. Appending and companions: fitted across target types so that general,
  target-specific and pair-specific parts separate; nested in the order given in the tables.
- **Engine.** For each description, out of fold by pool, a ridge fit (relative penalty 1e-3) of (i) the task-averaged
  behaviour z and (ii) each predictor's task-averaged error z - z_P. With c the out-of-fold fit and r what was fitted,
  gain = sum w [r^2 - (r - c)^2]. For z it is the behaviour the description accounts for (share of the task-general
  signal); for a predictor's error it is what that predictor misses of the property; advantage on the property = gain
  (text) - gain(probe).
- **Component.** Task-general throughout: signal and advantage use the corrected split of 0.10; descriptions are
  fitted on other pools at type level and do not vary across the three tasks, so they can only move the task-averaged
  error. **Weights:** rows equal within a count (or transition), counts equal; NOT the registered hierarchical weights,
  so totals differ from 2.9. Pool bootstrap 2,000 draws conditional on the coefficients.
- **Limits.** Exploratory, no multiplicity correction. Type level only. The `before_minus_after` rows of
  `BF/position_behaviour_train.csv` average over cells without both sides and are attenuated; superseded by 2.15.
  Out-of-fold gains of both predictors can be negative together (shared overfitting); a difference of two negative
  gains is not read as closure (stated for the count modifier in C2.23).

### 2.14 Block closure on the registered contrasts and its verification (`bf_block_closure`, `bf_refit_verification`, level C)

Scripts `BF/bf_reg_build.py`, `bf_closure.py`, `bf_refit.py`. TRAIN out of fold.

- **Contrasts and weights.** Exactly those of 2.7 / 2.9: `encompassing.build`, registered hierarchical weights,
  triplets. dF = change of the target's structure-table columns across the contrast (position: cell mean over
  orderings).
- **Blocks** (existing columns, nothing added): O ordered companions (`before:*`, `after:*`); Bd boundary (`is_first`,
  `is_last`); N neighbours (`prev_type:*`, `next_type:*`); C controls (slot-by-count, `last_type:*`).
- **Estimand.** Corrected task-general error E_gen(P) = E_avg(P) - 0.5 E_dep(P); advantage A = E_gen(B2) - E_gen(H2).
  Augmentation: per target type, out of fold by pool, ridge fit of the triplet-mean residual of each predictor on
  dF[S]; gain_P(S) = sum W [r^2 - (r - c)^2] / sum W; closure K(S) = gain_B2(S) - gain_H2(S); share K/A. Table columns
  do not vary across a triplet's tasks, so only E_avg changes.
- **Ridge.** Relative strength from {1e-3, 0.03, 0.3, 3, 30}, chosen per block set by the summed out-of-fold gain of
  the two predictors (symmetric; `BF/closure_ridge_train.csv`). SUPERSEDED first version: fixed 1e-3, which gave
  negative own gains for both predictors (a shared overfitting penalty of 0.4 to 1.5 x 1e-3) while the closure agreed
  with the refits.
- **Sets.** Each block alone; pairs; O+Bd+N; all; each leave-one-out ("X given the other three" = all - all without
  X). Holm per model over 18 tests (O, Bd, N alone and given the rest, three factors); 5,000 draws.
- **Specificity.** Triplets split at the weighted median of the squared out-of-fold behaviour component of the block;
  advantage and closure reported as contributions of each half.
- **Verification.** Full out-of-fold refits through the path of 2.5 (recorded recipe, no tuning): B2+O, B2+N,
  B2+O+Bd+N and H2+O for all three models (`BF/refits/`), plus the existing B2+T, H2+T, B2+Tb. Refit gain =
  E_gen(P) - E_gen(P+S); refit closure = A - [E_gen(B2+S) - E_gen(H2+S)]. Result: closure agrees in sign in all nine
  cells for O and within intervals for the whole table; augmentation understates each predictor's own gain by a
  similar amount, so own gains are read from the refits.
- **Limits.** On position O, N and C change together with a move (conditional contributions small); in appending the
  appended type is also the last-slot type. All-pool coefficients for the held-out run: `BF/tables/coefs/`.

### 2.15 Cross-experiment transfer and slot-fixed examples (`bf_cross_factor`, `bf_examples`, level C)

- **Parametrisation.** For target type A and companion type B: presence P = before + after, order D = before - after
  (table columns). A move changes only D; a swap changes P and D; an append adds B after the target (P - D).
- **Transfers** (`bf_cross.py`; registered contrasts and weights, task-averaged shifts, per-type ridge 0.3,
  coefficients from the source experiment on the other folds' pools): order from swaps to position; order from
  position to swaps beyond the swap experiment's own presence fit; swap table to appends beyond a per-type mean (the
  common burden is not identified by swaps); appended-after table to swaps with the companion after / before the
  target; before-side swaps to after-side swaps. Reported: transferred gain, own gain, their ratio, slope; pool
  bootstrap 2,000. Table agreement: correlations of all-pool tables over type pairs present in 10+ pools (not
  corrected for estimation noise).
- **Why it separates order from compatibility.** Appending alone cannot (the added instruction is always after). If
  only compatibility mattered, the appended-after table would predict before-side and after-side swaps equally.
- **Examples** (`bf_examples.py`): inside every cell (pool, set, target, target slot) that contains both sides, mean
  rate with B before minus with B after; mean over cells, then pools; observed and each predictor. Pairs chosen for
  effect size (illustration only).

### 2.16 Held-out validation of ordered relationships (`ordered_heldout`, level B)

Specification `BF/PRESPEC_ordered_relationships.md` (sha256 58105aa9..., frozen 2026-12-06T03:33:52Z UTC; the .sha256
file also hashes the scripts, the coefficients and the all-training heads; logged in
`results/k10_paper/prespec/CHANGES.md`). It is the full reference for estimands, tests and decision rules; summary:

- 22 held-out pools; original chain lists primary, full design secondary; registered contrasts, weights recomputed on
  the retained contrasts with the registered function; triplets; corrected task-general error.
- Eight one-sided tests per model, Holm within model: S1 closure by O on each factor (3); S3 appended-after table gains
  more on after-side than before-side swaps; S4 order table from position moves gains on swaps beyond presence; S5
  closure by O larger in the larger-behaviour half, each factor (3). S2 (reported): each predictor's own gain; a closure
  without a positive text gain does not count. 10,000 pool resamples, seed 20261205, coefficients fixed.
- Across models: counted (three, two, one, none); no pooled test; equal-weight mean over models descriptive only.
- Secondary: other blocks; full design; full refits (B2+O, H2+O fitted on all 50 training pools before the freeze,
  applied after it; structure-only path check below 1e-7; closure also with non-converged target types dropped).
- Execution: `bf_refit_test.py apply`, `bf_reg_build.py`, `bf_heldout.py` with MIFE_K10_SPLIT=test. One invocation
  error (module path in the command) before any result; no script changed after the freeze.

### 2.17 Quotation diagnostics (`quotation_diagnostic`, level C; post hoc)

- **By target type** (`bf_diag_bytype.py`): contributions of each target instruction type to the task-general
  advantage and to the primary closure by O (same contrasts, weights, coefficients, bootstrap as 2.14 / 2.16), and
  both recomputed without quotation targets (renormalised to the remaining weight). Run on training pools (out of
  fold) and on held-out pools; the held-out breakdown is NOT in the frozen specification.
- **Head convergence** (`bf_diag_head.py`, training pools): the quotation head of Gemma-9B's all-training H2+O fit,
  which had reached the solver's cap of 200 iterations. Objective, penalties, features and standardisation unchanged;
  the saved solution is mapped to the solver's coordinates, its objective and gradient evaluated in float64, and the
  optimisation continued with an exact float64 Hessian. Compared with the title and bullet-list heads and the frozen H2
  quotation head. Per-type heads share no preprocessing, penalty selection or calibration (`cv.Engine.prepare` runs
  per head on its own rows; penalties are fixed from B2 / H2).

### 2.18 Interaction strength against ordering sensitivity (`strength_order`, level C)

Script `bf_strength_order.py`, TRAIN only. Per pool and ordered type pair (target A, companion B), task-averaged:
P = order-free strength (from the registered swaps: weighted mean shift with B entering minus leaving, averaged over
the two sides with equal weight, centred over the target's companions); D = ordering sensitivity (slot-fixed
before-minus-after as in 2.15), also for B2 and H2. Pools are split at random into four groups; strength^2 = product
of the means of groups 1 and 2, ordering^2 = product of groups 3 and 4, squared errors of a predictor's D likewise.
Products of independent groups are unbiased for the squared type-level effect, share no pool, and are task-general by
construction (task-specific leftovers do not survive across pools). 200 splits averaged; intervals from 300 pool
resamples x 40 splits. Pairs present together in 16+ pools. "Within target": ranks taken inside each target type.
Reported: rank correlations (all pairs; without quotation targets; without quotation on either side; pairs in 45+
pools; within target), thirds of strength, and the relation to the probe's advantage on ordering effects.

### 2.18a Correction of 2.18: fold-respecting estimator for the forecast errors (2026-12-06, level C)

**Issue (found on the difficulty dataset, `manyifeval_difficulty/pilots/difficulty_ordered/order_stats.py`).** In 2.18
a predictor's squared error on the type-level ordering effect is the product (obs - pred) of group 3 times (obs -
pred) of group 4. That product is unbiased only if the forecast for one group is independent of the outcomes of the
other. TRAIN forecasts are out of fold by CV fold, not by group: the model that forecasts a group-3 pool was fitted on
the other four folds, which contain group-4 pools. A predictor that learns the type-level ordering table from those
pools carries their sampling noise into its forecast, and the product is biased downward.

**Scope (audit of every K10 script that forms cross-pool products).** Only `bf_strength_order.py` splits pools into
groups and multiplies forecast errors across them. Every other split-half quantity in K10 (`bf_lib` targets,
`explain_adapt_where`, `explain_g6_support`, `explain_pc_audit`, `explain_g_corrected`, `explain_t1`, `explain_p12`,
`explain_e2`) multiplies RESPONSE halves of the same prompts, whose out-of-fold forecast saw neither half, so it is
unaffected. Inside 2.18 the affected quantities are those involving a forecast: text and probe errors, the advantage,
shares, and the correlations of strength or ordering sensitivity with the advantage (all scopes, both scales).
Strength against ordering and the ordering effect by strength third use observed rates only and are unaffected. The
figure `BF/figures/strength_vs_ordering.png` uses observed means only and is unaffected. No paper draft cites C2.31.

**Fix** (`BF/bf_order_folds.py`, adapted from the difficulty implementation; driver `BF/bf_strength_order_folds.py`;
synthetic tests `tests/test_bf_order_folds.py`). Inside each CV fold f: random halves A, B of fold f give the effect
(obs_A x obs_B) and each predictor's error ((obs_A - pred_A) x (obs_B - pred_B)); random halves C, D of the other
folds give ordering sensitivity (obs_C x obs_D) and strength (P_C x P_D, centred over companions). 100 halvings per
fold; correlations across pairs inside each fold, averaged over the five folds; shares are ratios of sums (fold means
of third means). Bootstrap: 300 pool resamples, a resampled pool enters one half with its multiplicity as weight (it
is never on both sides of a product), 20 halvings each. Thirds are thirds of sensitivity or strength measured on the
other folds. The frozen `bf_strength_order.py` is not modified (its table-building code is executed read-only); its
tables stay as the record. Tables `BF/strength_order_foldsafe_train.csv`, `..._logodds.csv`.

**Direct comparison** (`BF/bf_strength_order_estimator_check.py`, tables `BF/strength_order_estimator_check_<split>.csv`).
Both estimators target the same mean squares (effect, text error, probe error; all eligible pairs), so they must agree
when forecasts contain no outcome of the scored pools. TRAIN: the four-group probe error is lower than the
fold-respecting one for Llama and about equal for the Gemmas; no difference is distinguishable from zero. Held-out
(through the frozen specification's guard; 22 pools, fold-respecting halves formed in random pseudo-folds, averaged
over 20 assignments): no sign of a downward shift of the four-group errors. This check is noisy at 22 pools: the
ordering effect, which involves no forecast, differs between the two estimators by as much as the errors do.

**Held-out values are unaffected.** The held-out forecasts are those of the frozen 50-pool fits
(`results/k10_paper/v2/models/<model>/obj1`, `n_fitting_groups` 50, hash-checked by `mife.k10paper.predict`), so no
forecast contains a held-out outcome and the four-group product is unbiased there
(`test_fixed_predictor_four_group_is_unbiased`). The registered held-out statistics of PRESPEC_strength_order keep
the frozen estimator.

**Absolute against relative advantage.** Two different statements: (a) the absolute advantage (text error minus
probe error) grows with ordering sensitivity; (b) the probe's relative skill (advantage as a share of the effect, or
share captured) grows with ordering sensitivity. A predictor that captures a fixed share of every effect gives (a)
without (b) (`test_constant_share_gives_absolute_but_not_relative_gain`), so the correlation of sensitivity with the
advantage (rows "spearman ordering vs probe advantage") measures (a) only. (b) is read from the thirds rows: share
captured and advantage as a share, by third of sensitivity, and the strong-minus-middle contrast (the least sensitive
third's effect is about zero, so its share is undefined).

**Bootstrap calibration** (`BF/bf_order_boot_calibration.py`, table `BF/strength_order_boot_calibration.csv`).
Parametric simulation calibrated to the Llama TRAIN tables (per-pair noise SD and missingness of the real per-pool
ordering tables; true table rescaled to the fold-respecting mean square; predictors capture a fixed share of every
effect). Two scenarios: realistic (text about a fifth, probe about 0.85 of the effect) and null (equal shares, no
advantage anywhere). 100 synthetic data sets x 120 bootstrap replicates; estimand = the estimator's mean over 200
independent data sets at the same number of pools. Findings:
1. Fold-respecting estimator, weighted bootstrap, correlations: with a real relationship the bootstrap distribution
   lies about two sampling SDs below the point estimate (a replicate has about 63% distinct pools, so its halves are
   noisier and its rank correlations attenuated). Percentile intervals then under-cover badly; "basic" intervals
   (reflected) do no better. The percentile interval RECENTRED on the point estimate (shifted by est - bootstrap median)
   has close to nominal coverage, and its width matches the true sampling spread. Under the null there is no shift and
   the one-sided test (share of replicates <= 0) rejects at or below its nominal rate (conservative).
2. Shares by third (share captured by the probe): percentile intervals are adequate (slightly conservative).
3. Relative-advantage contrast (strong minus middle third): its sampling SD is large in the realistic scenario (of the
   order of the contrast's plausible range), and no interval covers well. "Not distinguishable from zero" is therefore
   weak evidence: the design cannot rule out a moderate rise in relative skill; it gives no evidence for one.
4. Frozen four-group estimator with a fixed predictor (the held-out situation, 22 pools), frozen bootstrap (the
   resampled index list is split into groups, so a duplicated pool can be on both sides of a product): with a real
   relationship the bootstrap lies about 1.8 SDs ABOVE the point estimate (the duplicate's noise is shared), percentile
   coverage about three-quarters; the recentred percentile interval is close to nominal. Under the null the one-sided
   test is conservative (rejection at or below its nominal rate), so the held-out "replicates" decisions are not
   inflated by this; only the reported percentile intervals are displaced upward. A multiplicity-weighted bootstrap
   removes the duplication but shifts downward instead (as in 1); recentring fixes both.

Consequence: corrected TRAIN tables carry `lo_recentred` / `hi_recentred`, and C2.31 cites them for the correlations.
Held-out intervals stay as frozen (percentile) and are to be read with point 4; recentring them needs the bootstrap
medians, which the frozen script does not save. Shared with the difficulty implementation (whose TEST draft reuses the
four-group estimator) on 2026-12-06.


### 2.18b Held-out validation of 2.18 (`strength_order_heldout`, level B)

**Specification.** `BF/../PRESPEC_strength_order.md`, frozen and hashed 2026-12-06T20:56:04Z UTC before any held-out
pool was read for this analysis (logged in `results/k10_paper/prespec/CHANGES.md`; `bf_guard2.py` refuses a held-out
read without a matching hash). Hashed inputs: the specification, `bf_guard2.py`, `bf_build_test.py`,
`bf_strength_order.py`, `bf_lib.py` and the held-out companion contrast caches. All matched after the run.

**What was fixed in advance.** Six one-sided tests per model (R1 strength vs ordering; R2 the same without quotation
targets; R3 ordering sensitivity vs the probe's advantage on ordering; R4 the same without quotation targets; R5 = R1
within target; R6 = R4 within target), Holm within model, no pooled test. Primary: probability scale, full held-out
design (with 22 pools the original chain lists leave most pairs in too few pools). Sensitivity, no claims: log-odds
scale, original chain lists, without quotation on either side, pairs in nearly all pools, thirds of strength. Pairs
kept if present together in at least 8 of 22 pools. The rule for "mainly between targets" (R1 holds and R5 does not)
against "also within targets" (R5 holds) was written before the run.

**Estimator.** The frozen four-group products of 2.18. On held-out pools the forecasts are those of the frozen 50-pool
fits, so the products are unbiased (2.18a); the fold-respecting estimator of 2.18a is a TRAIN correction and is not
used here.

**Outcome (claim C2.34).** Llama and Gemma-2B: six of six. Gemma-9B: four of six; R2 (without quotation targets) and
R5 (within target) do not replicate. Log-odds scale: the same pattern. Original chain lists: R5 also fails on Llama;
R2 holds on Gemma-9B with a small estimate.

**Limitations.** (1) The frozen bootstrap can place one resampled pool in two groups of the same product; at 22 pools
its percentile intervals are displaced upward by about 1.8 sampling SD and cover about 0.75, while the one-sided p is
conservative (2.18a, `BF/strength_order_boot_calibration.csv`). Intervals are reported as frozen with this caveat; no
recentred rerun was made, because it would lie outside the specification. (2) R3, R4 and R6 concern the absolute
advantage; they do not show that the probe is relatively better on order-sensitive pairs (2.18a). (3) The scope label
"pairs present in 45+ pools" in the held-out tables is carried over from the training run; the threshold applied was
20 of 22 pools. The hashed script was not edited to fix the label. (4) Five or six pools per group: low power.

### 2.19 Component audit of the explanatory analyses of position, appending and companions (2026-12-06)

Which component each analysis measures. "Overall" = the pooled shift (task-general and task-specific together); the
original controlled evaluations are overall by design and answer their own question.

| Analysis (claim) | Behaviour measured | Probe's advantage evaluated | Split used | Contrasts / weights | Supports a component-specific reading? |
|---|---|---|---|---|---|
| Evaluation 2, factor sizes, encompassing, error cuts (C2.1, C2.5) | overall | overall | none | registered | No, and not intended: overall evaluations |
| Last vs middle, first vs middle, append cost and shape, former-last, companion additive effects (C2.2, C2.3, C2.6) | means over tasks | none | none | registered or frozen-spec | Yes for behaviour: a mean over tasks is the task-general effect |
| Table-augmented baseline, share of the gap closed (C2.8) | overall within type cells | overall | none | registered | No: an overall statement. Component version: C2.13 / C2.24 |
| Nested table blocks (C2.9) | overall | overall; text side only, probe not refitted | none | registered, cells = type | No. SUPERSEDED for component statements by C2.24 |
| Type-level and instruction-specific references (C2.10, C2.11) | overall; references pooled over the pool's three tasks | overall gap on lists of 3+ | none | registered, restricted support | Partly: the features do not vary by task, so what they close is task-averaged, but the gap they are compared with is overall. The null (about zero closed) stands under any denominator |
| Two-instruction strata (C2.12) | overall | overall | none | registered | No (overall by stratum) |
| Task split of the advantage (C2.13) | averaged / dependent | averaged / dependent | exact sample split | registered | Yes for the sample split; corrected rows beside it |
| Locators L1, L2 (C2.14, C2.15) | general / specific | general / specific | corrected | registered | Yes |
| P1, P2, organisation, position held-out (C2.16-C2.19) | task-specific positional | task-specific positional | corrected | registered | Yes (task-specific) |
| Behaviour-first analyses (C2.20-C2.23) | task-general | task-general | corrected | own targets, equal weight per count | Yes (task-general), on their own targets and weights |
| Block closure, verification, specificity (C2.24-C2.26) | task-general | task-general | corrected | registered | Yes |
| Cross-experiment transfer (C2.27) | task-averaged shifts, type-level tables from other pools | none | n/a | registered | Yes: the transferred component is task-general by construction |
| Held-out validation (C2.29), quotation breakdown (C2.30) | task-general | task-general | corrected | registered, held-out | Yes |
| Strength vs ordering (C2.31) | task-general (cross-pool products) | task-general error on ordering effects | n/a | own slot-fixed cells; swaps with registered weights | Yes |

Consequences. (i) No analysis has to be rerun: every component-specific statement the investigation makes is backed by
an analysis that scores that component. (ii) C2.9's block shares and C2.8's closing shares are statements about the
overall advantage and are worded so; statements about the task-general advantage cite C2.24. (iii) The behavioural
shares of C2.20-C2.23 exist only with equal-per-count weights; the registered-weight version exists for the blocks of
the table (C2.24), not for every description. (iv) Per-type behavioural tables from the earlier frozen analyses (last
vs middle by type, former-last by transition) are means over tasks and need no correction.

### 2.20 Consistent weighting, held-out task split for all factors, log-odds sensitivity (2026-12-06)

- **Behaviour on the registered estimand** (`bf_behaviour_registered`, `BF/bf_behaviour_reg.py`, level C). The
  descriptions of 2.13 rescored on the registered contrasts with the registered weights, triplets, corrected
  task-general component (same caches as 2.14). Position: per target type; appending and companions: across types,
  nested. Ridge chosen separately for the behaviour fit (largest out-of-fold behaviour gain) and for the predictors'
  errors (largest summed gain). Main-text version (C2.32); 2.13 is the equal-weight sensitivity version. Differences of
  estimand are listed in C2.32's limits. Note: `behaviour_share` in `BF/closure_train.csv` uses the predictors' ridge
  and understates the behaviour share of blocks both predictors already have; it is not cited by any claim.
- **Held-out corrected split, all three factors** (`task_split_heldout`, level B, secondary). `P/explain_l1.py` computes
  the corrected split of 2.9 for position, appending and companions in one run; its held-out execution under
  `PRESPEC_position_explanations.md` therefore produced all three. Only position is covered by registered statements;
  the other two are reported pointwise as secondary (C2.33).
- **Log-odds sensitivity of 2.18** (`MIFE_BF_LOGODDS=1`): every per-pool effect (strength, ordering, predictors'
  ordering forecasts) divided by m(1 - m), m = the target type's mean violation rate in that pool (lists of 3+),
  clipped to [0.02, 0.98]; a first-order log-odds scale. Table `BF/strength_order_train_logodds.csv`.

### 2.21 Correction of the held-out weighting in the task split and the positional explanations (2026-12-07, post hoc)

- **What was specified.** `PRESPEC_position_explanations.md`, section 3: the registered position contrasts "with the
  registered weights (equal weight per count k, then per pool, task, list and slot pair)"; primary lists = the held-out
  pools' original chain lists (10 lists per count).
- **What the as-run code did.** `P/explain_l1.py` and `P/explain_p12.py` take the contrasts from `encompassing.build`,
  whose hierarchical weights are computed over the FULL held-out design (45 / 120 / 210 / 252 / 210 / 120 / 45 / 10 / 1
  lists at k = 2..10), then keep only the original lists WITHOUT recomputing the weights. A retained list at count k
  kept 1 / C(10, k) of its count's weight, so the counts carried 0.08 / 0.03 / 0.017 / 0.015 / 0.017 / 0.03 / 0.08 /
  0.36 / 0.36 of the positional weight (k = 2..10) instead of 1/9 each. Appending and companion contrasts were affected
  in the same way. An implementation error relative to the specification; found on 2026-12-06 by an independent review
  of the paper draft, from the code and from the by-count rows of the saved table.
- **What was not affected.** Training-pool runs (every list is original; the restriction is a no-op). The full-design
  secondary runs (`*_alllists`). `BF/bf_reg_build.py` and everything downstream of it (C2.24 to C2.30, C2.34), which
  recompute the weights. The task-explanation analyses (section 3), Evaluation 1 and Evaluation 2, which use the full
  design. `P/explain_org.py` (S5), which uses its own per-count means and no contrast weights.
- **Correction.** `P/explain_reweight_fix.py` wraps `encompassing.build`: for a held-out run on the original lists it
  restricts the contrasts before the scripts see them and recomputes the weights with the registered function
  (`encompassing.hier_weights`), after asserting that this function reproduces the registered weights on the full
  design. No frozen script, specification, coefficient file or as-run table is changed. Outputs:
  `P/explain_l1_test_reweighted.csv`, `P/explain_l1_reconciliation_test_reweighted.csv`,
  `P/explain_p12_test_reweighted.csv`, `P/explain_p12_by_type_test_reweighted.csv`,
  `P/explain_pos_spec_summary_test_reweighted.csv`. Same predictions, coefficients, estimators, bootstrap and seeds.
- **Check.** The corrected task-general advantages (B2 vs H2 and B2+T vs H2+T) equal those of
  `BF/heldout_summary_test.csv` in all nine model-by-factor cells to the printed precision.
- **Status.** The corrected values are POST HOC (computed after the as-run results were known). Both are reported;
  claims that concern the held-out split or S1 to S4 lead with the corrected values (C2.35) and keep the as-run
  values beside them (C2.19, C2.33). Logged in `results/k10_paper/prespec/CHANGES.md`.

---

### 2.21a Non-reproducing rows of the first corrected table, and their replacement (2026-12-07)

- **Established.** `P/explain_l1_test_reweighted.csv` (run of 2026-12-06 19:32 EST) contains 160 rows that four independent
  recomputations with the same code, inputs, weights, resamples and seed do not reproduce (two full bootstrap reruns, a
  sensitivity rerun, a point-estimate diagnostic; `paper_acl/tools/derive_fig2_components.py`, `diag_l1_point.py`,
  `diag_l1_byk.py`). All 160 are for Gemma-2-2B and are level / sensitivity quantities with suffix `|ti` (level_first,
  sens_after_level, level_avgpath, sens_avgpath, level_share) in the position subsets all, k 2-9, k 5-7 and in companions. Every
  other row of that table, every row for the other two models, the as-run table `P/explain_l1_test.csv` and the tables of
  `explain_p12` from the same evening (7,293 rows) reproduce to 1e-9. The original run's log shows the same contrast counts and
  weight shares as the reruns.
- **Locus.** Only the hybrid predictor HYA2 (probe's task-instruction level plus text's profile) had a different error; the
  sister hybrid HYB2, built from the same level estimates, and the list-level hybrids did not. The excess error lies in lists of
  five to seven instructions, about two-thirds of it in the task-dependent component.
- **Not established.** The cause. The pattern excludes a difference in data, code path, weights, contrasts or definitions and
  is what a few aberrant in-memory values of that one column in that one process would produce; this is an inference.
- **Handling.** The original table is unchanged and its 160 rows are SUPERSEDED by `P/explain_l1_test_reweighted_v2.csv`
  (identical in the other 3,005 rows); the rows are listed side by side in `P/explain_l1_test_reweighted_v2_changes.csv`. The
  decision table recomputed from v2 is `P/explain_pos_spec_summary_test_reweighted_v2.csv`
  (`paper_acl/tools/pos_spec_summary_v2.py`); only S2 for Gemma-2-2B differs and no Holm decision changes. Claim C2.35 points at
  the v2 tables. Regression check: `paper_acl/tools/check_reproducibility.py` (also `tests/test_paper_reproducibility.py`).
  The rerun drivers now assert that every predictor column is a finite probability in (0, 1) and every forecast shift lies in
  [-1, 1] before scoring.

---

## 3. Question 3: why the probe is better on task (developed on TRAIN out of fold; 3.2, 3.3 and 3.8 replicated on TEST, see 3.10)

### 3.1 Endpoint

For pool g, list (configuration) c, task t and instruction r in the list, let p be the observed violation rate.
Within each (g, c), over its 3 tasks and k instructions:

r_obs(t, r) = p(t, r) - mean_r p(t, .) - mean_t p(., r) + mean p(., .)

This is the task-by-instruction interaction of that list: what remains after removing what the task does to every
instruction of the list and what the list does to that instruction under every task. The same double-centring is
applied to each predictor's probabilities (r_B2, r_H2) and to every feature column.

- **Support.** Lists with all 3 tasks present; k >= 2 (at k = 1 the residual is identically zero). 2,745,000 TRAIN
  rows over 1,500 (task, instruction) cells.
- **Predictions.** p_B2 = beta_type * r_B2 with one slope per instruction type, fitted on the other folds' pools;
  likewise H2. The slope is fitted once at row level and used unchanged at every level of every decomposition.
- **Relation to the level-B task analyses.** `encompassing` on the task factor works on pairwise task swaps with
  type and risk controls; `task_varsplit` separates shared and instruction-specific variance. r_obs is the
  instruction-specific part, per list.

### 3.2 Two-stage decomposition: context-averaged effect and context-dependent modulation (`joint_decomposition`, PRIMARY) - `P/explain_b2.py`

**Terminology and presentation (owner's decision, 2026-12-04).** The decomposition and its numbers are unchanged; it is
presented in two stages and two parts are renamed.
- *Context-averaged task-instruction effect* (short: context-averaged) = the component called "persistent" in the
  code and tables (`component: persistent`, level L0): the average task-instruction relationship across the designed
  list contexts.
- *Context-dependent modulation* (short: context-dependent) = count + target slot + which companions + arrangement:
  departures from that average that go with list context. As a share it is 1 minus the context-averaged share, with
  the interval ends swapped (`one_minus` in `claims.yaml`).
- Stage 1 reports the two-part split of the real effect, of what each predictor captures, and of the probe's
  advantage. Stage 2 breaks the context-dependent modulation into count-, target-slot-, companion- and
  arrangement-dependent modulation. The five-part figure is supplementary.
- Not to be used: "direct" and "indirect" effect, or any wording that implies mediation. The split describes
  variance, not a causal pathway. "Persistent", "load-dependent" and "list-specific" remain only as code and table
  names (in the three-part ledger, load = count and list-specific = slot + companions + arrangement).


- **Hypothesis.** The task-by-instruction effect has a part common to all lists and parts that depend on the count,
  the target's slot, the identity of the companions and their arrangement; the probe's edge is not spread across
  these in proportion to the behaviour.
- **Levels.** Group means of r_a, r_b (response halves) and of each prediction:
  L0 cell (mean of the cell's nine per-count means); L1 cell x k; L2a cell x k x slot; L2b cell x set;
  L3 cell x set x slot; L4 the row.
- **At each level.** signal_L = mean[ybar_a * ybar_b]; error_L(P) = mean[(ybar_a - pbar)(ybar_b - pbar)].
- **Components** (X = signal or error; they telescope to L4 exactly):
  persistent = X(L0); count = X(L1) - X(L0);
  slot = 1/2 {[X(L2a) - X(L1)] + [X(L3) - X(L2b)]}; companions = 1/2 {[X(L2b) - X(L1)] + [X(L3) - X(L2a)]};
  arrangement = X(L4) - X(L3).
  Slot and companion identity are crossed, not nested, so each gets the average over its two entry orders (the
  Shapley value for two factors). Both orders are in the table (`slot_first`, `slot_last`, `set_first`, `set_last`).
- **Edge of a component** = error(B2) - error(H2). **Captured by P** = 1 - error(P)/signal.
  **Captured by P as a share of the whole effect** = [signal_c - error_c(P)] / signal_total (`captured_*_of_total`);
  these add over the five components to the predictor's total captured share, so a figure can show the real effect,
  each predictor's captured amount and the uncaptured remainder on one denominator. The edge share of a component is
  the difference of the two predictors' captured amounts over the difference of their totals. "Captured" is always
  defined by noise-corrected error, never by the variance of the predictions: a predictor whose predictions vary as
  much as the real effect but point at the wrong task-instruction pairs captures nothing.
- **Weighting.** Per k then equal average over k = 2..10. **Inference.** 2,000 pool-bootstrap draws.
- **Coverage.** Every (set, slot) group has k-1 >= 2 orderings from k = 3; at k = 2 it has one, so arrangement is
  zero there by construction and the set x slot level equals the row.
- **Limitations.** (i) Group means are over the design's lists: with few lists per group (short lists) a group mean
  absorbs some higher-order variation into the lower level. (ii) "Companions" is the identity of the set; the
  design's sets are consecutive runs of a chain, so not every combination of companions occurs. (iii) The equal split
  of the slot x companion overlap is a convention; the two orders differ by about one point of the edge.

### 3.3 Three-part ledger with explanatory blocks (`ledger_three`, `single_instruction`) - `P/explain_g.py`

- **Purpose.** Test explanations separately on the persistent and count ("load") parts.
- **Cell-level data.** y(cell, k) = mean of r_obs over the cell's lists at count k, in two response halves;
  13,500 rows. persistent = mean over k of y; load = y - that mean; given_count = persistent + load (exactly L1 of
  3.2). list_specific = total - given_count.
- **Base predictors.** Cell-by-count mean of r_B2 / r_H2 with one slope per type, refitted at cell level out of
  fold (unpenalised). (This refit is why the persistent edge here, 1.92 / 2.11 / 2.64, differs in the second decimal
  from 3.2's 1.91 / 2.06 / 2.60.)
- **Blocks.** Each block is a set of columns feature x 1[type], double-centred like the target and averaged to
  cell-by-count. Joint ridge, penalty on block column j = 0.1 * sum of x_j^2 over the fitting rows (fixed, no search),
  fitted on the full y of the other folds, scored with the split-sample product.
  - Four properties, each its own block: L natural response length; F natural response organisation; N natural
    propensity for the target instruction (all 3.5); S single-instruction compliance (3.6, generation-assisted).
  - Fits reported for the persistent part: each block alone; all four jointly (L+F+N+S); each of the four
    leave-one-out sets, giving "X beyond the other three" = share(L+F+N+S) - share(set without X); supporting sets
    L+F+N (no generation-assisted block) and N+S.
  - K = (N and S columns) x standardised count, used only for the count part (N+S+K).
  - W awkwardness is still computed but is an archived earlier formulation (3.9), not a fifth property.
  - **Same procedure in every row:** identical cells and counts, identical per-count weighting, each predictor's
    per-type slope refitted jointly with the block (so the base predictor is recalibrated identically whether or not
    a block is present), identical ridge penalty, identical out-of-fold folds, identical bootstrap draws.
  - **Conceptual separation of L, F, N.** L and F are properties of the whole natural answer and take the same value
    for every instruction of a task; they enter through one coefficient per instruction type. N is specific to the
    (task, instruction) pair. For rate-type instructions N is a log rate per word or per character, so it is
    length-adjusted by construction. Two instruction types have a propensity that coincides with a general property
    and are assigned to exactly one block: word count (its propensity is L; no N column) and sentence count (its
    propensity is sentence length; N column, and F3 is dropped for that type). N is undefined for title and
    quotation. Statistical overlap between blocks remains possible and is measured by the leave-one-out increments.
  - **Non-additivity.** Each row is a separate fit. Individual shares sum to 0.70 / 1.03 / 0.90 while the joint
    share is 0.62 / 0.57 / 0.56; no share is to be added to another.
- **Reported per part.** captured_alone; gain of each predictor from the block; edge left; share of the edge removed;
  increments (each property beyond the other three; S beyond N; N beyond S; K beyond N+S), each with its own
  bootstrap interval.
- **Limitations.** Blocks overlap, so shares are not additive and increments depend on which other blocks are present.
  With 15 types x several features x 50 pools the joint fit overfits on Gemma-9B: the probe's own gain on the
  persistent part falls from 1.13 (S alone) to 0.22 (all four jointly), and the text baseline's from 2.38 to 1.71
  (x10^-3). Its joint share is therefore less reliable than its individual shares.
- **Reconciliation with 3.2.** The persistent part is the same quantity. The base edge here (1.92 / 2.11 / 2.64) differs
  from the split's (1.91 / 2.06 / 2.60) only because the per-type slope is refitted at cell level in every row here.

### 3.4 Ceiling test and its reconciliation (`ceiling_test`, `reconciliation`) - `P/explain_t0b.py`, `P/explain_reconcile.py`

- **Ceiling test.** S_ind = mean[r_obs * m_other], with m_other the cell's mean r_obs over a random other half of
  the lists (halves by a hash of the list id); S_tot = mean[r_a * r_b]; list-specific = S_tot - S_ind. Edge on the
  list-independent part = MSE(mB2) - MSE(mH2), where mP is the cell mean of a predictor's residual prediction with a
  **refitted** per-type slope. Rows of all k, k = 1 included (where r_obs = 0), cell means over all rows.
- **Why its numbers differ from 3.2** (`T/explain_reconcile_train.csv`, claim C3.9):

| Choice | Ceiling test | Five-part split | Effect on the list-independent share |
|---|---|---|---|
| Cell-mean weighting | every list once (long lists dominate) | equal weight per count | effect: 0.55 / 0.55 / 0.62 vs 0.49 / 0.52 / 0.54 |
| Population | held-out half of lists | design's own lists | none once weighting is equal (0.49 / 0.52 / 0.54 both) |
| Count | one mean per cell (or per cell and count in the "same-k" variant) | separate "count" part | + about 10 points when the count is allowed to vary |
| k = 1 rows | included (zeros) | excluded | scales levels by 9/10, shares unchanged |
| Predictor's cell mean | slope refitted | slope fixed | edge: 0.50 / 0.68 / 0.66 vs 0.64 / 0.80 / 0.74 |

- **Primary: the five-part split,** because (a) it decomposes the predictors actually evaluated, with nothing
  refitted per level; (b) it is an exact identity; (c) it uses the per-count weighting of every other K10 analysis.
  The ceiling test remains a legitimate alternative question ("how well could a rescaled task-only summary of each
  predictor do?") and its numbers are reported as such, never mixed with the split's.

### 3.5 Natural-response features (`natural_features`) - `P/explain_t1.py`

From the 20 rule-free responses per task and model; halves = even / odd sample index.

| Block | Definition |
|---|---|
| L | mean log(1 + words) |
| F1, F2, F3 | share of responses opening with a heading or title-like line; mean share of lines that are list items, headings or table rows; mean log words per sentence (F3 dropped for the sentence-count instruction) |
| N | per instruction type, the checker's own count relative to exposure (log rate per word or character), or the awkwardness spec's distance for exact-count types; multiplied by -1 for "at least" instructions so larger always means further from compliance |
| W (archive) | awkwardness composite (frozen `pilots/awkwardness/PRESPEC_awkwardness.md`): the earlier formulation, a distance to compliance where one is defined and binary natural compliance otherwise. Not one of the four properties |

- **Reliability gate.** Spearman-Brown split-half reliability of the within-pool contrast >= 0.70
  (`T/task_feature_reliability.csv`). All L and F features pass (>= 0.98). N passes for every type and model except
  Llama all-capitals (0.61; zeroed). N is **undefined** for word count (its quantity is L), title and quotation (the
  form never occurs naturally): for these types propensity is "not defined", not "uninformative".
- z-scores use TRAIN tasks / cells only.

### 3.6 Single-instruction block (`single_instruction`, level D) - `P/explain_g2_features.py`

- **Status.** A generation-assisted behavioural reference. It uses verified outcomes of responses, so it is not a
  pre-generation predictor and is never compared with the probe as a forecasting method.
- **Source.** The k = 1 prompt of each (task, instruction): 5 responses. These responses are disjoint from every
  response in the k >= 2 evaluation support.
- **Features.** (i) violation rate shrunk towards its type mean with a beta-binomial method-of-moments weight fitted
  on TRAIN cells; (ii) mean distance to compliance of the 5 responses (the awkwardness spec's distance; none for
  title and quotation). z-scored within type.
- **Reliability** (`T/g2_feature_reliability.csv`): 2-vs-3 response split correlations mostly 0.6-0.9; weak for
  title and quotation, which are rarely violated alone.
- **Noise.** Measurement error in a 5-response feature attenuates its coefficient and the overlap it can show. The
  reported overlap is the measured one. A reliability correction would assume classical, cell-independent error,
  which a binomial rate near zero does not satisfy; no corrected value is reported as a finding.
- **Interpretation limit.** Single-instruction compliance is itself instruction following. Overlap with the edge
  says the probe's advantage is partly already visible with one instruction; it does not say why.

### 3.6a What single-instruction compliance represents: adaptability analyses (level C, TRAIN only, exploratory)

Framework (owner's decision, 2026-12-04). The four properties are kept and grouped: *natural generation tendencies*
(length, organisation, propensity: behaviour without the instruction) and *instruction-conditioned behaviour*
(single-instruction compliance: behaviour when the instruction is the only explicit constraint). Adaptability is not
a fifth property; the analyses below investigate what single-instruction compliance reflects. A residualised
"adaptability" feature was considered and dropped (see i).

i. **Feasibility** (`adapt_feasibility`, `P/explain_adapt_feasibility.py`; features only). Per model and type, on the
   within-pool contrast: pool-cross-fitted ridge of the single-instruction violation rate on natural length,
   organisation, propensity, natural violation rate of the exact instruction (20 instruction-free responses) and
   natural distance; Spearman-Brown reliability (2 vs 3 responses) of the raw rate, the residual and the change
   score. The natural features predict about a tenth or less, so a residual would be nearly the raw rate, and by
   Frisch-Waugh the existing "single-instruction beyond the other three" row already is the residual analysis for
   length, organisation and propensity. The change score (natural minus single-instruction compliance) equals the raw
   rate where natural compliance is constant and otherwise mostly re-measures natural compliance.
   Instruction-difficulty controls are redundant: the endpoint compares the three tasks of a pool on the same exact
   instruction.
ii. **Adaptation-required subset** (`adapt_subset`; `P/explain_g_corrected.py` with `MIFE_ADAPT_THR`). A
   pool-and-instruction group is kept if all three tasks satisfy the instruction in at most THR of their 20
   instruction-free responses (primary 0.05; 0 and 0.10 as robustness; `MIFE_ADAPT_SIDE=rest` for the complement).
   Whole groups are selected so that the three-task comparison is intact. Fits, slopes, reliability gates, clipping,
   weighting and bootstrap are those of 3.3 unchanged (all training cells, out of fold); only the cells that are
   scored change. Shares are therefore of the advantage inside the subset and are not comparable with full-dataset
   shares. `P/explain_adapt_shares.py` gives the subset's share of the effect and of the advantage. In this mode the
   script also writes absolute quantities (`edge_removed_x1e3`, `edge_removed_increment_x1e3`) and refuses held-out
   pools. Default output verified byte-identical.
iii. **By instruction type** (`adapt_by_type`): the same run's by-type table, summarised in
   `T/explain_adapt_by_type_summary_train_tbl_adapt05.csv`. Pointwise; no multiplicity correction; gated-out types
   (feature set to zero by the 0.70 rule) cannot show overlap by construction.
iv. **Where the advantage sits** (`adapt_where`, `P/explain_adapt_where.py`; no fitting). Unit: a group in the
   subset. Level = mean single-instruction violation rate over its three tasks (15 responses), bins fixed from the
   feature alone (0; (0, 0.2]; (0.2, 0.8); [0.8, 1]). Task spread = noise-free variance of the task deviations
   (products of the 2- and 3-response halves), observed range for binning. Outcomes per group from the cell export
   (`MIFE_EXPLAIN_DUMP_CELLS=1`): context-averaged signal, each predictor's noise-corrected error, edge. Adjusted
   model: weighted least squares of the group edge on level bins and spread with instruction-type fixed effects,
   then adding signal and the violation rate in lists of two or more; pool bootstrap, 2,000 draws.
- **Reading.** Predictive overlap from a generation-assisted reference; not evidence of an adaptation mechanism.
  None of i-iv has a hashed specification or a held-out run.

### 3.7 Task effect by count (`load_support`) - `P/explain_g6_support.py`

- **Different endpoint.** Cell rates at each k, double-centred within (pool, k): task mean over the pool's
  instructions and instruction mean over the pool's tasks removed. Defined at k = 1, unlike r_obs.
- **Quantities.** S_k = noise-free variance at count k (2-vs-3 response split). rho(1, k) = mean[r_1 * r_k] /
  sqrt(S_1 * S_k). The numerator uses different prompts, so needs no correction; the denominator's S_1 rests on the
  response split of 5 responses.
- **Limitation.** Probability scale: a rising base rate changes attainable variance. Per-type values at k = 1 have
  wide intervals.

### 3.8 Task-by-factor interactions (`task_by_factor`) - `P/explain_b1.py`

- **Hypothesis.** The effect of a context change on an instruction differs by task, and the probe predicts part of
  that difference.
- **Construction.** Each matched contrast of 2.1 (position, append, companion) exists for all 3 tasks of its pool
  with identical lists: 457,500 / 37,000 / 188,000 complete triplets on TRAIN. The encompassing engine of 2.3 is run
  unchanged with one fixed effect per triplet, so all quantities are on the within-triplet (task-dependent) part of
  the shift.
- **Quantities.** sig_within = Var_within(y) - V_within; share_within = sig_within / (Var(y) - V);
  R2_true within for B2 and H2; edge_within. 10,000 bootstrap draws, fixed effects re-solved per draw.
- **Limitations.** No risk control is possible inside a 3-row triplet; a risk-level sensitivity analysis (for
  example on the logit scale, or triplets binned by mean predicted risk) is still to be designed. Shares are of
  shift variance and are not comparable to 3.2's edge shares.

### 3.9 Awkwardness, shared vs specific (level B) and failure modes (level C)

- `awkwardness` is an **archived earlier formulation**: its results and method are kept (claim C3.11, page section
  "Archive") and it is not presented as an explanatory property beside the four of 3.3.
- `awkwardness`, `shared_vs_specific`: frozen specifications in `pilots/awkwardness/` and `pilots/k10_task_extras/`;
  row-level r_obs endpoint over all lists, per-type stacking; TEST with TRAIN beside it.
- `overlap_natural` (`P/explain_t3.py`): the same overlap method for L, F, N on the row-level endpoint with all
  counts; superseded for the main reading by 3.3 but retained as the all-list view and for the length and
  organisation negative result (C3.5).
- `failure_modes`: `P/explain_e5.py` classifies quotation responses by form with and without a title instruction in
  the list; `P/explain_audit.py` classifies every failing TRAIN response for bullets, quotation and title with text
  rules fixed before any output was seen. Descriptive shares; no inference.

### 3.10 Held-out replication (`P/PRESPEC_task_explanation.md`)

- **What is fixed.** Saved TEST predictions of B2 and H2 (no head refitted). Per-type slopes, block coefficients,
  z-score constants, reliability exclusions and shrinkage weights from all 50 TRAIN pools
  (`results/k10_paper/explain/coefs/`, hashes in the `.sha256`). Single-instruction features of a TEST cell come from
  that cell's own k = 1 TEST responses. Response split, per-count weighting and seeds as on TRAIN.
- **Design difference.** TEST pools contain every subset of the ten instructions at each count (45 to 252 sets) and
  11,750 prompts per task; TRAIN pools contain 10 consecutive runs per count and 2,500 prompts per task. Rows are
  weighted equally within a count on both. Consequently the "which companions" share is larger on TEST and the
  "count" share smaller; the persistent share is the same. Primary rules concern sign and majority only.
- **Primary family and outcome** (Holm across four statements per model, one-sided bootstrap p; claim C3.0):
  P1 persistent edge positive and at least half of the edge: all three models. P2 list-specific edge positive: all
  three. P3 joint overlap of the four properties with the persistent edge positive: Gemma-2B and Gemma-9B, not Llama.
  P4 probe predicts the task-dependent part of position shifts better than text: all three.
- **Why P3 fails on Llama (post-hoc diagnosis, `T/explain_g_diag_allcaps.csv`).** The failure is confined to the
  all-capitals instruction (24 TEST cells in 8 pools; the text baseline's gain from the single-instruction block on
  that type is -44.8 [-118.5, -0.2] x10^-3). Its single-instruction distance feature has SD 0.005 on Llama's TRAIN
  cells (the model almost always complies when the instruction is alone), so z-scoring with that SD sends two TEST
  cells to about 86 standard deviations (TRAIN maximum 3.9) and their predictions explode. With that type excluded,
  the cell-weighted joint share on Llama's TEST pools is 0.41 and the single-instruction share 0.30 (point estimates
  from the per-type table; no interval). The natural-response blocks are stable there (L+F+N share 0.33
  [0.14, 0.58]). The frozen result stands: P3 does not replicate on Llama, and the statement is not reworded.
- **Post-hoc correction** (`P/PRESPEC_task_explanation_ADDENDUM_scaling.md`, sha256 0f2ce138…, hashed
  2026-12-04T04:25:54Z UTC, after the frozen run and before the corrected run; code `P/explain_g_corrected.py`, a copy
  of `explain_g.py` differing only in the two rules; `explain_g.py` and its tables are unchanged):
  1. *Reliability gate for single-instruction features.* The gate of 3.5 is applied to them: a (model, type, feature)
     is kept only if Spearman-Brown 2r/(1+r) of its 2-vs-3 response split on TRAIN cells is at least 0.70
     (`T/g2_feature_reliability.csv`); undefined counts as failing; the shrunken rate uses the raw rate's reliability.
     Decisions: `T/explain_g_corrected_gate.csv` (10 or 11 of 15 types kept per model and feature).
  2. *No extrapolation.* Every standardised value in every block is clipped to that feature's TRAIN range for the
     instruction type (task-level features: over TRAIN tasks). A no-op on TRAIN.
  Applied to all models, types and blocks; no type removed; B2 and H2 not refitted; 3.2 and 3.8 not rerun. Block
  coefficients refitted on TRAIN, applied once to TEST.
- **Corrected result** (`T/explain_g_{train,test}_corrected.csv`): held-out joint share of the persistent edge
  0.56 [0.43, 0.71] / 0.69 [0.45, 0.93] / 0.74 [0.54, 0.98] (as frozen: -0.24 / 0.76 / 1.04); TRAIN 0.58 / 0.54 / 0.58
  (as frozen 0.62 / 0.57 / 0.56). Natural-response blocks are unchanged. Gemma-9B's share above 1 disappears.
- **Status of the corrected result.** Post hoc: the rules were chosen after the TEST pools had been seen for this
  analysis, although neither has a tuned parameter. It is always shown beside the frozen result and never described
  as the outcome of the frozen specification, whose P3 remains "two of three".
- **Checks made before the run.** The TRAIN rerun with coefficient saving reproduced the earlier TRAIN tables exactly;
  the application path was exercised on TRAIN; the interaction script was rerun on TRAIN and reproduced its earlier
  table exactly immediately before its TEST run.
- **Still exploratory.** The analyses were designed after K10 TEST had been opened for earlier work.

---

## 4. Question 4: representation

### 4.1 Decoding natural-response properties (`decode_natural`, level C) - `P/explain_taskonly.py`, `P/explain_t24.py`

- **Inputs.** A new extraction: the 216 task-only prompts (task text in the K10 chat template, no instruction), one
  forward pass, final prompt token, every layer; BF16, eager attention, on the Mac CPU. Stored as its own block and
  never mixed with the K10 full-prompt states (which were extracted on CUDA). Text counterpart: BGE-M3 embedding of
  the task text.
- **Model.** q = 10 principal components fitted on TRAIN tasks, ridge (lambda = 1), 5 K10 folds; the same layer row
  as H2. q fixed before looking at results; q = 5 and 20 are in the table as sensitivity.
- **Targets.** L, F1-F3 across tasks and within pool; N within instruction (per type and pooled).
- **Metric.** Held-out R2 for text, hidden and their paired difference; pool bootstrap.
- **Limitations.** 150 TRAIN tasks. Decodability shows linear availability only.

### 4.2 Task-only vs full-prompt state (`taskonly_vs_full`, level E)

Stacks on r_obs with task-only components x type. The "alone" comparison (task-only hidden vs task-only text)
changes sign between q = 10 and q = 20; adding the task-only state to H2 does not help at any q. Not a headline.

### 4.3 Decoding awkwardness from the full-prompt state (`decode_awkwardness`, level B)

Ridge per type on a 1,024-dimensional random projection, penalty by pooled out-of-fold R2 on TRAIN, applied to
TEST; one documented deviation (grid widened before the TEST run).

### 4.4 Another model's state (`swapped_state`, level C, stopped)

Refit of H2 with a different model's hidden state for the same prompt, TRAIN out of fold. Refits complete for
Llama and Gemma-2B and partial for Gemma-9B; stopped on 2026-12-04 to free the machine for 2.5. Not on held-out
pools; supports no paper statement.

**Pooled read-out (`other_model_state_pooled`, level E, 2026-12-05 audit).** The saved fit records give the pooled
out-of-fold negative log-likelihood of each other-model predictor (`BF/other_model_state_pooled_train.csv`): another
model's state recovers most of the own-state gain over text (claim C4.5). No intervals; other-model fits at the
target's penalties; controlled contrasts unscored; Gemma-9B from Gemma-2B missing. UNRESOLVED and important for any
wording about the generating model's own representations.

### 4.5 Other-model hidden state, full scoring (`other_model_scoring`, level C, 2026-12-06)

- **Question.** Is the probe's advantage specific to the generating model, or would any language model's hidden state
  for the same prompt do as well? This separates "language-model representations of the prompt beat a sentence encoder"
  from "the generating model knows something about itself".
- **Predictors.** Text B2; own state H2; other state XH2 = structure + another model's final-prompt-token state at that
  model's selected layer + instruction embedding, fitted to the TARGET model's violations with the target's H2 penalties
  (no re-tuning), same folds and recipe (`explain_fit.py` XH2 specs; the missing pair by `BF/bf_xfit.py`). No structure
  table in any of the three.
- **Other model.** Fixed in advance as the larger alternative: Gemma-9B for Llama and Gemma-2B, Llama for Gemma-9B
  (role = primary in the table); the second pairing is reported beside it (role = second).
- **Scored** (`BF/bf_other.py`): Evaluation 1 (pooled and type-macro NLL per response; pooled and within-type AUROC);
  the registered contrasts and weights for position, matched position, appending, companions, task (squared error of
  the shift); the corrected task-general / task-specific split of 0.10 for position, appending, companions. For each:
  own minus text, other minus text, own minus other, and the share of the own-state advantage the other state recovers.
  2,000 pool-bootstrap draws (AUROC: 300).
- **Task-instruction decomposition** (`BF/bf_other_b2.py`): `explain_b2.py` unchanged with one predictor substituted
  (text vs other; other vs own), outputs and slopes under `pilots/behaviour_factors/tables/`.
- **Limits.** Training pools only. Untuned penalty for the other state. Model size and family are confounded with
  "other": Gemma-2B's other model is its larger sibling. Equal predictive value does not show the two states hold the
  same information.

---


### 4.6 Other-model hidden state on held-out pools (`other_model_heldout`, level B, 2026-12-06)

**Specification.** `pilots/behaviour_factors/PRESPEC_other_model.md`, frozen and hashed 2026-12-07T00:51:08Z UTC
before any held-out pool was read for this analysis (logged in `results/k10_paper/prespec/CHANGES.md`; `bf_guard2.py`
refuses a held-out read without a matching hash). Hashed: the specification, the five scripts, `bf_lib.py`,
`explain_b2.py`, the nine heads with their records, and the training-pool slope files. All matched after the run.

**Predictors.** Registered trio (primary): text B2, own state H2 (frozen all-training fits, saved held-out
predictions), other state XH2_<src> = structure + the hidden state of model <src> at <src>'s selected layer +
instruction embedding, one head per instruction type fitted on all 50 training pools to the TARGET model's violations
with the target's H2 penalties (no tuning, no layer search). Other model fixed in advance: Gemma-9B for Llama and
Gemma-2B, Llama for Gemma-9B; the remaining pairing is fitted and reported descriptively. Table trio (secondary):
B2+T, H2+T, XH2T_<src> (the same plus the existing structure table), primary pairing only, no training-pool preview.

**Cells.** (1) Evaluation 1 pooled likelihood; (2-4) position overall, task-general, task-specific; (5-7) appending;
(8-10) companions; (11) task overall; (12) context-averaged task-instruction effect (`explain_b2.py` unchanged, with a
substituted predictor; slopes fixed on training pools). Task-general and task-specific by the corrected three-task
split (2.9). Registered contrasts and hierarchical weights; on the original lists the weights are recomputed on the
retained contrasts.

**Tests.** Per model, Family A (other minus text > 0) and Family B (own minus other > 0), one-sided, Holm within
family and model: 12 cells for the registered trio, 11 for the table trio. Pool bootstrap, 10,000 resamples (cell 12:
2,000). Counted across models, never pooled. Share recovered = (other minus text) / (own minus text), reported with
its interval, not tested, not interpreted where the denominator's interval includes zero.

**Outcome (claim C4.9).** Family A: individual violations, position (overall and task-general) and the
context-averaged task-instruction effect hold in all three models; no task-specific cell holds in any model. Family B:
no cell holds in all three models; Llama seven of twelve (individual violations, appending / companions / task
overall, the three task-specific parts), Gemma-2B and Gemma-9B two each (position overall and task-general). Table
trio, Family B: Llama eight of eleven, Gemma-2B one, Gemma-9B none.

**Difference from the training-pool reading (4.5).** Training pools had the own state ahead on position in all three
models. On held-out original lists this holds for the two Gemma models; for Llama the estimate is positive but does not
survive the correction, and its task-general part is about zero (consistent with 2.16, where Llama's task-general
positional advantage did not replicate). It holds for Llama under the full design (secondary).

**Limitations.** Penalties of the other state not re-tuned (understates it, if anything). "Other" confounded with
size and family. One head per XH2T fit at the iteration cap, kept as fitted and not diagnosed individually. Shares
unstable where the own-minus-text advantage is near zero. Predictive comparison only.

## 5. Question 5: the difficulty dataset

Not analysed here. Frozen confirmation specification: `results/k10_paper/prespec/CONFIRMATION_difficulty_2026-12-02.md`.
Transfer rules for K10 analyses: (i) replace "task" by "step version of a scenario"; (ii) run the reliability gate of
3.5 on within-scenario contrasts first; (iii) run the five-part split first and report a part as "not measurable"
if its noise-free variance interval includes zero.

---

## 6. Limitations that apply across the investigation

1. Exploratory status of everything specified after 27 November; TRAIN-only status of everything in section 3 and
   4.1-4.2.
2. Probability-scale effects: shifts, interactions and variance shares all depend on base rates.
3. Three models, one decoding setting, 15 checkable instruction types, writing tasks only.
4. All explanatory statements are about predictive overlap. No intervention on the model has been made.
5. Gemma-2B has the smallest edge and the widest relative intervals; several of its component edges are not
   distinguishable from zero.
