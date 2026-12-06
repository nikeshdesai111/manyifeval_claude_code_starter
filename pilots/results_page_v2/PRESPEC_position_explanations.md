# Specification: held-out run of the task-specific positional explanations

Status: FROZEN 2026-12-05 at the owner's instruction ("Yes, freeze with S5"), after the training-pool results
(claims C2.14, C2.16, C2.17, C2.18). The sha256 of this file is in `PRESPEC_position_explanations.sha256` and the
freeze is logged in `results/k10_paper/prespec/CHANGES.md`. No held-out outcome was read for this analysis before
the hash. The held-out pools have been opened before for other analyses, so whatever this run shows is a
replication of training-pool findings under rules fixed in advance, not a blind first look. Freezing is not the
go-ahead: the run itself still needs the owner's explicit go.

Model order: Llama-3.1-8B / Gemma-2-2B / Gemma-2-9B. Text = B2+T, probe = H2+T (the table-augmented pair, itself
post hoc; `PRESPEC_table_baseline_ADDENDUM.md`). Methods: `research_master/METHODOLOGY.md` 2.7, 2.9, 2.10.

## 1. Scope

In: for POSITION only,
- the split of the probe's advantage into task-general and task-specific parts with the three-task correction, the
  level-against-sensitivity split and the recurring share (`explain_l1.py`);
- the level control, the placement reference from short lists, and the four properties as moderators
  (`explain_p12.py`);
- the behavioural relationship between a task's natural list-likeness and the effect of placement for the
  bullet-list instruction, with the paragraph instruction as secondary (`explain_org.py`; observed rates only).

Out: companions and appending (their locator results stay training-pool only; a companion specification is
postponed); the leave-one-chain-out upper-bound reference as a claim; the classification of response texts into
failure types (training pools only); any refit of B2, H2 or the structure table; any generation.

## 2. Fixed for the run

| Item | Value |
|---|---|
| Predictions | Saved held-out predictions of B2, H2, B2+T, H2+T (`results/k10_paper/explain/predictions_test/`, heads fitted on all 50 training pools). Nothing is refitted |
| Contrasts and weights | Registered position contrasts (ordering-averaged slot pairs), registered hierarchical weights, triplets = the same contrast under the pool's three tasks |
| Lists used | PRIMARY: the held-out pools' original chain lists only (10 lists per count, chains 0-10; the same construction as every training pool). SECONDARY: all held-out lists (the full design: 45 / 120 / 210 / 252 / 210 / 120 / 45 / 10 / 1 lists at k = 2..10) |
| Component | Task-specific = 1.5 x task-dependent; task-general = task-averaged - 0.5 x task-dependent (METHODOLOGY 2.9). The uncorrected three-task split is reported beside it |
| Support for the explanations | Lists of five or more instructions (primary); all counts (secondary, blocks without the short-list reference) |
| Level control V | Level = mean over k = 2..9 of logit(rate at k); observed rate (v + 0.5) / (n + 1) from the pair's prompts in the other original chains, never the scored prompt's chain. Each base keeps its own log-odds profile and is moved to that level. Held-out outcomes of the same pool are used here by design (generation-assisted control). In the secondary full design a list is its own unit: the observed rate leaves out the scored prompt's own list |
| Placement reference R | Per (task, instruction): slope on the relative slot, last-slot excess, first-slot excess, from the original-chain lists of two to four instructions; features = reference x move, as in METHODOLOGY 2.10. Scored outcomes are lists of five or more, disjoint from the reference responses |
| Properties L, F, N, S | Exactly as in the corrected four-property ledger: z-score constants from training pools, values clipped to the training range, reliability exclusions decided on training pools (`PRESPEC_task_explanation_ADDENDUM_scaling.md`). Each enters as property x the type's mean shift for that (k, slot pair) and property x change in relative slot |
| Type mean shift per (type, k, slot pair) | From all 50 training pools |
| Reliability gate for R | Decided on training pools per (model, type, reference), threshold 0.70 (`tables/explain_p12_reliability_train.csv`); applied unchanged |
| Augmentation coefficients | Per instruction type, weighted least squares on triplet-centred shifts, ridge 1e-4, fitted on ALL 50 training pools for bases 0, B2+T, H2+T and every block; saved to `results/k10_paper/explain/coefs/p12_coefs_<model>.json`; applied unchanged to held-out pools. No search, no tuning |
| Centring | Features and shifts centred within the triplet, on held-out pools as on training pools |
| Behavioural analysis (S5) | (pool, task, instruction) cells of the bullet-list instruction (in all 22 held-out pools; paragraphs in 8), lists of three or more, original chains. List-likeness = the task's F2 from its natural responses (responses to the task with no instruction; already used in the frozen task-explanation run), raw. Measure = slope of the violation rate on the relative slot, mean over k. Within-pool regression of the measure on F2 with the task's interior violation rate m and m(1 - m) as covariates (METHODOLOGY 2.11). One-sided p = half the two-sided bootstrap p when the estimate has the stated sign |
| Inference | Pool bootstrap over the 22 held-out pools, 10,000 draws, seed 20261203; one-sided p = (number of draws <= 0, + 1) / (draws + 1). Coefficients are fixed, so the intervals are unconditional for the held-out run |
| Runs | One run. No block, support or definition is changed after the run |

## 3. Primary family (five statements per model, Holm across the five within each model)

| # | Statement | Quantity that must be > 0 | Training pools (x1e3) |
|---|---|---|---|
| S1 | After the structure table the probe keeps a task-specific positional advantage | `advantage_specific_x1e3|tbl`, all counts (k = 2..10) | 1.17 / 0.61 / 0.71 |
| S2 | Part of it is sensitivity to placement, not only the risk level | `sens_avgpath_specific_x1e3|ti`, all counts | 0.48 / 0.34 / 0.41 |
| S3 | Organisation of the natural response closes part of it beyond the observed risk level | `closed_beyond_level_specific_x1e3|V+F`, k >= 5; and the text predictor's own gain beyond the level (`text_gain_beyond_level_specific_x1e3|V+F`) has a positive point estimate | 0.22 / 0.09 / 0.16 |
| S4 | A placement reference from lists of two to four instructions closes part of it | `closed_specific_x1e3|R`, k >= 5; and the reference alone captures a positive share (`alone_captured_specific|R` > 0, point estimate) | 0.40 / 0.07 / 0.34 |
| S5 | Bullet-list instruction: the more list-like a task's natural answer, the more its violation rate rises as the instruction moves later | within-pool slope of `overall_slope` on F2, adjusted for starting risk (`explain_org`, analysis "slope adjusted for starting risk") | 0.22 / 0.40 / 0.20 (per unit of F2) |

S1 and the "advantage before" of S3 and S4 are the same estimand on two supports. The estimand is the
task-specific part (1.5 x task-dependent) of the noise-free squared-error reduction of H2+T over B2+T on the
registered position contrasts, with the registered weights (equal weight per count k, then per pool, task, list
and slot pair). S1 uses all counts (nine strata); S3 and S4 use lists of five or more (six strata, re-normalised),
because the short-list reference occupies k = 2..4. Training pools: 1.17 / 0.61 / 0.71 on all counts and 1.43 /
0.51 / 0.74 on five or more; the advantage grows with the count on Llama and shrinks on Gemma-2B.

Decision rules, fixed now (computed by `explain_pos_spec_summary.py`, which reads the result tables only):
- A statement **replicates in a model** if its estimate is positive, its Holm-adjusted one-sided p (across the five
  statements of that model) is below 0.05, and any side condition in the table holds.
- A statement is labelled **general** if it replicates in at least two models, **model-specific** if in one, **not
  replicated** if in none. The other models' estimates are always shown beside it.
- S3 and S4 are read only for what they are: overlap between the probe's advantage and a named piece of
  information. A closure produced by the probe's error rising (probe's own gain negative with an interval excluding
  zero) is reported as such and does not count as replication.
- S3 depends on S2 only for interpretation, not for testing; all five are tested regardless.
- S5 is a statement about behaviour (no predictor). It was added after the training-pool analysis showed the
  direction in all three models; it is counted in the Holm family for that reason, so the family is five, not
  four. Its direction is fixed here: positive. A negative estimate cannot replicate it.

Expected precision, stated before the run: with 22 pools instead of 50 the standard errors should be about 1.5
times the training-pool ones. On that basis S1 and S2 are well powered; S3 and S4 are moderately powered on Llama
and Gemma-9B and weakly powered on Gemma-2B, whose advantage is the smallest. A non-replication on Gemma-2B would
therefore be inconclusive rather than negative; this is said now so that it is not said afterwards. S5 is well
powered in all three models on the same basis (training-pool estimates are four to seven standard errors from
zero). Adding S5 raises the Holm multiplier for the other four statements from four to five.

## 4. Secondary (intervals reported, read pointwise, no claim of replication)

- Task-general positional advantage after the table; the uncorrected three-task split; the registered pair
  (B2, H2) beside the table-augmented pair.
- Share of the task-specific advantage that recurs across lists (all counts, and counts 2 to 9).
- Level share with the list-level definition.
- Closure by the observed risk level alone (V), with each predictor's own gain.
- Length, natural propensity and single-instruction compliance beyond the level (expected: none); all four
  properties jointly; level + reference + four properties.
- Reference beyond the level (V+R minus V); the reference without the reliability gate.
- By target instruction type: the task-specific advantage, the level's closure, and the natural-tendency closure
  beyond the level, with attention fixed in advance on bullet lists and paragraphs.
- Bullet lists, further descriptions of S5: the violation rate in the first, interior and last slot for the least,
  middle and most list-like task of each pool; the most-minus-least contrast of the slope, of the interior slope, of
  the last-slot and first-slot excess (probability and log-odds); the unadjusted regression slope.
- Paragraph instruction: the same quantities, expected sign negative, 8 held-out pools; too few pools for a claim.
- Everything above on the full held-out design (all lists), including a reference built from all lists of two to
  four instructions.
- Sensitivity to the non-converged per-type heads of the held-out fits (`tables/explain_fit_test_convergence.csv`,
  fit diagnostics only): S1 to S4 recomputed after dropping every contrast whose target instruction type had such a
  head in T, B2+T or H2+T of that model (`MIFE_EXCL_NONCONV=1`). These are number-placeholders on Llama,
  number-placeholders and keyword-frequency on Gemma-9B, none on Gemma-2B.

## 5. Reporting

- Held-out and training-pool estimates side by side for every primary and secondary quantity, same definitions.
  The training-pool column is regenerated with the coefficients fitted on all training pools and applied to the
  training pools themselves only as a pipeline check; the training-pool results that stand are the out-of-fold ones.
- Every outcome is reported, including non-replication, with the label from section 3.
- The level control, the placement reference and single-instruction compliance are described as
  generation-assisted references, not as information available before generation.
- Standalone closures of overlapping blocks are not added.
- Evidence level after the run: B for statements that replicate (developed on training pools, replicated once on
  held-out pools under this specification, table pair post hoc), C otherwise.

## 6. Implementation status at the freeze (everything on training pools only)

1. Apply mode in `explain_p12.py` (`MIFE_EXPLAIN_APPLY=1`): coefficients for every block and base fitted on all 50
   training pools and saved with the type mean shifts (`results/k10_paper/explain/coefs/p12_coefs_<model>.json`,
   `p12_mu_<model>.parquet`; their sha256 values are listed in `PRESPEC_position_explanations.sha256`). Only the
   training run on the original lists writes these files; every other run loads them. `explain_l1.py` and
   `explain_org.py` need no fitted quantity.
2. Guard: `explain_l1.py`, `explain_p12.py` and `explain_org.py` call
   `explain_guard.require_named(split, "PRESPEC_position_explanations")` before any data module is imported and stop
   on held-out pools unless this file's hash matches. Checked before the freeze: each refused.
3. Regression: after all changes, every saved training table of the three scripts is byte-identical to its
   previous version.
4. Pipeline check: coefficients applied back to the training pools give closures that agree with the out-of-fold
   ones (`tables/explain_p12_train_apply.csv`; level 0.70 / 0.12 / 0.17 against 0.70 / 0.06 / 0.17, reference 0.40 /
   0.07 / 0.34 against 0.40 / 0.07 / 0.34, organisation beyond level 0.22 / 0.06 / 0.18 against 0.22 / 0.09 /
   0.16); own gains are larger in sample, as expected.
5. Secondary paths executed on training pools as code-path tests: the full-design mode (`MIFE_EXPLAIN_LISTS=all`;
   on training pools every list is original, so only the leave-one-list-out level differs) and the convergence
   sensitivity (`MIFE_EXCL_NONCONV=1`).
6. Decision rules: `explain_pos_spec_summary.py train` reproduces the training-pool values of section 3.
7. Design, from prompts and file schemas only: every held-out (task, instruction) has 2 / 3 / 4 original-chain
   lists at k = 2, 3, 4 and original lists at every k >= 5; the held-out feature files have the required columns.
8. Not possible before the hash: an end-to-end run of the held-out code path. The first held-out run is therefore
   also its first execution; if it stops with an error, the error is fixed without looking at any result and the
   fix is logged in `results/k10_paper/prespec/CHANGES.md`.

Run order once the owner says go, each with `MIFE_K10_SPLIT=test`: `explain_l1.py`; `explain_p12.py` with
`MIFE_EXPLAIN_APPLY=1`; `explain_org.py`; `explain_pos_spec_summary.py test`. Then the secondary runs: the first
three with `MIFE_EXPLAIN_LISTS=all`, and the first two with `MIFE_EXCL_NONCONV=1`.

## 7. Owner decisions (2026-12-05)

1. Primary lists: the original chains; the full held-out design is secondary.
2. S1 and S2 stay in the primary family with S3 and S4.
3. Organisation is the primary behavioural property; length, natural propensity and single-instruction
   compliance are pre-declared secondary nulls.
4. The companion specification is postponed.
5. S5 is a fifth primary statement: the risk-adjusted within-pool slope of the placement slope on natural
   list-likeness, bullet-list instruction, direction positive.
