# What explains the probe's gain, factor by factor (exploratory; DRAFT 2026-12-03, not frozen, nothing run)

Purpose: turn each control (position, count, companions, task, overall ranking) into a statement about **what kind
of information is needed** to predict the shift, and **whose** information it is. Motivation and the takeaways
these tests are meant to earn: `paper/notes/TAKEAWAYS_rewrite_2026-12-03.md`. This replaces the position-only
scope in `paper/notes/SCOPE_position_why_2026-12-03.md`; its Phases 0-2 are special cases of E1.

Status: K10 TEST is open, so everything here is exploratory. Order of work: develop on TRAIN out-of-fold only;
Nicky approves this file; it is renamed `PRESPEC_explain_gain.md` and hashed (`.sha256`, as the other specs); only
then is anything run on TEST. TEST is reported with the TRAIN replication beside it.

Unchanged from `PRESPEC_encompassing.md` unless stated: the matched contrasts, the observed shift y, the noise
variance V, the controls (`type`, `type_risk`, `strict`), the row weights, R²_true, and the paired pool bootstrap
(10,000 draws, seed 20261203, fixed effects re-estimated in every replicate). Models: Llama / Gemma-2B / Gemma-9B.

## E1. Explanation ladder (all four factors and Evaluation 1)

Each rung is a predictor; each names a kind of information.

| Rung | Predictor | Information | Needs |
|---|---|---|---|
| 1 | REF_structure | k, linear slot, companion types, lengths | saved predictions |
| 2 | T | a type-level table: rung 1 plus the T block below | refit (structure only, CPU) |
| 3 | B2 | frozen text embeddings of prompt and instruction | saved |
| 3T | B2 + T | text plus the table | refit |
| 4 | H2 | the model's own hidden state | saved |
| 4T | H2 + T | hidden state plus the table | refit |
| 5 | XH2 | another model's hidden state (S + R + other model's H) | refit (E3) |

**T block** (type-level only; no exact-instruction or task identifiers, because test pools have new instructions
and tasks): slot indicators by k; first-slot and last-slot indicators; the type of the instruction in the last
slot; the types of the instructions immediately before and after the target; for each companion type, whether it
sits before or after the target. One per-type head, as now, so every term is already specific to the target type.

**Fitting.** The T block is added to the structure block and takes the structure penalty (fixed at 10, never
tuned). B2 and H2 keep their selected prompt and instruction penalties and H2 its selected layer (16 / 27 / 21).
No re-tuning. Refit per TRAIN fold for out-of-fold predictions, and once on all TRAIN pools for TEST.

**Reported, per model and factor (TRAIN then TEST):** R²_true raw and within `type` and `type_risk` for every rung;
the pre-specified Evaluation 2 Δ-MSE for 3T → 4T; for Evaluation 1, NLL and within-type AUROC for every rung.
Also, descriptively from saved predictions, the B2 → H2 NLL gain by k (by type already exists:
`results/k10_paper/test/tables/eval1_per_type.csv`).

**Closing share** for a factor = 1 − [R²_true(4T) − R²_true(3T)] / [R²_true(4) − R²_true(3)], control `type`.

**Reading rule (fixed at freeze).**
- Closing share ≥ 2/3 on TEST and TRAIN: "a type-level table is enough for this factor; the probe had learned the
  table". The paper then says so and stops describing the gap as the hidden state knowing more.
- Closing share ≤ 1/3 on both: "not a table; the hidden state reflects something specific to the prompt".
- Otherwise: "partly a table", with both numbers.
- If rung 2 alone reaches rung 3 (interval of T − B2 includes zero or is positive), the text embedding adds nothing
  beyond types for that factor, and the paper's "the text already explains" wording changes to "types explain".

## E2. Shared across models, or specific to each (saved outcomes and predictions only)

All three models answered the same prompts, so every matched contrast exists three times.

1. **Agreement of the real shifts.** For each factor and model pair, the noise-corrected correlation of observed
   shifts within `type` cells: cov(y_A, y_B) / √[(var y_A − V̄_A)(var y_B − V̄_B)]. Sampling noise is independent
   across models, so the covariance needs no correction.
2. **Where the probe's gain sits.** Let d = (H2's predicted shift − B2's predicted shift) for model A, and c = the
   mean observed shift of the other two models. Report cov(d, c) / cov(d, y_A) within `type` cells: the share of
   the probe's extra predictive signal that also predicts the other models' shifts. Noise in c is independent of d,
   so the ratio needs no correction.

**Reading rule.** For a factor, agreement ≥ 0.7 in all three pairs: "the effect is a property of the prompt".
Agreement ≤ 0.3: "the effect is specific to each model". For the gain: share ≥ 2/3 "the probe's extra signal is
about the prompt"; ≤ 1/3 "about this model". Both on TEST and TRAIN, or reported as mixed.

## E3. Whose hidden state (refits)

XH2 for target model A = S + R + the hidden state of source model B, with A's outcomes, folds and heads. Both other
models serve as source (six fits in all). Layer: the source's own selected layer. Penalties: the target's selected
H2 penalties, no tuning. Hidden states are cached for TRAIN and TEST for every model; nothing is extracted. The
code path exists in `k10paper/cv.py` (the other-generator reference, off by default) and needs the instruction
block added.

**Reported:** the E1 quantities for XH2, and own-state advantage = R²_true(H2) − R²_true(XH2) per factor.

**Reading rule.** XH2 above B2 with own-state advantage not distinguishable from zero for both sources: "a language
model reads the prompt better than a text encoder; the state need not be the model's own". Own-state advantage
above zero on TEST for both sources and positive on TRAIN: "the model's own state carries information about its
own failures". Anything else is reported as mixed, by source.

**Known asymmetries, to be stated with the result.** No penalty tuning or layer search for XH2 favours the model's
own state; if the advantage is large, a tuned XH2 is run as a robustness check before any claim. Hidden sizes
differ (4096 / 2304 / 3584).

## E4. Task: why the readable rule measures weakly (saved awkwardness scores only)

The named cases suggest "an instruction fails when it runs against the task's natural response", yet awkwardness
accounts for 16 / 25 / 16% of the probe's task advantage. Using `awk_scores_{train,test}.csv` as they are:

Target: the double-centred task × instruction residual of the awkwardness spec, with its per-type stacking
(TRAIN out-of-fold; TEST with the saved TRAIN coefficients). For awkwardness alone, B2, H2 and each with awkwardness:

1. Share of the residual's sum of squares explained, per k then averaged over k; overall and per type. The target
   includes sampling noise, so the ceiling is below 100 and predictors are compared on the same cells.
2. The same on "large" cells and on the rest. Large is defined without the model's own outcomes (selecting on five
   responses would select noise): the mean residual of the other two models is at least 20 points in absolute value.
3. Awkwardness reliability per type, from `awk_reliability_train.csv`, beside 1.

**Reading rule.** High share on large cells and near zero elsewhere: "the readable rule covers the extreme cases; the
probe's advantage is in the ordinary ones". Low everywhere with low reliability: "the measure is too coarse to
test the rule". Low everywhere with high reliability: "the rule is not the explanation".

## E5. Named cases (stored responses only; descriptive)

For the companion example (a title instruction raises quotation violations by 52 / 53 / 29 points): among stored
responses to prompts with at most four instructions that include the quotation instruction, with and without a
title instruction, the form of each response by a deterministic string check: wholly quoted; title first and then a
quoted body; quotation marks on the first line only; no outer quotation marks; other. This says whether the largest
companion effect is a mechanical conflict between two checkers, and whether its form is the same in each model.
No regeneration and no re-verification; if the responses are not on this machine, E5 is dropped.

## Rules

- Nothing is regenerated, re-verified or re-extracted. One MPS job at a time (CPU fallback in `cv.py`).
- Tables: `pilots/results_page_v2/tables/explain_*.csv`. Every reported number comes from one.
- No edits to the paper drafts, PAPER_STRATEGY.md, PAPER_OUTLINE.md or the results page, and no commit, without
  Nicky's OK.
- Intervals are pointwise. With four factors, three models and several rungs, the reading rules above are the only
  claims; no result outside them is promoted afterwards.

## Decisions before freezing

1. T block contents (above). Adding more terms later would be a new spec.
2. Thresholds in the reading rules (2/3 and 1/3; 0.7 and 0.3).
3. XH2 without tuning or layer search, with the tuned version only as a robustness check.
4. Whether E3 runs on the Mac (it competes with the difficulty runs) or on Betty.
5. Attention stays out (owner decision 2026-12-02).
