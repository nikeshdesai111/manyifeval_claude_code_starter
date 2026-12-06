# Remaining work, prioritised (K10; deadline 7 December)

Created 2026-12-03. Status of running jobs at the time of writing: failure-mode audit finished;
other-model refits running (Gemma-2B done; Llama in progress).

## A. Essential before any new claim enters the paper: DONE on 2026-12-03

| # | Work | Outcome |
|---|---|---|
| A1 | Frozen, hashed specification for the split, the four-property ledger and the interactions | `pilots/results_page_v2/PRESPEC_task_explanation.md`, frozen 2026-12-04T03:27:24Z UTC |
| A2 | Single TEST run with TRAIN beside it, all coefficients from TRAIN | Run; P1, P2, P4 replicate in all three models; P3 in two of three (not Llama) |
| A3 | Ledger and page rebuilt with held-out values; claims downgraded where needed | C3.0 added; C3.5 and C3.6 now "partial" |

**A4 (done 2026-12-03).** The Llama failure of P3 is confined to the all-capitals instruction: a near-constant TRAIN
feature standardised with a tiny spread, two held-out cells about 86 standard deviations out (`METHODOLOGY.md` 3.10).
The frozen result stands.

**A5 (done 2026-12-03).** Post-hoc correction under a hashed addendum (reliability gate for single-instruction features;
clipping to the TRAIN range). Corrected held-out joint overlap is positive in all three models (0.56 / 0.69 / 0.74).
Both results are in the ledger; the corrected one is labelled post hoc.

## B. Robustness required before the methodology is final

| # | Work | Why | Cost |
|---|---|---|---|
| B1 | Risk-level sensitivity for the task-by-factor interactions (triplets binned by mean baseline-predicted risk, or logit-scale shifts) | A pure change in overall risk creates probability-scale interactions | 2-3 hours |
| B2 | Sentence-count instruction: why the probe is worse than text on two models | An unexplained sign in the per-type table | 1-2 hours, one diagnostic table |
| B3 | The few non-converged per-type heads in the table-augmented refits (number-placeholders, keyword-frequency; `tables/explain_fit_test_convergence.csv`). Training-pool fits checked 2026-12-05: excluding the affected contrasts changes no conclusion (METHODOLOGY 2.8); the held-out fits are still unchecked; Llama's negative shared shares in the cross-model analysis | Unresolved anomalies; neither supports a claim today | 1-2 hours each; may end as "dropped" |
| B4 | Seed and split sensitivity of the five-part split (a second random response split; leave-one-fold-out slopes) | The split rests on one 2-vs-3 response split | 1 hour |

## C. Useful supporting work

| # | Work | Status |
|---|---|---|
| C1 | Failure-mode audit for bullets, quotation, title; then test a matching natural-response property per mode | descriptive audit done (C3.14); second half not started |
| C2 | Distributional natural propensity (probability of natural compliance, spread of the checker count) | not started; cannot help title or quotation |
| C3 | Type groups declared in advance for the per-type tables (about 33 instructions per type is thin) | not started |

## C'. Context-averaged analysis: status on 2026-12-04

Complete for the paper's main claim: each property alone, the three natural tendencies jointly, the
single-instruction increment and all four are run on training and held-out pools for both pairs, with each
predictor's own gain (C3.4, C3.5, C3.15).

| # | Work | Status |
|---|---|---|
| C4 | Held-out run of the adaptation-required subset (C3.17) under a hashed post-hoc specification | Optional. Needed only if the subset result is stated beyond "on training pools". Scoring only; one run. |
| C5 | More single-instruction responses for quotation, title, keyword existence | Would need new generation, which is out of scope. Without it adaptability cannot be tested for these types. |
| C6 | Further adaptability modelling (residualised feature, change score) | Not recommended: natural tendencies predict about a tenth or less of single-instruction compliance (C3.16). |

## C''. Position, appending, companions: status on 2026-12-04

E0-E4 of `PLAN_factor_explanations_2026-12-04.md` are run on training pools (C2.9-C2.12).

| # | Work | Status |
|---|---|---|
| C7 | E5: one exploratory held-out run of the exact-pair analysis (companion compatibility cannot be tested on training pools; held-out pools have nine partners per instruction) | Owner's decision. Low prior after the training-pool null; scoring only; needs a hashed specification. |
| C9 | Targeted explanations for position and companions: `PLAN_position_companions_2026-12-05.md`. Step 1 (L1, L2) done 2026-12-05 (C2.14, C2.15). Gates: P1 and P2 pass in all three models; the companion exact-swap level is not established in any model after adjustment, and C2' is mis-targeted (advantage sits on quotation, title, bullet and no-comma targets) | Owner's decision on P2 / P1, and on how to pursue companions (by-target account; C1 held-out has low expected yield). |
| C11 | DONE 2026-12-05: held-out run of the positional findings under `PRESPEC_position_explanations.md` (C2.19): S1, S2 general (three models); S3 general (Llama, Gemma-2B); S5 general (Gemma-2B, Gemma-9B); S4 model-specific (Llama). Open: owner's decision on which of these go in the paper and where | (was:) Needed before either is stated beyond "on training pools". Coefficients fitted on all training pools, applied once. Specification: `pilots/results_page_v2/PRESPEC_position_explanations.md` (FROZEN 2026-12-05T22:02:14Z, sha256 12a16c8f…; five primary statements S1-S5; apply mode, full-design mode and convergence sensitivity verified on training pools; decision rules in `explain_pos_spec_summary.py`). NOT RUN: the held-out run needs the owner's explicit go. |
| C10 | Held-out run of the task split with the three-task correction (C2.13, C2.14) | Needed before the corrected split is stated beyond "on training pools". Scoring only; needs a hashed specification. |
| C8 | Held-out run of C2.9 and C2.10 (structure blocks, type-level transfer) | Needed only if these are stated beyond "on training pools". Block refits on all training pools would be required for C2.9. |

## D. Optional; omit if time is short

| # | Work | Why optional |
|---|---|---|
| D1 | Other-model hidden state (refits for Llama and Gemma-9B, then the ladder analysis) | Refits are slow; the question is secondary to the paper's argument |
| D2 | Task-only vs full-prompt state beyond a supporting sentence | 150 tasks; sign depends on dimensionality |
| D3 | Property-by-context models for the list-specific part | Most of that part is unpredicted by the probe itself; low expected yield |

## Standalone position, appending and companion effects

No further explanatory analysis is recommended. Their "why" question is answered at the depth the paper needs
(`METHODOLOGY.md` 2.4), and their interaction with the task is covered by the task-by-factor analysis. Making these
branches as deep as the task branch would add experiments without adding a claim.

## Suggested order

4 Dec: B1, B4. 5 Dec: B2, B3, narrative decisions with the owner. 6-7 Dec: paper text for Section 5.4 and the
appendix from the ledger.

## Not part of this list

Anything on the difficulty dataset. Its held-out groups are sealed and its specification is handled in its own
worktree.

## E. Status after the audit of 2026-12-06

Added to the master since 5 December: behaviour-first analyses (C2.20-C2.23), block closure with verification and
specificity (C2.24-C2.26), cross-experiment transfer and examples (C2.27, C2.28), the held-out validation of ordered
relationships (C2.29), the quotation diagnostics (C2.30), strength against ordering (C2.31), the other-model state
read-out (C4.5), the component audit (METHODOLOGY 2.19) and the definitions of the two decompositions (METHODOLOGY 0.10).

| # | Item | Importance for the paper | Status |
|---|---|---|---|
| E1 | Other-model hidden state: score the saved training-pool predictions on Evaluation 1 and 2 and the task split; fit the missing Gemma-9B pair; then decide on a held-out run | **Important.** Decides whether "the generating model's own state" can be claimed | Not started; owner's decision |
| E2 | Which estimator of decomposition A the paper reports (exact sample split, corrected split, or both) | **Important** for consistent wording | Owner's decision (open since 5 December) |
| E3 | Held-out run of the corrected task split for all three factors (C2.13 / C2.14 beyond position) | Useful. Held-out values now exist for the task-general advantage of all three factors (C2.29) and for the task-specific positional advantage (C2.19); the task-specific advantage for appending and companions has no held-out value | Scoring only; needs a short hashed specification |
| E4 | Behavioural shares of C2.20-C2.23 with the registered weights | Optional. The registered-weight version exists for the table's blocks (C2.24) | Not started |
| E5 | Held-out versions of the behaviour-only findings (description shares, strength against ordering) | Optional; the closure and transfer statements that rest on them are validated | Not started |
| E6 | Strength against ordering on the log-odds scale | Optional robustness for the between-target relationship | Not started |
| E7 | Held-out run of the adaptation-required subset (C3.17) | Optional (unchanged from C4 above) | Not started |
| E8 | Risk-level sensitivity for the task-by-factor interactions (B1 above); seed and split sensitivity of the five-part split (B4 above) | Useful robustness, unchanged | Not started |
| E9 | Nonlinear heads, task-embedding interactions, stronger text encoder | Deferred by the owner on 2026-12-05; to be stated as a limitation | Deferred |
| E10 | The task-general advantage that remains after the whole table on appending and companions | Unexplained; no type-level property tested accounts for it; the design cannot resolve exact-instruction effects | Open finding, no experiment proposed |
| E11 | Commit: nothing since 12fc7d0 is committed (research_master, pilots/results_page_v2 additions, pilots/behaviour_factors) | Housekeeping | Owner's go-ahead needed |

## F. Targeted checks before the paper (owner's list of 2026-12-06): status

| Item | Status |
|---|---|
| 1. Other-model hidden state | Stage A DONE on training pools (C4.6-C4.8): most of the advantage is recovered by another model's state; a model-specific part remains, clearest for position. Stage B (held-out: hashed specification, six all-training fits, about 2 to 3 hours) awaits the owner's decision |
| 2. Corrected split as primary estimator | DONE (METHODOLOGY 0.10; C2.13 labelled supporting) |
| 3. Held-out corrected split for appending and companions | DONE from the existing frozen run (C2.33, secondary rows) |
| 4. Strength versus ordering on held-out pools | Log-odds sensitivity DONE on training pools. Held-out specification frozen and run 2026-12-06 (PRESPEC_strength_order; tables BF/strength_order_test*.csv); its claim entry is NOT yet in claims.yaml. **Estimator correction 2026-12-06 (METHODOLOGY 2.18a):** TRAIN forecast-error rows of C2.31 recomputed fold-respecting; held-out values unaffected by the leak. After the correction the log-odds ordering-advantage relationship for Gemma-9B without quotation is not distinguishable from zero. Open: the frozen held-out bootstrap lets a resampled pool fall into two groups of one product (see 2.18a for its calibration) |
| 5. Adaptation-required subset on held-out pools | Recommended against (low power; one-model result on training pools); not run |
| 6. Consistent weighting for main-text behaviour | DONE (C2.32, registered contrasts and weights; C2.20-C2.23 kept as the equal-weight sensitivity version) |
