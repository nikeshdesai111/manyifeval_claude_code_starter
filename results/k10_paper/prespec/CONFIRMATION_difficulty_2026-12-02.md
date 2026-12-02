# Confirmation spec: K10 exploratory claims on the difficulty step-task dataset (written 2026-12-02, before any data)

Review issue X3 (`results/k10_paper/STATISTICAL_REVIEW_2026-12-01.md`). The K10 page's exploratory claims were chosen
in a sequence after its TEST was opened. This spec fixes, before any difficulty outcome exists, which of them are
re-tested on the difficulty dataset, how, and what counts as confirmed. When written, generation was still running on
Betty; no difficulty TRAIN or TEST label, feature or prediction had been read.

**Status of this file.** It is frozen here by its sha256. It does not unlock anything: the difficulty pipeline's TEST
loaders look for `results/difficulty/prespec/DIFFICULTY_TEST_PRESPEC.md` in the difficulty worktree, and that file
is written there only with the owner's decision (this spec is meant to be included in it unchanged) and the owner's
"go".

## Dataset (from `docs/handoff/HANDOFF_difficulty_steps_2026-12-01.md`, difficulty branch)
32 seed groups (20 TRAIN / 12 TEST); 3 tasks per group at 2 / 12 / 20 dependent steps (s02 / s12 / s20, same
scenario); one 10-rule pool per group from 12 difficulty types x easy / medium / hard; K10 structure (COA chains, full
pool), TEST all-subsets expansion with 2k Williams orders; Gemma-2-2B-it, Llama-3.1-8B-Instruct, Gemma-2-9B-it,
5 samples, temperature 0.6, top-p 0.9. Probes and baselines (B1, B2, H1, H2, A2) selected on TRAIN by the carried-over
K10 recipe and frozen (`cv.freeze`) before TEST is decoded.

## What is and is not confirmable
The rule types and tasks differ, so per-type and per-pair claims (quotation, title, specific companion pairs, task
families) are **not** re-tested. The general claims are. Task contrasts here are step-level contrasts.

## Inference (all claims)
TEST, 12 pools. With 12 clusters the percentile bootstrap undercovers, so the **primary interval is the
delete-one-pool jackknife-t (11 df)**; the paired pool bootstrap (10,000 draws, seed 20261203) is reported next to it.
Weights: the frozen K10 hierarchies, as in each source spec. A claim "passes" in a model by its rule below; it is
**confirmed** if it passes in all three models, **partly confirmed** if in one or two. Holm across the whole primary
family below (all claims x 3 models) is reported next to the unadjusted results; the headline uses Holm.

## Primary family (each from its K10 spec, code reused unchanged except the dataset paths)
| # | Claim (K10 source) | Statistic | Passes if |
|---|---|---|---|
| P1 | The last rule is riskier than the middle rules (`sig_last_mid.py`) | last − middle pooled over k = 3..10 | jackknife-t interval above 0 |
| P2 | The probe predicts position shifts beyond the baseline, type and risk, with only the target moving (`PRESPEC_matched_position.md`, `PRESPEC_encompassing.md`) | encompassing β H2 over B2 on matched pairs (k = 3..7), control `type_risk` | interval above 0 |
| P3 | Same for the ordering-averaged position contrast, append, companion and task (step) contrasts (`PRESPEC_encompassing.md`) | β H2 over B2, `type_risk`, per factor (4 tests) | interval above 0 |
| P4 | Every added rule raises the others' risk (`PRESPEC_append_trend.md`) | subset-append middle-slot cost, every step 3 → 4 … 9 → 10 | all 7 step intervals above 0 |
| P5 | The direction of the append trend replicates per model (`PRESPEC_append_trend.md`) | linear trend b | Llama b > 0; Gemma-2B b < 0 (interval excludes 0 in the stated direction). Gemma-9B: no prediction (reported) |
| P6 | Companion effects are mostly additive (`PRESPEC_companion_additive.md`) | share additive (point estimate) | ≥ 0.70 |
| P7 | The task (here step level) effect is rule-specific (`PRESPEC_task_decomposition.md`, interaction part) | noise-corrected task x rule interaction RMS | interval above 0 |
| P8 | Choosing the rule order with the probe lowers violations, and beats the baseline's choice (`PRESPEC_new_claims_N1_N4.md`, N1) | Gain_H2; Gain_H2 − Gain_B2 | both intervals above 0 |
| P9 | Failures are close to independent within a response (N2) | variance ratio VR | 90% interval inside [0.90, 1.10] |
| P10 | The order of the other rules is a factor the probe predicts (N3) | arrangement RMS; β H2 over B2 (`type_risk`) | both intervals above 0 |
| P11 | The probe explains more of the noise-free variation than the baseline (N4) | R²_true(H2) − R²_true(B2), raw, per factor (5 tests) | interval above 0 |
| P12 | The probe beats the baseline on who will break which rule (Evaluation 1, #2 B2 → H2) | NLL reduction | interval above 0 |

## Secondary (reported, not part of the Holm family)
- S1 Arrangement larger than the slot effect: arrangement RMS − slot RMS (paired), K10 direction > 0.
- S2 Position β with rule level added to the cells (type x level), since difficulty is designed.
- S3 Step-level dose-response (N7): mean violation rate s02 < s12 < s20 (linear trend over levels, jackknife-t), and
  the interaction (hard − easy) x (s20 − s02).
- S4 The attention probe adds beyond the hidden-state probe (β A2 over H2 > 0), seen in every K10 factor.
- S5 The probe's share of the oracle gain in N1 (K10: 0.60–0.70).

## Reporting
Every primary row is reported whatever its outcome, with TRAIN (out-of-fold) beside TEST. No claim is added, dropped
or re-thresholded after any difficulty TEST outcome is read; any later change is logged as a deviation in CHANGES.md
and in the difficulty session log.
