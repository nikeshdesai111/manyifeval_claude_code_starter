# DRAFT — D4 / D6 stacking: TRAIN comparison and proposed change (for owner decision)

| | |
|---|---|
| Status | **Adopted by the owner on 2026-12-03 (proposals 1–4)** and applied to the draft prespec (sections 4, 5, 7 D4/D6, 9, 11, 12, 13, 14, 15, 16, appendix A) and to `ev/difficulty_tests.py`. TRAIN only (20 pools, out of fold). Item for the section 16 change list of `DRAFT_DIFFICULTY_TEST_PRESPEC_2026-12-02.md`. Nothing frozen, nothing TEST read. |
| Code | difficulty worktree: `src/mife/difficulty/probe/ev/stacking_compare.py`; tables `results/difficulty/probe/tables/dtest_stacking_{selection,variants}_train.csv` |
| Disclosure | The spec version's D4 / D6 (V0) had already been seen when this comparison was set up (`dtest_verdict_train.csv`). The selection rule below was written into the script before D4 / D6 were computed for V1–V4. |

## 1. Problem
As specified (section 4: per rule type, unpenalised logistic on logit(pred), plus 8 design terms for "+D"), the stacked predictors are worse out of fold than the raw predictions in all three models (Llama: B2 0.509 → B2c 0.516 → B2+D 0.523 nats). Calibration differs from pool to pool, and 16 training pools do not pin down 2–10 coefficients per type. D4 then partly rewards the baseline's larger estimation penalty, and D6 comes out negative (about −0.38).

## 2. Variants and the fixed selection rule
V0 spec; V1 slope fixed at 1 (raw prediction as offset), per type; V2 one model for all types (intercept + slope [+ 8 design terms]); V3 V0's terms ridge-shrunk toward the identity, penalty by inner CV; V4 slope fixed at 1, one model for all types.

Rule (judged only on each variant's own out-of-fold NLL, in every model, tolerance 0.001 nats): (a) recalibration does not hurt (B2c ≤ B2, H2c ≤ H2); (b) adding the design does not hurt (B2+D ≤ B2c, H2+D ≤ H2c); among passing variants, lowest mean NLL.

## 3. Result (NLL, equal per k then pool)

| Variant | (a) recal. OK in all 3 | (b) design OK in all 3 | mean NLL of stacked predictors |
|---|---|---|---|
| V0 spec | no | no | 0.493 |
| V1 offset, per type | yes (identity) | no | 0.496 |
| **V2 shared** | **yes (improves: Llama B2 0.509 → 0.503, H2 0.492 → 0.487)** | no (+0.001 to +0.003) | **0.472** |
| V3 shrink | no | no | 0.480 |
| V4 offset, shared | yes (identity) | no | 0.477 |

**No variant passes (b).** Even 8 design terms shared over all types make out-of-fold predictions slightly worse. So on TRAIN, the designed rule and step levels add no predictive information beyond B2 or H2. B2 reads the level from the rule text (the parameter is stated in it), and the strong within-type level effect (D1, +27 to +34 pts) is already in the baseline.

## 4. What this means for D4 and D6

| | Llama | Gemma-2B | Gemma-9B |
|---|---|---|---|
| D4 under V2 (B2+D − H2c, nats) | 0.018 [0.009, 0.027] | 0.027 [0.015, 0.039] | 0.031 [0.019, 0.043] |
| B2c − H2c under V2 (D6 denominator) | 0.016 | 0.024 | 0.028 |
| D6 under V2 | 0.01 [−0.04, 0.05] | −0.12 [−0.21, −0.03] | −0.09 [−0.16, −0.02] |

- **D4** is well defined under V2 and positive in all three models. Because "+D" adds nothing, D4 ≈ the probe's recalibrated edge (B2c − H2c).
- **D6** is close to 0, and slightly negative in the Gemmas: the design terms' estimation noise hurts B2+D a little more than H2+D. It cannot reach its intended reading ("how much of the edge is designed difficulty") when difficulty adds no information to either predictor; a negative share here is an artefact, not a finding.

## 5. Proposal (owner decides)
1. **Stacking = V2** (one per-model recalibration over all types; "+D" = the same plus 8 shared design terms). It is the only variant whose recalibration helps out of fold in every model and it has the lowest NLL. This departs from the rule in section 2, which no variant could meet: the fallback is (a) plus lowest NLL.
2. **D4 stays primary** in family E, computed under V2.
3. **D6: move from family E to secondary**, reported with the TRAIN finding that designed difficulty adds no out-of-fold information beyond B2 or H2. This is a change made because of a TRAIN result and must be listed as such (section 16, item 6). Alternative: keep D6 in family E as specified; on TRAIN it would read "no evidence", at the cost of one Holm slot.
4. Add to D4's "reported beside it": the out-of-fold NLL of B2, B2c, B2+D, H2, H2c, H2+D (the "does difficulty add information" check).
