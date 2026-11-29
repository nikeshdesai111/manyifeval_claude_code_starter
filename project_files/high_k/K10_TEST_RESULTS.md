# K10 TEST results (all three models)

Scored 2026-11-29 14:08 ET on the Mac. TEST = 22 S3 groups, 4,526,940 rule rows per model. Predictions come from the frozen 50-group TRAIN refits. 95% CIs come from a 22-pool cluster bootstrap (B = 10,000, seed 20261203), per `results/k10_paper/prespec/K10_TEST_PRESPEC.md` (sha256 a42cbbd9…). Gemma-2-9B is scored under `K10_TEST_PRESPEC_ADDENDUM_gemma9b.md` (sha256 0cd859e4…).

Source tables: `results/k10_paper/test/tables/` (eval1_*, eval2_*, factor_e_*, per-type, calibration). One code fix (a TRAIN-only fold read in `ev.common.oof`) is logged in `prespec/CHANGES.md` and was not prompted by any TEST result.

## Evaluation 1: TEST NLL reduction per response-rule

Positive means the candidate is better. Values are the point estimate with its [95% CI], then the number of the 15 rule types on which the candidate wins.

| # | Comparison | Llama-3.1-8B | Gemma-2-2B | Gemma-2-9B |
|---|---|---|---|---|
| 1 | B1 → H1 | +0.051 [.036, .065], 14/15 | +0.044 [.026, .062], 12/15 | +0.055 [.041, .072], 12/15 |
| 2 | B2 → H2 | +0.033 [.026, .041], 14/15 | +0.032 [.026, .039], 14/15 | +0.035 [.025, .046], 11/15 |
| 3 | B2 → A2 | +0.041 [.034, .048], 13/15 | +0.033 [.024, .045], 15/15 | +0.051 [.039, .064], 14/15 |
| 4 | H2 → A2 | +0.008 [.001, .014], 7/15 | +0.001 [−.008, .011], 6/15 | +0.016 [.006, .026], 10/15 |
| 5 | B1 → B1+H | +0.048 | +0.045 | +0.046 |
| 6 | B2 → B2+H | +0.025 | +0.031 | +0.032 |
| 7 | B2 → B2+A | +0.039 | +0.041 | +0.050 |
| 8 | B2+H → B2+H+A | +0.018 [.008, .027] | +0.021 [.014, .030] | +0.021 [.014, .029] |

The CIs for rows 5–7 all exclude 0. AUROC gains point the same way; for row 1 they are +0.048, +0.045 and +0.053. For row 4, the AUROC CI includes 0 for Llama and Gemma-2-2B, and for Gemma-2-9B it is +0.009 [.002, .016].

## TEST NLL / AUROC by predictor

| Model | B2+H+A (best) | B1 | Structure only |
|---|---|---|---|
| Llama-3.1-8B | 0.330 / 0.886 | 0.413 / 0.814 | 0.424 / 0.799 |
| Gemma-2-2B | 0.421 / 0.879 | 0.534 / 0.794 | 0.545 / 0.785 |
| Gemma-2-9B | 0.322 / 0.890 | 0.408 / 0.814 | 0.423 / 0.791 |

## Evaluation 2: Delta-MSE skill on matched contrasts

Values are macro averages ×10⁻³, listed as Llama / Gemma-2-2B / Gemma-2-9B. Positive means the candidate tracks the observed changes better. Bold marks a CI entirely below 0.

| Contrast | #1 B1 → H1 | #2 B2 → H2 | #3 B2 → A2 | #4 H2 → A2 |
|---|---|---|---|---|
| Position | +1.0 / +4.1 / +2.1 (all CIs > 0) | +2.0 / +4.6 / +2.4 (all > 0) | −0.9 / −0.1 / +0.3 (all span 0) | −2.9 / −4.6 / −2.2 (all < 0) |
| Strict append | +1.3 / **−1.7** / +1.7 | +1.6 / +1.7 / +2.0 (all > 0) | −0.6 / **−4.0** / **−1.6** | −2.2 / −5.6 / −3.6 (all < 0) |
| Companion replacement | +1.5 / **−2.4** / +2.1 | +2.0 / +3.2 / +2.3 (all > 0) | −0.8 / **−1.7** / −1.0 | −2.7 / −4.9 / −3.4 (all < 0) |
| Task | +14.1 / −7.2 (CI spans 0) / +13.9 | +13.6 / +10.4 / +13.3 (all > 0) | +12.4 / +1.9 / +10.4 | −1.3 / **−8.5** / −2.9 |

## Reading, within each model

- **Pre-generation hidden states and attention beat prompt and rule embeddings in every model** (rows 1–3 and 5–8, all CIs above 0).
- **Attention on top of hidden states (row 4) adds little.** The gain is clear for Gemma-2-9B, marginal for Llama and absent for Gemma-2-2B.
- **For predicting how violation shifts across matched contexts, H2 beats B2 in every model and on every contrast.** A2 tracks those shifts worse than H2 for position, append and companion changes.
