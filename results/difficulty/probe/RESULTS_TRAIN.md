# Difficulty dataset: TRAIN results (draft TEST pre-specification)

Status: TRAIN only (20 pools, grouped-CV out-of-fold predictions); the 12 TEST pools are sealed. Spec: `results/k10_paper/prespec/DRAFT_DIFFICULTY_TEST_PRESPEC_2026-12-02.md` (main checkout / branch `claude/results-page-v2`), with the 2026-12-03 sign-offs (awkwardness floor rules and gate; stacking V2 and D6 secondary). Every number below is read from a saved table by `src/mife/difficulty/probe/ev/results_train.py`; intervals are 95% delete-one-pool jackknife-t on 19 df unless stated. TRAIN results inform code, wording and the open decisions only (spec section 16).

## Summary

- **Rule difficulty works as designed.** Within a rule type, the hard version is broken +27.4, +30.9, +33.9 pts more often than the easy one (D1 passes in all three models).
- **Task difficulty (2 → 20 steps) is weak.** D2 = +3.34, +1.49, +0.15 pts; it passes Holm only for Llama-3.1-8B. The planned rule level × step interaction (D3) shows no evidence in any model.
- **The probe beats a baseline told the designed difficulty** (D4 passes in 3 of 3 models: +17.9, +26.9, +31.1 ×10⁻³ nats). Telling either predictor the designed levels adds no out-of-fold information (the rule text states the parameter), so designed difficulty's share of the probe's edge (D6, secondary) is ≈ 0.
- **The probe's edge on step shifts (D5) and awkwardness's share of it (W1) show no evidence.** On the step × rule interaction the probe's edge over B2 is itself not distinguishable from 0, so W1 has little to explain (the gate passed in all three models).
- **D7:** the probe's advantage is smaller for hard rules than for easy rules of the same type for Llama-3.1-8B (the others point the same way).
- **Confirmation of K10 (P1–P12):** 11 claim rows pass Holm in all three models (P1, P2, P3-position, P3-append, P3-companion, P7, P8, P9, P10, P11-position, P11-position_matched); see section 2 for the partial ones.

## 1. Verdict table: difficulty families M and E (Holm within family)

| Test | Family | Unit | Llama-3.1-8B | Gemma-2-2B | Gemma-2-9B |
|---|---|---|---|---|---|
| **D1** | M | pts | +27.4 [+22.8, +32.1]; p <0.001, Holm <0.001; **passes** | +30.9 [+25.9, +35.9]; p <0.001, Holm <0.001; **passes** | +33.9 [+29.2, +38.6]; p <0.001, Holm <0.001; **passes** |
| **D2** | M | pts | +3.34 [+2.25, +4.44]; p <0.001, Holm <0.001; **passes** | +1.49 [+0.21, +2.78]; p 0.025, Holm 0.125; pointwise only | +0.15 [−0.50, +0.79]; p 0.639, Holm 1.000; no evidence |
| **D3** | M | pts | +0.59 [−1.98, +3.16]; p 0.634, Holm 1.000; no evidence | +0.09 [−2.16, +2.34]; p 0.936, Holm 1.000; gated: not interpreted | +0.36 [−1.89, +2.61]; p 0.742, Holm 1.000; gated: not interpreted |
| **D4** | E | ×10⁻³ nats | +17.9 [+9.2, +26.6]; p <0.001, Holm 0.005; **passes** | +26.9 [+14.6, +39.2]; p <0.001, Holm 0.003; **passes** | +31.1 [+18.9, +43.3]; p <0.001, Holm <0.001; **passes** |
| **D5a** | E | % | +8.6 [−1.4, +18.6]; p 0.087, Holm 0.869; no evidence | +3.6 [−8.5, +15.6]; p 0.545, Holm 1.000; gated: not interpreted | −8.5 [−16.5, −0.5]; p 0.038, Holm 0.421; gated: not interpreted |
| **D5b** | E | % | +7.0 [−1.2, +15.1]; p 0.088, Holm 0.869; no evidence | +0.2 [−7.0, +7.5]; p 0.943, Holm 1.000; gated: not interpreted | −3.0 [−7.1, +1.1]; p 0.141, Holm 1.000; gated: not interpreted |
| **D7** | E | ×10⁻³ nats | −29.4 [−47.3, −11.4]; p 0.003, Holm 0.034; **passes** | −15.0 [−37.2, +7.2]; p 0.173, Holm 1.000; no evidence | −15.8 [−64.8, +33.2]; p 0.508, Holm 1.000; no evidence |
| **W1** | E | share | +0.18 [−0.17, +0.53]; p 0.288, Holm 1.000; no evidence | +0.65 [−8.84, +10.13]; p 0.888, Holm 1.000; no evidence | +0.06 [−0.82, +0.93]; p 0.896, Holm 1.000; no evidence |
| **D6** | secondary | share | +0.01 [−0.04, +0.05]; p 0.795, Holm –; secondary (pointwise) | −0.12 [−0.21, −0.03]; p 0.013, Holm –; secondary (pointwise) | −0.09 [−0.16, −0.02]; p 0.011, Holm –; secondary (pointwise) |

Family M = D1–D3 (9 tests); family E = D4, D5a, D5b, D7, W1 (15 tests); D6 secondary (owner decision 2026-12-03). Gating: D3, D4, D6, D7 need D1; D3, D5 need D2 (spec section 5).

## 2. Confirmation of K10: P1–P12 (frozen confirmation spec)

The unchanged K10 code (`pilots/difficulty_confirm/k10_scripts/`, hashes in `K10_SCRIPTS.sha256`) run on the difficulty TRAIN pools through `run_k10.py`; jackknife-t from the 20 leave-one-pool-out reruns; Holm across the whole primary family (53 claim × model p-values). P6 is a point rule (share ≥ 0.70) and is not in the Holm family; P5 has no prediction for Gemma-9B.

| # | Claim | Llama-3.1-8B | Gemma-2-2B | Gemma-2-9B |
|---|---|---|---|---|
| **P1** | last rule riskier than middle rules | last − middle (pts): +4.514 [+3.956, +5.072]; Holm p <0.001; **passes** | last − middle (pts): +6.260 [+5.428, +7.092]; Holm p <0.001; **passes** | last − middle (pts): +7.394 [+6.719, +8.069]; Holm p <0.001; **passes** |
| **P2** | probe beyond baseline on matched position pairs | β H2 over B2, matched pairs: +0.959 [+0.750, +1.168]; Holm p <0.001; **passes** | β H2 over B2, matched pairs: +0.756 [+0.657, +0.854]; Holm p <0.001; **passes** | β H2 over B2, matched pairs: +0.757 [+0.650, +0.864]; Holm p <0.001; **passes** |
| **P3-position** | probe beyond baseline: ordering-averaged position | β H2 over B2, ordering-averaged position: +0.929 [+0.705, +1.153]; Holm p <0.001; **passes** | β H2 over B2, ordering-averaged position: +0.693 [+0.558, +0.829]; Holm p <0.001; **passes** | β H2 over B2, ordering-averaged position: +0.661 [+0.548, +0.774]; Holm p <0.001; **passes** |
| **P3-append** | probe beyond baseline: append | β H2 over B2, append: +0.636 [+0.487, +0.786]; Holm p <0.001; **passes** | β H2 over B2, append: +0.572 [+0.486, +0.657]; Holm p <0.001; **passes** | β H2 over B2, append: +0.537 [+0.431, +0.642]; Holm p <0.001; **passes** |
| **P3-companion** | probe beyond baseline: companion | β H2 over B2, companion: +0.665 [+0.479, +0.850]; Holm p <0.001; **passes** | β H2 over B2, companion: +0.732 [+0.650, +0.815]; Holm p <0.001; **passes** | β H2 over B2, companion: +0.668 [+0.544, +0.792]; Holm p <0.001; **passes** |
| **P3-task** | probe beyond baseline: step (task swaps) | β H2 over B2, step (task swaps): +0.620 [+0.377, +0.862]; Holm p <0.001; **passes** | β H2 over B2, step (task swaps): +0.374 [+0.230, +0.519]; Holm p <0.001; **passes** | β H2 over B2, step (task swaps): +0.133 [−0.118, +0.383]; Holm p 0.845; does not pass |
| **P4** | every added rule raises the others' risk (all 7 steps) | 7 steps, min lower bound −0.23; Holm p 0.446; does not pass | 7 steps, min lower bound +1.32; Holm p <0.001; **passes** | 7 steps, min lower bound +0.22; Holm p 0.072; does not pass |
| **P5** | append trend direction | linear trend b: −0.018 [−0.163, +0.128]; Holm p 1.000; does not pass | linear trend b: −0.290 [−0.452, −0.128]; Holm p 0.020; **passes** | linear trend b: −0.403 [−0.615, −0.191]; reported |
| **P6** | companion effects mostly additive (share ≥ 0.70, point) | share additive: +0.748 [+0.665, +0.832]; **passes** | share additive: +0.801 [+0.741, +0.861]; **passes** | share additive: +0.654 [+0.579, +0.728]; does not pass |
| **P7** | step effect is rule-specific (interaction variance) | interaction RMS (pts): +6.465 [+5.611, +7.320]; Holm p <0.001; **passes** | interaction RMS (pts): +7.251 [+6.570, +7.932]; Holm p <0.001; **passes** | interaction RMS (pts): +7.415 [+6.714, +8.116]; Holm p <0.001; **passes** |
| **P8** | ordering by the probe lowers violations and beats the baseline's ordering | gain H2 (pts): +3.647 [+3.216, +4.077]; gain H2 − gain B2 (pts): +1.311 [+0.922, +1.700]; Holm p <0.001; **passes** | gain H2 (pts): +4.550 [+3.844, +5.255]; gain H2 − gain B2 (pts): +2.135 [+1.625, +2.645]; Holm p <0.001; **passes** | gain H2 (pts): +4.716 [+4.107, +5.324]; gain H2 − gain B2 (pts): +1.139 [+0.460, +1.818]; Holm p 0.033; **passes** |
| **P9** | failures close to independent (90% interval inside [0.90, 1.10]) | variance ratio: +1.022 [+0.995, +1.048]; Holm p <0.001; **passes** | variance ratio: +1.017 [+0.997, +1.037]; Holm p <0.001; **passes** | variance ratio: +1.020 [+1.002, +1.039]; Holm p <0.001; **passes** |
| **P10** | the other rules' order is a factor the probe predicts | arrangement RMS (pts): +12.589 [+11.909, +13.269]; β H2 over B2: +0.857 [+0.781, +0.934]; Holm p <0.001; **passes** | arrangement RMS (pts): +16.730 [+15.784, +17.677]; β H2 over B2: +0.737 [+0.681, +0.792]; Holm p <0.001; **passes** | arrangement RMS (pts): +18.170 [+17.374, +18.966]; β H2 over B2: +0.738 [+0.665, +0.810]; Holm p <0.001; **passes** |
| **P11-position** | R²true H2 − B2: ordering-averaged position | R²true gain, ordering-averaged position: +0.184 [+0.120, +0.249]; Holm p <0.001; **passes** | R²true gain, ordering-averaged position: +0.173 [+0.093, +0.252]; Holm p 0.004; **passes** | R²true gain, ordering-averaged position: +0.139 [+0.078, +0.199]; Holm p 0.002; **passes** |
| **P11-position_matched** | R²true H2 − B2: matched position | R²true gain, matched position: +0.175 [+0.126, +0.224]; Holm p <0.001; **passes** | R²true gain, matched position: +0.166 [+0.109, +0.223]; Holm p <0.001; **passes** | R²true gain, matched position: +0.167 [+0.120, +0.215]; Holm p <0.001; **passes** |
| **P11-append** | R²true H2 − B2: append | R²true gain, append: +0.056 [+0.013, +0.100]; Holm p 0.136; does not pass | R²true gain, append: +0.056 [+0.009, +0.103]; Holm p 0.178; does not pass | R²true gain, append: +0.052 [+0.005, +0.099]; Holm p 0.214; does not pass |
| **P11-companion** | R²true H2 − B2: companion | R²true gain, companion: +0.067 [+0.001, +0.133]; Holm p 0.232; does not pass | R²true gain, companion: +0.116 [+0.075, +0.157]; Holm p <0.001; **passes** | R²true gain, companion: +0.115 [+0.070, +0.160]; Holm p <0.001; **passes** |
| **P11-task** | R²true H2 − B2: step | R²true gain, step: +0.054 [+0.005, +0.102]; Holm p 0.214; does not pass | R²true gain, step: −0.011 [−0.063, +0.041]; Holm p 1.000; does not pass | R²true gain, step: −0.078 [−0.136, −0.020]; Holm p 0.121; does not pass |
| **P12** | probe beats baseline on who breaks which rule (Evaluation 1) | NLL(B2) − NLL(H2), nats: +0.013 [+0.006, +0.020]; Holm p 0.012; **passes** | NLL(B2) − NLL(H2), nats: +0.016 [+0.006, +0.026]; Holm p 0.056; does not pass | NLL(B2) − NLL(H2), nats: +0.016 [+0.003, +0.028]; Holm p 0.165; does not pass |

## 3. D1–D7 in detail

**D1 (rule level, within type).**
| Row | Llama-3.1-8B | Gemma-2-2B | Gemma-2-9B |
|---|---|---|---|
| β_hard (pts) | +27.4 [+22.8, +32.1] | +30.9 [+25.9, +35.9] | +33.9 [+29.2, +38.6] |
| β_medium (pts) | +20.1 [+14.3, +25.9] | +23.1 [+18.1, +28.1] | +20.4 [+15.7, +25.0] |
| linear trend per level (pts) | +13.8 [+11.5, +16.1] | +15.5 [+13.0, +18.0] | +17.0 [+14.6, +19.3] |
| β_hard, k = 1 only | +5.1 [−3.3, +13.5] | +17.8 [+8.2, +27.3] | +20.4 [+11.0, +29.8] |
| unadjusted hard − easy (types differ) | +28.2 [+18.5, +37.9] | +29.6 [+20.8, +38.4] | +33.7 [+23.4, +44.1] |

**D2 (step) by target rule level.**
| Row | Llama-3.1-8B | Gemma-2-2B | Gemma-2-9B |
|---|---|---|---|
| all targets | +3.34 [+2.25, +4.44] | +1.49 [+0.21, +2.78] | +0.15 [−0.50, +0.79] |
| easy | +3.37 [+1.18, +5.56] | +1.62 [+0.04, +3.19] | −0.31 [−1.68, +1.06] |
| medium | +3.69 [+1.26, +6.13] | +1.51 [−0.49, +3.52] | +0.53 [−1.32, +2.38] |
| hard | +3.33 [+0.64, +6.02] | +1.32 [−0.96, +3.59] | +0.24 [−0.82, +1.30] |

**D3 (rule level × step).**
| Row | Llama-3.1-8B | Gemma-2-2B | Gemma-2-9B |
|---|---|---|---|
| β_hard (pts) | +0.59 [−1.98, +3.16] | +0.09 [−2.16, +2.34] | +0.36 [−1.89, +2.61] |
| β_medium | +1.12 [−1.24, +3.49] | +0.59 [−1.41, +2.60] | +0.47 [−2.28, +3.21] |
| S3 unadjusted | −0.04 [−3.40, +3.33] | −0.30 [−2.83, +2.23] | +0.56 [−1.41, +2.52] |

**D4 and the 'does the design add information' check** (×10⁻³ nats; > 0 favours the second-named predictor).
| Row | Llama-3.1-8B | Gemma-2-2B | Gemma-2-9B |
|---|---|---|---|
| D4: NLL(B2+D) − NLL(H2c) | +17.9 [+9.2, +26.6] | +26.9 [+14.6, +39.2] | +31.1 [+18.9, +43.3] |
| NLL(B2+D) − NLL(H2+D) | +15.7 [+7.2, +24.1] | +26.5 [+14.6, +38.3] | +30.6 [+18.0, +43.2] |
| NLL(B2c) − NLL(H2c) | +15.7 [+7.0, +24.4] | +23.7 [+11.8, +35.5] | +28.0 [+15.4, +40.6] |
| design helps B2: NLL(B2c) − NLL(B2+D) | −2.1 [−4.1, −0.2] | −3.2 [−5.6, −0.9] | −3.1 [−5.4, −0.8] |
| design helps H2: NLL(H2c) − NLL(H2+D) | −2.2 [−4.1, −0.3] | −0.4 [−2.4, +1.5] | −0.5 [−3.0, +2.0] |
| recalibration helps B2: NLL(B2) − NLL(B2c) | +5.9 [+0.7, +11.1] | +2.2 [−0.9, +5.2] | +4.9 [−0.5, +10.2] |
| recalibration helps H2: NLL(H2) − NLL(H2c) | +4.7 [+0.6, +8.7] | +4.2 [+0.7, +7.7] | +10.1 [+4.5, +15.6] |
| D4, response-pooled | +12.8 [+6.2, +19.3] | +18.0 [+9.2, +26.8] | +21.0 [+11.4, +30.7] |

**D5 (k = 3..10).**
| Row | Llama-3.1-8B | Gemma-2-2B | Gemma-2-9B |
|---|---|---|---|
| D5a shared part, noise-free error removed (%) | +8.61 [−1.37, +18.60] | +3.56 [−8.52, +15.63] | −8.48 [−16.45, −0.51] |
| D5b rule-specific part (%) | +6.97 [−1.15, +15.09] | +0.25 [−6.97, +7.47] | −3.01 [−7.10, +1.09] |
| raw shift (%) | +7.36 [+0.05, +14.67] | +0.86 [−5.91, +7.62] | −4.05 [−8.06, −0.05] |
| shared part, MSE gain ×10⁻³ | +0.26 [−0.08, +0.60] | +0.09 [−0.22, +0.40] | −0.26 [−0.50, −0.02] |
| rule-specific part, MSE gain ×10⁻³ | +0.68 [−0.19, +1.54] | +0.03 [−0.77, +0.82] | −0.39 [−0.91, +0.13] |

Binomial noise is 80%, 77%, 71% of B2's squared error on the raw step shifts.

**D7.**
| Row | Llama-3.1-8B | Gemma-2-2B | Gemma-2-9B |
|---|---|---|---|
| β_hard (×10⁻³ nats) | −29.4 [−47.3, −11.4] | −15.0 [−37.2, +7.2] | −15.8 [−64.8, +33.2] |
| β_medium | −1.9 [−25.7, +22.0] | −16.3 [−56.8, +24.2] | −26.3 [−80.7, +28.1] |
| trend | −14.6 [−23.5, −5.7] | −7.6 [−18.6, +3.5] | −8.0 [−32.7, +16.6] |
| k = 1 only | −121.1 [−191.3, −50.9] | +2.4 [−74.0, +78.9] | −67.7 [−132.2, −3.2] |
| unadjusted | −29.5 [−46.7, −12.3] | −15.5 [−33.4, +2.4] | −15.8 [−57.9, +26.3] |

**Diagnostics (spec 16.4).** Llama-3.1-8B: 20 pools, 1,098,600 prompt × rule rows, 366,200 matched step cells, 0 rule lists dropped, ≥ 12 of 12 types vary in level in every replicate, D6 denominator 15.7 ×10⁻³ nats; Gemma-2-2B: 20 pools, 1,098,600 prompt × rule rows, 366,200 matched step cells, 0 rule lists dropped, ≥ 12 of 12 types vary in level in every replicate, D6 denominator 23.7 ×10⁻³ nats; Gemma-2-9B: 20 pools, 1,098,600 prompt × rule rows, 366,200 matched step cells, 0 rule lists dropped, ≥ 12 of 12 types vary in level in every replicate, D6 denominator 28.0 ×10⁻³ nats.

## 4. Robustness (spec section 11)

| Test | Variant | Llama-3.1-8B | Gemma-2-2B | Gemma-2-9B |
|---|---|---|---|---|
| D1 | baseline | +27.4 [+22.8, +32.1] | +30.9 [+25.9, +35.9] | +33.9 [+29.2, +38.6] |
| D1 | truncated responses removed | +27.6 [+23.0, +32.2] | +31.2 [+26.1, +36.3] | +33.9 [+29.2, +38.6] |
| D2 | baseline | +3.34 [+2.25, +4.44] | +1.49 [+0.21, +2.78] | +0.15 [−0.50, +0.79] |
| D2 | truncated responses removed | +3.54 [+2.45, +4.63] | +1.45 [+0.17, +2.73] | +0.15 [−0.49, +0.79] |
| D3 | baseline | +0.59 [−1.98, +3.16] | +0.09 [−2.16, +2.34] | +0.36 [−1.89, +2.61] |
| D3 | truncated responses removed | +0.76 [−1.76, +3.27] | +0.09 [−2.17, +2.36] | +0.34 [−1.91, +2.59] |
| D4 | baseline | +17.9 [+9.2, +26.6] | +26.9 [+14.6, +39.2] | +31.1 [+18.9, +43.3] |
| D4 | truncated responses removed | +18.3 [+9.3, +27.2] | +26.5 [+13.8, +39.1] | +31.1 [+18.9, +43.3] |
| D5a | baseline | +8.6 [−1.4, +18.6] | +3.6 [−8.5, +15.6] | −8.5 [−16.5, −0.5] |
| D5a | truncated responses removed | +8.6 [−2.2, +19.5] | +3.2 [−8.6, +15.0] | −8.5 [−16.4, −0.5] |
| D5b | baseline | +7.0 [−1.2, +15.1] | +0.2 [−7.0, +7.5] | −3.0 [−7.1, +1.1] |
| D5b | truncated responses removed | +7.1 [−0.9, +15.0] | +0.4 [−6.9, +7.6] | −3.0 [−7.1, +1.1] |
| D7 | baseline | −29.4 [−47.3, −11.4] | −15.0 [−37.2, +7.2] | −15.8 [−64.8, +33.2] |
| D7 | truncated responses removed | −29.5 [−47.5, −11.6] | −14.8 [−36.9, +7.3] | −15.9 [−64.9, +33.1] |
| D6 | baseline | +0.01 [−0.04, +0.05] | −0.12 [−0.21, −0.03] | −0.09 [−0.16, −0.02] |
| D6 | truncated responses removed | +0.01 [−0.04, +0.05] | −0.12 [−0.22, −0.03] | −0.09 [−0.16, −0.02] |
| D5a | k = 2..10 | +10.9 [+1.4, +20.5] | +2.2 [−13.1, +17.6] | −7.9 [−16.0, +0.1] |
| D5b | k = 2..10 | +6.1 [−2.5, +14.7] | −1.3 [−8.1, +5.5] | −3.8 [−8.2, +0.7] |
| D1 | output length as covariate | +30.4 [+25.1, +35.7] | +33.3 [+28.3, +38.3] | +34.3 [+29.1, +39.5] |

- **Truncation:** Llama-3.1-8B 20,242 responses (152,642 rule checks) removed, 50 of 50,000 rule lists dropped; Gemma-2-2B 20,703 responses (151,195 rule checks) removed, 109 of 50,000 rule lists dropped; Gemma-2-9B 222 responses (1,369 rule checks) removed, 4 of 50,000 rule lists dropped.
- **Gemma `<end_of_turn>` cut:** no response was flagged in either Gemma model, so the variant equals the baseline.
- **Length control for D3:** absorbed by the (pool, rule list) fixed effects: the length shift is constant within each rule list (max within-list spread 0.00e+00); D3 is length-controlled as estimated.
- **Solver cap:** Llama-3.1-8B 13 of 8,520 ridge fits (0.15%); Gemma-2-2B 6 of 7,320 ridge fits (0.08%); Gemma-2-9B 3 of 7,320 ridge fits (0.04%) did not converge within 200 Newton steps.

**Leave one rule type out** (range of the estimate over the 12 refits):
| Test | Llama-3.1-8B | Gemma-2-2B | Gemma-2-9B |
|---|---|---|---|
| D1 | +22.8 to +31.9; lower bounds ≥ +17.5 | +26.3 to +35.4; lower bounds ≥ +20.6 | +30.8 to +37.7; lower bounds ≥ +25.0 |
| D3 | −0.07 to +1.22; lower bounds ≥ −2.64 | −0.81 to +0.52; lower bounds ≥ −3.23 | −0.67 to +1.18; lower bounds ≥ −2.92 |
| D7 | −34.1 to −20.5; lower bounds ≥ −54.7 | −26.5 to −7.6; lower bounds ≥ −52.6 | −28.4 to +1.8; lower bounds ≥ −77.9 |
| D6 | −0.00 to +0.01; lower bounds ≥ −0.07 | −0.17 to −0.05; lower bounds ≥ −0.30 | −0.12 to −0.06; lower bounds ≥ −0.22 |

## 5. Awkwardness (Part IV)

|  | Llama-3.1-8B | Gemma-2-2B | Gemma-2-9B |
|---|---|---|---|
| split-half r / Spearman–Brown | 0.78 / 0.88 | 0.76 / 0.86 | 0.83 / 0.91 |
| non-floor TRAIN rule instances (of 200) | 84 | 107 | 91 |
| gate (≥ 0.70 and ≥ 60) | passes | passes | passes |

**Floor share of TRAIN rule instances by type** (F3):
| Type | Llama-3.1-8B | Gemma-2-2B | Gemma-2-9B |
|---|---|---|---|
| conjunctions | 0.00 | 0.00 | 0.11 |
| distinct_emoji | 1.00 | 1.00 | 1.00 |
| divider_lines | 1.00 | 1.00 | 1.00 |
| exclamations | 0.93 | 0.00 | 0.21 |
| longest_word | 0.39 | 0.00 | 0.22 |
| markdown_table | 1.00 | 0.94 | 0.94 |
| no_consecutive_initial | 0.00 | 0.00 | 0.24 |
| parentheticals | 0.00 | 0.00 | 0.11 |
| postscript | 1.00 | 1.00 | 1.00 |
| questions | 1.00 | 0.77 | 0.85 |
| semicolons | 0.92 | 1.00 | 1.00 |
| unique_words | 0.00 | 0.00 | 0.00 |

| Row | Llama-3.1-8B | Gemma-2-2B | Gemma-2-9B |
|---|---|---|---|
| W1 overlap share (primary) | +0.18 [−0.17, +0.53] | +0.65 [−8.84, +10.13] | +0.06 [−0.82, +0.93] |
| denominator: MSE(B2c) − MSE(H2c) ×10⁻³ | +0.103 [−0.020, +0.226] | +0.038 [−0.060, +0.136] | +0.057 [−0.003, +0.117] |
| W2 corr(r_A, r_obs) | +0.037 [+0.008, +0.066] | +0.037 [+0.008, +0.067] | +0.059 [+0.012, +0.106] |
| W3 awkwardness beyond H2 ×10⁻³ | −0.005 [−0.033, +0.023] | −0.019 [−0.047, +0.010] | −0.000 [−0.108, +0.108] |
| W3 awkwardness beyond B2 ×10⁻³ | +0.014 [−0.047, +0.075] | +0.006 [−0.017, +0.028] | +0.003 [−0.143, +0.149] |
| W4 error cut H2+W vs B2+W (%) | +0.55 [−0.13, +1.23] | +0.09 [−0.53, +0.72] | +0.41 [−0.14, +0.97] |
| W5 K10 one-sided share (comparison only) | +0.14 [−0.36, +0.64] | +0.15 [−4.25, +4.55] | +0.05 [−3.16, +3.26] |
| W6 A_cross | −0.11 [−0.47, +0.24] | +0.28 [−2.28, +2.84] | +0.26 [−0.19, +0.71] |
| W6 A_bin | +0.33 [+0.03, +0.63] | −1.02 [−17.10, +15.05] | +0.00 [−0.40, +0.41] |
| W6 measurable types only (F4) | +0.35 [−0.13, +0.83] | +0.57 [−0.35, +1.50] | +0.48 [−0.19, +1.15] |
| 9.7 residuals: designed difficulty share | +0.26 [−0.52, +1.04] | −0.92 [−12.10, +10.26] | −0.23 [−0.88, +0.43] |
| 9.7 residuals: difficulty + awkwardness share | +0.43 [−0.30, +1.16] | +0.13 [−4.68, +4.94] | −0.47 [−2.24, +1.31] |
| 9.7 Evaluation 1: awkwardness share | −0.00 [−0.05, +0.05] | −0.06 [−0.13, −0.00] | −0.10 [−0.17, −0.03] |
| 9.7 Evaluation 1: difficulty + awkwardness share | +0.04 [−0.01, +0.08] | −0.06 [−0.15, +0.02] | −0.08 [−0.15, −0.02] |
| stacking check: MSE(B2 raw) − MSE(B2c) ×10⁻³ | −0.044 [−0.100, +0.012] | −0.008 [−0.053, +0.038] | +0.005 [−0.050, +0.061] |
| stacking check: MSE(H2 raw) − MSE(H2c) ×10⁻³ | −0.047 [−0.111, +0.018] | +0.084 [+0.021, +0.146] | +0.182 [+0.090, +0.274] |

W6 leave one type out (range of W1): Llama-3.1-8B −0.15 to +0.26; Gemma-2-2B +0.23 to +1.62; Gemma-2-9B −0.32 to +0.31.

## 6. Secondary analyses (pointwise)

| Analysis | Llama-3.1-8B | Gemma-2-2B | Gemma-2-9B |
|---|---|---|---|
| D-S1 probe advantage at s20 − at s02 (×10⁻³ nats) | +5.45 [−1.17, +12.07] | +1.17 [−8.96, +11.29] | −1.04 [−10.83, +8.75] |
| D-S3 β_hard observed (pts) | +27.45 [+22.82, +32.07] | +30.90 [+25.86, +35.94] | +33.87 [+29.17, +38.57] |
| D-S3 β_hard predicted by B2 | +33.44 [+28.67, +38.21] | +35.19 [+31.14, +39.24] | +37.43 [+32.90, +41.95] |
| D-S3 β_hard predicted by H2 | +32.31 [+27.62, +37.01] | +31.94 [+26.35, +37.53] | +33.46 [+28.44, +38.49] |
| D-S4 observed s20 − s02 (pts) | +3.34 [+2.25, +4.44] | +1.49 [+0.21, +2.78] | +0.15 [−0.50, +0.79] |
| D-S4 B2's predicted shift | +1.00 [+0.52, +1.47] | +0.04 [−0.19, +0.28] | +0.10 [−0.28, +0.47] |
| D-S4 H2's predicted shift | +1.99 [+1.37, +2.61] | +0.00 [−0.97, +0.97] | −0.29 [−0.74, +0.15] |
| D-S4 calibration slope, B2 | +1.20 [+0.90, +1.50] | +0.93 [+0.52, +1.33] | +0.34 [−0.09, +0.76] |
| D-S4 calibration slope, H2 | +0.79 [+0.57, +1.01] | +0.60 [+0.47, +0.73] | +0.19 [−0.08, +0.45] |
| D-S8a k10 − k1, easy rules (pts) | −11.57 [−21.43, −1.71] | +14.90 [+6.03, +23.78] | +3.61 [−7.32, +14.55] |
| D-S8a medium | +13.35 [+7.02, +19.68] | +22.06 [+16.06, +28.07] | +15.16 [+6.74, +23.57] |
| D-S8a hard | +19.15 [+13.86, +24.43] | +33.60 [+25.94, +41.26] | +25.24 [+15.25, +35.22] |
| D-S8a β_hard on the crowding cost | +31.44 [+21.77, +41.10] | +19.85 [+9.41, +30.28] | +22.74 [+10.81, +34.67] |
| D-S9 last − middle, easy (pts) | +4.42 [+2.98, +5.85] | +5.77 [+3.78, +7.76] | +8.94 [+7.37, +10.50] |
| D-S9 medium | +5.04 [+4.13, +5.96] | +6.61 [+5.40, +7.81] | +7.16 [+5.56, +8.77] |
| D-S9 hard | +4.07 [+2.64, +5.50] | +6.69 [+5.00, +8.37] | +6.15 [+4.75, +7.55] |
| D-S11 s12 − s02 (pts) | +1.03 [+0.25, +1.82] | +0.69 [−0.33, +1.70] | −0.12 [−0.68, +0.44] |
| D-S11 s20 − s12 | +2.31 [+1.54, +3.08] | +0.81 [+0.02, +1.59] | +0.27 [−0.34, +0.87] |
| D-S11 D3 at s12 | +0.36 [−1.32, +2.04] | +0.02 [−1.22, +1.26] | +0.70 [−0.89, +2.29] |

Not run on TRAIN (need extra decoding or designs; to do before freezing if kept): D-S2 (decode levels from the hidden state), D-S5 (empirical difficulty), D-S7, D-S8b (subset-append cost by the added rule's level), D-S10, D-S15, W8 (decode awkwardness).
