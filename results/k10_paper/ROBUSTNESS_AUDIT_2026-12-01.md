# Robustness audit of the 10-rule results page (2026-12-01)

Page audited: https://claude.ai/artifact/3ivGJVSs7uo7u9SKV6v5rH (version 1796014412-c277).
Checked against: `results/k10_paper/test/tables`, `results/k10_paper/test_obs9b/tables`, `results/k10_paper/prespec/`,
`src/mife/k10paper/ev/*`, the results_page_v2 scripts (they exist only in another session's scratchpad), `/tmp/tables`,
and the TEST verification parquets. No TEST outcome was re-scored and no file except this one was changed.

## A. Fix before sharing

1. **The position effect sizes were inflated (verdict "7.6 / 13.4 / 10.8 pts", per-type "RMS 5–30").** RESOLVED
   2026-12-01, see `src/mife/k10paper/ev/position_rms_ordercorr.py`. `eval2.position` subtracts only binomial noise.
   But each slot mean averages only 2 orderings in 90% of TEST contexts (2k Williams orderings on the all-subsets
   expansion; COA contexts have k − 1), and those orderings also differ in where the other rules sit. The new estimator
   subtracts the within-slot sample variance across orderings, which covers arrangement and binomial noise together, and
   is unbiased. Validated on TEST with shuffled slot labels at k ≥ 3 (corrected value ≈ 0 at every k).
   Corrected medians over types: **6.7 / 10.5 / 7.6 pts on test** (was 7.6 / 13.4 / 10.8) and 5.9 / 11.0 / 6.1 on
   train. *Correction to the first version of this audit:* it estimated "about 2x, ≈ 5.0 / 7.0 / 5.0" from
   permutation obs − null. That approximation is biased low, because the permutation null also absorbs part of the
   true position effect. The contradictions are gone: Gemma-2B number words 9.6 → 2.5, letter frequency 1–3 pts.
2. **What the "probes beat baselines on position" analysis measures (Eval 2 position Δ-MSE, last-slot shift, position
   decomposition and risk control).** At k ≥ 3 the observed squared slot-pair difference splits into about 37%
   position, 28–38% binomial noise and 25–34% arrangement of the other rules. Binomial noise cancels in Δ-MSE, but
   arrangement differences are real, prompt-specific signal that a probe can track. So part of the probe's "position"
   advantage may be about arrangement, not the target's slot. The claim "the hidden state knows how a specific rule
   reacts to where it is placed" should be softened, or retested on arrangement-matched pairs.
3. **Prespecified vs post hoc.** The frozen K10 prespec (sha a42cbbd9…) covers Evaluation 1 (primary #1–4) and the
   Evaluation 2 whole-factor RMS/skill only. Everything else was chosen after TEST was opened on 11-27: last − middle,
   ends contrasts, per-type permutation tests, companion pair lists, append decomposition and shape, task interaction,
   family effects and the "why" decompositions. Their mini-prespecs were hashed before each run, but after related TEST
   results had been seen. The "Main finding" boxes don't say this. The TRAIN replications are the real support and
   should be the headline evidence for these findings.
4. **The sources are not durable.** The `pilots/results_page_v2` code exists only in another session's scratchpad. The
   full CSVs behind cards A–D are in `/tmp/tables`, which a reboot clears. They aren't in the repo, which breaks the
   "every number comes from a saved table" rule.

## B. Overstatements to correct

5. **Rule-by-rule k = 1 → 10 table.** There are no intervals, and the comparison isn't paired. Several entries in the
   "lower at k = 10" list are noise (−0, −1, −4). Cells at 0% get degenerate [0, 0] percentile intervals, for example
   Llama title and number words at k = 1. Add a paired Δ with a pool bootstrap, or drop the list.
6. **Card B shape.** Gemma-9B is called "constant", but its own levelling test is significant on TEST (early − late
   +0.16, p = 0.005). Llama's shape disagrees between splits: late slope +0.18 on test vs +0.71 on train, early − late
   +0.18 vs −0.50. Only these claims are robust: Llama's cost grows, and the Gemmas' cost is flat or declining.
7. **Gemma-2B first slot "slightly safer".** This rests on TEST alone (p = 0.025), and it isn't significant on TRAIN. The
   Holm family here is 3 tests, while the other position contrasts use 9. Remove it from the verdict, or mark it as not
   replicated.
8. **Companion before vs after "about the same".** Gemma-9B is 15.6 [14.5, 16.7] before vs 17.6 [16.8, 18.5] after, and
   Gemma-2B is 20.9 vs 22.2. These need a paired test. Gemma-2B's companion RMS also falls with k (24 → 18), which the
   page doesn't mention.
9. **Two "task effect" sizes.** The verdict gives 24.9 / 32.1 / 27.6 (RMS of pairwise differences), and the
   interaction section gives 19 / 22 / 21 (SD across tasks). They differ by about √2. Label both.
10. **Per-type claims rest on few pools.** Capital word frequency and number words appear in 6 TEST pools. English
    capital/lowercase, paragraphs and sentences appear in 8. Percentile bootstrap intervals with 6–8 clusters cover too
    little. "Riskier last in all three models" includes capital word frequency (6 pools).
11. **Evaluation 1 gains are concentrated.** For Llama, 27% of the H2-over-B2 NLL gain comes from letter frequency, whose
    outcome is set by its parameters. For both Gemmas, 34–36% comes from quotation. AUROC is pooled across types, and
    Structure-only already reaches 0.79. Report within-type AUROC, and consider a baseline with explicit rule
    parameters so the hidden-state gain isn't just better encoding of parameters.

## C. Minor

- No multiplicity control across the ~100 Evaluation 2 cells or the 360 heatmap cells. Bold cells are pointwise.
- The truncation rate grows with k (Llama hit max tokens 0.1% at k = 1 → 1.9% at k = 10). That is small, but it touches
  the length rules.
- 99.95% of Gemma-9B responses needed the `<end_of_turn>` cut. This is declared.
- I could not find a recorded decision on Gemma decoding (T = 0.6, top-p 0.9). `pilots/high_k/PRESPEC.md` still says
  "needs a decision".
- Calibration and ECE are computed but not shown.

## D. Checked and sound

- The freeze timing holds: prespec hashes match, and the Gemma-9B addendum was frozen before any of its TEST features or
  predictions existed. Predictors were frozen on TRAIN.
- Evaluation 1 intervals: the t(21) jackknife agrees with the percentile bootstrap on all 24 contrasts. Only #4 for
  Gemma-2B is n.s., and it is n.s. under both methods.
- Evaluation 2 macro Δ-MSE: only 3 secondary cells change significance under the jackknife. They are borderline: task #5
  Llama, task #7 Gemma-2B, companion #5 Gemma-2B.
- Noise corrections for companion and task are correct: each side is a single prompt, and p̂(1−p̂)/(n−1) is unbiased.
  The task-interaction noise formula is exact under unequal variances.
- The last − middle pooled test is valid and reproduces the saved CSV: sign-flip at pool level, with arrangement
  averaging out across contexts. It also replicates on TRAIN.

## E. Status after page edits (2026-12-01, page version 22)

- A1 position RMS: corrected (see item 1).
- A2 probe on position: reworded on the page ("changes between orderings"), with the position / noise / arrangement
  split. A retest on arrangement-matched pairs (only the target moves) is still open.
- A3 pre-specified vs post hoc: every Main-finding box is labelled; a reading key is added under the page header.
- A4 sources: `pilots/results_page_v2/` (code, tables, the full `/tmp/tables` copy in `tables_full/`, and the live page
  HTML) is now in the repo working tree (not yet committed). The missing CHANGES.md entries were restored.
- B5: paired k = 1 → 10 per type with pool-bootstrap intervals (`pilots/results_page_v2/tables/k1_k10_paired.csv`).
  Significantly lower at k = 10 only for Gemma-2B english lowercase (−15) and title (−4).
- B6, B7, B9: verdict and card text corrected.
- B8: paired test added. Later − earlier is +0.2 [−0.2, +0.6] (Llama), +1.3 [+0.5, +2.0] (Gemma-2B) and
  +2.0 [+1.4, +2.7] (Gemma-9B). k = 8 − k = 2 is −5.5 for Gemma-2B and −1.6 for Gemma-9B.
- B10: pool counts shown in the k = 1 → 10 table and in the verdict; noted in the robustness section.
- B11: within-type AUROC (macro over types) added. The #2 gain is +0.054 / +0.037 / +0.050 (larger than pooled). The NLL
  gain without the dominant type is +0.027 / +0.023 / +0.026.
- Verdict phrase "no position effect: … sentence and paragraph counts" changed to "no consistent last − first
  difference".
- A2 follow-up (page version 23): the matched-pair test (spec `pilots/results_page_v2/PRESPEC_matched_position.md`,
  sha256 33b9b1b5…) passed its decision rule in all three models. With only the target moved, H2 still beats B2 for
  k = 3–7 on test and train (error cut 5.6 / 11.4 / 8.2% test). The slot wording is restored for k = 3–7.
- Full method-by-method review: `results/k10_paper/STATISTICAL_REVIEW_2026-12-01.md`.

## F. Status 2026-12-02 (page version 24)

The four "why" boxes were redone as an encompassing regression with an outcome-independent risk control (see
`STATISTICAL_REVIEW_2026-12-01.md`, Part 6). The pre-registered reading rule keeps every "beyond type and risk" claim.
