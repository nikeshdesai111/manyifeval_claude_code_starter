# Statistical review of the K10 results page, with fixes and new claims (v2, 2026-12-02)

Scope: every estimate, test and "why" analysis on https://claude.ai/artifact/3ivGJVSs7uo7u9SKV6v5rH (version 23),
checked against `src/mife/k10paper/ev/*`, `pilots/results_page_v2/*` and `pilots/results_page_v2/METHODS_EXPLAINED.md`.
For each weak spot: what is done now, why it is weak, and the method I recommend instead. Part 3 lists claims the
existing data can support but the page does not make yet. Part 4 is the implementation order.

Severity: **High** = can change a headline claim; **Medium** = can change a secondary claim or its strength;
**Low** = presentation or minor bias.

Already fixed (2026-12-01/02, not repeated): the position size estimator, the paired k = 1 vs 10 table, within-type
AUROC, the companion before/after test, the post-hoc labels, and the matched-pair position check.

---

## Part 1. One shared upgrade for every "why do probes win" box

Most of the weak spots in the four "why" boxes come from one design: demean the observed and predicted shifts within
cells (type, k, slot …, risk decile), then compare Δ-MSE, % error cut and Pearson r for probe vs baseline. That design
has five problems at once: the risk control uses outcomes (W1), cell means are fixed outside the bootstrap (W2),
% denominators include noise (W4), correlations are noise-attenuated (W5), and "ranks better but misjudges size"
cannot be separated from a scale mismatch (B4).

**Recommended replacement: a forecast-encompassing regression, one per factor, with noise-corrected effect sizes.**

For each matched contrast (position pair, append pair, companion swap, task swap):

    observed shift  =  β_B · (baseline's predicted shift) + β_H · (probe's predicted shift)
                       + cell fixed effects (type × k × slot pair, or the factor's analogue) + γ · risk + error

- **The question becomes one number:** β_H > 0 means the probe carries information about the shift that the
  baseline, the cell averages and risk do not. β_B tests the reverse. This is the standard test of whether one
  forecast adds to another (forecast encompassing; Chong & Hendry 1986, Harvey et al. 1998).
- **Controls are covariates, not bins.** Cell fixed effects replace demeaning, and they are re-estimated inside every
  bootstrap replicate because the whole regression is.
- **Risk is measured without the outcomes**, using the baseline's own predicted risk for the two prompts (fixed
  before TEST, so outcome-independent), or by cross-fitting (Part 2, W1).
- **Scale is separated from ranking.** The slope on the probe alone (observed on predicted) is a calibration slope.
  A slope < 1 with positive β_H is exactly "right direction, too large".
- **Inference:** fit with the same hierarchical weights; 22-pool cluster bootstrap (or wild cluster bootstrap with
  Rademacher weights, which behaves better with few clusters) for β; TRAIN as replication.

**Noise-free effect sizes to report alongside (they replace "% error cut" and raw r):**

- **Share of the real shift explained.** Each observed shift = true shift + binomial noise with known variance V (already
  computed per contrast). So
  R²_true(predictor) = 1 − (MSE − V̄) / (Var(observed) − V̄),
  the share of the true, noise-free variation in shifts that a predictor explains. "The probe explains 18% of the
  real position shifts, the baseline 11%" is directly interpretable and comparable across factors.
- **Disattenuated correlation:** r_true = cov(pred, obs) / √(var(pred) · (var(obs) − V̄)).
- **Noise-corrected error cut:** ΔMSE / (MSE_baseline − V̄).

---

## Part 2. Every weak spot, with the recommended fix

### 2.1 Cross-cutting

| # | Now | Weak spot | Sev. | Recommended fix |
|---|---|---|---|---|
| X1 | 22-pool percentile bootstrap everywhere | Percentile intervals cover too little with few clusters, especially for subgroups with 6–11 pools (per-type, per-pair, per-type × k). | Medium | (1) **Wild cluster bootstrap** (Rademacher weights on pool-level scores) or the jackknife-t you already compute, for every subgroup. (2) **Partial pooling for per-type estimates:** an empirical-Bayes (random-effects) model across the 15 types shrinks the 6-pool types toward the mean in proportion to their noise. It gives better per-type estimates and honest intervals, and it removes the need for ad hoc "≥ 8 pools" flags. |
| X2 | Hundreds of pointwise coloured cells; Holm/BH families inconsistent | No error control for "which cells are significant". | Medium | Define one family per table: BH within each table (FDR 5%), and Holm across the few headline claims. Write the family in each caption. Colour only BH-significant cells; show pointwise intervals in grey. |
| X3 | Sequential exploratory chain, each step hashed but chosen after the previous results | Garden of forking paths: the choice of controls, bins and splits was shaped by earlier results on both splits. | High (paper) | **Confirm on the difficulty-controlled dataset.** It has the same K10 design (COA chains, all-subsets TEST expansion with Williams orders, the same 3 models, 5 samples) and its 12 TEST groups are sealed. Write one frozen spec, before any of its TEST outcomes are read, containing: the four encompassing tests (Part 1), the noise-free R²s, matched-pair position, last − middle, the subset-append trend and the task × rule interaction, with pass rules. Caveat: its rule types (12, difficulty-graded) and tasks differ, so it confirms the general claims, not the per-type ones. |
| X4 | "No effect", "about the same", "flat", "not different" | Non-significance read as absence. | Medium | **Equivalence tests (TOST)** with a stated margin, e.g. ±1 pt for signed effects and ±10% relative for skill. A claim is "no effect" only if the 90% interval sits inside the margin; otherwise say "not detected; at most X". |
| X5 | Within-context permutation tests (sharp null, 1,000 draws) | With 10⁵–10⁶ contexts nearly every type rejects at the floor (p = 0.001), so the tests can't rank types. They are also conditional on these contexts, not inference about new pools. | Low–Med | Lead with the noise-corrected size and its pool-level interval (population inference). Keep the permutation test only as a check for the near-zero types, with 10,000 draws. |
| X6 | Model differences described in prose; "general only if all 3 models" | Differences between models are never tested as differences. Decoding (Gemma T/top-p never formally decided) and the Gemma-9B end-of-turn cut confound them. | Medium | **Paired between-model tests:** the same prompts and pools across models make each difference a paired bootstrap (e.g. quotation last − first, Llama minus Gemma-9B). For "same sensitivities in all models", test the model × factor interaction. Add a decoding caveat, or a small temperature-sensitivity pilot. |
| X7 | 5 responses; truncation rises with k | Small bias for length rules. | Low | Sensitivity analysis with truncated responses removed (or treated as missing for length rules). |

### 2.2 Failure section

| # | Now | Weak spot | Sev. | Fix |
|---|---|---|---|---|
| F1 | "All rules followed" vs k | Falls partly mechanically (more checks). | Low | Add the **independence curve**: for each prompt, the product of its per-rule compliance rates. The gap between observed and independent tests whether failures cluster within responses (see new claim N2). |

### 2.3 Card A: Position

| # | Now | Weak spot | Sev. | Fix |
|---|---|---|---|---|
| A1 | last − middle chosen after TEST among ~5 contrasts | Post hoc choice; TRAIN agrees. | Low | Treat the 5 contrasts as one Holm family on TEST; keep TRAIN as headline evidence; include it in the difficulty-dataset confirmation (X3). |
| A2 | "Riskier last" = significant at ≥ 5 of 8 k | Ad hoc counting of pointwise intervals; 6-pool types included. | Medium | Per type: one last − middle estimate pooled over k, partially pooled across types (X1), with BH across the 45 type × model tests. |
| A3 | "Stays positive after dropping the top types" | No interval. | Low | Bootstrap interval of the leave-one-type-out mean. |
| A4 | Probe skill on position | Arrangement confound resolved for k = 3–7 by matched pairs; k = 8–10 untestable here. | Low | Use the encompassing regression (Part 1) on matched pairs as the primary position-skill test in the confirmation spec. |

### 2.4 Card B: Increasing k (append)

| # | Now | Weak spot | Sev. | Fix |
|---|---|---|---|---|
| B1 | Clean load curve (strict prefix pairs, former-last excluded) | Still mixes in position-from-end: the former second-to-last rule rises less than the others (Llama +1.3 vs +2.2 pts; Gemma-2B +2.4 vs +2.6; Gemma-9B +1.5 vs +1.9). | Medium | Make the **subset-append, middle-slot measure primary** (position-balanced and present at every step in both splits). Or fit rate ~ step + slot-from-end + rule fixed effects, so load and relative position are estimated jointly. |
| B2 | Early/late/overall slopes with bootstrap p | Windows chosen after looking; 36 uncorrected slope tests; TEST and TRAIN disagree; TRAIN strict pairs miss two steps. | Medium | **One frozen shape test** on the primary measure: per-rule cost = a + b·step + c·step², with b and c reported (c < 0 = levelling off, c > 0 = accelerating), both splits. Drop the early/late wording unless c is significant. |
| B3 | Strict pairs only along chain prefixes | Specific orderings and appended rules; 8→9 has 1,320 pairs. | Low | Note it; the subset measure removes the dependence. |
| B4 | "Ranks better but error worse" under the strictest control | Untested interpretation. | Medium | The calibration slope from Part 1 answers it directly. |

### 2.5 Card C: Companion

| # | Now | Weak spot | Sev. | Fix |
|---|---|---|---|---|
| **C1** | Signed effect = named companion vs the **mean of the other eligible companions** in that slot | The reference set changes by context. It is sum-to-zero, so one very harmful companion (title, for a quotation target) makes every other companion look protective. "Letter frequency lowers quotation" may only mirror "title raises quotation". | **Medium–High** for the pair list | **Use an additive companion model fitted to the strict swaps.** Every strict swap compares companion X with companion Y for the same target, slot, task and other rules. Fit, per model and target type: shift(X→Y) = θ_Y − θ_X (+ noise), weighted as now and bootstrapped by pool. This is a paired-comparison (Bradley–Terry-style) model on a linear scale. Each θ is then estimated from all direct comparisons, so one strong companion no longer shifts the others' estimates. Report θ relative to a fixed, interpretable reference: the **median companion**, or a neutral rule that rarely interacts (e.g. forbidden words). Then "lowers" means "safer than a typical companion" with the same yardstick for every pair. Check how additive it is with the residual (pair-level non-additivity). Note: in a fixed-k design a companion effect is only identifiable relative to another companion; there is no "no companion" prompt at the same k. The model makes the reference explicit and stable. |
| C2 | Exact pair list: sign-flip per pair, BH within model | Pairs with 5 pools can't reach p < 0.05 but inflate BH's m. | Low | With the C1 model, test θ contrasts; restrict the BH family to pairs with ≥ 6 pools. |
| C3 | Strong vs weak pairs chosen on TRAIN; "same on train" | The TRAIN column is circular (selected and evaluated on TRAIN). | Medium | **Cross-fit on TRAIN:** choose strong pairs on 4 TRAIN folds and evaluate on the 5th (folds exist: `results/cv_s3/folds.json`). TEST stays as is. |
| C4 | "Why" with swap types and risk | Part 1 issues. | High | Part 1. |

### 2.6 Card D: Task

| # | Now | Weak spot | Sev. | Fix |
|---|---|---|---|---|
| D1 | Family effects | 3 tasks per pool, one per family: family = task text. | Medium | Keep descriptive. In the difficulty dataset task difficulty is designed (2 / 12 / 20 steps in the same scenario), which is the right way to make a causal "task property" claim (see N7). |
| D2 | Task × rule interaction, noise-exact | The 10–90% subset selects on observed means; "main task effect small" is inferred, not estimated. | Low–Med | Estimate the **variance decomposition directly** (main task variance, interaction variance, each noise-corrected with an interval), and select the 10–90% rules by **cross-fitting responses** (decide on 2 responses, measure on 3). |
| D3 | High vs low task-sensitivity split on TRAIN | Circular TRAIN column. | Medium | Cross-fit (as C3). |
| D4 | "Why" (c) on interaction residuals | k = 2 tables have one degree of freedom. | Low | Weight tables by (k − 1) or report k ≥ 3. |

### 2.7 Evaluation 1

| # | Now | Weak spot | Sev. | Fix |
|---|---|---|---|---|
| E1 | NLL pooled over outcomes | Dominated by frequent mid-rate types; the gain is concentrated (letter frequency 27% for Llama, quotation 34–36% for the Gemmas). | Low–Med | Add a **macro NLL reduction** (equal weight per type) next to the pooled one; within-type AUROC is already added. |
| E2 | Calibration computed, not shown | Part of the NLL gain could be calibration, not ranking. | Low | Show reliability diagrams. As a check, **recalibrate every predictor** (Platt or isotonic on TRAIN OOF) and recompare NLL: whatever gain remains is ranking. |
| E3 | "x/15 types" counts point estimates | Overstates breadth. | Low | Count BH-significant types (partially pooled, X1). |
| E4 | Holm across the 12 primary contrasts | Checked: all significant results survive. | — | — |

### 2.8 Evaluation 2 table and the "why" machinery

| # | Now | Weak spot | Sev. | Fix |
|---|---|---|---|---|
| **W1** | Risk deciles from the **observed** rates of the same prompts | The control is built from the outcome. 0% bins force shift = 0, noise is tied to bins, and nothing guarantees symmetric effects on probe and baseline. Underpins every "beyond risk" claim. | **High** | (a) **Outcome-independent risk:** the baseline's predicted risk (frozen before TEST), as a covariate in the Part 1 regression. (b) **Cross-fitting** if observed risk is wanted: bin on responses 1–2, measure the shift on 3–5, swap, average. Report both; they should agree. |
| W2 | Cell means fixed outside the bootstrap; many tiny cells | Intervals too narrow; tiny cells demean to ~0. | Medium | Fixed effects inside the regression (re-fitted per replicate); report the cell-size distribution. |
| W3 | TRAIN replication of TRAIN-defined subsets | Circular. | Medium | Cross-fit (C3, D3). |
| **W4** | Error cut % = ΔMSE / MSE(baseline) | Noise in the denominator differs by factor, so % values are not comparable across factors or controls. | Medium | Noise-corrected denominator, or R²_true (Part 1). |
| **W5** | Pearson r on noisy shifts | Attenuation varies with each control; "baseline correlation nearly vanishes" is partly noise. | Medium | Disattenuated r, or the encompassing β (Part 1). |
| W6 | Position skill | Resolved for k = 3–7. | Low | — |
| W7 | 96 Evaluation 2 cells, pointwise | No correction. | Low | BH within the table. |

---

## Part 3. Claims the existing data can support (not on the page yet)

Ranked by value for the paper and by how directly the data supports them. All use only data already collected.

| # | Possible claim | How to test it with the current data | Why it matters |
|---|---|---|---|
| **N1** | **"Using the probe to choose the rule order reduces violations."** | Every context has several orderings with observed outcomes. For each context, pick the ordering with the lowest predicted total risk (probe), and compare its observed violation rate with (i) a random ordering, (ii) the baseline's pick and (iii) the best ordering in hindsight (oracle). Since all orderings are observed this is exact off-policy evaluation, not a simulation. Pool bootstrap; TEST frozen predictions; TRAIN OOF as replication. | It turns "the probe predicts" into "the probe is useful": an actionable intervention that matches the page's own motivation (reorder or restate rules before generating). |
| **N2** | **"Failures cluster within responses"** (some responses fail many rules at once) | Per response we have every rule's outcome. Compare the observed share of "all followed" with the independence prediction (product of per-rule rates per prompt), and estimate within-response correlation of violations beyond the prompt-level rates (e.g. a beta-binomial or pairwise odds ratio within response vs across responses of the same prompt). | Explains why "all followed" collapses faster than per-rule rates, and whether failures are response-level ("bad generation") or rule-level. |
| **N3** | **"The order of the other rules matters as much as the rule's own slot."** | Already measured: the arrangement of the other rules moves a single prompt's risk by 7–13 pts SD, beyond binomial noise. Report it as a factor with its noise-corrected size and interval, test whether probes predict it (pairs that keep the target's slot but reorder the others), and check whether it is mostly adjacency (who is next to the target). | A new, sizeable effect the design can measure cleanly; it also sharpens the position story. |
| **N4** | **"How much of the real variation in risk shifts each predictor explains."** | R²_true from Part 1, per factor and model. | A single interpretable number for Evaluation 2, comparable across factors. |
| **N5** | **"Models fail on the same prompts" (or not).** | Correlate per-prompt (and per-rule-in-prompt) violation rates across the three models, noise-corrected; and use one model's observed rates as a predictor of another's (an upper bound on shared difficulty). Run the planned XH1 (another model's hidden state as predictor). | Separates prompt difficulty shared by all models from model-specific failure, and tests whether probes read model-specific internal state. |
| **N6** | **"The probe flags risky rules efficiently"** (selective checking) | Rank rule checks by predicted risk; report the share of all violations caught when only the top x% are checked (a lift or gain curve), probe vs baseline. | A practical metric for the "check only where needed" use case. |
| **N7** | **"Task difficulty causes the task effect"** (difficulty dataset) | There, the same scenario has tasks with 2 / 12 / 20 dependent steps, so difficulty is manipulated rather than observed. Test the dose-response of violation on steps, and whether the task × rule interaction tracks difficulty. | Answers the page's own open question ("we cannot say why a task makes a rule fail"). |
| N8 | **"Load acts partly through attention to each rule"** (exploratory, mechanism) | With the stored per-rule max-attention: does attention to a rule fall with k, and does it mediate part of the load effect (k → attention → violation)? Mediation with pool bootstrap; describe it as associational. | A mechanistic story for card B; interesting but needs careful wording. |

---

## Part 4. Implementation order

1. **Part 1 machinery** (encompassing regression with outcome-independent and cross-fitted risk, R²_true, disattenuated r,
   calibration slope). Rerun the four "why" boxes on TRAIN then TEST. This fixes W1, W2, W4, W5 and B4 together.
2. **Cross-fit the TRAIN strong/weak and high/low splits** (C3, D3).
3. **Companion additive model** (C1, C2) to replace the relative pair effects.
4. **Append:** subset-append primary with one quadratic trend test (B1, B2).
5. **Inference hygiene:** wild cluster or jackknife-t intervals for subgroups, partial pooling for per-type estimates,
   BH families per table, TOST for "no effect" claims, paired between-model tests (X1, X2, X4, X6).
6. **New claims N1 (ordering), N2 (clustering), N3 (arrangement) and N4 (R²_true)** on existing data. N1 is the strongest
   addition.
7. **Freeze one confirmation spec for the difficulty dataset** (X3) covering the headline exploratory claims and N1,
   before its TEST is read.
8. **Final cleanup pass** (after steps 2–7): remove every superseded result from the page (the demean-then-correlate
   "beyond type / risk" rows, the circular TRAIN columns, the relative companion pair effects and anything else a
   later step replaces), so each claim shows only its current, most robust test. Superseded scripts and tables move
   to an `archive/` folder with a pointer in CHANGES.md; old page versions stay on disk only. Then commit.

## Part 5. Checked and sound

- Freeze and pre-specification hashes; the Gemma-9B addendum timing.
- Evaluation 1 intervals (jackknife agrees) and multiplicity (Holm across the 12 primary contrasts).
- Binomial noise corrections for companion and task; the task-interaction noise formula.
- Corrected position sizes (shuffled-slot placebo ≈ 0 at k ≥ 3).
- last − middle replicates on TRAIN.
- Matched pairs: the observed last − first equals the ordering-averaged estimate on the same contexts, and the probe
  advantage holds on test and train.

---

## Part 6. Status

- **Step 1 done (2026-12-02).** Encompassing regression run on TRAIN then TEST (spec
  `pilots/results_page_v2/PRESPEC_encompassing.md`, sha256 dead1914…, frozen before the run; code
  `pilots/results_page_v2/encompassing.py`; tables `pilots/results_page_v2/tables/encompassing_{train,test}.csv`).
  The reading rule (β H2 over B2 under `type_risk`: TEST interval above 0, TRAIN positive) keeps the claim for all
  5 factors x 3 generators. The page's four "why" boxes now lead with it (page version 24); the earlier tables stay
  below as the earlier version. Resolves W1(a), W2, W4, W5 and B4. Still open from Part 1: cross-fitted observed risk
  (W1(b)), which needs per-response outcomes. Caveat: under the `strict` companion control the bootstrap intervals are
  unreliable (11 point estimates fall outside their own interval), so that control is not shown.
- New observation: the attention probe adds weight beyond the hidden-state probe in every factor (β A2 over H2
  0.12–0.49 on TEST), although alone it explains less than H2. Worth a sentence in the paper's predictor section.
- **Step 2 done (2026-12-02).** Cross-fitted TRAIN selection (spec `pilots/results_page_v2/PRESPEC_crossfit_splits.md`,
  sha256 33324cb1…, frozen 15:30:12Z; code `crossfit_splits.py`; tables `tables/crossfit_*_train.csv`). The "all"
  rows reproduce the original TRAIN numbers exactly. Reading rule (#2 difference above 0) kept for every model:
  companion strong − weak +9.7 / +11.5 / +13.6%, task high − low +14.6 / +9.7 / +10.5% (Llama / Gemma-2B / Gemma-9B).
  Selection stability: companion Jaccard vs the full-TRAIN list 0.67–0.92; task types identical in every fold for
  Llama and Gemma-9B, 0.75–1.0 for Gemma-2B. Page version 25. Resolves C3, D3, W3.
- **Step 3 done (2026-12-02).** Additive companion model (spec `pilots/results_page_v2/PRESPEC_companion_additive.md`,
  sha256 c56ca1c1…; code `companion_additive.py` with synthetic selftests; tables `tables/companion_additive_*`).
  10 target x companion cells are significant in all three models with the same sign on TEST (7 also on TRAIN).
  C1 confirmed: several earlier "lowers" cells were mirrors of a strong companion (letter frequency for quotation:
  −9 / −12 / −6 before, −0.2 / −4.0 / −0.7 now); 18 of 27 / 12 of 19 / 8 of 13 earlier significant "lowers" cells
  survive. Share additive 92% / 91% / 83% on TEST (85% / 84% / 73% TRAIN). Caveat: the non-additivity bootstrap
  intervals are skewed upward by pool resampling (point estimates sit at an interval end), so only point estimates are
  quoted. Page version 26: pairs box, heatmaps and captions replaced. Resolves C1, C2.
- Note for step 2's probe "where" rows: the strong-pair list there is still the earlier sign-flip selection. It is
  only a subset definition (TRAIN-chosen, cross-fitted), so it stays.
- **Step 4 done (2026-12-02).** Frozen append shape test (spec `pilots/results_page_v2/PRESPEC_append_trend.md`, sha256
  b7f89f54…; code `append_trend.py`; tables `tables/append_trend_*`). Subset-append middle slots is now the primary
  append measure; all 42 step x model x split intervals are above 0. Mean cost per added rule (TEST) +1.8 / +2.4 / +1.4.
  Linear trend: Llama grows (+0.20, train +0.16), Gemma-2B shrinks (−0.14, train −0.25), both Holm-significant on both
  splits; Gemma-9B n.s. on TEST (−0.05), shrinks on TRAIN (−0.13). Curvature negative on TEST in all three (Holm
  p ≤ 0.049) but near 0 on TRAIN, so test-only. Early / late slopes removed; the strict curve stays descriptive.
  Page version 27. Resolves B1, B2 (B4 was resolved by step 1's calibration slopes).
- Final-cleanup list so far: the "Old shape test, all rules already there" table in card B's appendix; the
  demean-then-correlate rows in the four "why" boxes.
- **Step 5 done (2026-12-02).** Inference hygiene (spec `pilots/results_page_v2/PRESPEC_inference_hygiene.md`, sha256
  005a781a…; code `inference_hygiene.py`; tables `tables/hyg_*`). Per-type claims now use jackknife-t + BH (45 tests per
  table): k10 − k1 significantly worse for 3 / 5 / 5 types (was 7 / 9 / 9 pointwise) and none better (was 2); last −
  middle riskier last for 7 / 6 / 5, safer for 3 / 1 / 1; "riskier last in all three" is number placeholders (last −
  middle) and english capital + number placeholders (last − first). Capital word frequency: large but 6 pools,
  significant for Llama and Gemma-9B only, not on train. Model-specific claims (quotation, title, no comma) confirmed by
  paired between-model tests, all train-confirmed. TOST: passes for Llama companion side (±1), Llama rule that was
  last at 2 → 3 … 7 → 8, Llama weak-pair skill (±2%), Gemma-9B title and Llama no comma last − first (test);
  fails, so reworded "not detected, at most X", for task families (all 18), Llama companion k8 − k2, Gemma weak-pair
  skill, Gemma-9B append trend, sentence / paragraph counts. Page version 28. Resolves X1 (per-type), X2 (per-type
  tables), X4, X6 (per-type claims), A2, E3. Not done: wild cluster bootstrap for the Evaluation 2 table (its 3
  borderline cells are already flagged), the model x factor interaction test, decoding caveat pilot (X6 remainder).
- Final-cleanup list adds: the per-type x k heatmap in card A is pointwise; its caption must say so.
- **Step 6 done (2026-12-02).** New claims N1–N4 (spec `pilots/results_page_v2/PRESPEC_new_claims_N1_N4.md`, sha256
  dae76728…; code `new_claims.py`; tables `tables/n{1,2,3}_*`, `tables/n4_r2true_summary.csv`). Page version 29, new
  "What else the data show" section.
  - N1 kept: choosing the ordering with H2 cuts violations by +2.8 / +4.1 / +2.6 pts per rule vs a random ordering
    (B2 +1.8 / +3.1 / +2.2; H2 − B2 +1.0 / +1.0 / +0.4, all > 0 on both splits); 63% / 70% / 60% of the
    leave-one-response-out oracle gain; all-followed share +3.0 / +2.7 / +5.0 pts.
  - N2: failures are close to independent within a response. VR 1.04 for Llama (> 1 on both splits), ≈ 1 or slightly
    below for the Gemmas; all-followed share matches the independence prediction within 0.2 pts. "Failures cluster"
    is claimed only for Llama, and it is small.
  - N3 kept: arrangement RMS 13.3 / 16.5 / 16.5 pts, larger than the slot effect; neighbours explain part (same-
    neighbour pairs 11 / 11 / 13, only 0.2% of pairs, composition caveat). Probe β 0.90 / 1.02 / 1.03, R²_true
    17% / 27% / 34% vs baseline 3% / 3% / 8%.
  - N4: summary table of raw R²_true; the probe is highest for every factor and model.
- **Step 7 done (2026-12-02).** Difficulty confirmation spec frozen:
  `results/k10_paper/prespec/CONFIRMATION_difficulty_2026-12-02.md` (sha256 d3e12631…), written before any difficulty
  data was read. 12 primary claims (last − middle; matched-pair and four-factor encompassing β; every append step > 0;
  append trend direction for Llama / Gemma-2B; companion additivity ≥ 0.70; step x rule interaction; N1 order choice;
  N2 near-independence within [0.90, 1.10]; N3 arrangement; N4 R²_true gain; Evaluation 1 #2), jackknife-t on 12 TEST
  pools, Holm across the family; 5 secondary checks. It is not placed in the difficulty worktree (that would satisfy
  the file check of its TEST loaders); the owner decides when to include it in `DIFFICULTY_TEST_PRESPEC.md`.
- **Step 8 done (2026-12-02).** Superseded content removed from the page (demean-then-correlate rows and tables in the
  four "why" boxes, raw correlation rows, the original card B curve appendix with its old shape test); pointwise
  tables labelled; old page versions and heatmaps archived under `pilots/results_page_v2/archive/`; build order in
  `pilots/results_page_v2/BUILD.md`. Page version 30. Committed as d3aef32 on `claude/results-page-v2` (worktree
  `~/Documents/manyifeval_results_page_v2`), not pushed.
- **Completion pass done (2026-12-02).** Every review item not covered by steps 1–8 (spec
  `pilots/results_page_v2/PRESPEC_completion.md`, sha256 058fefef…; tables `tables/comp_*`). Page version 31 with a
  paper-readiness ledger; `results/k10_paper/PAPER_LEDGER.md`. Remaining known limits are listed in the ledger (22 test
  pools; exploratory claims await the difficulty confirmation; one decoding setting). Not done, by design: a formal
  model x factor interaction test (model differences rest on the paired per-type tests) and a decoding-temperature
  pilot (new generation; stated as a caveat instead).
- **Scope narrowed (2026-12-02, owner decision).** All attention analyses removed from the page (A2; comparisons #3, #4,
  #7, #8); primary comparisons are #1 and #2, secondary #5 and #6. With these families every significant primary
  Evaluation 1 and 2 result survives Holm. Earlier notes in this review about the attention probe are historical.
