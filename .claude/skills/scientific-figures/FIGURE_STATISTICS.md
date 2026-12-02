# Figure statistics: how the K10 paper shows evidence

Grounded in the evaluation code (`src/mife/k10paper/ev/stats.py`, `eval1.py`, `eval2.py`), the frozen test
pre-specification (`results/k10_paper/prespec/K10_TEST_PRESPEC.md`), the exploratory specs logged in
`results/k10_paper/prespec/CHANGES.md`, and the ledger (`results/k10_paper/PAPER_LEDGER.md`). When code and this file
disagree, the code is right and this file is updated.

## 1. The data hierarchy and the resampling unit

```
pool (22 test / 50 train)  →  task (3 per pool)  →  context (rule set, target, k)  →  prompt (one ordering)
                                                                                    →  5 sampled responses
                                                                                    →  one verifier outcome per rule
```
- **The independent unit is the pool.** Prompts, contexts and tasks within a pool share rules and are dependent.
  Every interval resamples pools (cluster bootstrap) or deletes pools (jackknife). Never present an interval that
  treats prompts or responses as independent.
- **Paired by construction.** Predictors, models and splits of the same analysis use the same bootstrap draws
  (`Boot`: B = 10,000 multinomial pool draws, seed 20261203), so differences are paired. Models are generated on the
  same prompts and pools: model-vs-model differences are paired too and must be tested as differences.
- **Weights.** Estimates are hierarchical equal-split means (`group_table`): equal weight per stratum (k or
  transition), then per pool, then per task, context and pair. A caption that says "mean" means this weighting
  unless stated otherwise.
- **Interval methods.**
  - Percentile 95% pool bootstrap: the pre-specified primary interval for Evaluations 1 and 2 and the default
    elsewhere.
  - Delete-one-pool jackknife-t (pools − 1 df): per-type and other small-subgroup estimates, where the percentile
    bootstrap under-covers (6–8 pools for some types); also the sensitivity check for primary results.
  - With 12 test pools (the difficulty dataset), jackknife-t is primary.

## 2. Catalogue: each kind of result and how to show it

| Result family | Estimand and unit | Interval | Multiplicity | Status | Display |
|---|---|---|---|---|---|
| Evaluation 1 (who breaks which rule) | NLL reduction per response-rule outcome (also Brier, AUROC, ECE) for #1 B1→H1, #2 B2→H2 (primary), #5, #6 (secondary) | percentile bootstrap, paired | pointwise as pre-specified; Holm over the 6 primary and BH over the 12 shown as sensitivity | pre-specified | dot plot of the paired reduction per model with a zero line; levels (NLL, AUROC) in a table |
| Evaluation 2 skill | Δ-MSE (×10⁻³) of predicted vs observed shifts; noise cancels in the difference | percentile bootstrap | as Evaluation 1 (Holm over 24 primary, BH over 48) | pre-specified | dot plot per factor × model, zero line; for comparisons across factors use the noise-free share below |
| Noise-free error removed | ΔMSE / (MSE_B − mean binomial noise), % | bootstrap | pointwise | exploratory | the only error-cut metric allowed when comparing subsets or factors; never the raw ΔMSE/MSE_B share |
| Encompassing regression | β (H2 given B2) with cell × predicted-risk fixed effects; R²_true; calibration slope | bootstrap | reading rule fixed in spec | exploratory, train-replicated | β dot plot with reference lines at 0 (no added information) and 1 (full-size shift); R²_true as B2 → H2 dumbbell |
| Factor sizes | noise-adjusted RMS change (pts), binomial noise and, for position, between-ordering variance removed | bootstrap on the mean square, then √ (lower end clipped at 0); per type jackknife-t | per type: BH over 45 (one-sided) | sizes pre-specified; corrections exploratory | dot + interval per type; the clip at 0 stated |
| Signed contrasts (last − middle, k10 − k1, …) | pts | bootstrap (pooled); jackknife-t (per type) | Holm across models (pooled); BH over 45 (per type) | exploratory, train-replicated | signed dot plot with zero line; per type: filled = BH-significant |
| Between-model differences | paired difference of a per-type estimate, pts | jackknife-t | BH over the table | exploratory | the difference itself, or a model-vs-model scatter with the identity line |
| "No effect / equal / flat" | two one-sided tests: margins ±1 pt (risk), ±2 percentage points of error cut (skill), ±0.1 pts per step (trends) | 90% interval inside the margin | — | exploratory | margin band drawn as a shaded region; otherwise say "not detected, at most X" |
| Append shape | mean cost a, linear trend b, curvature c (orthogonal polynomials over steps 3→4 … 9→10) | bootstrap | Holm over the 6 b/c tests per split | exploratory | per-step curve with band; b (and c only if Holm-significant) annotated |
| Companion pair effects | θ vs the median companion (additive model), pts | bootstrap | BH within model over cells with ≥ 6 pools | exploratory | heatmap (diverging, centre 0) with BH-significant cells marked; never the old relative effects |
| Order choice (N1) | violation reduction vs a random ordering, pts per rule; oracle chosen on 4 responses and scored on the 5th | bootstrap | reading rule | exploratory | bars or dots for B2, H2, oracle per model, plus share of oracle gain |
| Within-response clustering (N2) | variance ratio (1 = independent); all-followed observed − independence prediction | bootstrap | — | exploratory | dot with reference line at 1 |
| Task × rule interaction | noise-corrected SDs (pts), k ≥ 3; main task vs rule-specific part | bootstrap; jackknife-t | — | exploratory | paired bars or dots of the two SDs per model |

## 3. Display rules

### Comparisons
- **Plot the paired difference** when the claim is a difference (H2 − B2, test model A − model B, last − middle).
  Levels may appear as context, but the inferential object on the figure is the difference with its paired interval.
  Two overlapping CIs on levels do not imply a non-significant difference and must never be offered as the test.
- Reference lines encode the null or a meaningful benchmark: 0 for differences; 1 for β, calibration slopes and
  variance ratios; chance or a random ordering for levels; an oracle as an upper reference.
- Compare like with like: when two effects are compared (e.g. arrangement vs slot), compute them on the same contexts,
  weights and noise correction, or say they are not comparable. (A median-over-types number must not be compared
  with a pooled number.)

### Uncertainty
- Every plotted estimate has its interval. Caption states: interval type and level, resampling unit, number of
  pools, and B (e.g. "95% percentile intervals from 10,000 paired bootstrap resamples of the 22 test pools").
- Spread (variation across rules, tasks or prompts) is shown as spread (dots, strip, box), never as an error bar.
- Clipped intervals (RMS at 0) are drawn to 0 and the caption says so.

### Significance and multiplicity
- Encode significance by fill (filled = significant after the stated correction, open = not), not by stars. The
  caption names the family and correction ("BH across the 45 type × model tests").
- Pre-specified primary results are read pointwise, as frozen; show corrected results as a sensitivity only when the
  text discusses them.
- A pointwise display that is not corrected says "pointwise, not adjusted" in the caption.

### Pre-specified vs exploratory
- Pre-specified: Evaluation 1, the whole-factor Evaluation 2 table, the per-factor sizes (frozen 2026-11-27).
- Everything else is exploratory: chosen after the test set was opened, spec hashed before the run, reported with
  its training-group replication. Captions say "exploratory" for such panels; in mixed figures, mark the exploratory
  panels (e.g. "C, D exploratory").
- Train replication is shown with the test estimate when the figure's claim depends on it: test solid/filled, train
  dashed/open (`FIGURE_DESIGN.md` §4).

### Effect sizes and units
- Risk effects in percentage points (pts). Predictive skill as NLL reduction, Δ-MSE (×10⁻³) or noise-free shares.
- Relative percentages only when the denominator is noise-corrected and stated.
- Show magnitude against a reference the reader understands (the base rate, a random ordering, the oracle).

### Sample sizes and scope
- State n as pools (and, where useful, contexts or prompt pairs). State which k range, which subsets (e.g. matched
  pairs only, k = 3–7) and which split.

## 4. Caption template
1. **Lead** (what the figure shows), bold in the paper.
2. **Encoding guide**: what marks, fills, lines and bands mean; reference lines and their meaning.
3. **Statistics sentence**: estimand and unit; interval type, level, resampling unit, n pools, B; multiplicity
   family and correction or "pointwise"; pre-specified or exploratory (with train replication).
4. **Takeaway** with its number, computed in the script (e.g. "H2 removes 13–19% of the baseline's noise-free error
   in every factor").

## 5. Provenance and verification (required in every figure script)
- Read every number from a saved table listed in the ledger; never recompute statistics in a plotting script unless
  the figure's spec says so.
- Assert: point estimates inside their intervals; row counts and model/type coverage as expected; the takeaway
  holds (the script fails otherwise).
- Record in the docstring: source tables, spec file (and hash for exploratory analyses), status, and the caption draft.
- Before the paper is frozen, re-run every figure script from a clean checkout and diff the outputs.
