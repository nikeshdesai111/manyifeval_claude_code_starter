# Pre-specification: three K10 task analyses (exploratory; one TRAIN-only pilot)

Written 2026-12-02 (ET) before any part of it was run. Requested by Nicky (2026-12-02): fill two gaps in the K10 task
story, and pilot one analysis of the draft difficulty pre-specification, while keeping difficulty claims for the
difficulty dataset. K10's TEST set is already open, so A and B are exploratory; C runs on TRAIN only and supports no
K10 claim. The sha256 of this file is recorded in `PRESPEC_task_extras.sha256` before any run and the addition is
logged in `results/k10_paper/prespec/CHANGES.md`. Nothing frozen changes.

Common to all parts: cells are (pool, configuration, task, rule) from `task_pairs` (`cells_from_pairs`, as the task
card), restricted to configurations present under all 3 tasks and to k ≥ 3, with the observed rate p, its binomial
variance σ² = p(1 − p)/(n − 1), and the B2 and H2 predicted rates (TRAIN out of fold; TEST from the frozen refits).
Weights: equal per k, then pool, then the level stated, then row (`hier_weights`). Intervals: 95% percentile, paired
pool bootstrap (B = 10,000, seed 20261203), as the task card. Triplets: Llama-3.1-8B / Gemma-2-2B / Gemma-2-9B.

## A. Can awkwardness be read off the hidden state? ("test c" of PRESPEC_awkwardness.md)

- **Target:** the double-centred primary awkwardness r_A of each cell (as in the awkwardness analysis: A per
  (model, task, exact rule), z-scored within type with TRAIN constants, double-centred within (pool, configuration)).
- **Rows:** a seeded 20% of each pool's configurations (seed 20261202), all their cells, to keep memory bounded;
  the same configurations for both feature sets.
- **Feature sets** (per row: the prompt's features plus the target rule's text embedding):
  - text: EP (BGE-M3 prompt embedding, 1,024) ⊕ ER (rule embedding, 1,024);
  - hidden: the final-prompt-token hidden state at the layer H2 uses (Llama 16, Gemma-2B 27, Gemma-9B 21), reduced to
    1,024 dimensions by a fixed seeded Gaussian random projection (seed 20261202) ⊕ ER.
  Features standardised with TRAIN means and SDs.
- **Model:** ridge regression per rule type, penalty from {1, 10, …, 10⁵} chosen per type and feature set by pooled
  out-of-fold R² over the 5 K10 folds (whole pools held out).
- **Quantities:** out-of-fold R² on TRAIN, and TEST R² from the TRAIN fit (all TRAIN rows, chosen penalty), for each
  feature set, pooled over types (weighted: per pool, then configuration, then cell); the paired difference
  R²(hidden) − R²(text) with its interval.
- **Reading:** "the hidden state carries awkwardness beyond the text" if the TEST difference interval is above 0 and
  the TRAIN difference positive.

## B. Is the probe's task edge in the part shared by all rules, or the rule-specific part?

Within each (pool, configuration), decompose each observed rate and each prediction into:
- **shared part** s_t = (mean over the configuration's rules of task t) − (mean over all its cells): how much harder
  task t is than the configuration's average task, for every rule. One row per (configuration, task); level
  `task_key`.
- **rule-specific part** r_tr = double-centred value (the task × rule interaction). One row per cell; level `cell`.
- **raw task effect** e_tr = p_tr − (mean of rule r over the 3 tasks) = s_t + r_tr. One row per cell; level `cell`.

Exact binomial noise of each transformed quantity: the sum over the configuration's cells of (coefficient² × σ²); for
the rule-specific part the task card's formula (1 − 1/3)(1 − 1/J)σ² is used so that this row reproduces the page.

- **Quantity:** noise-free error removed by H2 relative to B2 = (MSE_B2 − MSE_H2) / (MSE_B2 − noise), raw predictions,
  pooled sums (the task card's error-cut machinery), for each part.
- **Check:** the rule-specific row must reproduce the task card's "(c) interaction" values (21.6% / 13.8% / 18.9% on
  TEST) to 0.1 points; otherwise the run stops.
- **Reading:** "the probe's task edge includes the shared part" if that interval is above 0 on TEST and positive on
  TRAIN. In K10 the shared part is how much harder one task is than another for every rule, measured from outcomes,
  not designed; it is reported as such, with no claim about difficulty.

## C. Pilot for the difficulty pre-specification: empirical difficulty (TRAIN only, no K10 claim)

- **Empirical difficulty** of a cell in configuration c, measured from the other configurations so no outcome
  predicts itself: ED_task = mean observed rate of task t in pool g over configurations ≠ c; ED_rule = mean observed
  rate of rule r in pool g over configurations ≠ c (all tasks).
- **Targets** (each predictor and ED transformed the same way): (i) the shared part s_t (ED_task); (ii) the
  within-configuration level p_tr − (configuration mean) (ED_task and ED_rule).
- **Stacked predictors** per rule type, least squares without intercept, out of fold with the 5 K10 folds: B2c, H2c,
  B2+E, H2+E.
- **Quantity:** overlap share = 1 − [MSE(B2+E) − MSE(H2+E)] / [MSE(B2c) − MSE(H2c)] with its interval.
- **Use:** code check and realistic effect sizes for the draft difficulty pre-specification only. Not run on TEST.

## Procedure

`code/extras.py`; parts B and A run with `MIFE_K10_SPLIT=train`, then `test`, with no code change in between (the
TEST run refuses unless the TRAIN tables exist and this file matches its sha256); part C refuses to run on TEST.
Outputs in `tables/`; every reported number comes from them.
