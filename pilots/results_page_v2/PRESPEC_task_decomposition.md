# Pre-specification: task effect, task × rule interaction, and where and why probes win (exploratory)

Written 2026-11-29 (ET), before the analysis was run on TRAIN or TEST. Requested by Nicky (22:32–22:41 ET). It was
written after the TEST task tables (card D) and the position, append and companion work were seen, and it is logged in
`results/k10_paper/prespec/CHANGES.md`. The sha256 of this file is recorded in `PRESPEC_task_decomposition.sha256`
before any run.

## Scope and framing

This dataset was not built with tasks or rules of known difficulty, so the analysis does not try to say why a task
changes a rule's risk. It establishes:

1. that task changes risk (strictly tested);
2. that the task effect differs between rules (a task × rule interaction exists; difference in differences);
3. whether probes beat text baselines on task effects and on the interaction.

Separating "the task is hard", "the task is hard for this rule" and "the rule is hard" is left to the
difficulty-controlled dataset.

## Data

- `matches/task_pairs.parquet`: within each (pool, configuration), the same exact ordered rules under each of the
  pool's 3 tasks.
- Labels: v violations out of n responses per prompt and rule. Predictions: the frozen predictor outputs.
- A cell is one (pool, configuration, task, rule). Its rate is p = v/n, and each predictor's predicted rate is q.

## Part A1: per rule type, does the task matter? (strict)

- A context is (pool, configuration, rule), with its 3 task prompts.
- Statistic: the variance of the rule's rate across the 3 tasks, averaged over contexts.
- Null hypothesis: the task is irrelevant, so the rule's binary outcomes are exchangeable across the 3 prompts.
- Permutation: reallocate the pooled violations at random (multivariate hypergeometric), 1,000 times, seed 20261129.
- p = (1 + #(null ≥ observed)) / 1,001. BH across 15 types × 3 models.

## Part A2: does the task effect differ between rules? (interaction, difference in differences)

- For each (pool, configuration) with k ≥ 2: the 3 × k table of cell rates, double-centred. The residual is
  r = p − task mean − rule mean + grand mean.
- Every difference in differences between two tasks and two rules is a contrast of these residuals. The interaction
  is zero exactly when all residuals are zero.
- **Noise correction (exact for independent cells):**
  - E[Σ r²] = (1 − 1/3)(1 − 1/k) Σ σ², with σ̂² = p(1 − p)/(n − 1) per cell.
  - Interaction variance per configuration = (Σ r² − (2/3)(1 − 1/k) Σ σ̂²) / (2(k − 1)).
- Aggregation: equal weight per k (2..10), then pool and configuration. Reported as RMS (pts) = 100·√max(variance, 0),
  with a 95% pool-bootstrap interval (B = 10,000, seed 20261203).
- The interaction "exists" if the bootstrap interval of the noise-corrected variance lies above 0.
- **Checks:**
  - (i) logit scale: empirical logit log((v + 0.5)/(n − v + 0.5)), with σ̂² its exact variance under
    Binomial(n, p̃), p̃ = (v + 0.5)/(n + 1), reported in logit units. With n = 5 the empirical logit is bounded and
    shrinks sizes, so this check is read for exists / does not exist, not for size;
  - (ii) away from the floor and ceiling: keep only rules whose mean rate over the 3 tasks is in [10%, 90%], requiring
    k′ ≥ 2 kept rules.
- For scale, the task RMS (variance of a rule's rate across tasks, noise-corrected the same way) is reported alongside.
  This is not an attribution.

## Part B: probes, where

- High vs low task-sensitivity types, split per model at the median of the TRAIN A1 excess statistic (observed − null
  mean) over the 15 types. TRAIN writes the list; TEST reads it.
- Δ-MSE (×10⁻³) and % error reduction on task-swap shifts (pb − pa from `task_pairs`), for the all, high and low
  subsets. Strata k; levels task-pair cell, configuration, comparison.

## Part C: probes, beyond the easy stuff and on the interaction

- Task-swap shifts are demeaned (observed and each predictor's, each by its own cell means, computed once per split)
  within:
  - `type`: (rule type, k, slot);
  - `type_family_risk`: the same plus the two task families (oriented) plus a risk decile (mean of the two observed
    rates).
- **Interaction:** observed residual r vs each predictor's residual computed from q in the same way.
- Metrics: Δ-MSE, % error reduction, and the correlation of predicted vs observed values for candidate and comparator,
  plus their difference. Correlations are computed per k from weighted moments, then averaged.

## Primary quantities and decision rules (fixed in advance)

- **A1:** the number of task-sensitive types per model (q < 0.05).
- **A2:** noise-corrected interaction RMS per model, with the interval excluding 0 on the probability scale, and the
  same direction of conclusion on the logit scale and away from the floor and ceiling.
- **B, #2 (B2 → H2):** % error reduction on high vs low types.
- **C, #2:**
  - the correlation difference in `type_family_risk`;
  - the correlation difference on interaction residuals. If its interval is above 0 in all three models, the probe
    predicts the task × rule interaction better than the text baseline.
- Run TRAIN first, then TEST, with no change in between.

## Synthetic checks (test only, before any real run)

- Probability scale: with no planted interaction, the RMS is 0 and the variance interval includes 0. With a planted
  10-pt interaction, the RMS is 10.6 [7.9, 13.0].
- Logit scale: the textbook variance formulas (delta method; 1/(v+½) + 1/(n−v+½)) over-corrected to 0 even with a
  planted interaction, so the binomial-exact variance is used. Null: 0.13 (interval includes 0); planted 0.6 logit:
  0.50 [0.39, 0.62].
- Permutation: null p ≈ 0.15–0.21; planted p = 0.001.
- Probe: a predictor that knows the planted interaction has interaction correlation gain +0.50 [0.44, 0.56].

## Code

`pilots/results_page_v2/task_decomposition.py`, which reuses `mife.k10paper.ev` unchanged.
