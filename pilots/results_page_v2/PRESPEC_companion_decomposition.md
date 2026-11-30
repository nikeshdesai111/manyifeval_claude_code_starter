# Pre-specification: companion effect, strict tests, and where and why probes win (exploratory)

Written 2026-11-29 (ET), before the analysis was run on TRAIN or TEST. Requested by Nicky (22:05–22:08 ET). It was
written after the TEST companion tables (card C) and the position and append decompositions were seen, and it is
logged in `results/k10_paper/prespec/CHANGES.md`. The sha256 of this file is recorded in
`PRESPEC_companion_decomposition.sha256` before any run.

## Data

- `matches/companion_ctx.parquet` (C1): fixed-background contexts, one row per available companion at the replacement
  slot.
- `matches/companion_pairs.parquet` (C2): strict one-companion swaps.
- Labels: per prompt and rule, violations v out of n responses. Predictions: the frozen predictor outputs (as in
  Evaluation 2).

## Part A: is the companion effect real? (observed data only)

**A1. Per rule type: a strict response-level permutation test.**
- In every C1 context with at least 2 companions, take the target rule's violation rate under each companion.
- Statistic: the variance of those rates across companions, averaged over contexts, per target type.
- Null hypothesis: the companion is irrelevant, so the target's binary outcomes are exchangeable across the context's
  prompts.
- Permutation: reallocate the context's pooled violations to its prompts at random (a multivariate hypergeometric
  draw with each prompt's n), 1,000 times, seed 20261129.
- p = (1 + #(null ≥ observed)) / 1,001. q = Benjamini–Hochberg across the 15 types × 3 models.
- A type is companion-sensitive if q < 0.05.

**A2. Per target × companion pair: exact pool sign-flip p-values.**
- dsig = the target's rate with the named companion − the mean rate with the other companions in the same context,
  as in card C.
- Pool values use equal weights over tasks and contexts.
- Estimate = mean over pools, with a 95% pool-bootstrap interval (B = 10,000, seed 20261203).
- p = two-sided sign-flip test on the pool values (100,000 flips, as in `sigtests.signflip`).
- BH within each model over pairs with ≥ 5 pools.
- Pairs significant in all three models with the same sign are listed. This replaces the approximate-p list on card C.

## Part B: where does the probe win?

- "Strong" pairs are defined on TRAIN, separately per model: target × companion pairs with A2 q < 0.05 in that
  model's TRAIN run. TEST never chooses them.
- A C2 swap (companion a ↔ b, same target) is "strong" if either (target type, comp a type) or (target type, comp b
  type) is strong for that model, and "weak" if neither is.
- Δ-MSE (×10⁻³) and % error reduction are computed on the all, strong and weak subsets (strata k; levels task,
  context, swap).

## Part C: why does the probe win? (beyond the easy stuff)

- Each swap is oriented so that the two companion types are in a fixed (sorted) order, with the sign of every shift
  flipped as needed.
- Shifts (observed and each predictor's, each by its own cell means, computed once per split) are demeaned within:
  - `type`: (target type, k, target slot, replacement slot);
  - `type_swap`: the same plus the two companion types;
  - `type_swap_risk`: the same plus a risk decile. Risk = the mean of the two observed rates of the target, cut into
    deciles over the split, with ties merged.
- Metrics: Δ-MSE, % error reduction, and the correlation of predicted vs observed demeaned shifts for the candidate
  and the comparator, plus their difference. Correlations are computed per k from weighted moments, then averaged.

## Primary quantities and decision rules (fixed in advance)

- **A1:** the number of companion-sensitive types per model (q < 0.05).
- **A2:** the list of pairs significant in all three models with the same sign (TEST); also reported for TRAIN.
- **B, comparison #2 (B2 → H2):** % error reduction on strong vs weak swaps.
  - Both intervals above 0: the advantage is "not limited to strong pairs".
  - Strong above 0 and weak including 0: "concentrated in strong pairs".
- **C, #2 correlation difference in `type_swap_risk`:**
  - interval above 0 in all three models: the probe predicts swap effects beyond the swap's rule types and risk level;
  - otherwise the advantage is attributed to rule-type combinations and risk.
- Run TRAIN first; it writes the strong-pair list that TEST reads. Then TEST, with no change in between.

## Synthetic check (test only, before any real run)

With no companion effect, A1 gives p = 0.85 and no A2 pair is significant. With a planted ±15-pt effect for two
companions, A1 gives p = 0.005 (the minimum with the 200 permutations used in the check) and exactly those two pairs
are significant.

## Code

`pilots/results_page_v2/companion_decomposition.py`, which reuses `mife.k10paper.ev` unchanged.
