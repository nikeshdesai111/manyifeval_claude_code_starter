# Pre-specification: position direction test with a risk-level control (exploratory)

Written 2026-11-29 (ET), before the analysis was run on TRAIN or TEST. Requested by Nicky (18:01–18:02 ET). This is a
follow-up to test (b) in `PRESPEC_position_decomposition.md`, written after its results were seen. It is logged in
`results/k10_paper/prespec/CHANGES.md`. The sha256 of this file is recorded in `PRESPEC_position_risk_control.sha256`
before any run.

## Question

Test (b) found that the hidden-state probe predicts context-specific position shifts, beyond each rule type's
average, better than the baseline. Is that only because the probe knows how risky the rule already is in each prompt
(shifts are larger at mid-range risk), or does it hold among prompts of similar risk?

## Data

- The same pairs as test (b): Evaluation 2 position pairs, k ≥ 3, all pairs. Slot risk and pair shifts are as before.
- **Context risk level:** the context's observed mean slot risk, averaged over all k slots. Every predictor gets the
  same value. It is cut into deciles over the split's contexts, per model; ties at 0 are merged, so there may be fewer
  than 10 bins.
- **Versions, scored side by side:**
  - `type`: shifts demeaned within (rule type, k, i, j), as in test (b).
  - `type_risk`: shifts demeaned within (rule type, k, i, j, risk decile).
- Each predictor's shift and the observed shift are demeaned by their own cell means, computed once on the whole split.

## Metrics (comparisons #1–#8)

- Δ-MSE (×10⁻³) and % error reduction, as in test (b).
- The correlation of predicted vs observed demeaned shifts for the candidate and the comparator, and their difference.
- Weights, bootstrap and seed are as in test (b): equal per k, then pool, task, context and pair; B = 10,000; seed
  20261203.

## Interpretation rule (fixed in advance)

- The primary quantity is the correlation difference for #2 (B2 → H2) in the `type_risk` version.
- If its 95% interval lies above 0 in all three models, the probe predicts position shifts beyond rule type and beyond
  the rule's risk level in that prompt.
- If it includes 0 in all three, the probe's position advantage is attributed to its better risk levels.
- Anything in between is reported per model.
- Deciles are coarse, so some risk-level variation stays inside each bin. A synthetic check (test only) where the probe
  knew only risk levels kept about half its correlation gain after the control (no longer significant). So the
  size of the drop from `type` to `type_risk` is reported alongside the sign test: a large drop points to risk levels,
  a small drop to position-specific information.
- Run on TRAIN, then TEST, with no change in between.

## Code

`pilots/results_page_v2/position_risk_control.py`, which is self-contained and reuses `mife.k10paper.ev` unchanged.
