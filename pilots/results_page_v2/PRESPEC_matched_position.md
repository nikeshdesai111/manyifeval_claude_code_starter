# Matched-pair position test (exploratory, written 2026-12-01 before it is run on TRAIN or TEST)

Question: do the probes predict how a rule's risk changes when only that rule moves (the other rules keep their
order)? This separates the target's own slot from the arrangement of the other rules, which the ordering-averaged
Evaluation 2 position pairs mix together (audit item A2, `results/k10_paper/ROBUSTNESS_AUDIT_2026-12-01.md`).

Pairs: within a position context (pool, task, rule subset, target), two prompts a, b with target slots i < j whose
sequences are identical once the target is removed. Built from manifest metadata only (`position_cells` + prompt rule
orders), before any outcome is read. Expected coverage: k = 2–4 all contexts; k = 5–7 COA chain contexts, first ↔ last
only; none at k = 8–10. k = 2 is reported separately: there the pair is the ordinary position pair.

Observed shift d = rate(b) − rate(a) for the target (5 responses each). Predicted shift = prediction(b) − prediction(a).

Reported, per generator, for TEST (frozen refits) and TRAIN (out-of-fold), k = 3–7 primary:
1. Observed: mean signed shift by (k, i, j); first ↔ last pooled over k = 3–7; noise-adjusted RMS (binomial).
   Comparison with the ordering-averaged estimate of the same (context, i, j): paired difference matched − averaged.
2. Probe skill: Δ-MSE for comparisons #1–#8 (positive = candidate better), and H2 vs B2 error cut (%) and correlation
   gain after removing the mean shift within (rule type, k, i, j).
3. The same H2 vs B2 skill on the ordering-averaged pairs of the same contexts and slot pairs, so the two designs are
   compared on identical contexts.

Weights: equal per k, then pool, task, context, pair. Uncertainty: paired pool bootstrap, 10,000 draws, seed 20261203,
percentile 95% intervals, pointwise. Interpretation rule, fixed now: if H2 beats B2 on matched pairs (interval above 0)
in a model, the page may say the probe tracks the rule's own slot for k = 3–7 in that model; otherwise the
"changes between orderings" wording stays.
