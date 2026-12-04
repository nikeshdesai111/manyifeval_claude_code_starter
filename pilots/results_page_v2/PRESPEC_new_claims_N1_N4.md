# New claims N1–N4 from existing data (exploratory, written 2026-12-02 before any of it is run)

From `results/k10_paper/STATISTICAL_REVIEW_2026-12-01.md`, Part 3. Observed outcomes and frozen predictions only;
nothing frozen changes. TRAIN (out-of-fold predictions) first, then TEST (frozen refits). Pool bootstrap: 22 test / 50
train pools, 10,000 draws, seed 20261203, percentile 95% intervals.

## N1. Choosing the rule order with the probe (off-policy, exact)
Unit: an order set = (pool, task, exact rule set S, |S| = k ≥ 2) with at least 2 observed orderings. Per ordering
(prompt) o: observed mean violation rate over its k rules ȳ_o, and the share of its 5 responses that follow every rule
a_o. For each predictor P (B1, B2, H1, H2, A2): π_o = mean of P's predicted per-rule risks; the chosen ordering is the
argmin of π (ties averaged).
- Gain_P = mean over orderings of ȳ − ȳ at the chosen ordering (pts; > 0 = fewer violations than a random ordering).
  The same for the all-followed share (gain = chosen − mean).
- Oracle: leave-one-response-out (choose the ordering with the lowest rate on 4 responses, evaluate on the 5th,
  average over the 5 folds), so the oracle is not inflated by sampling noise.
- Reported: gains for each predictor, H2 − B2 and A2 − B2 (paired), oracle gain, and the share of the oracle gain
  captured (ratio of means), overall (k = 2..10, equal weight per k, then pool, task, set) and per k.
- Reading rule: "choosing the order with the probe reduces violations" is claimed if Gain_H2 has its TEST interval
  above 0 and is positive on TRAIN; "better than the baseline's choice" if H2 − B2 does.

## N2. Do failures cluster within responses?
Per prompt with k ≥ 2: s²_X = sample variance over the 5 responses of the number of rules violated, and
Σ_r s²_r = the sum of each rule's sample variance (unbiased for Σ p(1 − p)). Under independence of rules within a
response (given the prompt), E[s²_X] = E[Σ s²_r].
- Variance ratio VR = Σ w s²_X / Σ w Σ s²_r (1 = independent, > 1 = failures cluster in some responses).
- All-followed share: observed 1[X_j = 0] vs the independence prediction Π_r (1 − p̂_r^(−j)) from the other 4
  responses (unbiased under independence); difference observed − predicted (pts).
- Overall and per k; weights equal per k, then pool, task, prompt.
- Reading rule: "failures cluster within responses" if VR's TEST interval is above 1 and TRAIN VR > 1.

## N3. Arrangement of the other rules
Pairs: two prompts in the same position context (pool, task, rule set, target rule; `position_cells`), with the
target in the same slot but the other rules ordered differently, k ≥ 3. Shift y = rate(b) − rate(a), noise V.
- Size: noise-corrected RMS √(mean(y² − V)) (pts), with weights equal per k, then pool, task, context, pair.
- Adjacency: the same for pairs whose target keeps both neighbours (slot − 1 and slot + 1 rules) vs pairs where at
  least one neighbour changes, and the paired difference of the mean squared sizes.
- Probe: the encompassing regression of `PRESPEC_encompassing.md` (same code, controls `type` = (type, k, slot) and
  `type_risk`), β H2 over B2 and R²_true.
- Reading rule: "arrangement is a factor" if the RMS TEST interval is above 0 and TRAIN agrees; "the probe predicts
  it beyond the baseline" by the encompassing reading rule (β TEST interval above 0 under `type_risk`, TRAIN > 0).

## N4. Noise-free variance explained
A summary table of R²_true (raw, no controls) per factor and predictor from the step-1 encompassing tables
(`encompassing_{train,test}.csv`, control `type`, quantity `r2true_raw_*`). No new computation.
