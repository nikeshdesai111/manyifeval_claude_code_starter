# One frozen shape test for the append (increasing-k) curve (exploratory, written 2026-12-02 before it is run)

Fixes review issues B1 and B2 (`results/k10_paper/STATISTICAL_REVIEW_2026-12-01.md`). The current shape claims on
card B use early / late / overall slopes on the strict prefix curve: the windows were chosen after looking, 36 slope
tests are uncorrected, TRAIN lacks two strict steps, and the strict curve still mixes in position-from-end (the former
second-to-last rule rises less).

## Primary measure
The subset-append, middle-slot curve (`PRESPEC_subset_append.md`, `middle_slots` version): for each pool, task and
rule set S, a rule's risk averaged over the orders that put it in slots 2..k−1; shift = risk in S ∪ {a} − risk in S
for every rule in S. It is position-balanced and exists at every step 3 → 4 … 9 → 10 in both splits. Per-step means
use the same weights (equal per step, then pool, task, set pair).

## One shape test per model and split
Over the 7 steps x = 3..9 (k before), with equal weight per step, the per-step mean cost m_x is decomposed with
orthogonal polynomials:
m_x = a + b·(x − 6) + c·((x − 6)² − 4).
- a = mean cost per added rule over the 7 steps (pts);
- b = linear trend (pts per step; > 0 the cost grows with k, < 0 it shrinks);
- c = curvature (pts per step²; < 0 levelling off / decelerating, > 0 accelerating).
Paired pool bootstrap (22 test / 50 train pools, 10,000 draws, seed 20261203), the same replicates for a, b and c.
Percentile 95% intervals; two-sided bootstrap p. Holm across the 6 tests (b and c x 3 models) within each split.

## Reading rule (fixed now)
- "Every added rule raises the others' risk" stays if every step's interval is above 0 (both splits).
- Trend words: "grows" if b's Holm-adjusted p < 0.05 with b > 0; "shrinks" if b < 0 likewise; otherwise "no clear
  trend". Curvature words ("levels off", "accelerates", "rises faster early") are used only if c's Holm-adjusted
  p < 0.05; otherwise the page says no curvature was detected. The early / late window slopes are removed.
- A shape statement is labelled train-confirmed only if TRAIN meets the same condition with the same sign; otherwise it
  is labelled test-only.
- The strict prefix curve stays on the page as the per-step description of appending at the end (including the rule
  that was last), without shape tests.
