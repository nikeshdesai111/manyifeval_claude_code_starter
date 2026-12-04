# Pre-specification: subset append, a position-balanced load curve (exploratory robustness check)

Written 2026-11-29 (ET), before it was run on TRAIN or TEST. Nicky left the choice to me (20:50 ET) after asking why
TRAIN has no strict 5 → 6 and 6 → 7 append pairs: the k = 6 Williams-square orders never extend k = 5 COA orders, and
no k = 7 order extends them. It was written after the strict append decomposition results
(`PRESPEC_append_decomposition.md`) were seen, and it is logged in `results/k10_paper/prespec/CHANGES.md`. The sha256
of this file is recorded in `PRESPEC_subset_append.sha256` before any run.

## Question

Is the load effect (adding one rule raises the violation risk of the rules already present) significant at every
step, and what is its shape over k, when measured without the strict-prefix requirement and without any position
confound? This is a robustness check on card B's clean load curve.

## Definition

- **Rule set:** for each (pool, task, rule set S), a rule's set-level risk is its observed violation rate averaged
  over every prompt whose rules are exactly S, in any order. The orders are balanced (COA or Williams), so every rule
  sits in every position equally and position averages out.
- **Subset append:** every pair (S, S ∪ {a}) where both sets exist in the split.
  - Shift = set-level risk in S ∪ {a} − set-level risk in S, for every rule in S.
  - Transition = |S| → |S| + 1, covering 1 → 2 … 9 → 10.
  - TRAIN pairs come from the nested chain prefixes plus the full pool; TEST also includes the expansion subsets.
- No predictions are used; this is observed data only.
- **Two versions:**
  - `all_slots`: set-level risk over every order. Caveat: a rule sits last (or first) in 1/k of the orders, so the end
    effects enter its set-level risk with weight about 1/k. That share shrinks with k, so a riskier last (or
    first) slot makes early steps look smaller: the shift is lowered by about (last + first effect)/(k(k+1)), roughly
    0.4 pts at 2 → 3. That creates an artificial early rise.
  - `middle_slots`: set-level risk only over the orders that put the rule in slots 2..k−1, in both S and S ∪ {a}. This
    removes the end effects and starts at 3 → 4 (|S| ≥ 3). It is the primary version for shape.

## Estimates

- Per transition, the mean shift (pts), with equal weight per pool, task and set pair (rules within a pair equal).
- 95% intervals from the pool bootstrap (TEST 22, TRAIN 50 pools), B = 10,000, seed 20261203.
- Slopes over the same replicates (x = k before), with two-sided bootstrap p-values:
  - overall 2 → 3 … 8 → 9 (x = 2..8), early x = 2..5, late x = 5..8, and early − late (the same windows as the strict
    analysis);
  - also overall over all available steps (x = 1..9 for `all_slots`; x = 3..9 for `middle_slots`, where the early
    window then covers x = 3..5).

## Interpretation (fixed in advance)

- A step is significant if its interval excludes 0.
- **Overall slope:** > 0 means the cost per added rule grows with k; ≈ 0 means a constant cost; < 0 means it shrinks.
- "Rise then plateau" requires early > 0, late ≈ 0 and early − late > 0.
- The check confirms card B's clean curve if each model's shape conclusion in `middle_slots` (overall slope over the
  steps available, 3 → 4 … 9 → 10) matches the strict TEST rest curve. `all_slots` is reported with the caveat above.

## Synthetic check (test only, before any real run)

With a constant +2.5-pt load per added rule and a +3-pt last-slot penalty, `middle_slots` returns 2.5 at every step
with all slopes 0, while `all_slots` shows the predicted artificial early rise (2.0, 2.25, 2.35, 2.4 … from 2 → 3).

## Code

`pilots/results_page_v2/subset_append.py`. It reads the manifest and labels via `mife.k10paper` and changes nothing
there.
