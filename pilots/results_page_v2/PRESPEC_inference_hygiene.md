# Inference hygiene for per-type, between-model and "no effect" claims (exploratory, written 2026-12-02 before it is run)

Fixes review issues X1, X2, X4 and X6, and A2 / E3 (`results/k10_paper/STATISTICAL_REVIEW_2026-12-01.md`).
Scope: the claims on the page that name individual rule types, compare models, or say "no effect / flat / same".
Pooled headline estimates already passed the jackknife-t check (audit, 2026-12-01) and are unchanged.

## 1. Per-type tables (X1, X2, A2, E3)
Per model and rule type, TEST and TRAIN:
- **H1a last − middle** and **H1b last − first** (position), pooled over k = 3..10 with equal weight per k, then pool,
  task, context (`position2.contrasts`; last − first = last_mid − first_mid per context);
- **H2 k10 − k1** (paired change from alone to among 10 rules; the `robustness_extra.k1_k10` unit: exact rule within
  pool, rules equal within pool, then pools).
For each estimate: the delete-one-pool jackknife SE and a **jackknife-t interval** with (pools present − 1) degrees of
freedom, and a two-sided t p-value. **BH within each table** (15 types x 3 models = 45 tests per table per split).
**Partial pooling:** per model and table, a random-effects (DerSimonian–Laird) model across the 15 types gives
shrunken estimates μ + B_t(θ_t − μ), B_t = τ²/(τ² + SE_t²), with posterior SD √B_t · SE_t; shown next to the raw ones.
A type is called "riskier last" (or "higher among 10") in a model if its BH q < 0.05; counts of types use this rule.
The "significant at ≥ 5 of 8 k" classification is dropped.

## 2. Between-model differences (X6)
For H1b and H2, per type and model pair (Llama − Gemma-2B, Llama − Gemma-9B, Gemma-2B − Gemma-9B): the paired
difference on the same pools, jackknife-t interval, BH across the 45 differences per table. A claim that a type behaves
differently in two models is kept only if that difference has q < 0.05.

## 3. "No effect" claims (X4): two one-sided tests
Margins fixed now: ±1 pt for signed risk effects, ±0.1 pts per step for append trends, ±2 percentage points of error
cut for probe skill. A claim of "no effect / flat / equal" is kept only if the 90% interval lies inside the margin;
otherwise it becomes "not detected; at most X" with X the larger absolute end of the interval. Where only a saved 95%
interval exists, it is used (conservative: a pass at 95% implies a pass at 90%). Claims tested:
- Gemma-2B first − middle (pooled position, k = 3..10), test and train;
- per-type last − first for the types the page calls "no consistent" or "flat" (from table H1b);
- Llama companion later − earlier, and Llama companion k = 8 − k = 2 (`companion_side.csv`);
- Llama, the rule that was last, every step (`append_decomposition_curve_test.csv`, former_last);
- probe error cut on weak companion pairs, #2 (`companion_probe_test.csv`);
- task family averages (`eval2_task_family.csv`);
- Gemma-9B append linear trend on test (`append_trend_shape_test.csv`).

## 4. Pointwise tables
Descriptive per-k and per-cell tables stay pointwise; their captions say so (already stated in the robustness table).

## Reading rule
The page's per-type, between-model and "no effect" sentences are rewritten to follow sections 1–3 exactly. TRAIN is
reported next to TEST; a per-type claim is train-confirmed if TRAIN has q < 0.05 with the same sign.
