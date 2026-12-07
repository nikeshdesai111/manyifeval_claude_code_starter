# Sensitivity analyses of 2026-12-07 (owner's request; POST HOC; scoring only; no fit, no generation)

Nothing in the manuscript has been changed on the basis of these results yet. Original tables are untouched.
Model order: Llama-3.1-8B / Gemma-2-2B / Gemma-2-9B. Errors and advantages x1e-3; 95% pool-bootstrap intervals (22 held-out pools).

## 1. Second decomposition: null simulation of the within-list centring
Script `paper_acl/tools/sim_task_centering.py` (executes `explain_b2.py` with one line replaced); outputs
`paper_acl/derived/sim_task/{real_ca,iid,sparse}/explain_b2_test_tbl.csv`. Synthetic effects take the same value in every list
(no context dependence), are placed on the real held-out design and pass through the real centring, levels, per-count weighting
and bootstrap. No noise is added.

| Scenario | Behaviour booked as context-averaged | companions | count | slot | arrangement | Advantage booked as context-averaged |
|---|---|---|---|---|---|---|
| real_ca (each cell's observed level-0 effect; each predictor's level-0 forecast) | 0.873 / 0.873 / 0.873 | 0.105 / 0.106 / 0.106 | 0.021 | 0.000 | 0.000 | 0.873 / 0.872 / 0.873 |
| iid (N(0,1) per cell; text 0.3u, probe 0.6u) | 0.873 | 0.106 | 0.021 | 0.000 | 0.000 | 0.873 |
| sparse (probe better on three instruction types only) | 0.873 | 0.106 | 0.021 | 0.000 | 0.000 | 0.875 / 0.872 / 0.874 |

The leak (12.7%: 10.6 points to companions, 2.1 to count) is a constant of the list design; it does not depend on the size or
structure of the effect, and it is the same for the advantage as for the behaviour.

Reading, under the assumption that genuinely context-dependent effects are uncorrelated with the centring-induced term (the
task's mean effect over the instruction set): observed context-averaged share = 0.873 x true share, so
- behaviour: 0.50 / 0.49 / 0.54 observed -> 0.57 / 0.56 / 0.62;
- advantage (+T): 0.60 [0.48, 0.69] / 0.80 [0.69, 0.91] / 0.79 [0.73, 0.85] -> 0.68 [0.55, 0.79] / 0.92 [0.79, 1.04] / 0.91 [0.83, 0.97];
- companion-dependent share after removing the leak (observed - 0.1214 x observed context-averaged share): behaviour
  0.24 / 0.27 / 0.22 -> 0.18 / 0.21 / 0.15 (still the largest context-dependent part); advantage 0.22 / 0.07 / 0.11 ->
  0.14 / -0.03 / 0.01, i.e. on the two Gemma models the companion-dependent advantage is fully accounted for by the leak.
The correction is arithmetic on saved estimates; intervals are the saved intervals divided by 0.873. If genuine companion effects
were correlated with a task's mean effect over the set, the cross term would not vanish and the direction is not guaranteed.

## 2. First decomposition: task-sampling assumptions
With deviations of variance s2 and pairwise correlation rho across a pool's three tasks: E[M] = g2 + (1+2rho)/3 s2,
E[D] = 2(1-rho)/3 s2. For a given rho the unbiased split is general = M - D(1+2rho)/(2(1-rho)), specific = 1.5 D/(1-rho).
rho = 0 is the corrected split; rho = -1/2 is the exact sample split (the three tasks are the population); rho > 0 would move
BEYOND the corrected split (more task-specific, less task-general), so the two estimators do not bracket the truth in general.
Design fact (verified from `configs/task_families_v1.csv`): every pool, training and held-out, has three tasks from three
different families of six. If task-specific deviations = family effect + independent within-family effect and the three families
are a random draw without replacement from six, rho = -(share of s2 between families)/5, so rho lies in [-0.2, 0]. Under that
model the population quantities lie between the corrected split and the rho = -0.2 split (general = M - 0.25 D, specific =
1.25 D), not out to the exact split. Assumptions: the family labels capture the stratification (they are provisional; 68 of 216
flagged ambiguous, which pulls rho toward 0); families are drawn roughly uniformly (they are unequal in size); within-family
deviations are independent.

Source: `paper_acl/derived/sens/tables/explain_l1_test_reweighted_derived.csv` (rerun of the corrected-weight scoring with added
quantities; reproduces `explain_l1_test_reweighted_v2.csv` exactly in all 3,165 shared rows).

| Position | exact (rho=-0.5) | rho=-0.2 | corrected (rho=0) |
|---|---|---|---|
| task-specific share of behaviour | 0.39 / 0.33 / 0.34 | 0.49 / 0.41 / 0.43 | 0.59 / 0.49 / 0.52 |
| task-general advantage, B2 vs H2 | 0.68 [0.19, 1.26] / 3.10 / 0.84 | 0.50 [0.05, 1.05] / 3.00 / 0.77 | 0.32 [-0.10, 0.84] / 2.89 / 0.71 |
| task-general advantage, +T | 0.42 [0.23, 0.63] / 0.60 [0.30, 0.84] / 0.14 [-0.11, 0.41] | 0.24 [0.04, 0.44] / 0.50 [0.18, 0.77] / 0.08 [-0.14, 0.29] | 0.06 [-0.16, 0.28] / 0.41 [0.05, 0.70] / 0.01 [-0.19, 0.20] |

Appending and companions: task-specific share 0.38 / 0.33 / 0.36 and 0.40 / 0.38 / 0.46 (exact), 0.47 / 0.41 / 0.45 and
0.50 / 0.48 / 0.57 (rho=-0.2), 0.57 / 0.49 / 0.54 and 0.60 / 0.57 / 0.68 (corrected). Their task-general advantages are reliably
positive before and after the table under all three estimators in all three models.

Estimator-independent: every statement about the task-specific advantage (constant factor); the task-general advantage for
appending and companions (all models) and for position on the Gemma models before the table; Gemma-9B's positional task-general
advantage not distinguishable from zero after the table; Gemma-2B's remaining after the table.
Estimator-dependent: the size of the task-specific share; Llama's task-general positional advantage, which is reliably positive
before and after the table under the exact split and at rho = -0.2, and not distinguishable from zero under the corrected split.

## 3. Paired change of the advantage when both predictors receive the structure table (Figure 2C)
Advantage(B2 vs H2) minus advantage(B2+T vs H2+T), same resamples.

| Component | Position | Appending | Companions |
|---|---|---|---|
| task-general (corrected) | 0.27 [-0.14, 0.76] / 2.48 [1.82, 3.32] / 0.70 [0.40, 1.02] | 0.56 [0.27, 0.88] / 0.72 [0.32, 1.11] / 1.29 [0.80, 1.80] | 0.30 [0.02, 0.71] / 1.67 [1.25, 2.14] / 1.02 [0.67, 1.41] |
| task-averaged (exact) | 0.26 [-0.14, 0.74] / 2.50 / 0.69 | 0.57 / 0.72 / 1.26 | 0.33 [0.05, 0.73] / 1.68 / 1.00 |
| task-specific (corrected) | -0.02 [-0.13, 0.11] / 0.05 [-0.04, 0.14] / -0.01 [-0.07, 0.05] | 0.02 [-0.06, 0.11] / 0.02 [-0.08, 0.12] / -0.11 [-0.24, 0.02] | 0.08 [-0.04, 0.23] / 0.03 [-0.08, 0.15] / -0.09 [-0.23, 0.06] |

The decrease of the task-general advantage is established in eight of nine cells and is the same under both estimators (the
table does not vary across a triplet's tasks). It is NOT established for position on Llama. No change of the task-specific
advantage is established in any cell.

## 4. The 160 non-reproducing Gemma-2B rows of `explain_l1_test_reweighted.csv`
Root cause not proven. Established:
- The original run's log (`pilots/results_page_v2/logs/reweight_l1.log`) shows the same contrast counts and weight shares as the
  reruns; code and inputs are unchanged (git, file times); the as-run table reproduces exactly; four independent recomputations
  of the corrected-weight values agree (two bootstrap reruns, the sensitivity rerun, a point-estimate diagnostic).
- `explain_p12_test_reweighted.csv` and its by-type table, produced the same evening, reproduce exactly (7,293 rows;
  `paper_acl/tools/repro_p12.py`).
- Locus (`paper_acl/tools/diag_l1_byk.py`): only the hybrid predictor HYA2 ("probe's task-instruction level + text's profile")
  is affected; its sister HYB2, built from the same level estimates, is identical to 1e-9, as are the list-level hybrids and every
  error of B2, H2, B2+T, H2+T. The excess error of HYA2 sits in lists of five to seven instructions (position) and in companion
  swaps (which exist at k = 5, 6, 7 among others); appending (no 5->6 or 6->7 transition) is unaffected, which points to k = 6.
  About two-thirds of the excess is in the task-dependent component, as expected if one task's values were disturbed and not a
  whole triplet's. The saved companion intervals are much wider than the reruns', as expected if one pool carries the disturbance.
- This pattern cannot come from a difference in data, code path, weights, contrasts or the level definition (each would also
  change HYB2 or other counts). It is what a small number of aberrant in-memory values of that one column in that one process
  would produce. The magnitude needed is larger than any valid probability, so it was not a legitimate value.
Affected estimands: quantities built from HYA2 at the task-instruction level for Gemma-2B: level_first, sens_after_level,
level_avgpath, sens_avgpath, level_share (suffix `|ti`), in position subsets all, k 2-9, k 5-7 and in companions (all).
Unaffected: sens_first and level_after_sens (HYB2 only), all `|list` quantities, all signal / captured / advantage rows, other models.
Affected tables: `explain_l1_test_reweighted.csv` (160 rows) and `explain_pos_spec_summary_test_reweighted.csv` (one row: S2,
Gemma-2B). Affected claims: research-master C2.35 / C2.14 values for Gemma-2B's level and sensitivity parts; in the paper only
S2 for Gemma-2B (now cited from the v2 table: 0.34 [0.16, 0.53]; decision unchanged). No figure uses the affected rows.
