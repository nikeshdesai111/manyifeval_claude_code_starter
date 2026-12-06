# Pre-specification: ordered instruction-type relationships (held-out validation)

Written 2026-12-05 on the 50 training pools only (`pilots/behaviour_factors/`). Approved by the owner on 2026-12-05
(augmentation primary, full refits secondary; original chain lists primary, full held-out design secondary; eight-test
Holm family per model). No held-out outcome was read to write it. The K10 held-out pools were opened on 2026-11-27 for
other work, so this is an exploratory analysis under a frozen specification (evidence level B), not a registered one.
The existing structure table, the registered predictors and every frozen result are unchanged; no feature is added.

## 1. Data, units and weights

- **Pools.** The 22 held-out K10 pools; three models (Llama-3.1-8B, Gemma-2-2B, Gemma-2-9B); 5 responses per prompt.
- **Lists.** Primary: the original chain lists (`is_original`). Secondary: the full held-out design
  (`MIFE_EXPLAIN_LISTS=all`).
- **Contrasts.** The registered matched contrasts built by `pilots/results_page_v2/encompassing.build`: position
  (target in slot i vs j, each slot averaged over the orderings of the set), append (list of k vs the same list plus one
  instruction at the end; targets other than the former-last one), companion (one companion replaced in the same slot).
- **Unit of analysis.** A triplet: the same contrast under the pool's three tasks. Triplets with fewer than three tasks
  are dropped. Observed shift y = difference of observed violation rates; predicted shift x_P = the same difference of
  predictor P's probabilities.
- **Weights.** The registered hierarchical weights (`encompassing.hier_weights`): position (stratum k; task, context,
  pair), append (stratum transition; task, pair), companion (stratum k; task, context, swap). On the original-list
  support they are recomputed on the retained contrasts with the same function. W_t = sum of the weights of a triplet;
  every quantity below is a sum over triplets divided by the sum of all weights.
- **Independent unit.** The pool. Nothing is shared between pools.

## 2. Predictors and blocks

- Registered pair: text B2, probe H2 (saved held-out predictions of the frozen all-training fits). Reported beside
  it, not tested: the table pair B2+T, H2+T.
- Blocks of the existing structure table (`explain_fit.t_columns`): **O** ordered companions = the 30 columns
  `before:<type>`, `after:<type>`; **Bd** boundary = `is_first`, `is_last`; **N** neighbours = `prev_type:*`,
  `next_type:*`; **C** controls = slot-by-count indicators and `last_type:*`. dF = change of the target's table columns
  across a contrast (for position, the cell mean over orderings); identical for the three tasks of a triplet.

## 3. Estimands

For predictor P let ybar, xbar_P be the weighted triplet means and
E_avg(P) = sum_t W_t (ybar_t - xbar_P,t)^2 / sum W,  E_dep(P) = sum w ((y - ybar) - (x_P - xbar_P))^2 / sum W.
Sampling noise is identical for every predictor and cancels in every difference used below.

- **Task-general error** (three-task correction, METHODOLOGY 2.9): E_gen(P) = E_avg(P) - 0.5 E_dep(P).
- **Task-general advantage** A = E_gen(B2) - E_gen(H2).
- **Augmentation (primary).** For block set S and predictor P, c_P,t = dF_t[S] . beta_P,type(t), with beta fitted on the
  training pools only (per target instruction type, all 50 pools, ridge strength recorded in
  `tables/closure_ridge_train.csv`; files `tables/coefs/aug_<model>_<factor>_<S>.npz`). With r_P = ybar - xbar_P,
  gain_P(S) = sum_t W_t [r_P,t^2 - (r_P,t - c_P,t)^2] / sum W. Table columns do not vary across the tasks of a triplet,
  so E_dep is unchanged and gain_P(S) is the reduction of E_gen(P).
- **Closure** of S: K(S) = gain_B2(S) - gain_H2(S) = A - [E_gen(B2 + S) - E_gen(H2 + S)]. Share = K(S) / A.
- **Behaviour component of O.** b_t = dF_t[O] . beta_beh,type(t), beta_beh = the training-pool fit of ybar on dF[O]
  (first column of the O coefficient files). High / low half: b_t^2 above / not above its weighted median over the
  scored triplets (a function of the prompts and training coefficients only).
- **Transfer gains (companion contrasts).** dd = indicator of companion b's type minus indicator of companion a's type.
  (i) a = appended-after table from the training pools' append contrasts (`cross_<model>.npz`,
  `append_mean_and_after`, last 15 columns); c = 2 dd . a; G_side = sum W [y^2 - (y - c)^2] / sum W over the swaps whose
  replaced companion sits after (before) the target. (ii) r = ybar minus the training-pool presence fit
  (`swap_presence_only`) applied to P = before + after; c = D . d with D = before - after and d = the order table fitted
  on the training pools' position contrasts (`order_from_position`); G_order = sum W [r^2 - (r - c)^2] / sum W.

## 4. Primary statements and tests

Per model, eight one-sided tests; the alternative is always "> 0":

| Id | Statistic | Factor |
|---|---|---|
| S1a, S1b, S1c | K(O) | position, appending, companions |
| S3 | G_after - G_before | companions |
| S4 | G_order | companions |
| S5a, S5b, S5c | K(O) in the high half minus K(O) in the low half (each as its contribution to the total) | position, appending, companions |

- **S2 (reported with S1, not a separate test).** gain_B2(O) and gain_H2(O) with intervals. A closure with
  gain_B2(O) <= 0 is labelled "closure through the probe's loss" and does not count as support.
- **Uncertainty.** Pool bootstrap: 10,000 resamples of the 22 pools with replacement (seed 20261205), every statistic,
  including ratios, recomputed from pool-level sums in each resample; training-pool coefficients are fixed. Intervals:
  2.5 and 97.5 percentiles. One-sided p = share of resamples with statistic <= 0, floored at 1/10,000.
- **Multiplicity.** Holm over the eight tests within each model.
- **Decision per model.** A statement replicates in a model if its estimate is positive and its Holm-adjusted p < 0.05
  (for S1 also gain_B2(O) > 0).

## 5. Conclusions across models

- No pooled test. The paper states, for each statement, the number of models in which it replicates: "all three
  models", "two of three (naming the third)", "one", or "does not replicate". "Holds generally" is used only for three
  of three.
- The shared-property claim (ordered type relationships as one property across the three experiments) requires, in the
  same model, S1a-S1c, S3 and S4; it is reported per model and counted the same way.
- Descriptive only: the equal-weight mean of each statistic over the three models with an interval from resampling
  pools jointly (the same resampled pools for every model). It supports no claim on its own.
- Every statement is reported for every model, including failures and intervals that include zero.

## 6. Secondary analyses (reported with intervals; no claims rest on them)

1. Bd, N, O+Bd+N and the whole table: gains of both predictors, closure, share.
2. Full design (`MIFE_EXPLAIN_LISTS=all`).
3. **Full refits.** B2+O and H2+O fitted once on all 50 training pools with the recorded K10 recipe and the selected
   penalties and layer of B2 / H2 (`bf_refit_test.py fit`, heads hashed below), applied to the held-out pools
   (`bf_refit_test.py apply`; the structure-only path check must reproduce the saved held-out structure-only predictions
   to below 1e-6). Reported: each predictor's refit gain E_gen(P) - E_gen(P+O) and the refit closure
   A - [E_gen(B2+O) - E_gen(H2+O)]. The primary conclusion does not change with the outcome of this check; if
   augmentation and refit closures disagree in sign or their intervals do not overlap, that is stated.
4. Table pair: A for B2+T, H2+T on the same triplets.

## 7. Non-converged heads

- The primary analysis uses only the frozen registered predictions of B2 and H2 and training-pool least-squares
  coefficients; no head is fitted for it, so head convergence cannot affect S1-S5.
- Secondary refits: a per-type head that reaches the solver's iteration cap is kept as fitted and listed
  (`refits/models/<model>/<spec>.json`, `not_converged`). The refit closure is reported twice: all target types, and with
  every triplet whose target type had a non-converged head in B2+O or H2+O of that model removed (both predictors'
  errors recomputed on the reduced set).
- Training-pool diagnosis (2026-12-05, Gemma-2B out-of-fold refits: four of 75 fold-by-type heads of H2+O and one of
  B2+O+Bd+N): each stopped at the iteration cap; their held-out-fold likelihood improved over the base predictor by as
  much as the converged folds of the same type and no prediction was extreme. Treated as slow convergence of weakly
  penalised indicator columns.
- The out-of-fold H2+O refits of Llama and Gemma-9B each had one such head of 75. The all-training fits used for the
  secondary check are listed with their convergence in `refits/models/<model>/<spec>.json`.

## 8. Known limits fixed in advance

- On position contrasts O, N and C change together with a move; "O alone" is the tested quantity and no claim is made
  that O is the unique carrier there. In appending the appended instruction is also the last-slot type.
- Augmentation understates each predictor's own gain by a similar amount for both (training pools, against refits);
  closure is the validated quantity. For O alone augmentation gave the smaller closure on Gemma-2B.
- Predictive overlap only. Nothing here shows that the hidden state encodes or uses instruction order.

## 9. Procedure

1. Freeze: this file is saved as `PRESPEC_ordered_relationships.md`; `PRESPEC_ordered_relationships.sha256` records its
   sha256 and the sha256 of `bf_lib.py`, `bf_guard.py`, `bf_reg_build.py`, `bf_heldout.py`, `bf_refit.py`,
   `bf_refit_test.py`, every file in `tables/coefs/`, `tables/closure_ridge_train.csv` and every file in
   `refits/models/`. Logged in `results/k10_paper/prespec/CHANGES.md`. `bf_guard.py` refuses any held-out read before.
2. `bf_refit_test.py apply <model>` (three models); `MIFE_K10_SPLIT=test bf_reg_build.py`; `MIFE_K10_SPLIT=test
   bf_heldout.py`; then the same two with `MIFE_EXPLAIN_LISTS=all`.
3. If the first held-out execution of a script errors, it is fixed without looking at any result and the fix is logged.
4. All rows of `tables/heldout_summary_test*.csv` are reported.

## 10. Training-pool reference values (out of fold)

K(O) / A: position 0.48 / 0.57 / 0.64, appending 0.42 / 0.30 / 0.47, companions 0.27 / 0.36 / 0.26
(Llama / Gemma-2B / Gemma-9B). The same with both predictors refitted out of fold: position 0.57 / 0.67 / 0.75,
appending 0.40 / 0.47 / 0.61, companions 0.39 / 0.58 / 0.48. The two methods agree in sign in all nine cells;
augmentation gives the smaller closure in eight of nine. Full table: `tables/closure_verify_train.csv`. Augmentation
remains the primary method irrespective of which gives the larger closure.
