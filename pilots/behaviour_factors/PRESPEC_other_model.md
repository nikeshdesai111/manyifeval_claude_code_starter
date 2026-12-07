# Pre-specification: another model's hidden state against the generating model's own state (held-out validation)

Written 2026-12-06 on the 50 training pools only (`pilots/behaviour_factors/`). Approved by the owner on 2026-12-06. No
held-out outcome was read to write it. The K10 held-out pools were opened on 2026-11-27 for other work, so this is an
exploratory analysis under a frozen specification (evidence level B). No predictor, feature or frozen result is changed.

## 1. Question

Is the probe's advantage over the text baseline specific to the generating model, or does another language model's
hidden state for the same prompt predict the generating model's violations as well? Two directional questions per cell:
(A) does the other model's state beat the text baseline; (B) does the generating model's own state beat the other
model's state. Together with the share of the own-state advantage that the other state recovers.

## 2. Predictors (all fitted on the 50 training pools only, before this file was hashed)

- **Registered trio (primary).** Text B2 and own state H2: the frozen all-training fits and their saved held-out
  predictions. Other state XH2_<src>: structure + the hidden state of model <src> at the final prompt token, at <src>'s
  selected layer, + instruction embedding; one logistic head per instruction type fitted to the TARGET model's
  violations with the recorded K10 recipe and the target's selected H2 penalties (no tuning, no layer search); heads in
  `refits/models/<target>/XH2_<src>.npz` (hashed below). No structure table in any of the three.
- **Other model (fixed).** Primary pairing: Gemma-9B's state for Llama and for Gemma-2B; Llama's state for Gemma-9B (the
  larger alternative). The second pairing (the remaining model) is fitted and reported as secondary.
- **Table trio (secondary, registered).** B2+T, H2+T (frozen all-training fits of 2026-12-04) and XH2T_<src> = XH2_<src>
  plus the existing structure table, primary pairing only. It has no training-pool out-of-fold counterpart, so it is run
  on the held-out pools without a training-pool preview; nothing about it can be adjusted.
- Held-out prompts are identical in text and order for the three models; the other model's held-out hidden states are
  the saved ones (`data/k10_paper/<src>/test/`).

## 3. Data, units, weights

22 held-out pools; the pool is the independent unit. Evaluation 1: every held-out prompt and instruction (as in the
registered Evaluation 1). Contrasts: the registered position, matched-position, append, companion and task contrasts
(`encompassing.build`) with the registered hierarchical weights; primary support = original chain lists (weights
recomputed on the retained contrasts with the registered function), secondary = full held-out design. Triplets = the
same contrast under the pool's three tasks.

## 4. Estimands

For a trio (text T, own O, other X) and an error functional E (smaller is better):
advantage of own over text = E(T) - E(O); of other over text = E(T) - E(X); own over other = E(X) - E(O);
share recovered = [E(T) - E(X)] / [E(T) - E(O)].

| Cell | E |
|---|---|
| 1. Evaluation 1 | pooled negative log-likelihood per response |
| 2-5. Position, appending, companions, task: overall shift | weighted squared error of the predicted shift (sampling noise is common and cancels) |
| 6-8. Position, appending, companions: task-general | E_avg - 0.5 E_dep over triplets (corrected three-task split, METHODOLOGY 0.10) |
| 9-11. Position, appending, companions: task-specific | 1.5 E_dep |
| 12. Task-instruction effect, context-averaged | the context-averaged ("persistent") component of `explain_b2.py` (METHODOLOGY 3.2), with the per-type slopes fitted on all training pools for each pairing (`tables/coefs/b2_slopes_<model>_<pairing>.json`) and applied unchanged; registered trio only |

## 5. Tests and decision rules

- **Family A (12 tests per model):** other-minus-text advantage > 0 in each cell. **Family B (12 tests per model):**
  own-minus-other advantage > 0 in each cell. One-sided; Holm within family and model.
- **Uncertainty.** Pool bootstrap, 10,000 resamples of the 22 pools (seed 20261206), every statistic recomputed from
  pool-level sums; cell 12 uses the 2,000 resamples of `explain_b2.py` (seed 20261203). Intervals: 2.5 and 97.5
  percentiles. p = share of resamples <= 0, floored at 1/10,000 (cell 12: 1/2,000).
- **Per model.** A cell "holds" if its estimate is positive and its Holm-adjusted p < 0.05.
- **Share recovered** is reported with its interval for every cell and is not tested. It is not interpreted where the
  interval of the own-minus-text advantage includes zero.
- **Across models.** Counted, never pooled: three, two (naming the third), one, none. "The own state adds predictive
  value for <cell>" is stated generally only for three of three in Family B. "The advantage is recovered by another
  model's state" is stated for a cell where Family A holds and Family B does not, with the share and its interval.
- **Table trio:** the same two families over cells 1-11 (11 tests each), Holm within family and model; reported as
  secondary. It answers whether the own-versus-other distinction persists once all three predictors have the same
  structural facts.

## 6. Secondary and descriptive

Second pairing; full design; type-macro NLL; pooled and within-type AUROC (300 pool resamples); the other components of
the task-instruction split (count, slot, companions, arrangement, total) for both pairings; captured shares.

## 7. Non-converged heads and other limits fixed in advance

- A per-type head that reached the solver's iteration cap is kept as fitted and listed in
  `refits/models/<target>/<name>.json`. The training-pool diagnosis of 2026-12-06 showed such heads to miss a very
  strict tolerance without any change in predictions beyond the sixth decimal; no exclusion is applied.
- State at the freeze (all nine all-training fits finished 2026-12-06): the six XH2 fits converged in every head. Each
  XH2T fit has one head at the iteration cap: Gemma-2B from Gemma-9B `startend:quotation`; Gemma-9B from Llama and Llama
  from Gemma-9B `detectable_content:number_placeholders`. These three heads were not diagnosed individually; they are
  kept as fitted, affect the secondary table trio only, and are named beside its results.
- The other state's penalties are the own state's and are not re-tuned; this can only understate the other state.
- "Other" is confounded with model size and family (Gemma-2B's primary other model is its larger sibling). Equal
  predictive value does not show that two states hold the same information. Predictive comparison only.

## 8. Procedure

1. Freeze: this file saved as `PRESPEC_other_model.md`; `PRESPEC_other_model.sha256` records its sha256 and those of
   `bf_guard2.py`, `bf_xfit_test.py`, `bf_other.py`, `bf_other_b2.py`, `bf_other_summary.py`, `bf_lib.py`, `../results_page_v2/explain_b2.py`, the XH2 /
   XH2T heads and the slope files. Logged in `results/k10_paper/prespec/CHANGES.md`. `bf_guard2.py` refuses any held-out
   read before.
2. `bf_xfit_test.py apply` (six XH2, three XH2T); `MIFE_K10_SPLIT=test bf_other.py` (original lists), then with
   `MIFE_EXPLAIN_LISTS=all`; `MIFE_K10_SPLIT=test bf_other_b2.py text_vs_other` and `other_vs_own`;
   `bf_other_summary.py test`.
3. If the first held-out execution of a script errors, it is fixed without looking at any result and the fix is logged.
4. Every row is reported, including cells that do not hold.

## 9. Training-pool reference (out of fold, registered trio, primary pairing; Llama / Gemma-2B / Gemma-9B)

Share recovered, pooled NLL: 0.84 / 1.00 / 0.84. Own minus other (x1e3): position overall 0.78 / 0.74 / 0.78; position
task-general 0.23 / 0.89 / 0.33; appending overall 0.93 / 0.05 / -0.07; companions overall 0.98 / 0.25 / 0.64; task
overall -1.78 / -1.19 / 6.53; context-averaged task-instruction -0.10 / -1.26 / 0.63. Full table:
`tables/other_model_train.csv`, summary `tables/other_model_summary_train.csv`.
