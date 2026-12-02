# Cross-fitted TRAIN splits for "where do probes win" (exploratory, written 2026-12-02 before it is run)

Fixes review issues C3, D3 and W3 (`results/k10_paper/STATISTICAL_REVIEW_2026-12-01.md`). On the page, the TRAIN
column for the companion strong / weak pairs and the task high / low sensitivity types is circular: the subsets were
chosen on all 50 TRAIN pools and then scored on the same pools. TEST is unchanged (it already uses the TRAIN-chosen
subsets, which never saw TEST).

## Folds
`kdata.fold_of_group()` (`results/cv_s3/folds.json`, 5 folds x 10 TRAIN pools), the same folds that produced the
out-of-fold predictions.

## Selection (same rules as the original specs, applied to the 40 pools outside each fold)
- **Companion** (`PRESPEC_companion_decomposition.md`): per model, target-type x companion-type pair effects from the
  companion contexts; exact pool sign-flip p (100,000 draws, seed 20261129); pairs with at least 5 pools eligible; BH
  across eligible pairs; strong = q < 0.05. A swap is "strong" if either swapped companion forms a strong pair with
  the target's type.
- **Task** (`PRESPEC_task_decomposition.md`): per model, per-type response-level permutation excess (1,000
  permutations, seed 20261129) on full 3-task contexts; high = excess above that fold's median across types.

For fold f, the subsets chosen on the other 4 folds label the swaps whose pool is in fold f. Labelled swaps from all 5
folds are then pooled.

## Scoring (unchanged)
Strict companion swaps and task swaps, raw shifts. Percent error reduction and Delta-MSE for #2 B2->H2, #3 B2->A2,
#4 H2->A2, per subset (all / strong / weak; all / high / low). Same hierarchical weights as the originals; paired
pool bootstrap over the 50 TRAIN pools, 10,000 draws, seed 20261203; out-of-fold predictions.

**Added:** the paired difference strong - weak (companion) and high - low (task) of the percent error reduction for
each comparison (same bootstrap draws for both subsets).

**Stability:** per model, the Jaccard overlap between each fold's selection and the full-TRAIN selection, and the
share of swaps labelled strong / high.

## Reading rule (fixed now)
The TRAIN replication of "the probe's gain is concentrated in strong pairs" (companion) or "in task-sensitive types"
(task) is kept for a model if the cross-fitted difference for #2 (strong - weak, or high - low) has its interval above
0. Otherwise the page says that the TRAIN column does not hold out of fold for that model, and the claim rests on TEST
alone. The circular TRAIN numbers are replaced on the page by the cross-fitted ones.
