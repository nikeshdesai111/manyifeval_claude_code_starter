# Changes after the K10 TEST pre-specification was frozen (2026-11-27, sha256 a42cbbd9...)

- 2026-11-27 22:55 UTC. Scope addition, not a change prompted by any TEST result: Nicky asked to add Gemma-2-9B-it to the
  observed-effect results ("can you add these results to the html now then"). Gemma-2-9B's TEST responses are verified with
  the same official verifiers (`pilots/high_k/code/verify.py --split test`, which cuts each response at the first
  `<end_of_turn>` because that model's stop token did not end sampling; raw shards unchanged) and scored with the same
  observed-effect estimands, weights and bootstrap as the other two generators. Its predictors are not fitted yet.
- 2026-11-29 18:35 UTC. Code fix after TEST predictions were read, not prompted by any TEST result:
  `mife.k10paper.ev.common.oof` always requested a `fold` column, which only the TRAIN out-of-fold files have, so
  TEST Evaluation 1/2 stopped with "No match for FieldRef.Name(fold)" before computing anything. It now requests
  `fold` on TRAIN only. The TEST branch of `data()` already used no folds; no predictor, setting, metric or weighting
  changed. TRAIN results are unaffected (same columns read).

- 2026-11-29 21:55 UTC. Exploratory addition, not a change to the frozen analysis: Nicky asked for a position
  sub-analysis on whether probes predict the last-slot shift (risk at the last slot minus mean risk over slots 2..k-1)
  better than baselines. Spec `pilots/results_page_v2/PRESPEC_last_slot_shift.md` (sha256 e5328b03771c...), written before
  it was run on TRAIN or TEST; code `pilots/results_page_v2/last_slot_shift.py`. The contrast (last - middle) was
  chosen after TEST observed effects were read, and was confirmed on TRAIN observed effects
  (`pilots/results_page_v2/tables/sig_position_last_mid_train.csv`). No frozen predictor, setting, metric or weighting
  changed.

- 2026-11-29 22:50 UTC. Exploratory addition, not a change to the frozen analysis: Nicky asked where and how the
  probes win on position: (a) Evaluation 2 position pairs split into last-slot pairs vs other pairs; (b) the same after
  demeaning shifts within (rule type, k, slot pair), plus the correlation of predicted vs observed shifts. Spec
  `pilots/results_page_v2/PRESPEC_position_decomposition.md` (sha256 35bde2af1664...), written before it was run on TRAIN or
  TEST, after the last-slot shift results were seen; code `pilots/results_page_v2/position_decomposition.py`. No
  frozen predictor, setting, metric or weighting changed.

- 2026-11-29 23:15 UTC. Exploratory addition, not a change to the frozen analysis: Nicky asked to repeat the position
  direction test (b) with a risk-level control (shifts demeaned within rule type × k × slot pair × context risk
  decile). Spec `pilots/results_page_v2/PRESPEC_position_risk_control.md` (sha256 2160da850b17...), written before it was
  run on TRAIN or TEST, after test (b) results were seen; code `pilots/results_page_v2/position_risk_control.py`. No
  frozen predictor, setting, metric or weighting changed.

- 2026-11-30 01:50 UTC. Exploratory addition, not a change to the frozen analysis: Nicky asked to re-examine the
  append effect (card B). In a strict append the retained former-last rule also loses the last slot, and its share
  falls as 1/k, which can make the all-retained curve rise then plateau. This was noticed in the saved TEST per-slot
  table `eval2_append_by_slot.csv`. The new analysis covers the clean load curve (rest rules), its slopes, and probe
  vs baseline by subset and beyond type / risk / appended type. Spec
  `pilots/results_page_v2/PRESPEC_append_decomposition.md` (sha256 fbcbeb90775d...), written before it was run on TRAIN or
  TEST; code `pilots/results_page_v2/append_decomposition.py`. No frozen predictor, setting, metric or weighting
  changed.

- 2026-11-30 02:05 UTC. Exploratory robustness check, not a change to the frozen analysis: TRAIN has no strict
  5 -> 6 or 6 -> 7 append pairs (k = 6 Williams-square orders never extend k = 5 COA orders, and no k = 7 order
  extends them). A subset-append load curve (set-level risk over balanced orders, all slots and middle slots only) is
  added to cover every step in both splits. Spec `pilots/results_page_v2/PRESPEC_subset_append.md` (sha256 b327d0c6e476...),
  written before it was run, after the strict append decomposition results were seen; code
  `pilots/results_page_v2/subset_append.py`. Observed data only; nothing frozen changed.

- 2026-11-30 03:30 UTC. Exploratory addition, not a change to the frozen analysis: Nicky asked to tighten the companion
  effect (card C) and to ask where and why probes win on companion swaps.
  - A1: a strict per-type response-level permutation test.
  - A2: exact pool sign-flip p for every target x companion pair, with cross-model agreement.
  - B: probe gain on swaps involving TRAIN-defined strong vs weak pairs.
  - C: correlation gain beyond swap rule types and risk.
  Spec `pilots/results_page_v2/PRESPEC_companion_decomposition.md` (sha256 ae62a89dd367...), written before it was run,
  after the TEST companion tables were seen; code `pilots/results_page_v2/companion_decomposition.py`. No frozen
  predictor, setting, metric or weighting changed.

- 2026-11-30 04:05 UTC. Exploratory addition, not a change to the frozen analysis: Nicky asked to set up the task
  card for the paper narrative (no difficulty attribution in this dataset).
  - A1: a strict per-type response-level permutation test.
  - A2: a noise-corrected task x rule interaction (difference in differences via double-centred 3 x k tables) on the
    probability scale, the logit scale and away from the floor/ceiling.
  - B / C: probe gain for high vs low task-sensitivity types (TRAIN median split), beyond type / family / risk, and
    on interaction residuals.
  Spec `pilots/results_page_v2/PRESPEC_task_decomposition.md` (sha256 df71663b9710...), written before it was run, after the
  TEST task tables were seen; code `pilots/results_page_v2/task_decomposition.py`. No frozen predictor, setting,
  metric or weighting changed.

- 2026-12-01 UTC. Estimator correction after TEST was read, prompted by an internal inconsistency found in a robustness
  audit (`results/k10_paper/ROBUSTNESS_AUDIT_2026-12-01.md`): some types showed a large position RMS while the
  permutation test gave p near 1. The frozen prespec's position RMS subtracts only the binomial floor. But a slot's
  risk averages a few orderings that also differ in where the other rules sit (2 orderings per slot in the 2k Williams
  expansion contexts, k - 1 in COA contexts), so arrangement variance was counted as position effect. New code
  `src/mife/k10paper/ev/position_rms_ordercorr.py` subtracts the within-slot sample variance across orderings
  (unbiased; validated with shuffled slot labels at k >= 3). It writes the new tables
  `test/tables/position_rms_ordercorr*.csv` and `tables/position_rms_ordercorr*.csv` (train). The frozen
  `eval2_position_rms_by_type.csv` is unchanged and kept as the pre-specified, binomial-only version. Companion and task
  RMS are unaffected (one prompt per side). No predictor, Evaluation 1 or Δ-MSE result changes.

- 2026-12-01 UTC. Results page edits following the robustness audit. Presentation and exploratory additions only; no
  frozen predictor, setting, metric or weighting changed. Each Main-finding box is now labelled pre-specified,
  exploratory (chosen after TEST was opened, with its TRAIN replication) or descriptive. Probe-on-position claims are
  reworded from "position" to "changes between orderings", with the position / noise / arrangement split. Overstated
  claims were softened or removed: the Gemma-2B first slot, Gemma-9B "constant", the companion before/after and the
  task-effect scale. New exploratory tables in `pilots/results_page_v2/tables/` from
  `pilots/results_page_v2/robustness_extra.py`: paired k = 1 vs 10 per type, companion earlier vs later and k = 8 vs 2,
  and within-type AUROC.

- 2026-12-02 04:20 UTC. Exploratory addition: matched-pair position test (only the target moves; the other rules keep
  their order). Spec `pilots/results_page_v2/PRESPEC_matched_position.md` (sha256 33b9b1b5…) was frozen before the
  test was run on TRAIN or TEST. Code `pilots/results_page_v2/matched_position.py`. Nothing frozen changed.

- 2026-12-02 UTC. Exploratory addition: encompassing regression for the four "why do probes win" boxes (y on
  comparator and candidate predicted shifts, with cell fixed effects; risk control from deciles of the B2-predicted
  risk, so it does not use the outcomes). Spec `pilots/results_page_v2/PRESPEC_encompassing.md` (sha256 dead1914…)
  was frozen at 05:09:30Z before the regression was run on TRAIN or TEST. Code `pilots/results_page_v2/encompassing.py`;
  tables `pilots/results_page_v2/tables/encompassing_{train,test}.csv`. Reading rule outcome: beta_H2 (#2, type_risk)
  is above 0 on TEST and positive on TRAIN for all 5 factors x 3 generators. Caveat: under the `strict` control the
  companion intervals are unreliable (the point estimate falls outside its own interval for 11 quantities), so strict
  is shown as supporting only. Nothing frozen changed; the old demean-then-compare tables are kept.

- 2026-12-02 15:30 UTC. Exploratory fix (review C3 / D3 / W3): cross-fitted TRAIN selection of the companion strong /
  weak pairs and the task high / low sensitivity types (chosen on 4 TRAIN folds, scored on the 5th, pooled). Spec
  `pilots/results_page_v2/PRESPEC_crossfit_splits.md` (sha256 33324cb1…) frozen before the run. Code
  `pilots/results_page_v2/crossfit_splits.py`; tables `pilots/results_page_v2/tables/crossfit_*_train.csv`. TRAIN only;
  TEST unchanged. Nothing frozen changed.

- 2026-12-02 UTC. Exploratory fix (review C1 / C2): additive companion model θ_Y − θ_X fitted to the strict swaps per
  model and target type, reported relative to the median companion, BH over cells with at least 6 pools, plus a
  noise-corrected additivity check. Spec `pilots/results_page_v2/PRESPEC_companion_additive.md` (sha256 c56ca1c1…)
  frozen before the run; code `pilots/results_page_v2/companion_additive.py` (with synthetic selftests); tables
  `pilots/results_page_v2/tables/companion_additive_*_{train,test}.csv`. TRAIN first, then TEST. Nothing frozen changed.

- 2026-12-02 UTC. Exploratory fix (review B1 / B2): one frozen shape test for the append curve (mean, linear trend,
  curvature by orthogonal polynomials over steps 3 → 4 … 9 → 10, Holm across the 6 trend / curvature tests per split)
  on the subset-append middle-slot measure, now the primary append measure. Spec
  `pilots/results_page_v2/PRESPEC_append_trend.md` (sha256 b7f89f54…) frozen before the run; code
  `pilots/results_page_v2/append_trend.py`; tables `tables/append_trend_{steps,shape}_{train,test}.csv`. The early /
  late window slopes were removed from the page. Nothing frozen changed.

- 2026-12-02 UTC. Exploratory fix (review X1 / X2 / X4 / X6, A2, E3): inference hygiene. Per-type tables (last − middle,
  last − first, k10 − k1) with delete-one-pool jackknife-t intervals, BH within each table (45 tests) and
  DerSimonian–Laird partial pooling as a check; paired between-model differences with BH; equivalence tests (TOST)
  for every "no effect / equal / flat" claim. Spec `pilots/results_page_v2/PRESPEC_inference_hygiene.md`
  (sha256 005a781a…) frozen before the run; code `pilots/results_page_v2/inference_hygiene.py`; tables
  `tables/hyg_{pertype,between,firstmid}_{train,test}.csv`, `tables/hyg_tost.csv`. Page claims rewritten to match.
  Nothing frozen changed.

- 2026-12-02 UTC. Exploratory additions (review Part 3, N1–N4): N1 choosing the rule order with each predictor
  (exact off-policy over observed orderings, leave-one-response-out oracle); N2 within-response clustering of
  failures (variance ratio, all-followed vs independence); N3 arrangement of the other rules (size, adjacency,
  encompassing probe test); N4 noise-free variance explained summary from the step-1 tables. Spec
  `pilots/results_page_v2/PRESPEC_new_claims_N1_N4.md` (sha256 dae76728…) frozen before any run; code
  `pilots/results_page_v2/new_claims.py` (selftests); tables `tables/n{1,2,3}_*_{train,test}.csv`,
  `tables/n4_r2true_summary.csv`. Per-response outcomes read through the same split guards as `kdata`. Nothing frozen
  changed.

- 2026-12-02 UTC. Confirmation spec for the difficulty step-task dataset (review X3): 12 primary claims with pass
  rules, jackknife-t on 12 TEST pools, Holm across the family, 5 secondary checks. Frozen as
  `results/k10_paper/prespec/CONFIRMATION_difficulty_2026-12-02.md` (+ `.sha256`) before any difficulty data was read
  (generation still running). It does not unlock the difficulty TEST loaders; it is meant to be included unchanged in
  `results/difficulty/prespec/DIFFICULTY_TEST_PRESPEC.md` on the difficulty branch when the owner decides.

- 2026-12-02 UTC. Completion pass (review W4 for the "where" rows, D2, D4, X1, X2, X5, X7, E1, E2, A3, X6 caveat):
  noise-corrected error cuts and TEST subset differences, task x rule interaction with k ≥ 3 and a direct variance
  split with a response-cross-fitted 10–90% subset, per-type sizes with jackknife-t + BH (figures regenerated),
  Holm / BH sensitivity for Evaluation 1 and 2, Evaluation 1 macro NLL and recalibration, leave-type-out intervals,
  truncation sensitivity, decoding caveat; paper-readiness ledger (`results/k10_paper/PAPER_LEDGER.md` and a page
  section). Spec `pilots/results_page_v2/PRESPEC_completion.md` (sha256 058fefef…) frozen before any run; code
  `completion_a.py`, `completion_b.py`, `fig_sizes.py`, `insert_completion_a.py`, `insert_completion_b.py`; tables
  `tables/comp_*`. Changed claims: weak companion pairs (probe slightly worse than the baseline), task high − low
  (concentration holds on test only for Gemma-9B), per-type counts (12/14/14 companion, 12/13/12 task, 11/12/10
  position), leave-two-types-out not detectable on train for Llama and Gemma-9B. Nothing frozen changed.

- 2026-12-02 UTC. Owner decision: all attention analyses removed. Page: comparisons #3 B2 → A2, #4 H2 → A2,
  #7 B2 → B2+A, #8 B2+H → B2+H+A, the A2 / B2+H+A predictor rows, the attention rows of the encompassing, Evaluation 1
  additions, N1 and N4 tables, and every attention sentence removed (38 table rows); no Objective 2 mention existed.
  Script `pilots/results_page_v2/remove_attention.py`. Multiplicity sensitivity recomputed for the narrowed families
  (`tables/comp_multiplicity_noattn.csv`): Evaluation 1 6 of 6 primary survive Holm, 12 of 12 BH; Evaluation 2 23 of 23
  significant primary cells survive Holm across 24, 43 of 43 significant cells survive BH across 48. Difficulty
  confirmation amended (`CONFIRMATION_difficulty_AMENDMENT_2026-12-02.md`, S4 removed). Nothing frozen changed;
  computed attention tables stay on disk but are not shown.

- 2026-12-02 ET. Exploratory addendum to the awkwardness analysis, written after its TRAIN and TEST results were seen
  and before this addendum was run: `pilots/awkwardness/PRESPEC_awkwardness_overlap.md` (sha256 14b5c378…). Adds the
  overlap share (awkwardness added to both B2 and H2), awkwardness's own predictive value beyond each predictor, the
  measurable-type scope (continuous variant), per-type estimates and a capital-word-frequency sign check. Code
  `pilots/awkwardness/code/overlap.py`; tables `pilots/awkwardness/tables/awk_overlap_*`, `awk_capword_check_*`.
  Nothing in PRESPEC_awkwardness.md or any frozen specification changes.

- 2026-12-02 ET. Three K10 task analyses, written before any run: `pilots/k10_task_extras/PRESPEC_task_extras.md`
  (sha256 f29b7e97…). A: can awkwardness be read off the hidden state (test c; exploratory, TRAIN then TEST). B: is the
  probe's task edge in the part shared by all rules or the rule-specific part (exploratory, TRAIN then TEST; the
  rule-specific row must reproduce the task card). C: empirical-difficulty pilot for the draft difficulty
  pre-specification (TRAIN only, no K10 claim). Nothing frozen changes.

- 2026-12-02 ET. Deviation, task extras part A (before its TEST run): the pre-specified ridge grid {1 … 10^5} was
  too narrow (86 of 90 TRAIN fits chose 10^5; text R² negative), so the grid is widened to {1 … 10^9}
  (`pilots/k10_task_extras/DEVIATION_partA_grid_2026-12-02.md`, sha256 3ef549bb…). The first TRAIN attempt is kept in
  `tables/partA_*_attempt1_grid1e5.csv`. Parts B and C unchanged.

- 2026-12-03 (2026-12-04T03:27:24Z). Held-out replication of the task-explanation analyses, frozen before any TEST run:
  `pilots/results_page_v2/PRESPEC_task_explanation.md` (sha256 3df77ad9…). Five-part split of the task effect and of
  the probe's edge, three-part ledger with four explanatory properties, task-by-factor interactions; four primary
  statements per model with Holm; all coefficients from TRAIN (hashes of scripts and coefficient files in the
  `.sha256`). Exploratory (developed on TRAIN after K10 TEST was opened). Nothing previously frozen changes.

- 2026-12-03 (2026-12-04T04:25:54Z). POST-HOC addendum to PRESPEC_task_explanation.md, written after its held-out run and hashed
  before the corrected held-out run: `pilots/results_page_v2/PRESPEC_task_explanation_ADDENDUM_scaling.md`
  (sha256 0f2ce138…). Corrected scaling of explanatory features only (reliability gate for single-instruction
  features; clipping of standardised values to the TRAIN range). The frozen specification, its tables and its
  outcome (P3: two of three) are unchanged; B2 / H2 predictors, the split and the interactions are not rerun.

- 2026-12-04 (2026-12-04T05:29:07Z). POST-HOC addendum: table-augmented baseline on the held-out pools,
  `pilots/results_page_v2/PRESPEC_table_baseline_ADDENDUM.md` (sha256 ab6af027…). B2+T and H2+T fitted on all 50
  TRAIN pools and applied to TEST; reported beside the pre-specified B2 -> H2 comparison, which is unchanged.

- 2026-12-04 (2026-12-04T16:27:56Z). POST-HOC addendum: the table-augmented pair (B2+T against H2+T) becomes the baseline reported
  as primary throughout, at the owner's decision; `pilots/results_page_v2/PRESPEC_table_throughout_ADDENDUM.md`
  (sha256 6c1b0f95…), hashed before any of its analyses was run on TEST. Scoring only, no predictor refitted; outputs
  suffixed `_tbl` or under `results/k10_paper/explain/registered_tbl/`. Every frozen result and the registered
  B2 -> H2 comparison are unchanged and reported beside it. `explain_b2.py`, `explain_g_corrected.py` and
  `explain_b1.py` gained a baseline switch (`explain_base.py`); with the switch unset their TRAIN tables and
  coefficient files were regenerated and are byte-identical to the originals (checked before hashing).

- 2026-12-04 (2026-12-04T17:31:37Z). POST-HOC extension of the table-throughout addendum:
  `pilots/results_page_v2/PRESPEC_table_throughout_EXTENSION.md` (sha256 5e957566…), hashed before its held-out runs.
  Supporting analyses (within-type AUROC, error cuts; ceiling test and reconciliation on TRAIN only) rerun unchanged
  on the table-augmented pair through `run_tbl.py`, outputs `*_tbl.csv`. Nothing frozen changes.

- 2026-12-05 (2026-12-05T22:02:14Z). New specification for a held-out replication of training-pool findings on POSITION:
  `pilots/results_page_v2/PRESPEC_position_explanations.md` (sha256 12a16c8f…), frozen at the owner's instruction
  before any held-out outcome was read for it. Five primary statements per model (task-specific positional
  advantage after the structure table; its sensitivity part; natural-response organisation beyond the observed risk
  level; a placement reference from lists of two to four instructions; the direction of the bullet-list placement
  effect with natural list-likeness), Holm across the five; original chain lists primary, full design secondary.
  Scoring only: saved held-out predictions, coefficients fitted on all 50 TRAIN pools
  (`results/k10_paper/explain/coefs/p12_*`, hashes in the .sha256 file), no predictor refitted, no generation.
  Scripts `explain_l1.py`, `explain_p12.py`, `explain_org.py` refuse TEST unless the hash matches; with the changes
  in place every saved TRAIN table is byte-identical to its previous version. Nothing frozen earlier changes.
  NOT YET RUN: the run needs the owner's explicit go.
  Update: RUN on 2026-12-05 at the owner's go (primary 22:39Z; secondary runs, non-converged heads dropped 23:09Z and
  full design 23:38Z). Outcome in `pilots/results_page_v2/tables/explain_pos_spec_summary_test*.csv` (claim C2.19).
  The specification, scripts and coefficient files matched their frozen hashes after the runs.


- **2026-12-06T03:33:52Z (UTC): PRESPEC_ordered_relationships frozen** (`pilots/behaviour_factors/PRESPEC_ordered_relationships.md`,
  sha256 58105aa9df549fc00cdd8af02d7ccb0a96a420ad094570dd09bb640067c7daf6; owner's approval and instruction to freeze, 2026-12-05). Exploratory held-out validation of the
  ordered instruction-type relationship findings: closure of the task-general advantage by the ordered-companion block
  of the EXISTING structure table (residual augmentation primary, full refits secondary), specificity, and two
  cross-experiment transfer tests; eight one-sided tests per model, Holm within model; original chain lists primary.
  Scoring only for the primary analysis (saved B2 / H2 held-out predictions, training-pool coefficients in
  `pilots/behaviour_factors/tables/coefs/`); secondary heads B2+O / H2+O fitted on training pools under
  `pilots/behaviour_factors/refits/models/` (hashes in the .sha256 file). No held-out pool was read before the freeze;
  `bf_guard.py` refuses held-out reads unless the hash matches. Nothing frozen earlier changes.

- **2026-12-06T20:56:04Z (UTC): PRESPEC_strength_order frozen** (`pilots/behaviour_factors/PRESPEC_strength_order.md`,
  sha256 89c35a9ad462b9eca50471b6e85d948ac7d2126d3fb97df2494358b1bc9ed0dd; owner's approval, 2026-12-06). Exploratory held-out validation of the relationship between
  interaction strength and ordering sensitivity of instruction-type pairs: six one-sided tests per model (R1-R6), Holm
  within model; probability scale and full held-out design primary, log-odds scale and original chain lists as
  sensitivity analyses. Scoring only (saved B2 / H2 held-out predictions); no head is fitted. No held-out pool was read
  for this analysis before the freeze; `bf_guard2.py` refuses held-out reads unless the hash matches. Nothing frozen
  earlier changes.

- **2026-12-06 (evening, UTC 2026-12-06/07): estimator correction for the TRAIN strength-versus-ordering analysis**
  (METHODOLOGY 2.18a; found on the difficulty dataset). On TRAIN the four-group forecast-error products of
  `bf_strength_order.py` cross CV folds and are biased downward; the TRAIN rows of C2.31 that involve a forecast are
  recomputed with a fold-respecting estimator (`bf_order_folds.py`, `bf_strength_order_folds.py`;
  `BF/strength_order_foldsafe_train*.csv`). Consequence for PRESPEC_strength_order: its section 8 training-pool
  reference values for R3, R4 and R6 were computed with the biased estimator (reference only; nothing registered rests
  on them). The specification, its hashed files and the held-out run are NOT changed: on held-out pools the forecasts
  come from the 50-pool fits and the four-group estimator is unbiased. The frozen bootstrap's percentile intervals are
  displaced upward when a relationship exists (simulation, `BF/strength_order_boot_calibration.csv`); its one-sided
  tests are conservative under the null. Original TRAIN tables kept unchanged.
