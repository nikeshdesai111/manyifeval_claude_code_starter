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

- 2026-12-01 19:20 UTC. Exploratory addition, not a change to the frozen analysis: Nicky asked whether the probe's task
  advantage comes from detecting rule-task awkwardness. Awkwardness = distance of the model's rule-free response
  (20 per task, same weights and decoding) from compliance with each exact rule (official verifier pass rate, and a
  continuous distance). Test: share of the H2-vs-B2 interaction-residual edge closed by adding awkwardness to B2
  (per-type stacking, OOF by CV fold on TRAIN, TRAIN coefficients applied to TEST). Spec
  `pilots/awkwardness/PRESPEC_awkwardness.md` (sha256 025586d3f0e3...), written before any rule-free response was generated,
  after the TEST task results were seen; code `pilots/awkwardness/code/`. No frozen predictor, setting, metric or
  weighting changed.

- 2026-12-02 ET. Exploratory addendum to the awkwardness analysis, written after its TRAIN and TEST results were seen
  and before this addendum was run: `pilots/awkwardness/PRESPEC_awkwardness_overlap.md` (sha256 14b5c378…). Adds the
  overlap share (awkwardness added to both B2 and H2), awkwardness's own predictive value beyond each predictor, the
  measurable-type scope (continuous variant), per-type estimates and a capital-word-frequency sign check. Code
  `pilots/awkwardness/code/overlap.py`; tables `pilots/awkwardness/tables/awk_overlap_*`, `awk_capword_check_*`.
  Nothing in PRESPEC_awkwardness.md or any frozen specification changes.
