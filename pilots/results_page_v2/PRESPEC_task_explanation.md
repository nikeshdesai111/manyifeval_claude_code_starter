# Where the probe's task advantage sits: specification for the held-out replication

Frozen on 2026-12-03 on the owner's instruction ("Freeze and run"), before any of these analyses was run on the 22
held-out pools. Hash and timestamp: `PRESPEC_task_explanation.sha256`; logged in
`results/k10_paper/prespec/CHANGES.md`.

**Status of the evidence.** K10 TEST was opened on 2026-11-27, and every analysis below was developed on the 50
training pools between 3 and 4 December after earlier TEST results had been seen. The replication is therefore
exploratory. Its purpose is to check that the TRAIN findings are not artefacts of iterating on TRAIN.

Methods are defined in `research_master/METHODOLOGY.md` (sections cited as M 3.x). Where this file and that one
differ, this file governs the TEST run.

## 1. Scope

In: the five-part split (M 3.2), the three-part ledger with explanatory blocks (M 3.3, 3.5, 3.6), and the
task-by-factor interactions (M 3.8).

Out (not run on TEST): task-only vs full-prompt state (M 4.2), cross-model agreement, the other-model refits, the
ceiling test and its reconciliation (definitional, TRAIN only).

## 2. Fixed for the run

| Item | Value |
|---|---|
| Endpoint | r_obs, double-centred within (pool, list); lists with all three tasks; k >= 2 |
| Predictions | Saved TEST predictions of B2 and H2 (heads fitted on all TRAIN under the K10 pre-specification); no head is refitted |
| Per-type slopes (M 3.1) | Fitted on all 50 TRAIN pools; applied unchanged to TEST |
| Block coefficients (M 3.3) | Joint ridge fitted on all 50 TRAIN pools, penalty 0.1 x sum of squares, no search; applied unchanged to TEST |
| Feature constants | z-score means and SDs, the reliability gate's exclusions, and the shrinkage weights of the single-instruction rate: all from TRAIN |
| Single-instruction features for TEST cells | From the TEST k = 1 responses of the same cell (5 responses). These responses are not in the k >= 2 support |
| Noise | Response split {0, 1} vs {2, 3, 4} |
| Weighting | Per count, then equal average over counts |
| Intervals | Pool bootstrap over the 22 TEST pools: 2,000 draws for the split and ledger, 10,000 for the interactions; seed 20261203 |
| Code | `explain_b2.py`, `explain_g.py`, `explain_g2_features.py`, `explain_b1.py` at the commit recorded at freeze; the TEST path added before the freeze and exercised on TRAIN with TRAIN-fitted coefficients ("TRAIN-as-TEST") to confirm it reproduces the in-sample numbers |

**Held-out design, counted from the prompt manifest on 2026-12-03 (no outcome read).** The held-out pools use a
richer design than the training pools: 11,750 prompts per task against 2,500.

| | TRAIN | TEST |
|---|---|---|
| Instruction sets per count, k = 2..9 | 10 (consecutive runs of the chain) | all C(10, k) subsets: 45, 120, 210, 252, 210, 120, 45, 10 |
| Lists per (task, instruction) cell at k = 2..10 | 4, 18, 48, 100, 180, 294, 448, 648, 90 | 18, 216, 688, 1310, 1620, 1372, 896, 648, 90 |
| Orderings per (set, target slot), k >= 3 | k - 1 | 2 to k - 1 (chain sets have k - 1, the others fewer) |
| Cells with all nine counts | 1,500 of 1,500 | 660 of 660 |

Consequences, fixed now:
- Every level of the split is estimable on TEST. Arrangement has at least 2 orderings per (set, slot) from k = 3.
- Rows are weighted equally within a count, as on TRAIN. On TEST this gives sets with more orderings (the chain
  sets) more weight within a count. No reweighting is applied.
- "Which companions" covers all subsets on TEST and only chain runs on TRAIN, so the sizes of the companion and
  arrangement shares are not expected to match across splits. The primary rules below are therefore about sign and
  majority, not about equality of shares.

**Guard.** `explain_guard.require_freeze` makes every script refuse `MIFE_K10_SPLIT=test` unless this file exists
as `PRESPEC_task_explanation.md` with a matching `.sha256`. Verified on 2026-12-03: the TEST call is refused.

**Coefficients.** The TRAIN run writes the all-TRAIN slopes and block coefficients to
`results/k10_paper/explain/coefs/`; the TEST run only reads them. The application path was exercised on TRAIN
(`MIFE_EXPLAIN_APPLY=1`, tables `*_trainastest.csv`).
Result of that exercise (2026-12-03): the TRAIN rerun that saves the coefficients reproduces the earlier TRAIN tables
exactly (maximum absolute difference 0 in every estimate and interval bound), and the application path runs end to
end for all three models. Its numbers are in-sample for the slopes and blocks and are not reported as results.

**Code identity.** The scripts are not committed. At the freeze, the sha256 of `explain_b2.py`, `explain_g.py`,
`explain_g2_features.py`, `explain_b1.py`, `explain_guard.py`, `explain_t3.py`, `explain_t0b.py`, `encompassing.py`
and of the six coefficient files is appended to the `.sha256` file.

## 3. Primary family (four statements per model)

| # | Statement | Quantity | Replicates on TEST if |
|---|---|---|---|
| P1 | The probe's edge on the persistent part is positive and is the majority of the edge | persistent edge; persistent share of the edge (M 3.2) | interval of the persistent edge excludes 0 **and** the share's point estimate is at least 0.50 |
| P2 | The probe captures more of the list-specific task effect than the text | edge on slot + companions + arrangement (M 3.2) | interval excludes 0, positive |
| P3 | The four properties jointly (natural length, natural organisation, natural propensity, single-instruction compliance) overlap with part of the persistent edge | share of the persistent edge removed by block L+F+N+S (M 3.3) | interval excludes 0, positive |
| P4 | The probe predicts the task-dependent part of position shifts better than the text | within-triplet R2_true(H2) - R2_true(B2), position (M 3.8) | interval excludes 0, positive |

- Sources: P1 `tables/explain_b2_test.csv` (component persistent: `edge_x1e3`, `share_of_edge`); P2
  `tables/explain_g_test.csv` (component list_specific, `edge_x1e3`); P3 `tables/explain_g_test.csv` (component
  persistent, block L+F+N+S, `share_of_edge`); P4 `tables/explain_b1_test.csv` (factor position,
  `r2true_within_gain_#2`).
- Multiplicity: Holm across the four statements within each model, applied to the one-sided bootstrap p-values
  (column `p_le0`: share of draws at or below 0; a value of 0 is read as below 1 / number of draws). A statement
  meets "interval excludes 0" for the primary family when its Holm-adjusted p-value is below 0.05; the pointwise 95%
  interval is shown beside it.
- Summary wording, fixed now: a statement "replicates" if it meets its rule in all three models; "replicates in two
  of three" names the exception; otherwise "does not replicate". No statement is reworded after the run.
- TRAIN values (for reference; `research_master/CLAIMS.md` C3.2, C3.3, C3.6, C3.10): P1 holds in all three; P2 holds
  in all three (Gemma-2B's companion part alone does not); P3 holds in all three (0.62 / 0.57 / 0.56, intervals above 0; Gemma-9B's joint fit shows signs of overfitting); P4 holds in all three.

## 4. Secondary (reported with intervals, read pointwise, no claim of replication)

- Shares of the real effect for the five parts; captured share per part and predictor.
- Count part: edge and captured shares.
- Each property alone (L; F; N; S); each beyond the other three; L+F+N (no generation-assisted block); N+S; N+S+K on the
  count part; W (archived earlier formulation).
- Task-by-factor for appending and companions.
- Per instruction type: persistent edge and edge left after N+S. Types present in fewer than 8 TEST pools are listed
  but not interpreted.
- Task-pattern correlation with the single-instruction pattern by count (M 3.7).
- Decoding of natural-response properties (M 4.1): readout fitted on TRAIN tasks, applied to the 66 TEST tasks.
- Failure-mode shares for bullets, quotation and title (descriptive).

## 5. Reporting

- Every TEST number is shown beside its TRAIN value, in `research_master` via `claims.yaml` pointers.
- A primary statement that does not replicate is downgraded in `claims.yaml` to "partial" or "unsupported" and its
  paper placement is revisited; the TRAIN result stays in the ledger.
- Any deviation from this file is written to a dated deviation note before the affected number is looked at.

## 6. Owner decisions

Approved by the owner on 2026-12-03 ("Approve, prepare freeze"): the four primary statements, the 0.50 threshold in
P1, decoding secondary. Amended by the owner the same day ("Yes, all four jointly"): P3 is the joint overlap of the
four properties, replacing propensity plus single-instruction; awkwardness is an archived earlier formulation.
