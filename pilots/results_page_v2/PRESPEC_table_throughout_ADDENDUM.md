# Table-augmented pair as the baseline throughout (POST HOC addendum)

Written 2026-12-04 at the owner's request ("use this better-structured table thing throughout"; "Yes, hash and run").
Hashed before any analysis below is run on the held-out pools with the table-augmented pair. Already seen when this
was written: the held-out ladder result (`tables/explain_e1_test.csv`) and the TRAIN reruns of items 1-3 (`*_tbl.csv`).

## Decision

From this addendum on, the comparison reported as primary in every K10 analysis is **text + table (B2+T) against
probe + table (H2+T)**, as defined in `PRESPEC_table_baseline_ADDENDUM.md`. The original pair (B2 against H2) is the
registered comparison of `results/k10_paper/prespec/K10_TEST_PRESPEC.md` and of `PRESPEC_task_explanation.md`; its
results are kept unchanged and reported beside the new ones in every table.

## Why, and what it costs

B2 receives the target's position as one linear number and no explicit facts about the list's structure. The stronger
baseline removes that handicap, so the remaining gap is not attributable to it. The change was decided after the
held-out pools had been seen with both baselines (the gap is smaller but positive under the stronger one). It is a
change towards the more conservative comparison, and it is disclosed as post hoc wherever it is reported.

## What is rerun (scoring only; no predictor is refitted)

Predictions already exist: TRAIN out of fold (`explain/predictions/`), held-out from the all-TRAIN fits
(`explain/predictions_test/`, path check passed). `MIFE_EXPLAIN_BASE=table` (`explain_base.py`) substitutes them for
B2 and H2; every output carries the suffix `_tbl`.

1. Five-part split of the task effect and of the edge - `explain_b2.py` (P1; captured shares).
2. Three-part ledger with the four properties, corrected scaling - `explain_g_corrected.py` (P2, P3). Per-type slopes
   and block coefficients are refitted on TRAIN for the new pair (`coefs/*_tbl.json`) and applied unchanged.
3. Task-by-factor interactions - `explain_b1.py` (P4).
4. Question 1 (pooled NLL, Brier, calibration) and Question 2 (matched-contrast skill for position, appending,
   companions, task) with the registered evaluation code `mife.k10paper.ev.run_all` unchanged, called by
   `explain_registered_tbl.py` for comparison #2 only, written to
   `results/k10_paper/explain/registered_tbl/<split>/tables/`; the frozen `results/k10_paper/tables` and
   `results/k10_paper/test/tables` trees are not written. Read with the decision rules of `K10_TEST_PRESPEC.md` for
   comparison #2; the registered outcome of that specification is not replaced.

Not rerun: behaviour-only quantities (shares of the real effect, reliability), decoding analyses, feature
reliabilities; they do not involve the baseline.

## Statements and decision rules

P1-P4 exactly as worded and thresholded in `PRESPEC_task_explanation.md`, read on the new pair; Holm across the four
within each model; one-sided bootstrap p-values; same seeds, draws, weights and response split. P3 uses the corrected
scaling (itself post hoc). One held-out run.

## Reporting (fixed now)

- Every table shows the registered pair and the table-augmented pair side by side; the latter is labelled "stronger
  baseline, chosen post hoc".
- If a statement that held under the registered pair fails under the stronger one, both outcomes are reported.
- Heads that did not converge are listed (`tables/explain_fit_test_convergence.csv`).

## Limits

Post hoc: baseline chosen after held-out results under both baselines were seen. The table was not tuned, but its
contents were chosen by us. Scripts `explain_b2.py`, `explain_b1.py` and `explain_g_corrected.py` gained the baseline
switch after their hashes were recorded; with the switch unset their TRAIN tables and coefficient files were
regenerated and compared byte for byte with the originals before hashing (result logged in `CHANGES.md`).
