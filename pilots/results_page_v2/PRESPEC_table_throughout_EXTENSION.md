# Extension of PRESPEC_table_throughout_ADDENDUM.md: supporting analyses on the table-augmented pair (POST HOC)

Written 2026-12-04 at the owner's request ("Yes, do the full switch"), after the held-out results of the addendum had
been seen. Hashed before any analysis below is run on the held-out pools with the table-augmented pair.

## What is added

Existing analysis scripts are run unchanged through `run_tbl.py`, which substitutes B2+T and H2+T for B2 and H2
(`explain_base.py`) and redirects every output to `<name>_tbl.csv`. No predictor is refitted; no script is edited; no
original table is overwritten.

| Script | Split | What it gives for the new pair | Its own specification |
|---|---|---|---|
| `robustness_extra.py` | held-out | AUROC within instruction type (comparison #2 only is read) | post hoc audit of 2026-12-01 |
| `completion_a.py` | TRAIN and held-out | noise-corrected error cuts and their differences | `PRESPEC_completion.md` |
| `explain_t0b.py`, `explain_reconcile.py` | TRAIN only | ceiling test and its reconciliation (edge shares) | none; TRAIN-only as before |

Rows of these outputs that do not involve B2 or H2 (observed effects, other predictors) are not used; the originals
remain the source for them.

## Reading

The decision rules of each script's own specification, applied to the new pair. Results are reported beside the
registered-pair results and labelled "table-augmented pair, post hoc". No new primary statement is added; the primary
statements are those of the addendum (already run).

## Limits

Post hoc throughout. Analyses that feed only the older results page and are not listed here (per-type hygiene tests of
observed effects, companion pair model, cross-fitted subset rows, append shape test, N1-N4) are either observed-only or
not rerun; where they involve the baseline they remain on the registered pair and are labelled so.
