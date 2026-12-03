# How the results page is built (state after the 2026-12-02 statistical review)

The published page (https://claude.ai/artifact/3ivGJVSs7uo7u9SKV6v5rH) is `page/index.html`. It is produced in two
stages; re-running only the first stage reverts the review changes.

1. `build_v2.py` writes the base page and figures from `results/k10_paper/test/tables` and `tables/`.
2. Review edits, applied in this order (each script refuses to run twice; each has a frozen spec, see
   `results/k10_paper/prespec/CHANGES.md`):
   1. `insert_encompassing.py` — "why" boxes lead with the encompassing regression (`PRESPEC_encompassing.md`)
   2. `insert_crossfit.py` — cross-fitted TRAIN subset rows (`PRESPEC_crossfit_splits.md`)
   3. `insert_companion_additive.py` — additive companion model, pairs box and heatmaps (`PRESPEC_companion_additive.md`)
   4. `insert_append_trend.py` — one frozen append shape test (`PRESPEC_append_trend.md`)
   5. `insert_hygiene.py` — jackknife-t + BH per-type claims, paired between-model tests, TOST (`PRESPEC_inference_hygiene.md`)
   6. `insert_new_claims.py` — "What else the data show" section, N1–N4 (`PRESPEC_new_claims_N1_N4.md`)
   7. `cleanup_page.py` — removes superseded content (demean-then-correlate rows, the original card B curve
      appendix, raw correlation rows) and labels pointwise tables.
   8. `fig_sizes.py`, `insert_completion_a.py`, `insert_completion_b.py` — completion pass (`PRESPEC_completion.md`):
      noise-corrected error cuts, per-type size figures with jackknife-t, multiplicity notes, Evaluation 1 additions,
      variance split, leave-type-out, truncation, and the paper-readiness ledger (`ledger.py`).
   9. `remove_attention.py` — removes every attention analysis (A2; #3, #4, #7, #8) per the owner's decision of 2026-12-02.
   10. `insert_figures_v2.py` — v36: replaces every card figure with the redesigned paper figure from
       `paper_figures_v2/` (run `paper_figures_v2/build_all.py` first; files copied to `page/figures/v36/`), adds the
       figures that had no page counterpart beside their tests, tags each "proposed: main text / appendix", adds the
       "Paper figures" overview, and corrects the N3 slot-vs-arrangement wording. Text numbers are unchanged.
   11. `insert_awkwardness.py` — adds the awkwardness box to the task card (exploratory; overlap share from
       `pilots/awkwardness/PRESPEC_awkwardness_overlap.md`), every number read from `tables/awk_*.csv` (copies of the
       awkwardness branch tables; see `tables/awkwardness_SOURCE.txt`).
   12. `insert_task_extras.py` — task-card box: the probe's task edge on the part shared by all rules vs the
       rule-specific part, and decoding awkwardness from the hidden state vs the text (exploratory;
       `pilots/k10_task_extras/PRESPEC_task_extras.md`); numbers from `tables/partA_*`, `tables/partB_*` (see
       `tables/task_extras_SOURCE.txt`).
   13. `fix_truncation_text.py` — the failure note's truncation figure was the share of response × rule checks,
       not of responses; both truncation sentences now come from `tables/trunc_rates_*.csv` (`trunc_rates.py`).
   14. `update_ledger.py` — v43: adds the task-card boxes of steps 11-12 and the truncation table of step 13 to the
       paper-readiness ledger (page section and `results/k10_paper/PAPER_LEDGER.md`), and corrects the awkwardness
       footnote that still called test c unrun. No number changes.
   Then rebuild the placement audit: `cd placement_audit && python outline.py && python verify_numbers.py &&
   python annotate.py` (block ids follow the page; `remap_ids.py` renumbers placement.py after a page change).
   Earlier position RMS correction: `fig_position_ordercorr.py` and `src/mife/k10paper/ev/position_rms_ordercorr.py`.

Superseded analyses kept for the audit trail (not shown on the page): `position_risk_control.py` and the
correlation parts of `position_decomposition.py`, `append_decomposition.py`, `companion_decomposition.py`,
`task_decomposition.py` (their "where" error cuts are still shown); the relative companion pair effects in
`companion_decomposition.py` (replaced by `companion_additive.py`); the strict-curve early / late slopes
(replaced by `append_trend.py`). They stay in place because `build_v2.py` reads their tables.

`archive/page_versions/` holds every pre-edit page; `archive/figures_old/` the heatmaps from the relative pair effects.
Reviews: `results/k10_paper/ROBUSTNESS_AUDIT_2026-12-01.md`, `results/k10_paper/STATISTICAL_REVIEW_2026-12-01.md`.
