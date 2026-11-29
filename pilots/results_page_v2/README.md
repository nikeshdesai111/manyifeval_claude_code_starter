# Results page v2 (cards A–D revised, 2026-11-29)

Nicky's notes (2026-11-29 15:00 ET) on the K10 observed-effects page, applied to cards A–D. Everything outside those
cards is the exported live page (`artifacts_export/results_page/index.html`, live as of 14:13 ET), kept as it is.

- Build: `MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src python3 pilots/results_page_v2/build_v2.py`
- Output: `page/index.html` + `page/figures/`. Published (new account) at https://claude.ai/artifact/3ivGJVSs7uo7u9SKV6v5rH
- Inputs: saved TEST tables in `results/k10_paper/test/tables/` (read-only).
- `tables/`: derived exploratory tables (companion pair FDR, task distribution, append split by former-last slot).

## Changes by card
- **A Position:**
  - Brought back the ends − middle figure (`pos2_ends.png`).
  - Redrew the per-type sensitivity panel with significance for all 3 models. The old panel was missing Gemma-9B
    because `MIFE_K10_GENS` defaulted to two generators.
  - Kept the pooled significance table (ends − middle, last − all others, last − second-to-last; sign-flip
    permutation, Holm-adjusted), the per-model tables by k (now those three contrasts) and the permutation table.
  - Added a count of the k values whose interval is above zero, and a "how we know it is not noise" box.
  - Removed the slot curves and the B1–B3 heatmaps.
- **B Append:**
  - Kept the per-step significance figure and table, plus the early/late slope test.
  - Added a clarification: the plateau concerns the per-step increment, not the violation rate.
  - New exploratory finding: the appended rule raises every earlier rule's risk except the one it pushes out of last
    place. That rule stays flat, and for Gemma-9B it gets safer from 5 → 6 on.
- **C Companion:**
  - New per-type sensitivity panel with significance (pool-bootstrap interval of the noise-corrected squared effect
    > 0; no permutation test was saved for companion).
  - New list of 13 target × companion pairs that are significant (BH q < 0.05, ≥ 5 pools; p approximated from the
    bootstrap interval) and have the same sign in all 3 models.
  - The matrices and the RMS-by-k table moved to a collapsible appendix.
- **D Task:**
  - Removed the strip figure and the type × family heatmap.
  - New figure: sensitivity with significance (panel A) beside the family effects (panel B).
  - New distribution of each exact rule × task violation rate by rule type, with a summary table.

## Caveats
- The bootstrap significance used for C and D is less strict than the permutation test. On position it agreed with the
  permutation test for 38 of 45 cells and called 7 more significant. A permutation test for C and D needs the raw
  TEST verification data on the Mac.
