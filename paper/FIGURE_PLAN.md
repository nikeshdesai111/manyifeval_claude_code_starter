# Figure plan (started 2026-12-02; only decided items are listed)

The full figure set and main/appendix placement are not decided yet; the proposal on the story page
(`pilots/results_page_v2/placement_audit/`, Figures 1–7, A1–A9) is the starting point. Build with the
`scientific-figures` skill; figures say "instruction", not "rule" (`paper/PAPER_STRATEGY.md` §7).

## Decided

| Date | Figure | Decision |
|---|---|---|
| 2026-12-02 | Factor sizes (story-page Figure 3) | Pair with predictability: left, effect size per factor (position, companion, task; adding an instruction as its own measure); right, noise-free variance of each factor's shifts explained by B2 vs H2. One exhibit for "task moves risk most" and "the probe's gap over text is largest for task". Use one control consistently across factors (e.g. same instruction type and B2-predicted risk, `pilots/results_page_v2/tables/encompassing_{test,train}.csv`) and say which in the caption; exploratory panel labelled. |
| 2026-12-02 | Position, adding-an-instruction, companion-pair figures (story-page Figures 4, A5, A6/A7) | Appendix (lean treatment of non-task factors). |
| 2026-12-03 | Order choice (story-page Figure 7) | Cut from the paper entirely. |
| 2026-12-03 | Predictor figure (story-page Figure 6) | Dropped; Table 1 (predictor levels; numbered by first reference) and the paired sizes figure carry the predictor results. |
| 2026-12-03 | Design figure (story-page Figure 1) | Main text, page 2. |

## Not yet decided

Content of the design, failure and task figures; Table 1 and Table 2 layout; appendix set.

## Decided 2026-12-03 (cut plan to meet 9 pages; Nicky: "Apply cut plan")

| Figure / table | Decision |
|---|---|
| Failure figure (Figure 2) | Panels A–B only in the main text, target 5.5 × 2.2 in; per-type panel C to the appendix. |
| Paired sizes figure (Figure 3) | Target 5.5 × 2.5 in. |
| Factor-sizes table (was Table 2) | Removed from the main text: every value is stated in Section 5.3 prose and the left panel of Figure 3. Restore by reinstating the block in `paper/latex/build.py` if space allows. |
| Methods predictor table | Folded into one sentence in Section 4.1 and the Figure 1 caption. |
| Main-text exhibits now | Figure 1 design, Figure 2 failure (A–B), Table 1 predictor levels, Figure 3 sizes + predictability, Figure 4 task; plus the uncaptioned contrast table in Section 3.2. |

## Built 2026-12-03

Scripts in `paper/figures/` (run `.venv/bin/python paper/figures/build_all.py`; the system Python's older Matplotlib
drops tick labels), outputs in `paper/figures/outputs/`, all from saved tables with the takeaway asserted in code:
- Figure 1 `design` (5.5 × 2.45 in): relabelled to "instruction"; contrast B renamed "Adding one".
- Figure 2 `failure` (5.5 × 2.2 in): panels A–B only, as decided.
- Figure 3 `sizes_predictability` (5.5 × 2.5 in): rows = the four changes; (A) per-type sizes and medians, (B) B2 → H2
  variance explained (levels), (C) paired gain H2 − B2 with intervals. Panel C was added after the cold read: the
  overlapping marginal intervals in B invited a "no difference" misreading, and the claim rests on the paired gain.
  Fill means predictor (open B2, filled H2) throughout, so per-type dots in A are not coded for significance.
- Figure 4 `task` (5.5 × 2.2 in): relabelled to "instruction".
The approved results-page figures in `pilots/results_page_v2/paper_figures_v2/` are unchanged.

## Changed 2026-12-03 (Nicky: "Yes, let's do this, please.")

- **Order:** the failure figure is now Figure 1 (introduction, page 2), the design figure is Figure 2 (same page).
- **Appendix figures restored** (12, relabelled to "instruction", scripts `paper/figures/apx_*.py`), each beside the
  table or text it supports: A1 where H2 beats B2 (D); A2 per type alone vs among ten (E; replaces the per-type
  table, which was removed from `appendix_tables.py`); A3 factor sizes per type; A4 position; A5 last minus middle by
  type and k; A6 slot profiles; A7 ordering beyond the slot; A8 strict-prefix curve; A9 adding an instruction;
  A10 companions in every model; A11 companion heatmaps; A12 task families (F).
- **Figure 3 redesigned (Nicky: "Both as recommended"):** per-type sizes panel dropped (now only appendix Figure A3;
  medians stay in the Section 5.3 prose); two panels, (A) B2 → H2 variance explained, (B) paired gain; 5.5 × 2.15 in.
- **Figure 4 redesigned:** (A) the three instructions that vary most across tasks (largest range, fixed rule) in the
  model colour, the other seven grey, pool ID removed; (B) shared vs instruction-specific SD, narrower; (C) new: share
  of B2's noise-free error H2 removes on each part (`pilots/k10_task_extras/tables/partB_task_edge_test.csv`, the
  values in Table A11); 5.5 × 1.95 in. Main text still ends on page 9.
