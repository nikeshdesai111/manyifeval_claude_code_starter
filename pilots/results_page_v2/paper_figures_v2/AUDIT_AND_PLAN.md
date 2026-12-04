# Figure audit and redesign plan (2026-12-02)

> **Superseded labels and placement (2026-12-02).** Figure numbers in this report (Fig 1–10, A1–A4) are the redesign's
> working numbers. The files have since been renamed to descriptive stems, and the proposed paper labels (Figure 1–7,
> A1–A9, Table 1–2) live in `figure_registry.py`. Mapping: Fig 1 → design (Figure 1), Fig 2 → failure (Figure 2),
> Fig 3 → factor_sizes (Figure 3), Fig 4 → position (Figure 4), Fig 5 → ordering_beyond_slot (Figure A3),
> Fig 6 → increasing_k (Figure A5), Fig 7 → companions (Figure A6), Fig 8 → task (Figure 5), Fig 9 → predictors
> (Figure 6), Fig 10 → order_choice (Figure 7), A1 → where_probe_wins (Figure A9), A2 → last_mid_type_k (Figure A1),
> A3 → companion_heatmaps (Figure A7), A4 → slot_profiles (Figure A2); new: strict_curve (Figure A4),
> task_families (Figure A8). Section 3 (placement) is superseded by `../placement_audit/PLACEMENT_AUDIT.md`.


Scope: the 14 figures on the results page (v35) and the 6 draft paper figures (`paper_figures/`), audited against
their source tables and evaluation code. Everything is drawn from saved tables; no new statistical analysis is run.

## 1. Data verification (Step 1)
- Reconciled with the page: violation k = 1 → 10 (15.8 → 29.6 / 25.7 → 45.9 / 13.2 → 25.9 %), all-rules-followed
  (84.2 → 1.5 / 74.3 → 0.1 / 86.8 → 3.8 %), median per-type sizes (position 6.7/10.5/7.6, companion 13.9/18.3/14.2,
  task 24.9/32.1/27.6 pts). All match.
- Interval sweep over every table: estimates outside their interval occur only in the strict-control encompassing rows
  and the additivity bootstrap, both documented and not displayed.
- The page's per-type position table already uses the ordering-corrected sizes (not the older binomial-only ones).

## 2. Audit of existing figures

| Existing | Message | Weaknesses | Decision |
|---|---|---|---|
| Page f0 failure (3 panels) | violations grow with k; all-followed collapses; per-type alone vs 10 | panel C dumbbells have no uncertainty and colour-only model identity; panel B shows the collapse without explaining it | **Redesign (Fig 2)**: B overlays the independence prediction (N2), which explains the collapse; C becomes Δ with jackknife-t intervals and BH fill |
| Page A slot curves (27 panels) | last slot riskiest | far too many panels; shared 10–50% axis flattens every profile | **Replace (Fig 4A)** with deviation-from-context-mean at k = 10; full grid to appendix (Fig A4) |
| Page A last−mid type×k heatmap | breadth across types | pointwise bold; dense; useful as reference only | **Appendix (Fig A2)**, new palette, pointwise label |
| Page A ends by k | last vs first vs middle by k | four panels for one idea | **Merged into Fig 4B** |
| Page A/C/D sensitivity plots (3 figures) | each factor moves most types | three separate figures with three scales hide the most important comparison: how big the factors are relative to each other | **Synthesise (Fig 3)**: one figure, types × factor sizes on a common axis |
| Page B load curve (strict) | each rule raises the others' risk | position-confounded, missing steps on train; superseded as primary | **Appendix only** (not redrawn; stays on archived page) |
| Page B subset curve | primary append measure | fine; lacks the tested trend | **Refine (Fig 6)** with the pre-specified shape test annotated |
| Page C heatmaps (3) | additive companion effects | three full-page heatmaps; main message (10 robust cells) not visible | **Fig 7** shows the robust cells as a dot plot; heatmaps to appendix (Fig A3) |
| Page D task dots / distribution | rules move a lot between tasks | two figures say the same; very tall | **Fig 8** shows the decomposition (shared vs rule-specific task effect); dots not redrawn (archived page) |
| Paper fig1 design | the four contrasts and predictors | abstract; does not show what is held fixed or the train/test split; does not introduce the B open / H filled encoding | **Redesign (Fig 1)** |
| Paper fig5 probes | H2 beats B2 | good structure; four narrow panels; mixes four comparisons in A | **Refine (Fig 9)**: 2 × 2, primary comparison emphasised |
| Paper fig6 order choice | probe-chosen order helps | bars + separate share panel; oracle as hatched bar competes visually | **Redesign (Fig 10)**: dot plot with the oracle as a reference mark |

## 3. New figures (existing analyses, newly visualised)
- **Fig 3 Factor magnitudes**: the four tested factors' per-type sizes on one axis. The paper's central descriptive claim
  (task ≫ companion > position) is currently spread over three figures with different scales.
- **Fig 5 Ordering beyond slot**: arrangement of the other rules vs the rule's own slot, as comparable noise-adjusted magnitudes (the slot size weights
  rule types equally, the arrangement size weights contexts equally, so they are not a formal comparison), and how
  much of each the probe vs the baseline explains (N3 + matched pairs). Currently only text and a table.
- **Fig A1 Where the probe wins**: noise-free error removed by subset with paired subset differences (currently tables).

## 4. Figure set and recommended placement (recommendation only; FIGURE_PLAN.md decides)
Main: 1 Design · 2 Failure · 3 Factor magnitudes · 4 Position · 5 Ordering beyond slot · 6 Increasing k ·
7 Companions · 8 Task · 9 Probes · 10 Order choice.
Appendix: A1 Where the probe wins · A2 Last − middle by type × k · A3 Companion heatmaps · A4 Slot profiles, all k.
Ten main figures is too many for a NeurIPS paper; see the report for a recommended cut.
