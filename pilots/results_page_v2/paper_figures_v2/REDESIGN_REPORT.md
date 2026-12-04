# K10 figure redesign: report (2026-12-02)

> **Superseded labels and placement (2026-12-02).** Figure numbers in this report (Fig 1–10, A1–A4) are the redesign's
> working numbers. The files have since been renamed to descriptive stems, and the proposed paper labels (Figure 1–7,
> A1–A9, Table 1–2) live in `figure_registry.py`. Mapping: Fig 1 → design (Figure 1), Fig 2 → failure (Figure 2),
> Fig 3 → factor_sizes (Figure 3), Fig 4 → position (Figure 4), Fig 5 → ordering_beyond_slot (Figure A3),
> Fig 6 → increasing_k (Figure A5), Fig 7 → companions (Figure A6), Fig 8 → task (Figure 5), Fig 9 → predictors
> (Figure 6), Fig 10 → order_choice (Figure 7), A1 → where_probe_wins (Figure A9), A2 → last_mid_type_k (Figure A1),
> A3 → companion_heatmaps (Figure A7), A4 → slot_profiles (Figure A2); new: strict_curve (Figure A4),
> task_families (Figure A8). Section 3 (placement) is superseded by `../placement_audit/PLACEMENT_AUDIT.md`.


Page: https://claude.ai/artifact/KSbSB8egy2shFH3RHoNMza (new; private until shared). The v35 results page
(https://claude.ai/artifact/3ivGJVSs7uo7u9SKV6v5rH) is unchanged. Scripts, outputs and the audit are in this folder;
`build_all.py` rebuilds everything and stops on the first failed check. The data audit and the decision table for each
old figure are in `AUDIT_AND_PLAN.md`.

Ground rules followed: every plotted number comes from a saved table and is read by the figure script; each script
checks that estimates lie inside their intervals and that the stated takeaway still holds (it fails otherwise). No new
statistical analysis, no change of method, no result left out. Placement is a recommendation for FIGURE_PLAN.md.

## 1. Figure by figure

| Fig | Message | Weakness of the old version | What changed | Why better | Remaining concerns |
|---|---|---|---|---|---|
| 1 Design | Four matched contrasts each change one thing; predictors see only the prompt | Text boxes with coded contrasts (12[3]4 → 124[3]); no pools, split, H1/B1, or open/filled key | Before/after rule strips with the changed rule outlined; pool → prompt → 5 responses → verifier; all four predictors with an S/P/R/H key; train/test split; primary comparisons | What is held fixed is visible, not described; sets up the ○/● encoding used in Figs 5, 9, 10 | Task names are illustrative; use a real pool's tasks if preferred |
| 2 Failure | Violations roughly double from k = 1 to 10; the all-followed collapse is per-rule risks multiplying | B showed the collapse without explaining it; C had no intervals and colour-only identity | B overlays the N2 independence prediction; C = paired k10 − k1 per type with jackknife-t and BH fill; end labels on A | Mechanism visible in one panel; per-type heterogeneity shown with honest uncertainty | None |
| 3 Factor sizes (new synthesis) | Task ≫ companion > position, every model | Three figures with three axes; the central comparison had to be assembled | One figure, common 0–62 pt axis, fixed type order, model-coloured medians | The ordering of factor sizes reads directly | Magnitudes, not a tested ordering; keep the wording |
| 4 Position | Last slot riskiest in every model; type effects heterogeneous, some reversed | 27 slot panels on a 10–50% axis that flattened profiles; ends in a separate 4-panel figure | k = 10 deviations; last − middle by k with the tested pooled value; per-type panel | One idea per panel; heterogeneity (e.g. quotation) kept | Contrast chosen after unblinding (stated) |
| 5 Ordering beyond slot (new) | Arrangement of the other rules moves risk about as much as slot; only H2 tracks either | Text and a table only; text overstated comparability | Dumbbell of slot vs arrangement sizes; B2 → H2 R²true dumbbells for matched slot pairs and arrangement | Puts the two order effects and what each predictor captures side by side | Slot and arrangement sizes use different weights (types vs contexts): comparable magnitudes, not a test |
| 6 Adding a rule | Each added rule raises the others' risk; cost grows (Llama) / shrinks (Gemma-2B) | No tested trend; shown beside the position-confounded strict curve | Small multiples per model; test band + train line; pre-registered trend annotated | No crossing lines; the tested claim is on the figure | None |
| 7 Companions | Ten cells matter in all three models; title → quotation +30–50 pts | Three full-page heatmaps hid the robust finding | Dot plot of the 10 all-model cells, ordered by effect; fill = also on train (7/10) | The robust result is the figure; heatmaps moved to A3 | Fill means "train replication" here (see §5) |
| 8 Task | Task effect is mostly rule-specific | Two figures both saying "rules move between tasks"; difficulty not separated | (A) an unselected pool (first by ID) with crossing lines; (B) shared vs task × rule SD | Concrete example plus the decomposition that generalises it | Example pool choice must stay rule-based |
| 9 Predictors | H2 beats B2 on who breaks which rule and on how risk shifts | Four narrow panels; primary comparison not emphasised | 2 × 2; #2 bold and first; panels tagged pre-specified/exploratory; β reference lines at 0 and 1 | Room per panel; status visible; β readable | Predictive, not causal |
| 10 Order choice | H2's order recovers 60–70% of the oracle gain vs 44–54% for B2 | Bars plus separate share panel; hatched oracle competed visually | Oracle as grey ceiling; B2 → H2 dumbbell; share as direct label; paired H2 − B2 by k | Gain and ceiling read at once | k = 10 intervals wide (few rule sets) |
| A1 Where H2 wins (new) | Advantage is not the last slot; concentrated in strong companion pairs | Tables only | Subsets with paired differences | Shows where the gain lives, with the contrast that tests it | Early/late steps overlap at 5→6 by specification |
| A2 Last − middle type × k | Breadth across types and k | Old palette, unlabelled pointwise marks | RdBu_r centred at 0; dots = pointwise interval excludes 0 | Honest labelling | Pointwise only; small-pool types noisy |
| A3 Companion heatmaps | Full additive effects | Three page-height heatmaps; untested cells looked like zeros | One full-width figure; untested cells dark grey; colour cap ±20 with extend arrows | Untested ≠ zero; compact | Cap hides magnitude above 20 (stated) |
| A4 Slot profiles | Last-slot rise at every k | 27 panels on a shared absolute axis | 3 × 3 deviations from the context mean | Profiles visible | Descriptive |

Old figures not redrawn (stay on the archived v35 page): the strict-prefix append curve (position-confounded, missing
train steps), the task dot and distribution plots (superseded by Figs 3 and 8).

## 2. New figures and why they earn a place
- **Fig 3 Factor sizes:** the paper's central descriptive comparison was spread over three figures with three scales.
- **Fig 5 Ordering beyond slot:** N3 and matched-pair results existed only as text and tables; they change the
  position story (order matters beyond the slot, and only H2 tracks it).
- **Fig A1 Where H2 wins:** answers the obvious reviewer question ("is the probe just learning the last slot?") with
  the paired subset contrasts that were already computed.
- **Fig 10 panel B:** the H2 − B2 difference by k was in the table but not shown; it shows the gain grows with k.

## 3. Placement (recommendation)
Ten main figures is too many for a 9-page paper. Recommended main text: 1 Design, 2 Failure, 3 Factor sizes,
4 Position, 9 Predictors, 10 Choosing the order. Move 5 (or fold 5A into Fig 4), 6, 7 and 8 to the appendix with
A1–A4; Fig 3 already carries their sizes in the main text.

## 4. Numerical inconsistencies, statistical issues and bugs
1. **Overstated comparability (fixed in new work; v35 page still has it).** The v35 N3 card and my earlier summary
   said slot and arrangement effects were "measured the same way". Both are noise-adjusted RMS, but the slot size
   weights rule types equally (`["type_id"] + levels`) and the arrangement size weights contexts equally. Fig 5 and the
   audit note now say "comparable magnitudes, not a formal test". Correct the v35 wording before the paper draws on it.
2. **Caption slip caught before publishing.** A draft Fig 2 caption said observed and independence-predicted
   all-followed shares agree "at k = 10"; the table value (0.14 / 0.00 / 0.03 pts) is averaged over k. Fixed.
3. **Palette failed colour-vision checks.** The old blue / teal / purple palette made two models nearly identical
   under deuteranopia (ΔE00 ≈ 0.5). New palette: worst ΔE00 36.4 across normal, protan, deutan and tritan vision.
   Gemma-2B's light blue has 2.1:1 contrast on white; text uses a darker variant, and markers carry identity.
4. **Overlapping subsets (not a bug).** Early (2→3…5→6) and late (5→6…8→9) append subsets share the 5→6 step, as
   PRESPEC_completion.md F1 specifies; their difference is therefore conservative. Stated in the A1 caption.
5. **Untested cells drawn as zeros (fixed).** The old companion heatmaps used a near-white "missing" colour, so cells
   with < 6 pools looked like null effects. A3 draws them dark grey.
6. **No numerical mismatches** between figures, the v35 page and the source tables. Estimates outside their
   intervals occur only in rows already documented (strict-control encompassing, additivity bootstrap); none is
   plotted. Nothing found would change the methodology.

## 5. Unresolved decisions for you
- **Open/filled has three meanings:** predictor (Figs 5, 9, 10), significance (2, 3, 4, A1–A3), train replication
  (Fig 7). No figure mixes two and every legend states it. Stricter option: fill for predictors only; significance by
  a bold interval line; Fig 7 replication by a small mark.
- **Fig 3 wording:** describe the ordering as magnitudes, not a test.
- **Fig 8A example:** keep a rule-based choice (first pool by ID); do not swap in the clearest pool.
- **Predictive vs causal:** Figs 5, 9, A1 show prediction; text should not say the hidden state represents or causes
  the shifts.
- **FIGURE_PLAN.md** to be written together, using §3 as input.

## 6. Files
- Scripts: `fig01_design.py` … `fig10_order_choice.py`, `figA1_where_probe_wins.py`, `figA2_A4_heatmaps_profiles.py`,
  shared helpers in `common.py`, rebuild with `build_all.py`.
- Outputs: `outputs/*.pdf` (Type 42 fonts) and `outputs/*.png` (300 dpi), 5.5 in wide (Fig 7: 4.1 in).
- Page: `pilots/results_page_v3/index.html` with `figures/`.
- Archive: `pilots/results_page_v2/archive/page_versions/index_v35_before_figure_redesign_2026-12-02.html`,
  `pilots/results_page_v2/archive/paper_figures_v1_2026-12-02/` (first-draft figures, script and captions).
