# Exhibit plan, revision 3 (2026-12-06): four main figures, three tables

Governing documents: `~/Downloads/K10_ACL_Manuscript_Blueprint (1).md` (narrative, inventory), `~/Downloads/K10_ACL_Visual_Storyboard.html`
(layout), the author's decisions of 2026-12-06 on the reconciliation report. The previous six-figure version is preserved in
`versions/v1_2026-12-06_six_figures/`.

All held-out exhibits: 22 held-out pools, pool is the resampling unit, 95% percentile pool-bootstrap intervals. Models in the
order Llama-3.1-8B, Gemma-2-2B, Gemma-2-9B. Squared-error units are x 1e-3 on the probability shift.

## Figure data manifest

| Exhibit | Source file(s) | Split, lists | Predictor pair | Estimator and weighting | Units | Uncertainty shown | Evidence status | Script |
|---|---|---|---|---|---|---|---|---|
| Fig 1 design | none (METHODOLOGY 0.1, 0.4) | - | - | - | - | - | schematic | `figures_src/fig1_design.py` |
| Table 1 | `results/k10_paper/test/tables/eval1_contrasts.csv`; `results/k10_paper/explain/registered_tbl/test/tables/eval1_contrasts.csv`; `pilots/results_page_v2/tables/auroc_within_type_gain{,_tbl}.csv` | held-out, full design | B2->H2; B2+T->H2+T | paired differences of NLL, AUROC, macro within-type AUROC | metric units | paired CI | NLL, AUROC registered; within-type added later; +T post hoc | `tables_src/make_tables.py` (eval1) |
| Table 2 | `pilots/results_page_v2/tables/explain_l1_test_alllists.csv` (`signal_total_x1e3`; `captured_total|B2`, `|H2`, `|B2+T`, `|H2+T`; `advantage_total_x1e3|reg`, `|tbl`); task rows `explain_b2_test.csv` and `explain_b2_test_tbl.csv` (`total`: `signal_x1e3`, `captured_B2`, `captured_H2`, `edge_x1e3`) | held-out, full design | two rows per effect: B2->H2 and B2+T->H2+T, same contrasts | registered contrasts and hierarchical weights, contrasts observed under all three tasks; appending excludes the former-last target; task rows = task-instruction effect; noise-corrected | RMS in points (printed once per effect); captured %; advantage x1e-3 | none in cells (script asserts every advantage interval excludes zero); intervals in the appendix tables | registered pair / +T post hoc; later scoring of frozen analyses | `make_tables.py` (overview) |
| Fig 2B | `pilots/results_page_v2/tables/explain_l1_test_reweighted.csv` (`signal_{general,specific}_x1e3`, `captured_{general,specific}|B2+T/H2+T`) | held-out, original lists | B2+T, H2+T | corrected three-task split (METHODOLOGY 0.10); registered weights recomputed on the original lists (2.21); bars are component x share, checked against `derived/tables/explain_l1_test_reweighted_derived.csv` | % of the factor's total real effect | none on bars; intervals in appendix Table (components) from the derived rerun | frozen spec on opened pools; weights post hoc; appending, companions secondary; intervals derived post hoc | `figures_src/fig2_list.py`; `tools/derive_fig2_components.py` |
| Fig 2C | same file (`advantage_{general,specific}_x1e3|reg`, `|tbl`) | same | B2->H2 (open), B2+T->H2+T (filled) | same | x1e-3 | paired CI on every mark | same | `fig2_list.py` |
| Fig 3A | `pilots/behaviour_factors/tables/heldout_summary_test.csv` (S3 after, before, difference; S4) | tables learned on 50 training pools; scored on held-out original lists | none (behaviour only) | forecast gain of a type-level table on companion-replacement shifts | x1e-3 | paired CI of S3 difference and S4 (printed, S4 drawn) | frozen `PRESPEC_ordered_relationships`, Holm within model | `figures_src/fig3_transfer.py` |
| Fig 3B | same file (`O||closure_share`, `O||closure_x1e3`, `adv_general_x1e3|B2 vs H2`) | held-out, original lists | B2, H2 + ordered-companion block | residual augmentation, task-general component, recomputed registered weights | % of original task-general advantage | CI of the share; share suppressed where the advantage interval includes zero | frozen; Llama position inconclusive | `fig3_transfer.py` |
| Fig 4B (primary pair B2+T/H2+T by the author's decision; B2/H2 version = appendix `figA_task_reg`, `FIG4_PAIR=reg`) | `pilots/results_page_v2/tables/explain_b2_test_tbl.csv` (`persistent`, `total`); context-dependent from `derived/tables/explain_b2_test_tbl.csv` | held-out, full design, k >= 2 | B2+T, H2+T | double-centred task-instruction effect; level decomposition; mean within count then over counts | % of real effect (rows 1-3); % of advantage (row 4) | CI of the context-averaged share of the advantage printed | frozen `PRESPEC_task_explanation` (P1); +T post hoc; context-dependent sum derived | `figures_src/fig4_task_split.py`; `tools/derive_fig4_components.py` |
| Fig 4C | `explain_g_test_corrected_tbl.csv` (`L+F+N`, `S_beyond_other_three`, `L+F+N+S`); annotation `explain_g_test.csv` and `explain_g_test_corrected.csv` (`L+F+N+S`) | held-out | bars B2+T/H2+T corrected; annotation B2/H2 frozen and corrected | share of the context-averaged advantage removed, sequential | % | CI of the total as a line; frozen CI printed | corrected scaling post hoc; frozen P3 failed on Llama | `fig4_task_split.py` |
| Table 3 (cross-model) | `pilots/behaviour_factors/tables/other_model_summary_test.csv` (pair = registered; families A other beats text, B own beats other) | heads fitted on 50 training pools; held-out original lists (full design and table trio in appendix) | B2, H2, other-model H2 (Gemma-9B for Llama and Gemma-2B; Llama for Gemma-9B) | registered contrasts and recomputed weights; corrected split; context-averaged component of the task-instruction effect | NLL per response; x1e-3 squared error | bold = Holm-supported; intervals in appendix Table (primary) | frozen `PRESPEC_other_model`, exploratory level B | `make_tables.py` (crossmodel*) |
| Independent validation | none yet | - | - | - | - | - | pending (boxed placeholder) | - |

## Design decisions (mine; recorded as the workflow requires)

- Fig 2 has three lettered regions, approved by the author: A conceptual decomposition; B behavioural effects and coverage of the
  original B2/H2 pair; C the advantage by component before and after T. The B2+T/H2+T coverage is appendix `figA_list_tbl`.
- Fig 2B carries no intervals on the stacked segments (27 bars); they are in the appendix components table. Fig 2C carries the
  inference.
- Negative capture (Gemma-2B, appending, task-specific) is drawn hatched left of zero; nothing is clipped.
- Fig 3B suppresses a percentage where the denominator's interval includes zero (Llama, position) and prints "inconclusive".
- Fig 4C: natural-tendency segment in dark teal, incremental compliance ochre, unexplained grey; frozen and corrected B2/H2
  values printed under each bar so that like is compared with like.
- Palette: teal `#137C73` (task-general, context-averaged), violet `#7653A5` (task-specific, context-dependent), grey `#DDE1E5`.
- Appendix figures (`fig3_ordered`, `fig4_task`, `fig5_explain`, `fig6_bullets`, `figA_bullets_train`) are the previous draft's
  and keep its navy / ochre palette. Not restyled.

## Footprints (printed)

Fig 1 45 mm; Fig 2 89 mm; Fig 3 53 mm; Fig 4 76 mm; Table 1 full width; Table 2 full width, eight rows. The author asked
(2026-12-06) that figure sizes not be reduced further.

## Revision 5 (2026-12-07T07:14Z): simplified main figures (author approved "Approve, integrate")

Main text: Fig. 1 design (fig1_design_v3.py); Fig. 2 list decomposition, equal-model means, 9 bars + structure panel
(fig2_list_v3.py); Fig. 3 transfer schematic with per-model gains + closed/remaining bars (fig3_transfer_v3.py);
Fig. 4 task decomposition, equal-model mean + per-model advantage share + sequential references (fig4_task_v3.py ->
fig4_task_main). Table 1 compact; Table 2 compact (original predictors only).
Appendix additions: figA_list_models (old Fig. 2, per model), figA_task_models (old Fig. 4, per model), tab:modelmean,
tab:overviewfull (+T rows of Table 2), paragraph "Equal-model means". Old forest version of Fig. 3B dropped (same
numbers in the new 3B and tab:ordered). Proposal record: paper_acl/figures_proposed/FIGURE_PROPOSAL_v3.md.
Measured: content 7.68 pages (limit 8; Limitations and after are exempt), i.e. about 0.3 page free for Section 7.
