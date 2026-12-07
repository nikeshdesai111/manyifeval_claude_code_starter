# K10 ACL paper: proposed simplified main figures (v3, 2026-12-07)

Status: PROPOSAL awaiting the author's approval. Nothing under `paper_acl/latex/` was changed; the manuscript still
compiles with the previous figures. No fit, generation or frozen file was touched.

Files (all in `paper_acl/figures_proposed/`): `fig1_design`, `fig2_list`, `fig3_transfer`, `fig4_task` (vector PDF and
PNG at 16.0 cm, the ACL full text width); `K10_proposed_main_exhibits.pdf` (figures and tables typeset with the
unmodified ACL style and draft captions); `contact_sheet.png`. Scripts: `paper_acl/figures_src/fig{1_design,2_list,3_transfer,4_task}_v3.py`,
`paper_acl/tools/build_gallery.py`.

## 1. What each figure shows and where its numbers come from

| Figure / panel | Content | Data | Predictors | Estimator, denominator | Uncertainty | Status |
|---|---|---|---|---|---|---|
| 1 | design schematic (existing figure; edited companion now tinted gold as in Fig. 3; pool facts reworded) | none | n/a | n/a | n/a | n/a |
| 2A | real effect and parts forecast, per factor, 9 bars | 22 held-out pools, original lists, corrected weights | B2, H2 (no T) | corrected split; each share / that model's total real effect, then mean of 3 models | whisker: 95% interval of the mean total captured share, synchronized resamples | [F] analysis; weights and averages [P] |
| 2B | text-minus-probe squared error on each part, original vs +T; change with T | same | B2/H2 and B2+T/H2+T | corrected split; absolute x0.001; mean of 3 models; grey marks = single models | 95% intervals of each mean and of the paired change, synchronized | +T and averages [P] |
| 3A | transfer experiment: schematic plus gains per model | training pools (tables), 22 held-out pools (test) | none (behaviour only) | gain in squared error over the reference forecast, x0.001 | 95% pool-bootstrap intervals per model | [F] |
| 3B | closed / remaining share of the original task-general advantage, per model and factor | 22 held-out pools, original lists | B2, H2 + ordered-companion features (residual augmentation) | closure share; undefined where the advantage is not reliable (Llama, position) | 95% interval of the closed share | [F]; dagger [P] |
| 4A top | real task-instruction effect and parts forecast, 3 bars | 22 held-out pools | B2+T, H2+T | observed decomposition; each share / that model's real effect, then mean of 3 models | whisker: synchronized 95% interval of the mean total captured share | [F] analysis; +T and averages [P] |
| 4A bottom | context-averaged share of the probe's additional advantage, per model | same | B2+T, H2+T | denominator = the advantage, labelled on the axis | 95% interval per model | [P] for +T (frozen statement is for B2/H2) |
| 4B | sequential overlap with behavioural references, per model | same | B2+T, H2+T | % of the context-averaged advantage | 95% interval of the joint share | corrected scaling [P]; frozen outcome in caption/appendix |

## 2. Numerical verification

Method (`paper_acl/tools/derive_model_average_{l1,b2}.py`, `model_average.py`): the two saved scoring paths were rerun
unchanged and the per-resample arrays were kept. The 22 held-out pools are sorted identically for every model and the
resampling matrix depends only on the seed and the number of pools, so resample b contains the same pools for all three
models (asserted). The equal-model mean is recomputed inside every resample; its interval is the 2.5th/97.5th
percentile. No interval end point is averaged.

Checks that passed:
- every per-model point estimate and interval recomputed from the draws equals the saved table the paper already uses
  to 1e-9 (366 first-decomposition rows x 3 models; 35 second-decomposition rows x 3 models);
- general + specific + uncaptured = 100% in every model and every resample; context-averaged + context-dependent = total;
- the two analyses resample the same pool list;
- per-model values equal the blueprint's `figure2_mockup_values.csv` after rounding, and the means equal its means.

Figure 2A, % of each model's real effect (Llama / Gemma-2B / Gemma-9B -> mean):

| Factor | Task-specific share of real effect | B2 general | B2 specific | H2 general | H2 specific | Total captured, mean [95%] B2; H2 |
|---|---|---|---|---|---|---|
| Position | 59.1 / 49.4 / 51.6 -> 53.3 | 26.7 / 22.4 / 29.9 -> 26.3 | 2.4 / 0.3 / 0.6 -> 1.1 | 29.0 / 34.6 / 34.5 -> 32.7 | 9.8 / 2.9 / 3.0 -> 5.2 | 27.4 [24.2, 30.4]; 37.9 [33.2, 42.3] |
| Appending | 56.7 / 49.2 / 54.2 -> 53.3 | 26.9 / 30.1 / 21.5 -> 26.2 | 1.7 / 0.1 / 0.8 -> 0.9 | 31.2 / 35.8 / 30.7 -> 32.6 | 5.8 / -0.9 / 0.7 -> 1.8 | 27.0 [24.3, 29.9]; 34.4 [31.2, 37.9] |
| Companions | 59.7 / 57.4 / 68.5 -> 61.9 | 24.4 / 17.8 / 8.4 -> 16.9 | 2.1 / -0.0 / 0.2 -> 0.8 | 28.1 / 25.1 / 15.3 -> 22.8 | 4.9 / -0.4 / 1.1 -> 1.9 | 17.6 [14.1, 21.0]; 24.7 [20.9, 28.5] |

Figure 2B, text minus probe squared error x0.001, equal-model mean [95%]:

| Factor | General, original | General, +T | Change with T | Specific, original | Specific, +T | Change with T |
|---|---|---|---|---|---|---|
| Position | 1.31 [0.87, 1.85] | 0.16 [0.01, 0.30] | -1.15 [-1.63, -0.78] | 0.68 [0.42, 0.95] | 0.68 [0.42, 0.94] | -0.01 [-0.07, 0.05] |
| Appending | 1.40 [1.08, 1.73] | 0.55 [0.34, 0.75] | -0.85 [-1.18, -0.55] | 0.15 [-0.05, 0.36] | 0.17 [-0.03, 0.38] | +0.02 [-0.05, 0.09] |
| Companions | 2.14 [1.72, 2.58] | 1.14 [0.72, 1.55] | -1.00 [-1.32, -0.73] | 0.29 [-0.14, 0.73] | 0.28 [-0.17, 0.73] | -0.01 [-0.08, 0.06] |

Model-level exceptions that the mean hides and the prose must keep: Llama position task-general advantage (0.32,
interval includes zero under the corrected split; supported under the exact and design-based estimators); Gemma-2B
task-specific appending and companions negative (-0.28, -0.17 original); mean task-specific advantage is reliable for
position only. The grey marks in 2B show all of these.

Figure 4A (B2+T, H2+T), % of each model's real effect, equal-model mean [95%]: context-averaged share of the real
effect 50.9 [46.7, 54.5]; captured, text: 10.5 averaged + 1.6 dependent = 12.2 [6.2, 17.2]; probe: 20.1 + 5.2 =
25.4 [17.9, 31.6]. Per model, context-averaged share of the advantage: 60 [48, 69] / 80 [69, 91] / 79 [73, 85]
(unchanged from the saved table). For reference only, not plotted: equal-model mean of that share 73.1 [65.4, 79.3].

Figures 3 and 4B use saved per-model rows unchanged (`heldout_summary_test.csv`, `diag_bytype_test.csv`,
`explain_g_test_corrected_tbl.csv`); the scripts assert the statements the captions make (after-side transfer and
after-minus-before in 3 of 3 models; order-table transfer in 3 of 3; daggers on exactly five cells; no share where the
advantage is not reliable; compliance increment positive in every model).

## 3. Departures from the blueprint, and why

1. Fig. 1 is kept (existing figure with two small edits), predictor block retained: it is readable and the same height
   as the mockup's two-panel version; the author asked not to redesign it needlessly.
2. Fig. 2A carries a whisker for the total captured share; the mockup had none. Uncaptured labels are printed, the tiny
   task-specific captured segments are not labelled.
3. Fig. 2B shows the single models as small grey marks under each mean, and prints the paired change with its interval.
   The mockup showed means only; this keeps the signed model-level exceptions visible in the main figure.
4. Fig. 2 is 2.7 in tall, not the 155 pt (2.15 in) target, to keep 7 pt minimum text and room for the intervals.
5. Fig. 3A adds per-model gains with intervals beside the schematic rows in place of the "3/3 models" text, as asked.
   The before-target gains are plotted, so the figure does not suggest transfer occurs only after the target.
6. Fig. 3B uses the stacked closed/remaining bars (chosen over the forest plot: at print size they show at a glance
   that most of the advantage remains). Llama position reads "no reliable initial advantage", not 0%.
7. Fig. 4A's two denominators are stated on the two x-axes, not in a heading. Frozen/post hoc qualifiers for 4B are in
   the caption, not printed under each bar.
8. Palette is the manuscript's existing one (teal #075653 vs the mockup's #086c69; text grey #566371), kept for
   consistency with the appendix figures.
9. Table 2: a compact version with the original predictors only is proposed (the +T rows to the appendix). This is a
   choice for the author: with it the main text must say in prose that the task-instruction advantage is unchanged by T.

## 4. Appendix exhibit inventory after integration

Existing, unchanged: tab:predictors, tab:calibration, fig:reliability, tab:registered, tab:eval1full, tab:eval2,
tab:split, tab:splitcompare, tab:pairedchange, tab:rhoband, tab:components, tab:ordered, tab:strength, tab:task,
tab:centering, tab:position, fig:bullets, fig:bulletstrain, fig:orderingtrain, fig:orderedapp, fig:fivepart,
tab:cross, tab:xmprimary, tab:xmtable, tab:xmfull, tab:evidence.

Moved from the main text to the appendix:
- the current Figure 2 B/C (27 bars and nine advantage groups, original predictors, per model) -> new appendix figure
  beside fig:listtbl (the +T version already there);
- the current Figure 4B (per-model real/captured/advantage bars, +T) -> beside fig:taskreg (original pair);
- the current Figure 4C (each behavioural reference alone) -> fig:refsapp already shows it; the duplicate is dropped;
- the current forest version of Figure 3B is not kept (same numbers as the new 3B and tab:ordered);
- Table 2 +T rows -> appendix table (only if the compact Table 2 is approved).

New in the appendix: a table of the equal-model means with their synchronized intervals and the per-model values
(section 2 above), and one paragraph defining the average.

## 5. Page budget

Rule (verified on the ARR call for papers and the ACL formatting page): long papers have 8 pages of content; the
required Limitations section, optional ethical considerations, references and appendices do not count; figures and
tables of the main text do; the style files may not be modified and "vertical space hacking" is a desk-rejection reason.

Measured now: content ends at 8.00 pages (Limitations starts on page 9), with a 0.1-page reserved box for Section 7.

| Item | Height now (in) | Proposed (in) |
|---|---|---|
| Figure 1 | 1.78 | 1.78 |
| Figure 2 | 4.00 | 2.70 |
| Figure 3 | 2.20 | 2.50 |
| Figure 4 | 3.90 | 2.50 |
| Total | 11.88 | 9.48 |

Estimated (text height 9.72 in per page): figures save 2.40 in = 0.25 page; compact Table 2 about 0.06 page; captions
roughly neutral; the planned removal of number triples in prose about 0.10 to 0.15 page. Estimated content after
integration: 7.5 to 7.6 pages, leaving 0.4 to 0.5 page for the independent validation. The blueprint reserves 0.8 page;
reaching that needs a further 0.3 page (candidates: Section 5.2.3 to the appendix with one sentence kept; shorter
related work), to be decided when the validation results exist. These are estimates; the measured count follows
integration.

## 6. Checks at publication size

All four figures are exactly 16.0 cm wide, vector PDF, TrueType fonts embedded, minimum text 7 pt (panel headings 9 pt,
letters 10 pt). Grayscale screen (CIE L*): general 33, specific 42, natural 39, gold 62, uncaptured 89, ink 15. Teal
and violet are close in lightness, so they are never the only cue: segment order is fixed (general first), rows are
labelled, and open/filled markers distinguish original from +T. Not yet done: a printed-paper check.
