# Exhibit plan, revision 2 (2026-12-07): figures rebuilt on the K10 master-results structure

Status: PRELIMINARY, for the author's review before the manuscript is rewritten around them. Nothing here is integrated
into the text yet. Gallery: `build/gallery/index.html`. Scripts: `figures_src/fig{1..6}_*.py` (the first-draft forest
plots are kept in `figures_src/old/`).

## Shared rules

- **Denominators are never mixed in one bar.** Each bar states its own 100%: the real effect, or the probe's advantage,
  or the context-averaged advantage. Where two denominators sit in one panel they are separated by a rule and labelled.
- **Chart type by question.** Stacked bars only for decompositions that add up; grouped bars for comparing predictors or
  properties; lines for behaviour across slots; intervals on every estimate that has one.
- **Colours (as in the master results).** Text baseline grey `#7d8797`, probe teal `#0b6e6e`, not captured `#e9ecef`,
  observed behaviour slate `#3b4656`. Task-general and context-averaged navy `#1f3a5f`; task-specific and
  context-dependent ochre `#b9812c` (the two decompositions share the colour logic "shared / varying" and are labelled
  separately because they are different estimands). Five-part task split: count `#4f7cac`, slot `#86bcc4`, companions
  `#d9a441`, arrangement `#c8553d`. Models keep the figure-skill hues (Llama vermillion, Gemma-2B light blue, Gemma-9B
  navy) with a marker shape each.
- **Evidence status** is in every caption and, where a panel mixes statuses, in the panel title.

## Figures

| # | Scientific question, and why it follows | Panels, estimands, sources | Reader should see at once | Restores |
|---|---|---|---|---|
| 1 | What was varied and what was predicted? | Schematic, full width: pool (3 tasks x 10 instructions), every list posed with all 3 tasks, nested lists and balanced orders, 5 responses to a violation probability, four matched contrasts, the two predictors and the structure table. No data. Facts: METHODOLOGY 0.1, 0.4 | One thing changes per contrast; the same list is seen under three tasks | The original design figure, updated (B2 = S+R+P, H2 = S+R+H, +T; attention and B1/H1 removed) |
| 2 | Which contextual effects exist, how much of each is predictable, and is the probe's advantage shared across tasks? Follows from Table 1: aggregate accuracy does not say what is predicted better | **A** real (noise-free) shift per factor, RMS in points, by model (`explain_l1_test_alllists.csv` signal_total; task: `explain_b2_test_tbl.csv` signal). **B** share of that shift captured by text and by probe, both with the table, with intervals (same tables, captured_total). **C** probe's advantage on the three list factors, stacked task-general + task-specific, upper bar without and lower bar with the table; corrected weighting (`explain_l1_test_reweighted.csv`); signed components drawn left of zero | A: all four effects are real, 14-22 points. B: the probe captures more everywhere, both predictors miss most. C: the table removes task-general positional advantage and leaves task-specific | Master charts "Encompassing shares by factor" and "Probe's advantage split into task-averaged and task-dependent parts" (now the corrected split, held-out) |
| 3 | What list structure does the text baseline miss? Follows from 2C: a task-general advantage that explicit structure can remove | **A** two concrete ordering effects with slot, membership, count and task fixed: observed vs text, probe, text+table (C2.28; training pools; pairs chosen for size, one quotation, one not). **B** per structural property: share of the real task-general positional shift vs share of the probe's advantage (C2.32, training pools, registered weights). **C** held-out closure: each task-general advantage partitioned into closed by order (quotation / other targets), further closed by boundary and neighbours, remaining (C2.29, C2.30). **D** held-out transfer, after vs before (C2.29 S3) | A: the effect is large and the plain text baseline misses it. B: slot number is behaviourally large but carries none of the advantage; ordered companions carry it. C, D: validated on held-out pools, concentrated on quotation, absent for Llama position | Master "Structure table in nested steps", "What the remaining advantage consists of", the ordering examples, and the behaviour-vs-advantage distinction of the plan (section 6.1) |
| 4 | What does a task do to an instruction, and where is the probe ahead? Follows from 2: the task effect is the largest and the least captured | Per model, four bars. Rows 1-3 share one denominator, the real task-instruction effect = 100%: its five parts (context-averaged; count, slot, companions, arrangement), then what the probe captures of each part, then what the text baseline captures, with the uncaptured remainder in grey and the total at the right. Row 4, separated, own denominator: the probe's advantage = 100%, by the same five parts. C3.1, C3.3, C3.2 (`explain_b2_test_tbl.csv`), held-out | Half the effect is context-averaged; the probe captures about twice the text baseline; 72-80% is captured by neither; 60-80% of the advantage is context-averaged | Master "What the task effect consists of and how much of each part each predictor captures" and "Where the probe's additional captured effect sits" (five-part version) |
| 5 | What accounts for the context-averaged advantage? Follows from 4 | **A** each of four behavioural references alone, grouped by property and model, with intervals (C3.4). **B** stacked sequential accounting per model: natural properties jointly, + single-instruction compliance, unexplained; interval of the explained share under the bar; frozen result printed beside it (C3.5, C3.4). Held-out, corrected scaling (post hoc) | Single-instruction compliance is the largest single overlap; natural tendencies and compliance are complementary; a quarter to a half is unexplained; the frozen run failed on Llama | Master "Four properties and their joint overlap" and "Natural tendencies jointly, then single-instruction compliance beyond them" |
| 6 | How can a task change the effect of position? Follows from 2C and 4: the task-specific positional advantage | Violation rate of the bullet-count instruction by slot, least vs most list-like task of each pool; three panels training pools (exploratory), three panels held-out pools (C2.18; `explain_org_test.csv`) | Later placement does not hurt prose-like tasks and does hurt list-like ones; the held-out curves repeat the pattern on the Gemma models | Master "Bullet-list instruction: violation by slot and natural list-likeness" (training and held-out) |

Tables: Table 1 (prediction; NLL registered primary), reserved Table 2 (cross-model), reserved Table 3 (independent validation); appendix tables as before plus the registered family and the as-run vs corrected split.

## Open points for the author

1. Figure 2C is drawn with as-run weights until the corrected rerun completes (stamped on the panel); it will be redrawn from `explain_l1_test_reweighted.csv`.
2. Figure 3B uses training pools (no held-out version of the behaviour-share analysis exists). It is labelled exploratory.
3. Figure 3A's examples were selected for the size of the effect. A random or median pair could be added to the appendix if you want a typical case; that needs no new experiment, only a lookup in the saved example table.
4. Figure 4 is 3.5 in tall. A two-component version (context-averaged / context-dependent) would save about 0.5 in; the five-part version is the default per your note.
5. Failure-mode panel for Figure 6 is left to the appendix (numbers exist; no response snippets retrieved yet).
6. Page budget: six figures at these sizes take about 3.4 pages. With Table 1 and the two reserved tables, prose must fall to about 3.9 pages; the first candidates to shorten are number-heavy sentences the figures now carry.
