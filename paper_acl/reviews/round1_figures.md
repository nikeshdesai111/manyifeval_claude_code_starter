# Round 1 - figure and table evaluation

Reviewed: the frozen snapshot `paper_acl/reviews/round1_snapshot/` (main.pdf, 14 pages; `pages/`, `pages/gray/`,
`figures/`, `CLAIM_LEDGER.csv`). The copies I had read in `paper_acl/latex` and `paper_acl/build/pages` before the
freeze are byte-identical to the snapshot (checked with `cmp` for all five figure PNGs, pages 2, 4-8, 12-14 and
the ledger). Captions and table bodies were read from `latex/sections` and `latex/tables` as they stood at the
time of that build; the rendered pages agree with them.

Method: each figure PNG was looked at before its caption or script; cold readings are in the second part. Values
were then checked against the saved CSV tables named in the ledger (K10 dataset only; nothing from the difficulty
dataset was opened). Nothing was run, edited or sent anywhere.

Could not check: (a) print-size reading of whole pages above about 110 dpi - the page PNGs are 910 x 1287 px and
no PDF rasteriser is installed; text-size judgements come from the 300 dpi figure PNGs. (b) Colour-vision
simulation (would need a script run). (c) Font embedding.

Counts: Blocker 2, Major 11, Minor 14.

---

## Findings by severity

### Blockers

**B1. Table 3 vs Table 4 (and Fig. 2B vs Fig. 3B): the same-named quantity has different values in eight of nine cells, and only one is acknowledged.**
"Task-general, B2 vs. H2" (Table 3, `explain_l1_test.csv`) and "Task-general advantage (B2 vs. H2)" (Table 4,
`heldout_summary_test.csv`), both on 201,300 / 11,880 / 82,720 triplets:

| Factor | Model | Table 3 | Table 4 |
|---|---|---|---|
| Position | Llama | 0.77 [0.38, 1.21] | 0.32 [-0.12, 0.84] |
| Position | Gemma-2B | 1.94 [1.52, 2.41] | 2.89 [2.06, 3.86] |
| Position | Gemma-9B | 0.78 [0.52, 1.06] | 0.71 [0.38, 1.04] |
| Appending | Llama | 0.86 | 0.79 |
| Appending | Gemma-2B | 0.83 [0.38, 1.32] | 1.56 [1.12, 2.02] |
| Appending | Gemma-9B | 1.82 | 1.84 |
| Companions | Llama | 1.12 | 1.04 |
| Companions | Gemma-2B | 3.00 | 3.42 |
| Companions | Gemma-9B | 2.30 | 1.96 |

The footnote and Appendix D present this as one Llama cell. Both tables transcribe their sources correctly (I
checked), so the difference is in the analyses. Why it matters for the exhibits: Fig. 2B and Fig. 3B sit on
consecutive pages, use the same unit and the same words, and a reader will divide one by the other. Gemma-2B
position: closure 1.48 (Fig. 3B) against an advantage of 1.94 (Fig. 2B open marker) reads as 76% closed; the
text says 51%. Llama position: Fig. 2B shows a registered advantage whose interval excludes zero; the Fig. 3
caption says "there is no positional advantage to close". The "whole table" remainder also exists twice (Table 3
"with table" 0.05 / 0.44 / 0.19; Table 4 "Advantage left, whole table" 0.06 / 0.41 / 0.01).
Fix: find the cause (weighting over instruction types or over k strata is the first thing to test: the
`explain_l1` strata differ strongly by k for Gemma-2B, 6.05 at k 2-4 against 1.18 at k 8-9). Then either compute
both exhibits from one estimator, or give the two quantities different names in labels, captions and text, state
the difference in one sentence in each caption, and widen the footnote to all cells. Until then Fig. 3B should
not be read against Fig. 2B, and the caption must say so. Owner: author (cause), assistant (labels).

**B2. Visible TODO in an exhibit-bearing page and in the appendix text that explains Table 4.** The red footnote on
p.5 under Fig. 2 and the "Identify the cause before submission" note in Appendix D are part of what a reader sees
next to the exhibits; ARR desk-checks leftover notes. Resolves with B1. Owner: author.

### Major

**M1. All figures: the three models are distinguished by colour only.** Every model uses the same round marker and
solid line. In the greyscale pages Gemma-2B is light grey and separable, but Llama (mid grey) and Gemma-9B (dark
grey) are close, and for the open markers in Fig. 2 (a 1 pt coloured edge on white) the two are not reliably
separable. The only other cue is the fixed vertical order within a row (Llama, Gemma-2B, Gemma-9B), which no
caption states. This breaks the stated ACL rule ("add a second channel for every distinction").
Fix: give each model a marker shape (circle, square, diamond) in `fk.dot_ci`/`model_rows` and in the legend, and
add "within each row, top to bottom: Llama, Gemma-2B, Gemma-9B" to the first figure caption. Fig. 5 is exempt
(one model per panel, titled). Owner: assistant.

**M2. Fig. 2: the registered result is drawn as the weaker mark.** The registered comparison (B2 vs H2) is a hollow
marker with no interval; the post hoc comparison is the filled marker with the interval. The eye takes the
filled, interval-bearing point as the result and the hollow one as a ghost. The legend makes it worse: "text vs.
probe" next to the three model colours reads as if hollow = text and filled = probe (that was my first reading;
see cold reading). The caption never says why the open markers have no interval.
Fix: draw intervals on both (Table 2 and 3 have them); legend entries "registered: B2 vs H2" and "post hoc:
both given the structure table"; or put status in the panel as direct labels on the first row. Owner: assistant.

**M3. Fig. 2A: the task effect, the largest advantage in the paper, is the least visible panel.** It is a narrow
strip with one row, an x label that is not a label ("Same; own scale"), and a scale seven times that of the
neighbouring panel that the reader must notice from tick values. Because the list-factor panel is wide and the
task strip is thin, the figure visually says "position > task". The open and filled markers coincide there, which
is the point ("the table does not change the task advantage"), but it looks like missing data.
Fix: either one panel on a log or broken axis with all four factors, or give each advantage as a share of the
real effect of that factor (the text already has 14/11/12% vs 28/20/28% for task) so that the four are
commensurable; at minimum label the strip "Error reduction (x0.001); note scale" and say in the caption that the
task advantage is about 5-10 times the others. Owner: assistant, with author on the choice of metric.

**M4. Figs. 2-3 and Tables 2-4, 6-7: "x0.001" squared-error units with no reference magnitude.** A reader cannot
tell whether an error reduction of 2 x 10^-3 is large. Nothing on Fig. 2 or 3 shows the size of the real effect,
the baseline's error, or the share captured. The standard asks for "the reference the claim is made against" on
the exhibit. "(x0.001)" is also ambiguous as written (multiply the tick by 0.001, or the data were multiplied?).
Fix: write the axis as "Error reduction (10^-3, squared probability)", and add the reference: for example a
right-hand annotation per row with the baseline's squared error, or plot relative reduction. Table 2 could carry a
"text baseline error" column. Owner: assistant.

**M5. Fig. 3A caption and text overstate the before/after contrast for Llama, and the claimed comparison is not
plotted.** The claim is "after-side minus before-side > 0" (S3: 3.98 / 15.40 / 13.42). The figure shows the two
gains separately, so the reader must subtract, and the plotted intervals are not the interval of the difference.
For Llama the before-side gain is 3.05 [1.62, 4.66], clearly positive and 43% of the after-side gain; the caption
says "gains little or loses when it precedes the target" and the text says "and not on the before side". The
figure contradicts both for one model in three. "Gain" is also undefined in the caption (gain in what, over what
forecast?).
Fix: plot the paired difference (one row, three models, zero line) with the two components as lighter marks, or
add a third row "after minus before (registered)"; caption: "gains more ... in all three models; on Llama the
before-side forecast also gains". Define gain. Owner: assistant.

**M6. Fig. 3B shows absolute closure while the text argues in shares, and B and C are compared across panels.**
The sentence the panel supports is "ordered companions close 40/26/54% ... 51% ... 52%". The panel shows closure
in x0.001 without the advantage it is a part of, so the biggest dot (Gemma-2B position, 1.48) is not the biggest
share. Panel C is the same quantity on a subset; the claim "closure is concentrated on quotation" is the B-to-C
drop, which the reader must carry across two panels with separate y labels. Panel C also uses a third of its
x range.
Fix: one panel using the Fig. 2 idiom the reader has just learned: open marker = advantage before, filled =
after, grey line = closure; or keep closure and overlay "all targets" (filled) and "without quotation" (open) in
the same rows of one panel, and free the third panel for the share closed. Mark the Llama position cell as
failing the registered test (for example a hollow marker or a dagger). Owner: assistant.

**M7. Fig. 4A: Llama's interval crosses the "half" line while the text says the frozen requirement "holds in all
three models".** The dashed line is the criterion; Llama's share of the advantage is 0.60 [0.48, 0.69] (0.59
[0.47, 0.69] for the registered pair). A reader sees an interval straddling the threshold. If the rule was on the
point estimate, the caption must say so; if it was a test, it does not pass at the 95% level as drawn. The
caption says the panel uses the table-augmented pair (post hoc) but the criterion P1 was registered for B2 vs H2;
the two are mixed in one sentence of the text.
Fix: caption: "the registered rule required the point estimate to be at least half (dashed line)"; text: say that
Llama's interval includes one half. Plot the registered pair or say explicitly that the registered pair gives
0.59 / 0.79 / 0.81. Owner: assistant; author to confirm what the frozen rule was.

**M8. Fig. 4B: the "+ single-instruction compliance" row will be misread as cumulative.** Rows 5-7 read "Three
natural properties" (33/54/46), "+ single-instruction compliance" (23/14/28), "All four" (56/68/74). A leading
"+" on the same axis says "three natural plus this one", which should then equal "All four"; instead it is
smaller than the row above. It is an increment placed on a scale of totals.
Fix: relabel "added by single-instruction compliance" and draw it as the segment between the "three natural"
and "all four" markers (one row: open marker at three-natural, filled at all-four, line = increment), or move the
increment to the table only. Owner: assistant.

**M9. Fig. 4B: evidence status is not visible, and the frozen result that failed is absent.** The panel shows only
post hoc corrected values. The registered test (P3) failed on Llama (-0.24 [-1.91, 0.57]); a reader of the figure
sees three clean positive intervals for "All four" and learns of the failure only from the last caption sentence
("see text"). Same family of problem in Fig. 3: panel C is post hoc, panel B frozen, Llama-position failed; none
is marked on the panel. Fig. 5 is training-pool and exploratory inside a results section whose other figures are
held-out; only the caption says so.
Fix: a short status tag in each panel title, in one consistent vocabulary ("registered", "frozen", "post hoc",
"training pools, exploratory"); in Fig. 4B add the as-frozen "All four" values as open markers (clipped with an
arrow for Llama) or state the three frozen numbers in the caption. Owner: assistant.

**M10. Fig. 5: the caption's finding is stronger than the panels, and the most striking panel is the model that
did not replicate.** "Later placement helps prose-like tasks and hurts list-like ones." By panel: Llama prose
20.9 -> 17.2 with overlapping intervals (list rises clearly); Gemma-2B list 20.9 -> 24.5, flat within intervals
(prose falls clearly); only Gemma-9B shows both. So each half of the sentence holds visibly in two of three
models, a different two. On held-out pools the slope replicates on the two Gemma models and not on Llama, yet
Llama is the panel with the largest visible divergence. The intervals drawn are per-condition intervals; the
claim is about the difference in slopes, whose interval is not shown. "mid" is the average over all interior
slots and the middle-ranked task of each pool is omitted; neither is stated.
Fix: caption: "the gap between list-like and prose-like tasks widens with later placement in all three models
(training pools, exploratory; held-out slope in Table 7 replicates on the Gemma models only)"; define "mid";
consider plotting the list-minus-prose difference by slot with its interval, which is the claim. Owner: assistant.

**M11. Table 4: 34 rows mixing three units in one column, with no unit in the header or caption, and ratio rows
that are not meaningful.** Advantages and closures are x0.001, "Share closed" and "Quotation share" are fractions,
and there are p-values; only the appendix body text says which. "Share closed" for Llama position is 0.31
[-1.86, 1.97] and the quotation share 0.27 [-1.88, 2.26]: ratios with a denominator indistinguishable from zero.
The caption says "eight one-sided tests per model" but the table shows three Holm p-values per model and tags
only S1, S3 and S4, so the reader cannot identify the eight or the "22 of 24". The labels S1, S3, S4 here collide
with S1-S5 in Table 7, which mean different statements.
Fix: split into (i) a registered-tests table: one row per test with estimate, interval, Holm p, pass/fail, all
eight; (ii) a secondary/post hoc table. Put units in row labels or group headers ("x0.001", "share"). Print
"n/a (advantage not distinguishable from zero)" for the two Llama ratios. Prefix statement labels by analysis
(O-S1, P-S1) or drop them. Report shares as percentages to match the text and Fig. 4. Owner: assistant.

### Minor

- **m1. Captions do not open with the finding.** Fig. 2 "What the probe forecasts better", Fig. 3 "Ordered
  relationships between instructions", Fig. 4 "The task advantage", Fig. 5 "Violation rate of ...", Table 1
  "Predicting individual violations ..." are topics. The scripts' docstrings state the finding well; move those
  sentences to the front (for example Fig. 2: "The probe forecasts every contextual shift better than the text
  baseline; a structure table removes most of the task-general positional advantage and none of the
  task-specific one.").
- **m2. Table 1 has gains but no levels.** A gain of .027 AUROC cannot be judged without the baseline's AUROC;
  the text gives levels only for the within-type, with-table case. Add a "text baseline" value per metric (one
  extra row per block or a parenthesised level), or a column pair "B2 / H2". Table 1 also drops the leading zero
  (.027) where every other table keeps it (0.77).
- **m3. Fig. 1 is not on page 1** (it is at the top of the right column of page 2; standard Part D asks for it on
  the first page). It can move by placing the float before the abstract's end or at the top of the introduction.
- **m4. Fig. 1 encodings.** The blue outline means "what changed" but is never explained, and the Position row has
  none (the moved item is the orange target, and the script suppresses the outline on X), so the one row where
  the change is hardest to spot has no cue. The orange fill is explained only as "target instruction X". The Task
  row starts further left, so T2 sits outside the "modified prompt" header. The secondary labels ("move the
  target") are about 6.5-7 pt, at the floor. The figure does not show the feature the whole of section 5.2 depends
  on: every list is posed with a pool's three tasks. Suggest a blue outline (or a small arrow) on X in the
  Position row, one caption clause for the colours, and a small "x 3 tasks" bracket.
- **m5. Names differ between design and results.** Fig. 1 "Companions: replace one in place"; text "companion
  replacement"; Fig. 3A and Table 4 "Swap after/before the target"; Table 4 "after-side swaps". Legends say
  "Llama / Gemma-2B / Gemma-9B", table headers "Llama-3.1-8B / Gemma-2-2B / Gemma-2-9B". Captions use B2/H2;
  Fig. 2 legend uses "text/probe". Pick one of each.
- **m6. Fig. 2B rows are not grouped.** Six rows alternate general/specific with equal spacing; the within-row
  model spacing (0.24) is close to the between-row spacing, so the panel reads as eighteen undifferentiated
  lines, especially in greyscale. Add a gap or faint band per factor, and consider ordering as three "general"
  rows then three "specific" rows, since the claim is general-shrinks / specific-stays.
- **m7. Fig. 2B caption states the position result only.** The appending and companion rows, half the panel, get
  only a status clause. Either say what they show (general advantage remains in most cells; specific clear only
  on Llama) or move them to Table 3 and enlarge the position rows.
- **m8. Fig. 3: adjacent panels on scales differing eightfold** (A 0-20, B/C 0-2.5) with the same "(x0.001)"
  suffix. They are different quantities, so not wrong, but A's label "Gain from append table" and B's "Closed"
  do not signal that. A unit-bearing label for each would help.
- **m9. Fig. 4A x axis starts at 35%.** Acceptable for a dot plot, but the two rows are shares of different wholes
  (real effect; probe's advantage) on one axis. Say so in the caption. Table 6 reports the same quantities as
  fractions (0.50), the figure and text as percentages.
- **m10. Table 5 intervals look wrong at a glance.** Several estimates sit at the edge of their interval (R3 Llama
  0.18 [0.15, 0.34]; R4 Llama 0.15 [0.13, 0.31]). The caption warns they are approximate; a reader will still
  take it as an error. Report the Holm p and decision per cell instead, or a bias-corrected interval. The
  unsupported cells (R2 and R5, Gemma-9B) are named in the caption but not marked in the table.
- **m11. Table 6 "as frozen" block** has shares above 1 and below 0 with no note that the measure is unbounded,
  and mixes "(B2 vs. H2)" in one block with "(with table)" in the next, so the frozen and corrected rows differ
  in two respects at once. P1-P3 are undefined labels. Table 7: S5 is in different units from S1-S4 and the
  caption does not say so; pass/fail is in the caption instead of the cells.
- **m12. Appendix float placement.** Tables 2-3 are referenced in Appendix C on p.11 and appear on p.12; Table 4 is
  referenced on p.11 and appears on p.13 (a page with four lines of text and half a page blank); Tables 5-7 are
  referenced on pp.11-12 and appear together on p.14, a float-only page with large gaps. Page 6 has stretched
  vertical space around heading 6.4.
- **m13. Table columns are left-aligned,** not aligned on the decimal point; negative values (Table 4 Llama
  "-0.06 [-0.26, 0.13]") shift the column. Use `S` columns or separate estimate and interval columns.
- **m14. Stale file:** `paper_acl/build/pages/page_15.png` (18:10) is left over from an earlier 15-page build; the
  PDF has 14 pages. Not in the snapshot; delete at the next render so nobody reviews it.

### Which exhibit earns its space least

Fig. 5. It is the only main-text figure on training pools, it is exploratory, it concerns one instruction type,
it illustrates a result (S5) that replicates held-out on two models while visually featuring the third, and its
caption claim is not uniformly visible (M10). Its content is three sentences of text that already exist
(lines 515-520) plus Table 7. If the column is needed, it is the first to go to the appendix. Runner-up: Fig. 3C,
which could be folded into 3B (M6). Conversely, something is missing: no exhibit shows behaviour itself
(violation rate against number of instructions or slot) or the predictors' absolute performance; Table 1 has
only differences (m2).

### Style consistency across exhibits (item 9)

Consistent: palette, sans-serif figure font, forest-plot idiom in Figs. 2-4, model order, booktabs, interval
format "est [lo, hi]", column order in every table. Inconsistent: open marker means "registered, before table" in
Fig. 2 but "prose-like task" in Fig. 5; grey connecting line only in Fig. 2 although Fig. 3B and 4B show
before/after quantities of the same kind; shares as % in figures and text, fractions in tables; leading zeros
(Table 1); model names (m5); status vocabulary ("registered", "frozen specification", "frozen analysis",
"secondary", "unadjusted", "post hoc", "exploratory") used without a stated mapping.

---

## Per-exhibit cold readings

For each: (1) what I took it to show before reading caption or script; (2) comparison with the caption's first
sentence and the script's takeaway; then notes on items 3-7 and 10.

### Figure 1 (p.2, single column)
1. Cold: four ways of editing a prompt made of a row of instructions, with X a highlighted item: move X, add an
   item at the end, replace a neighbour, change a T box in front. Blue outline = the new or changed element. I did
   not understand why the Position row has no blue outline, or what T1/T2 are until I saw "Task".
2. Caption first sentence "The four matched interventions" (topic); script takeaway "each intervention changes one
   thing ... attributed to that one thing". Match is good; this is the clearest exhibit.
3. The before/after comparison is adjacent and easy. 4. Orange and blue unexplained (m4). 5. Greyscale fine
   (letters carry it); smallest text at the floor. 6. n/a. 7. "illustrations, not dataset rows" is stated. 10. On
   p.2, first referenced on p.1 (m3).

### Figure 2 (p.5, double column)
1. Cold: three models; for three "list factors" something drops from a hollow point to a filled point with a bar
   (I first took hollow = text baseline and filled = probe, from the legend entry "text vs. probe"; only the
   second legend entry made me doubt it). "Error reduction" is positive everywhere. A thin Task strip has much
   larger values and no hollow points. Panel B: for "general" rows the hollow point is far right of the filled
   one; for "specific" rows they coincide. I could not tell from the figure what the hollow point was a
   measurement of in B.
2. Caption: "What the probe forecasts better". Script: (A) probe better on all four factors, table shrinks the
   advantage for three and not for task; (B) with the table, task-general positional advantage nearly vanishes,
   task-specific stays. After reading the caption the figure does show this, but my cold reading had the marker
   meaning wrong (M2) and missed that Task is the largest effect (M3).
3. The B comparison (line length, general vs specific) is visible for position; it is diluted by four further
   rows (m6, m7). 4. Open/filled explained in caption, grey line explained; why open has no interval is not;
   "x0.001" not explained (M4); model order not stated (M1). 5. Tick labels about 8 pt, fine; in greyscale the
   open markers of Llama and Gemma-9B are hard to tell apart. 6. Task on own scale (M3). 7. Status in caption
   only, and the registered mark is the weak one (M2). 10. One page after first reference; acceptable.

### Figure 3 (p.6, double column)
1. Cold: A: some "append table" helps a lot for "swap after the target" (most for Gemma-2B) and less, nothing or
   negative for "swap before"; Llama still clearly positive before. B: something is "closed", by different
   amounts, largest and most uncertain for Gemma-2B position; Llama position at zero. C: the same with smaller
   values, mostly near zero except Gemma-2B. I did not know what "closed" was a part of, or what "gain" was
   relative to.
2. Caption: "Ordered relationships between instructions". Script: (A) append table predicts after-side swaps
   far better than before-side; (B) ordered features close part of the task-general advantage, not on Llama for
   position; (C) without quotation closure is much smaller, near zero on Gemma-9B. Matches, except Llama in A
   (M5) and the missing denominator in B (M6).
3. A needs a subtraction; B-to-C needs cross-panel reading. 4. "Closed", "gain", "append table" need the caption;
   intervals named. 5. Readable; greyscale as M1. 6. Scales differ A vs B/C (m8); C under-uses its range by
   design. 7. Frozen/post hoc only in caption; failed cell unmarked (M9). 10. Top of p.6, first referenced p.5.

### Figure 4 (p.7, double column)
1. Cold: A: a "context-averaged share" is about 50% of "the real effect" in all models and 60-80% of "the
   probe's advantage"; the dashed line is 50%; Llama's second interval touches it. B: seven rows of "advantage
   removed"; single-instruction compliance removes most among single rows; then a block where "three natural
   properties" is about 30-55, "+ single-instruction compliance" is lower (which puzzled me: adding something
   removed less?), and "all four" is highest.
2. Caption: "The task advantage". Script: (A) half the effect but 60-80% of the advantage is context-averaged;
   (B) single-instruction compliance overlaps most and adds to the natural properties. Matches after the caption
   explains the "+" row (M8).
3. A's comparison (row 1 vs row 2 against the half line) is easy. 4. "half" labelled; separator explained;
   "+" row explained in caption only. 5. Readable; long y labels take a third of panel B's width. 6. A starts at
   35 (m9); B runs to -25 for one interval. 7. Post hoc noted in the last caption sentence; frozen failure absent
   (M9); P1 criterion vs interval (M7). 10. p.7, first referenced p.6.

### Figure 5 (p.8, single column)
1. Cold: per model, violation rate of a bullet-count instruction at first/mid/last slot for prose-like (hollow,
   dashed) and list-like (filled) tasks. Llama and Gemma-9B: list-like rises, prose-like flat or slightly down.
   Gemma-2B: prose-like falls steeply, list-like flat. So "the two kinds of task diverge with later placement",
   through different arms in different models.
2. Caption opens with a description and ends "Later placement helps prose-like tasks and hurts list-like ones".
   Script: same sentence. My cold reading is weaker than that (M10).
3. The claim is an interaction; the reader must compare two slopes and judge overlap of per-point intervals.
   4. Encodings in legend; "mid" undefined. 5. Good in greyscale (line style and fill carry it). 6. Shared y from
   0, fine. 7. "training pools ... exploratory" in caption only. 10. Same page as reference.

### Table 1 (p.4)
1. Cold: probe minus text baseline on three metrics, three models, two baselines; everything positive with
   intervals excluding zero; the second block is slightly smaller. No idea of the base level.
2. Caption: descriptive first sentence; says positive favours the probe, defines within-type AUROC and NLL, names
   registered vs post hoc. Clear. 3. The registered/post hoc comparison is vertical across blocks, three rows
   apart; acceptable. 7. Status in block headers: good, the best status labelling in the paper. Issues: m2, m13.
   A table is the right form.

### Table 2 (p.12)
Cold: the numbers behind Fig. 2A; Task roughly 5-10 times the others; table reduces the three list factors and
not Task. Caption says so and points to the figure. Clean. Would carry a baseline-error column (M4).

### Table 3 (p.12)
Cold: for each factor four rows (general/specific x without/with table). Rows are ordered general, specific,
general, specific, so the before/after pair for one component is two rows apart; ordering as general-before,
general-after, specific-before, specific-after would put compared values adjacent. Conflicts with Table 4 (B1).

### Table 4 (p.13)
Cold: could not tell units, which rows are tests, or how "Share closed" relates to the two rows above it without
arithmetic (closure / advantage; I checked 1.48 / 2.89 = 0.51). See M11, B1. The caption's first sentence is a
title.

### Table 5 (p.14)
Cold: six small positive rank correlations, 0.03-0.25. Row labels are cryptic without the appendix text
("Strength vs. ordering"). Intervals lopsided (m10). Caption gives the decision count, which is useful.

### Table 6 (p.14)
Cold: three blocks; the middle one has a failed Llama column; the third repeats it "corrected". The relation
between "Three natural" + "beyond them" and "All four" is clear here (0.33 + 0.23 = 0.56), clearer than in
Fig. 4B. Units mixed and marked row by row, which works better than Table 4. See m11.

### Table 7 (p.14)
Cold: five statements, mostly positive; which pass is only in the caption. S5 in other units. See m11.

---

## Values checked against source tables

All agree with the saved tables to the printed precision. Sources relative to the repository root.

| # | Exhibit | Cell | Shown | Source | Source value |
|---|---|---|---|---|---|
| 1 | Fig. 2A / Table 2 | Position, registered, Llama | 2.00 [1.50, 2.53] | results/k10_paper/test/tables/eval2_position_skill.csv (macro, dmse_#2) | 2.0048 [1.4959, 2.5255] |
| 2 | same | Position, registered, Gemma-2B | 4.56 [4.10, 5.03] | same | 4.5631 [4.1009, 5.0280] |
| 3 | same | Position, registered, Gemma-9B | 2.44 [1.89, 2.99] | same | 2.4387 [1.8877, 2.9943] |
| 4 | same | Position, with table, all three | 1.49 / 1.25 / 0.86 | results/k10_paper/explain/registered_tbl/test/tables/eval2_position_skill.csv | 1.4929 / 1.2537 / 0.8650 |
| 5 | same | Task, registered, all three | 13.63 / 10.37 / 13.30 | results/k10_paper/test/tables/eval2_task_skill.csv | 13.633 / 10.371 / 13.304 |
| 6 | same | Appending, with table, all three | 0.93 / 0.53 / 0.51 | registered_tbl/.../eval2_append_skill.csv | 0.9277 / 0.5324 / 0.5131 |
| 7 | Table 1 | AUROC gain, registered, Llama | .027 [.021, .033] | results/k10_paper/test/tables/eval1_contrasts.csv (#2) | 0.02693 [0.02106, 0.03321] |
| 8 | Table 1 | NLL reduction, registered, Llama | .033 [.026, .041] | same | 0.03304 [0.02582, 0.04070] |
| 9 | Table 1 | AUROC gain and NLL, registered, Gemma-2B | .022 [.016, .027]; .032 [.026, .039] | same | 0.02166 [0.01647, 0.02721]; 0.03245 [0.02610, 0.03875] |
| 10 | Fig. 2B / Table 3 | Position general, B2 vs H2, Llama | 0.77 [0.38, 1.21] | pilots/results_page_v2/tables/explain_l1_test.csv (advantage_general_x1e3\|reg, all) | 0.7750 [0.3769, 1.2068] |
| 11 | same | Position general, with table, Llama | 0.05 [-0.20, 0.29] | same (\|tbl) | 0.0472 [-0.2024, 0.2890] |
| 12 | same | Position specific, reg and tbl, Llama | 1.36; 1.36 [0.89, 1.84] | same | 1.3610; 1.3568 [0.8881, 1.8402] |
| 13 | same | Position general, reg and tbl, Gemma-2B | 1.94; 0.44 | same | 1.9402; 0.4372 |
| 14 | same | Position general and specific, tbl, Gemma-9B | 0.19 [0.03, 0.35]; 0.38 [0.12, 0.69] | same | 0.1879 [0.0275, 0.3476]; 0.3810 [0.1202, 0.6933] |
| 15 | same | Companions general, reg and tbl, Gemma-2B | 3.00; 1.46 | same | 2.9987; 1.4610 |
| 16 | Fig. 3A / Table 4 | After-side gain, all three | 7.03 / 15.90 / 7.51 | pilots/behaviour_factors/tables/heldout_summary_test.csv | 7.026 / 15.896 / 7.508 |
| 17 | same | Before-side gain, all three | 3.05 / 0.50 / -5.91 | same | 3.051 / 0.496 / -5.907 |
| 18 | Table 4 | After minus before (S3), all three | 3.98 / 15.40 / 13.42 | same | 3.975 / 15.400 / 13.416 |
| 19 | Fig. 3B / Table 4 | Position closure (S1), Llama | 0.10 [-0.13, 0.38]; Holm p 0.375 | same | 0.1011 [-0.1296, 0.3816]; 0.3746 |
| 20 | Table 4 | Position task-general advantage, all three | 0.32 / 2.89 / 0.71 | same | 0.3248 / 2.8938 / 0.7116 |
| 21 | Table 4 | Position, text and probe own gain, Llama | 0.04; -0.06 | same | 0.0402; -0.0608 |
| 22 | Fig. 3C / Table 4 | Position closure without quotation, Llama | 0.08 [-0.10, 0.29] | pilots/behaviour_factors/tables/diag_bytype_test.csv | 0.0818 [-0.0995, 0.2856] |
| 23 | Table 4 | Quotation share of closure, Llama, position and appending | 0.27; 0.31 [0.03, 0.56] | same | 0.2718; 0.3122 [0.0279, 0.5608] |
| 24 | Fig. 4A / Table 6 | Share of the real effect, Llama | 0.50 [0.44, 0.54] | pilots/results_page_v2/tables/explain_b2_test_tbl.csv (persistent, share_of_signal) | 0.4962 [0.4433, 0.5397] |
| 25 | same | Share of the advantage, Llama, with table; registered pair | 0.60 [0.48, 0.69]; 0.59 [0.47, 0.69] | explain_b2_test_tbl.csv; explain_b2_test.csv (share_of_edge) | 0.5958 [0.4792, 0.6944]; 0.5892 [0.4738, 0.6857] |
| 26 | Fig. 4B / Table 6 | Llama, corrected: length, organization, propensity, single | 0.01 / 0.11 / 0.23 / 0.46 | pilots/results_page_v2/tables/explain_g_test_corrected_tbl.csv (persistent; L, F, N, S) | 0.0138 / 0.1103 / 0.2270 / 0.4601 |
| 27 | same | Llama: three natural; single beyond; all four | 0.33 [0.13, 0.58]; 0.23 [0.05, 0.41]; 0.56 [0.43, 0.72] | same (L+F+N; S_beyond_other_three; L+F+N+S) | 0.3269 [0.1345, 0.5774]; 0.2298 [0.0462, 0.4097]; 0.5567 [0.4340, 0.7180] |
| 28 | Fig. 5 | Llama prose-like: first, mid, last | 20.9, 18.9, 17.2 (read off; text 21 -> 17) | pilots/results_page_v2/tables/explain_org_train.csv (profile, rank 1) | 20.95 [16.0, 26.2]; 18.91; 17.24 [13.2, 21.7] |
| 29 | Fig. 5 | Llama list-like: first, mid, last | 23.9, 33.5, 36.8 (text 24 -> 37) | same (rank 3) | 23.87 [18.0, 30.4]; 33.52; 36.83 [28.3, 46.0] |

Derived checks: Table 4 "Share closed" Gemma-2B position 0.51 = 1.48 / 2.89; closure = text gain minus probe
gain (Gemma-2B position 2.35 - 0.87 = 1.48); Table 6 0.33 + 0.23 = 0.56 (Llama); Table 3 split reproduces from
`advantage_total` and `advantage_avg` (Llama position: 1.5 x (2.136 - 1.229) = 1.361; 1.229 - 0.5 x 0.907 = 0.775).
Fig. 3C is a re-averaged closure over the non-quotation target types, not panel B minus the quotation
contribution (Llama position: (0.1011 - 0.0275) x 10/9 = 0.0818); the caption's "same closure without quotation
targets" is accurate.

No transcription error was found. The problems are in what is compared, labelled and marked, not in the numbers.
