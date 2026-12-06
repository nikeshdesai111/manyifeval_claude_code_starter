# Figures and tables for an ACL paper

The design method (question, finding, comparisons, alternative concepts, cold-reader critique) and the visual
identity (colours, marks, statistics on figures) are in `.claude/skills/scientific-figures/`. Read its `SKILL.md`,
`FIGURE_DESIGN.md` and `FIGURE_STATISTICS.md`. This file adds the decisions that come before drawing, the ACL
page geometry, tables, and how exhibits are judged in the compiled paper.

An existing figure is evidence about what someone once thought worth showing. It is not a constraint. Start from
the claim, not from the figure.

## Part A - Decisions before anything is drawn

### A1. Does this claim need an exhibit at all?

| The claim rests on | Use |
|---|---|
| one to three numbers | a sentence, with interval and reference point |
| exact values the reader will look up or compare across a few rows and columns | a table |
| a pattern: trend, shape, interaction, distribution, ordering across many items | a figure |
| a design, a pipeline, a contrast between conditions | a diagram, or an example table showing real inputs |
| both a pattern and the exact values behind it | figure in the main text, table in the appendix |

An exhibit earns main-text space if a reader could not verify the claim from the sentence alone, or if it lets
the reader see the claim faster than reading it. A figure whose message is "these four numbers are similar" is a
sentence.

### A2. Does the existing exhibit support the argument as planned?

Check each against the claim it is assigned to in `EXHIBIT_PLAN.md`:
- Is the comparison the claim depends on directly visible (adjacent, same axis), or must the reader compute it?
- Is the reference the claim is made against (chance, baseline, no-change, noise ceiling) on the exhibit?
- Is the uncertainty shown the uncertainty of the quantity claimed (a paired difference needs the interval of
  the difference, not two overlapping bars)?
- Does it show the right population and status (held-out versus training, pre-specified versus exploratory)?
- Would a reader with only the caption state the intended finding?
- Does anything on it support a stronger reading than the text makes? Then either the text or the exhibit is wrong.

Outcomes: keep; restyle for ACL; redesign (same data, different comparison); replace (different quantity);
merge; demote to appendix; drop. Record the outcome and reason.

### A3. Would a new visualization do better?

Generate alternatives that differ in what is placed next to what: raw levels versus paired differences; pooled
versus small multiples by model; outcome against the manipulated variable versus against an explanatory
variable; the manipulated objects drawn on the outcome axis; a slope chart for before and after; a matrix when
both factors are categorical. Use `scientific-figures/references/chart_selection.md`. Choose by how fast and
how correctly a cold reader gets the finding, then by area.

### A4. Combine or separate?

Combine into one multi-panel figure when panels answer parts of one question, share an axis or an encoding, and
are read together (the effect and its explanation; the same analysis for each model). Give the panels a shared
axis, one legend, letters, and one caption that states the overall finding first. Keep separate when the claims
are made in different sections or the reader would compare nothing across them. A double-column figure with
three aligned panels usually costs less area than three single-column figures and reads better.

### A5. Main text or appendix?

Main text: exhibits that carry a claim in the abstract or contribution list; the design figure; anything a
reviewer needs to judge soundness. Appendix: full grids behind a main-text slice; per-item breakdowns;
robustness and sensitivity analyses whose result is stated in one main-text sentence; implementation tables.
Never appendix-only: the evidence for a main claim, the definition of the central manipulation, a result that
contradicts a main claim. Placement of a *finding* is the author's decision (Gate B); placement of supporting
detail is yours.

### A6. Showing a complex design

Prefer a concrete instance to an abstract flowchart: the actual prompt with the manipulated part marked; the two
conditions of a contrast side by side with the single difference highlighted; a small grid showing which cells
were sampled. Carry the diagram's labels, order and colours into the results figures so that the reader maps
design to data without a legend. Build diagrams in TikZ or Matplotlib (`scientific-figures/references/diagrams.md`);
no generated images.

### A7. Uncertainty and comparisons

- Plot the quantity the claim is about. For "A beats B", plot A minus B with its interval and a zero line.
- Intervals over the resampling unit that matches the design (groups, not prompts, when groups were sampled);
  the caption names type, level and unit.
- Many comparisons: a forest plot ordered by effect, or a compact table of estimates with intervals; mark what
  survives correction and say which correction.
- Spread across items is not uncertainty of the mean. Show whichever the claim concerns and label it.
- Exploratory panels are labelled in the panel or caption.

### A8. Density without loss of readability

Raise information per area by sharing axes, direct-labelling lines instead of legends, small multiples with
common scales, ordering categories by value, and removing ink that encodes nothing. Stop when text falls below
the size floor, when marks overlap, or when the reader needs the caption to decode the encoding. A dense figure
that takes fifteen seconds to read is worse than two that take five each.

## Part B - ACL geometry and standards

| Quantity | Value |
|---|---|
| Single column (`figure`, `table`) | 7.7 cm = 3.03 in |
| Double column (`figure*`, `table*`) | 16.0 cm = 6.30 in |
| Column height | 24.7 cm = 9.72 in; keep one float under about a third of it unless it is the paper's centrepiece |
| Body text / caption | 11 pt / 10 pt Times |

There is no intermediate width: a figure is one column or two. Build at the exact printed width and include it
with `\includegraphics[width=\columnwidth]` or `\textwidth` so that nothing is rescaled.

**Typography in figures.** ACLPUB asks for text in figures and tables to be the document text size "whenever
possible" and clearly readable on printed A4, and warns that abuse of small sizes can be desk rejected. Working
standard here: labels and legends 9 pt, tick labels 8 pt, nothing below 7 pt; one sans-serif family for all
figures (as in `FIGURE_DESIGN.md`), or Times to match the body if the author prefers; decide once. The NeurIPS
tokens in `scientific-figures/FIGURE_DESIGN.md` (7 pt base, 5.5 in width) are too small and too narrow for ACL:
import `scripts/acl_figure.py`, which applies the ACL sizes on top of `figkit` without changing that skill. Its
`save()` checks width, height and font embedding. Do not use the figure skill's `check_figure.py --width` for ACL
figures: it tests against the NeurIPS widths and will report a false failure.

**Colour and accessibility.** ACL requires that nothing depend on colour alone and encourages greyscale
readability. Keep the project palette and identities (`FIGURE_DESIGN.md`), add a second channel for every
distinction (marker shape, line style, fill, direct label), and check each figure in greyscale
(`render_pages.py --gray`) and under colour-vision simulation (`scientific-figures/scripts/palette_audit.py`).

**Visual hierarchy.** Data first: the marks carrying the claim are the darkest and heaviest elements. Reference
lines thin and grey. Axes light. One emphasis per figure. Panel titles state what the panel shows; the caption
states what it means.

**Labels and annotations.** Axis labels are words with units, not variable names. Direct labels beat legends.
Annotate the feature the caption names, at most one or two. Same names as the text and tables.

**Captions.** Below the exhibit. First sentence: the finding. Then: what is plotted, on what data and split,
what the marks and intervals are (type, level, unit), n, the status if exploratory, and how to read anything
non-obvious. A reader should understand the exhibit from the caption alone. Captions are 10 pt and count toward
the page; write them tight.

**Files.** Vector PDF with embedded TrueType fonts (no Type 3); raster only for images, at 300 dpi or more at
printed size. One script per figure in `figures_src/`, reading saved tables, asserting the takeaway, writing to
`latex/figures/`. No hand-edited outputs.

## Part C - Tables

Native LaTeX, never an image. Generated by script from saved tables (`scripts/table_from_csv.py` or a script in
`tables_src/`), written to `latex/tables/NAME.tex`, and included with `\input`.

- `booktabs` rules only (`\toprule`, `\midrule`, `\bottomrule`); no vertical rules; `\cmidrule` to group columns.
- Text left-aligned, numbers right-aligned or aligned on the decimal point, the same number of decimals within a
  column, units in the header.
- Rows ordered by the logic of the comparison (the claim's order), not alphabetically. Compared values adjacent.
- Intervals in the cell (`12.4 [9.8, 15.1]`) or in a neighbouring column; say which in the caption.
- Bold only with a stated rule (for example best per column among comparable rows, or estimates whose interval
  excludes zero), given in the caption. No bold by habit.
- Size: `\small` is the default for tables in this template; `\footnotesize` is the floor. No `\scriptsize`,
  `\tiny`, or `\resizebox` shrinking. If a table does not fit, it has too many columns for the claim: split it,
  transpose it, or move the full version to the appendix.
- Single column up to about five numeric columns; otherwise `table*`.
- A provenance comment at the top of the generated file: source path, script, date.

## Part D - Judging exhibits in the compiled paper

After every compile, render the pages and look (`review_protocol.md` Part C):
- Is each float on the page where it is first discussed, or the next?
- At 100% zoom on A4, can every label be read without effort? In greyscale?
- Do figure fonts look consistent with each other, and proportionate to the body text?
- Does the first page show Figure 1?
- Do adjacent exhibits use the same order, names and colours for the same things?
- Is any page mostly floats, or any column a thin strip of text between two floats?
- Does each caption's first sentence match what the eye sees first in the exhibit?

Fix placement by moving the float's source position or changing `[t]`/`[b]` preferences, by resizing the exhibit
at its source, or by rebalancing text. Not by negative space, shrunken captions or `[H]` forcing.
