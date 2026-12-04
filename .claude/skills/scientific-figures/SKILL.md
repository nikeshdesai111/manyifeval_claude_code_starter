---
name: scientific-figures
description: Design, critique and produce figures for the K10 / ManyIFEval paper as scientific communication problems, not plotting tasks - understand the experiment and its statistics, name the finding and the comparisons the reader must make, weigh genuinely different representations, then build reproducible Matplotlib or TikZ figures under the project's design and statistics conventions and inspect them at print size. Use for any paper figure, figure redesign, figure critique, methodology diagram, or decision between a figure and a table. Not for quick exploratory plots or the results web page.
---

# Scientific figures for the K10 paper

A figure exists to let a reader see a finding and judge how much to believe it. Appearance serves that; it never
substitutes for it. Every rule here applies unless the user decides otherwise for a specific figure.

Companion documents (read the relevant ones before any work):

| File | Governs |
|---|---|
| `FIGURE_DESIGN.md` | visual identity: sizes, type, colours, marks, notation, export |
| `FIGURE_STATISTICS.md` | how our statistics are shown: intervals, resampling unit, paired comparisons, multiplicity, exploratory vs pre-specified, provenance |
| `FIGURE_PLAN.md` (project root of the paper, written with the user) | approved decisions: which findings, which figures, main text vs appendix |
| `references/exemplars.md` | what excellent ML papers do, with the principle behind each choice |
| `references/chart_selection.md` | scientific question → candidate representations and their trade-offs |
| `references/diagrams.md` | methodology and design diagrams |
| `references/review_protocol.md` | the cold-reader critique and the automated checks |
| `assets/figkit.py` | style, colours, sizes and a few flexible helpers |
| `scripts/check_figure.py`, `scripts/palette_audit.py` | automated validation |
| `templates/` | starting points for a data figure and a diagram |
| `.claude/skills/research-writing/` | the paper's prose: shared terminology and notation (`references/project_science.md` §1–2), statistics in text, how text, captions and figures divide the work (`references/figures_and_text.md`) |

**Collaboration boundary.** Exercise strong independent judgement about *how* to show a finding, and say so plainly
when the user's suggestion is weaker than an alternative. Decisions about *which* findings to emphasise, which figures
enter the paper, and main text vs appendix are the user's, recorded in `FIGURE_PLAN.md`. Never edit the paper or
regenerate approved figures without being asked.

## 1. Principles

1. **Science first.** A figure answers one question about the evidence. If you cannot state the question and the
   answer in one sentence each, you are not ready to draw.
2. **Show the comparison the claim rests on.** If the claim is "H2 beats B2", plot the *paired difference* with its
   interval, not two bars the reader must subtract by eye. Put compared things on a common axis, adjacent.
3. **Magnitude, not just existence.** Express effects in interpretable units (percentage points of violation
   probability, share of noise-free variance) and against a meaningful reference (zero, chance, a random ordering,
   an oracle, the closed-book or no-change condition). A reference line often carries the message
   (`references/exemplars.md`, *Lost in the Middle* Fig. 1).
4. **Uncertainty is part of the result.** Every estimate shows its interval, named by type and resampling unit
   (`FIGURE_STATISTICS.md`). Spread across items is not uncertainty of the mean; show whichever the claim is about,
   and say which.
5. **Make the design visible.** The reader should see what was manipulated. Link the manipulation to the outcome
   (FormatSpread Fig. 1 attaches the actual prompt variants to their accuracy dots); carry the same notation and
   colour meaning from the method diagram into the result panels (CCS Fig. 1).
6. **Preserve what matters, remove what doesn't.** Keep heterogeneity, exceptions and per-model differences when they
   are part of the finding; aggregate only when the aggregate is the finding and say what was averaged. Remove
   decoration, redundant encodings, and anything the caption must apologise for.
7. **Honest encodings.** Bars start at zero; position encodings may not, but show context. Common limits across
   panels the reader compares. Sorting, normalising and filtering are allowed and often clarifying (ITI sorts heads
   within layers) but are stated in the caption.
8. **One identity per thing.** A model, predictor, split or condition keeps its colour, marker, line style and name in
   every figure and table (`FIGURE_DESIGN.md`). Never re-map colours between panels.
9. **Reproducible and verifiable.** Every number on a figure is computed in the figure script from a saved table under
   version control. No typed numbers. The script asserts the takeaway; if the data stop supporting it, the script
   fails and you tell the user.
10. **Readable at print size.** Judge the figure at its printed width (5.5 in or 2.65 in), not on a monitor zoomed in.

## 2. When to use the comparative workflow

Use the full workflow (§3) for figures that carry a main claim, any redesign, and any figure the user flags as
important. Use the short path (understand → draw → check) when a conventional representation is clearly right, e.g.
a single forest plot of six already-defined contrasts. Do not invent alternatives for their own sake: an alternative
must differ in what the reader can compare, not just in styling. Say which path you are taking and why.

## 3. Comparative design workflow

### Step 1 — Understand the experiment and verify the data
- Read the analysis code that produced the numbers, the frozen specification, and the source table. Know: the unit
  of observation, the resampling unit, the estimand, the contrast, the weights, the interval method, the multiplicity
  family, and whether the analysis was pre-specified (`FIGURE_STATISTICS.md`).
- Load the table, print its structure, check row counts, missing cells, ranges and that point estimates sit inside
  their intervals. Reconcile at least one number against the results page or the ledger. Any discrepancy stops the
  work until resolved.

### Step 2 — Establish what the figure must communicate
Write, before any code:

| Item | Content |
|---|---|
| Question | the scientific question in one sentence |
| Finding | the answer, with its main number and interval |
| Reader's comparisons | the specific comparisons the reader must make to see the finding (e.g. "H2 vs B2 within each model", "test vs train", "last slot vs middle") |
| Context needed | references, baselines, uncertainty, n, what is held fixed, exceptions that qualify the finding |
| Status | pre-specified / exploratory (train-replicated) / descriptive |
| Audience path | where the figure sits in the argument and what the reader already knows at that point |

### Step 3 — Develop two or three genuinely different concepts (when warranted)
Concepts differ in **what is placed next to what**: the encoding (position vs length vs colour), the unit shown
(raw levels vs paired differences vs normalised effect), the aggregation (pooled vs per type vs per model), the panel
arrangement (small multiples vs overlay vs aligned stacked panels), or the medium (figure vs table vs diagram vs a
hybrid). Use `references/chart_selection.md` as a starting map, not a menu to pick from.

### Step 4 — Evaluate each concept
Score each against the reader questions (write the reasoning, briefly):
- How fast does the main finding register (target: under 5 seconds for a main-text figure)?
- Are the comparisons that matter adjacent and on a common scale?
- Is the magnitude interpretable, against a meaningful reference?
- Is the link between the design and the plotted quantity obvious?
- Are uncertainty, variation and qualifying exceptions preserved?
- Would a different normalisation, aggregation, ordering or arrangement be clearer?
- Would a table, a diagram, or a figure + table pair communicate this better?
- Is anything redundant, distracting, or hard to decode (legends that need lookups, rotated labels, dual axes)?
- Does any simplification distort or hide evidence?

### Step 5 — Recommend
State the recommended concept, why it beats the others for this question, and what it gives up. If the user's
current figure or suggestion is weaker, say so directly with the reason. Main-text vs appendix placement is a
recommendation only; the decision goes in `FIGURE_PLAN.md`.

### Step 6 — Generate candidates when useful
Render the leading concepts as quick drafts only when the choice depends on seeing them (density, label fit,
readability of overlays). Drafts go to the scratchpad, never over approved outputs.

### Step 7 — Build and inspect at publication size
Build from `templates/figure_template.py` with `assets/figkit.py`. Export PDF + PNG at the exact printed size. Run
`scripts/check_figure.py`. Then **look at the PNG at its printed size** (pixel width / 300 = inches). Automated checks
miss real collisions (the Paper Figure skill's own example has a reference line through its value labels).

### Step 8 — Cold-reader critique
Follow `references/review_protocol.md`: describe the figure as a reader who has read only the abstract and the
caption would, list what they would conclude, where they would hesitate, and what they might misread. Compare that
with the intended finding.

### Step 9 — Revise
Fix every mismatch from Step 8 and every check failure. Repeat 7–9 until the figure is accurate, intuitive and
polished. Report what changed, what was traded off, and any `[TODO]` that needs the user.

## 4. Choosing the medium

| Situation | Prefer |
|---|---|
| Reader needs exact values for many cells and no pattern to see | table |
| One or two contrasts per model, with intervals | forest/dot plot of the contrasts (or a compact table if the figure would be mostly empty) |
| A pattern across an ordered variable (k, slot, step) | line or dot sequence with interval band, small multiples per model if lines overlap |
| Agreement or difference between models on many items | model-vs-model scatter with the identity line (not a regression line) |
| An effect and its explanation | aligned stacked panels sharing the x axis (effect above, explanatory variable below) |
| A manipulation and its consequence | hybrid: the manipulated objects drawn on the outcome axis |
| The method or design | diagram, notation identical to the text; colour meanings reused in the data panels |
| Many related findings | one figure per claim, unless panels answer parts of one question; then share axes and identity |

## 5. Non-negotiables
- Numbers from saved tables only; assert the takeaway in code.
- Intervals named (type, level, resampling unit) in every caption; corrected vs pointwise significance stated.
- Exploratory panels labelled as exploratory where the paper's convention requires (`FIGURE_STATISTICS.md`).
- No colour-only encodings of anything the reader must distinguish; pass `scripts/palette_audit.py`.
- Fonts embedded as TrueType (no Type 3); exact printed width; minimum text 5.5 pt at print size.
- No generative-image diagrams; diagrams are Matplotlib or TikZ code.
- Inspect the rendered PNG at print size before declaring a figure done.
