# Text, figures, tables and captions as one argument

The figure skill (`.claude/skills/scientific-figures/`) decides how a finding is drawn. This file decides how the
text and the exhibits share the work. Terminology, notation, statistics and status labels are common to both
(`project_science.md` §1–2, `FIGURE_DESIGN.md` §7, `FIGURE_STATISTICS.md`); a change in one is made in both.

## 1. Choosing the medium

| The reader must… | Use |
|---|---|
| grasp a construction with several moving parts (subsets, orders, matched pairs, train/test by pool) | a design diagram plus one running example in the text |
| see a pattern over an ordered variable (*k*, slot, step) or across types | a figure |
| compare paired differences with intervals across models | a figure (dot/forest plot) |
| look up exact values for many cells | a table (appendix unless the main text needs the values) |
| follow a logical argument, a definition, a caveat or an interpretation | prose |
| believe one headline number | prose, with the number, interval and the exhibit that shows its context |

If a figure would need a paragraph to decode, the figure or the paragraph is wrong. If a paragraph lists more than
four numbers, consider a table.

## 2. Division of labour

- **The text** states the claim, says why it matters for the argument, gives the one or two numbers the claim rests
  on, and tells the reader what to look at ("the last slot is the riskiest at every *k* in every model, Figure 4B").
- **The figure** shows the pattern, its uncertainty and its exceptions — the evidence that the claim is not cherry
  picked.
- **The caption** lets a reader who skipped the text read the figure correctly: what is shown, encoding, statistics
  (estimand, interval, unit, pools, multiplicity, status) and the takeaway with its number. Captions may state
  conclusions; they must not state conclusions the text does not support.
- **The table** holds exact values; the text quotes the cell the claim needs.
- Never narrate a figure panel by panel; never repeat the caption in the text; never leave a figure unreferenced
  or referenced only as "see Figure 3".

## 3. Methodological diagrams

- The design figure should let a newcomer answer: what is a pool, what is a prompt, what varies in each of the four
  contrasts, what is held fixed, what each predictor reads, what is train and what is test. Use the same letters,
  rule names and colours as the text's running example and as the result figures.
- Introduce the diagram at the moment the reader first needs the concept, and let the text be shorter because of it
  (the text then states purposes and guarantees; the diagram shows the structure).

## 4. Consistency checks between text and exhibits

- The same term, symbol, predictor name, model order and unit in text, figure labels and caption.
- Every number in the text that also appears in a figure or table is identical.
- The status in the caption (pre-specified / exploratory) matches the text.
- Figure order follows first mention; main-text figures are each referenced from the paragraph that makes their
  claim.
- Placement of figures (main vs appendix) follows `paper/FIGURE_PLAN.md`; propose changes, do not make them.
