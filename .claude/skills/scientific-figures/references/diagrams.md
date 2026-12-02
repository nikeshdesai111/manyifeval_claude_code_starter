# Methodology and design diagrams

A diagram explains structure the reader cannot infer from a sentence: the experimental design, what is held fixed,
what each predictor sees, what is evaluated. It is drawn in code (Matplotlib, or TikZ in the LaTeX source), never
generated as an image.

## 1. Specify before drawing
Write a specification table in the script docstring (or the TikZ comment block) first:

| Element | Exact text | Group | Position (column, row) | Connects to | Style |
|---|---|---|---|---|---|
| prompt box | "Task: write a story about a lost key." | Prompt | (0, 0) | contrasts | neutral fill |
| ... | | | | | |

Every label is written exactly as it will appear; every arrow is listed with source, target, meaning and style.
This prevents the most common diagram failures: inconsistent terms, unexplained arrows, labels that drift from the text.

## 2. Content rules
- **Use a concrete instance** (one prompt, one rule set, one contrast) next to the abstract structure (CCS, Heo et al.).
- **Same notation as the paper** (B2, H2, *k*, "pts"); define every symbol once in the diagram or caption.
- **Introduce the colour and marker meanings the results reuse** (B open, H filled; model hues only if models appear).
- **Show what is held fixed and what varies** for each contrast; this is the core of our design.
- **Show the evaluation split** if generalisation matters (pools, train vs test).
- Under-braces or short captions under stages in plain language; the reader should be able to narrate the method
  from the diagram alone.
- Left-to-right for pipelines; grids for factorial structure; no decorative icons.

## 3. Layout and type
- Same family and sizes as data figures (7 pt text, 6 pt secondary, 8 pt bold section heads). Text never touches a
  box border: pad by at least 1 mm at print size.
- Fixed coordinate system in data units on an `ax` with `axis("off")`, sized to the printed width; boxes from a helper
  so padding is uniform. Check the PNG at print size: clipped borders and text overflow are the usual failures.
- Monospace (`DejaVu Sans Mono`) only for literal prompt text or rule orderings.

## 4. Matplotlib vs TikZ
| | Matplotlib | TikZ |
|---|---|---|
| Consistency with data figures | identical fonts, colours, export path | needs the colours re-declared in LaTeX |
| Mixing data panels into the diagram | easy (one figure) | harder (include a PDF) |
| Typesetting math | mathtext (good enough for B2, *k*, β) | full LaTeX |
| Editing by co-authors | Python | LaTeX |
Default: Matplotlib (`templates/diagram_template.py`). Use TikZ when the diagram is mainly math or must be edited in
the paper source.

## 5. Review
Run the cold-reader protocol (`review_protocol.md`) on diagrams too: can someone who has read only the abstract say
what is manipulated, what is predicted, by what, and how it is scored?
