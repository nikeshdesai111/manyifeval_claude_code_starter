# Final consistency pass (2026-12-03)

Checked on the compiled `paper/latex/main.pdf` (text extracted from the PDF, including figure text) and its sources.

## Checked and consistent

- **Build:** no undefined citations or references, no overfull boxes, no BibTeX warnings; main text ends on page 9,
  references start page 10, appendix pages 13–25 (after the appendix figures were restored; Figures A1–A12, Tables A1–A13).
- **Terminology:** no "rule" in the paper text or figures (only "selection/tie rule" in the method sense);
  "instruction", "instruction type", B1/B2/H1/H2 used throughout.
- **References:** every "Figure", "Table", "Section" and "Appendix" mention points to an existing item (Figures 1–4,
  Table 1, Tables A1–A14, Sections 3–5 subsections, Appendices A, C–G).
- **Numbers across sections:** abstract, introduction, results, captions and appendix tables agree (74–87% → under
  4%; 12–18% fewer mis-ranked pairs within type; position 0.3–1.4% → 12–14%; task 2–8% → 15–26%; AUROC levels; NLL
  gains; factor sizes 24.9 / 32.1 / 27.6; last − middle 1.7 / 2.1 / 1.3 vs 1.71 / 2.07 / 1.30; cost per added
  instruction 1.8 / 2.4 / 1.4 vs 1.76 / 2.38 / 1.44; task interaction 18.9 / 22.0 / 21.1).
- **Status labels:** pre-specified, exploratory and descriptive results labelled in text, captions and appendix tables.

## Fixed in this pass

- §5.3 "H2 adds 4.5 to 10 points" → "4 to 10 points": 4.5 came from rounded levels; the exact paired gain (Table A7)
  is +4.4.
- §4.3 / §4.4 now name "Evaluation 1" and "Evaluation 2", matching the appendix table captions.
- Table A14 caption no longer refers to its own appendix section.

## Open (need a decision or later work)

1. Working title (`[Working title]` placeholder).
2. Caption for the contrast table in §3.2 (adding it needs about two lines; the main text has no slack).
3. Plain-text cross-references ("Figure 3", "Section 4.4") instead of `\ref`; numbering is correct now but will not
   update if sections move.
4. Appendix H TODOs: actual GPU-hours, release location and licence, model and dataset licences, AI-use wording.
5. Self-report baseline clause (review item M5), not added.
6. Units: figures use "pts" (figure-skill notation), text uses "points"; consistent within each, harmless, but can be
   unified.
7. NeurIPS paper checklist not yet written.
