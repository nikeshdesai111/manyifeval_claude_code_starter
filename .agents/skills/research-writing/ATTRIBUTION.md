# Attribution and how this skill was built

## Foundation: Orchestra Research, `ml-paper-writing`

Source: https://github.com/Orchestra-Research/AI-Research-SKILLs, directory `20-ml-paper-writing/ml-paper-writing`
(SKILL.md v1.2.0 and `references/`), commit `773a52944ba4747a18bd4ae9ade53fff041adcbc` (2026-06-15), reviewed
2026-12-02 in an isolated scratch directory. No code from it was executed or installed. It contains no executable
scripts; its markdown suggests installing an MCP server with `npx` and Python packages with `pip`, neither of which
this skill adopts.

This skill adapts ideas from it (it does not reproduce its text):

| Orchestra guidance | Here |
|---|---|
| Never hallucinate citations; fetch BibTeX programmatically; verify the cited claim; mark failures as placeholders | kept and extended (`references/verification.md` §3) with project traps and a claim ledger for numbers too |
| Narrative principle (one clear contribution; What / Why / So What, after Nanda) | kept in spirit (`references/sections.md`, "The narrative first"), made a Planning-mode discussion rather than something Claude fixes alone |
| Gopen & Swan reader-expectation principles; Perez micro-tips; Lipton and Steinhardt on precision and consistent terminology | kept, rewritten with project examples (`WRITING_STYLE.md` §2–3); the stress-position example was replaced |
| Abstract formula (Farquhar), intro length, contribution bullets | kept as a flexible shape, not a formula (`references/sections.md`) |
| Experiments: state what claim each supports; error bars with method | expanded into results-as-argument guidance and a statistics-in-prose reference |
| Limitations required; honesty helps | kept; added how to state limitations without undermining claims |
| Conference checklist and reviewer criteria | replaced with NeurIPS 2026 requirements checked against the official pages on 2026-12-02 (`references/review_protocol.md` §F) |

Changed or removed, and why:
- **"Deliver a complete first draft proactively; don't block on feedback."** Removed. This project separates
  Planning (user decides narrative, contributions, placement) from Writing (within approved decisions).
- **"Avoid incremental vocabulary (combine, extend); prefer develop, propose, introduce."** Removed: it trains
  novelty inflation. Here the verb matches what was done.
- **"Eliminate hedging; delete may/can."** Replaced by calibrated hedging (`WRITING_STYLE.md` §4): hedge once where
  the uncertainty is, never stack, never hedge what is well supported.
- **Unsourced statistics** (a 40% citation error rate; percentages of reviewers who read each section) — not carried
  over.
- **Exa MCP installation, LaTeX template workflows, venue-conversion tables, "cite this library in your
  acknowledgements"** — out of scope or inappropriate for this paper.
- **Generic figure advice** — delegated to the project's `scientific-figures` skill.

What is new here and not in the foundation: the three-mode collaboration boundary; the section brief and the
10-step workflow; project-specific scientific communication (`references/project_science.md`); statistics in prose
aligned with the figure skill; anti-AI-prose patterns; text–figure integration; newcomer and reviewer review
protocols; lessons from 14 papers (`references/exemplars.md`); `scripts/draft_check.py`.

### License of the foundation

```
MIT License

Copyright (c) 2025 Claude AI Research Skills Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Other sources

- Writing guidance cited through the foundation: G. Gopen & J. Swan, "The Science of Scientific Writing",
  *American Scientist* (1990); N. Nanda, "Highly opinionated advice on how to write ML papers" (Alignment Forum);
  S. Farquhar, "How to write ML papers" (2024); Z. Lipton, "Heuristics for scientific writing" (2018); E. Perez,
  "Easy paper writing tips"; J. Steinhardt's writing advice. Ideas paraphrased, no text reproduced.
- NeurIPS 2026 Reviewer Guidelines, Paper Checklist and Main Track Handbook (neurips.cc), read 2026-12-02;
  requirements paraphrased.
- The 14 papers in `references/exemplars.md`, read from arXiv; analysed, paraphrased, not quoted beyond short
  phrases.
- Project sources: `report/neurips_draft/CRITIQUE_2026-11-24.md`, `results/k10_paper/STATISTICAL_REVIEW_2026-12-01.md`,
  `pilots/results_page_v2/METHODS_EXPLAINED.md`, `pilots/results_page_v2/placement_audit/PLACEMENT_AUDIT.md`, the
  frozen specifications, and the `scientific-figures` skill.
