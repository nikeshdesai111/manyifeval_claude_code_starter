# Responsible NLP checklist: draft answers

Answer "yes" only with a section reference that exists in the current PDF; "no" needs a justification.
Re-read the live checklist before submitting: https://aclrollingreview.org/responsibleNLPresearch

| Item | Answer | Section(s) or justification | Verified against PDF (date) |
|---|---|---|---|
| A1 Limitations | | | |
| A2 Potential risks | | | |
| B Used or created artifacts | | | |
| B1 Creators cited (version, URL) | | | |
| B2 Licences and terms | | | |
| B3 Intended use | | | |
| B4 Personal or offensive content checks | | | |
| B5 Artifact documentation (incl. language of the data) | | | |
| B6 Data statistics and splits | | | |
| C Computational experiments | | | |
| C1 Parameters, compute budget, infrastructure | | | |
| C2 Setup, hyperparameter search, chosen values | | | |
| C3 Descriptive statistics; single run vs aggregate | | | |
| C4 Packages, versions, settings | | | |
| D Human annotators or participants | | | |
| D1-D5 | | | |
| E1 AI assistants: use reported | | | |

## Finalization checklist (author, 2026-12-06): verify before submission

- [ ] AI-assistance disclosure: wording agreed, placed in Acknowledgments, consistent with `AI_USE_LOG.md` and ACL policy.
- [ ] Frozen-specification documentation: appendix table listing every specification run on the held-out pools (including those
      the paper does not use), with freeze time, hash and outcome.
- [ ] Holm (1979): verified BibTeX entry added and cited where the adjustment is named.
- [ ] Appendix figures recoloured to the main paper's semantic palette (teal / violet / grey) wherever they show the same quantities.
- [x] S2 (Gemma-2B) cites `explain_l1_test_reweighted_v2.csv` in text and appendix table (author, 2026-12-06).
- [ ] Research master claim C2.35 updated to the v2 table, or the difference noted there.
- [ ] Table 3 (cross-model; independent validation) filled from frozen held-out results only; space recovered from prose.
- [ ] Venue rules re-verified in the week before the deadline.
- [ ] Human checker-validation record supplied by the authors and written into Appendix A (currently a TODO).
- [ ] Release statement and compute budget supplied (Appendix "Reproducibility", currently a TODO).
- [ ] `\usepackage[review]{acl}` restored and author block removed for the anonymous submission.
- [ ] Table 2's manual column-spacing override removed or justified.
- [ ] Float placement fixed once the length is final (Figure 2 currently lands after its section).
