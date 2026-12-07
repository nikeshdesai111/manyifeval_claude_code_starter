# Author decisions and open issues (2026-12-06, first compiled draft)

## Scientific decisions (yours)

0. **Registered comparisons that the draft does not report.** The specification registered before the held-out
   pools were opened names B1 to H1 and two attention-based comparisons as primary, beside B2 to H2. On the registered
   metric (NLL) the attention predictor beats the probe on Llama and Gemma-9B (`eval1_contrasts.csv`, #4). Attention
   was removed by your decision of 2026-12-02, after held-out results were seen. A paper that calls B2 to H2
   "registered" and omits the rest is open to a selective-reporting objection under the ACL ethics policy.
   *Options:* (a) report the full registered family in an appendix table and say in one sentence why the paper
   studies the hidden-state probe; (b) keep them out and drop the word "registered". *Recommendation:* (a). The draft
   carries a TODO in Section 3.2 and a corrected Limitations sentence.
1. **The held-out task-general / task-specific split was not weighted as its specification says.** `explain_l1.py`
   restricts held-out contrasts to the original chain lists but keeps the full-design weights, so lists of nine and
   ten instructions carry most of the weight; `bf_reg_build.py` recomputes the weights. That is why the task-general
   advantage is 0.77 / 1.94 / 0.78 in Table 3 and 0.32 / 2.89 / 0.71 in Table 4 (all nine cells differ; training
   pools agree). Found by the independent scientific reviewer from the code and saved by-count rows; I confirmed the
   code difference, not the arithmetic. Figure 2B, Table 3 and S1 to S4 are affected. *Options:* (a) rerun with
   recomputed weights as a logged, post-hoc correction and report both; (b) keep the as-run values and describe the
   weighting. *Recommendation:* (a). The draft currently does (b) with a TODO. I ran nothing.
1b. **Llama and position.** The draft now states that the ordered account does not hold for position on Llama
   (advantage present on the full design, closure not).
2. **Abstract wording changed from your text** in three places because the evidence is narrower: "major explanation"
   became a range with "unevenly across models"; "explained by" became "overlaps with"; the last sentence no longer
   says "establish" or "preventing". Restore your wording if you judge the evidence supports it.
3. **Behavioural-reference result:** the main text and Figure 4B lead with the post-hoc corrected scaling and state the
   frozen result (failed on Llama) in the same paragraph and in Table 6. Alternative: lead with the frozen result.
4. **Which predictor pair leads.** The draft follows your plan: table-augmented pair for headline numbers, registered
   pair beside it. A reviewer may ask why a post-hoc baseline is primary; the text says so in Section 3.2 and
   Limitations.
5. **Cross-model control and independent validation** are boxed placeholders. Their space (plan: 0.95 page) is not
   available without cuts; proposed cuts are in EXHIBIT_PLAN.md. The abstract and discussion do not yet carry the
   cross-model qualification, because no held-out result exists.
6. **AI-assistance disclosure.** The assistant drafted the full text from your plan. Whether that degree of drafting
   is acceptable under the ACL policy, and the disclosure wording (proposed in Acknowledgments, marked TODO), are yours.

## Editorial decisions made without asking

- Working title: "Anticipating Instruction Violations Before Generation: What Hidden-State Probes Predict Beyond the
  Prompt Text". Replace freely.
- Workspace `paper_acl/`; `paper/` untouched (its `refs.bib` was copied, not edited).
- Section structure: Evaluation 1, Evaluation 2 with the first split, instruction relationships, task effects
  (including task-specific position), two reserved sections, discussion.
- Figures 2 and 3 of the plan merged; strength-ordering analysis reduced to one paragraph and an appendix table;
  adaptability analysis reduced to one appendix paragraph; cross-factor transfer and closure kept in the main text.
- Figures restyled to the earlier paper figures' look at your request.
- Units written as "x0.001" in figures and tables to keep all text above 6.5 pt.

## Unresolved or unverified

- TODOs in the PDF: registered family (item 0), weighting (item 1) and the disclosure (item 6). `check_tex.py --final` will fail until
  they are resolved.
- Citations: 22 keys cited; all entries were previously verified to exist (`paper/CITATION_MAP.md`), but several
  lack a DOI or URL in the BibTeX, including two cited ones (heo2025know, orgad2025llms). The citation verifier's
  report lists what to add.
- Holm (1979) is not in `refs.bib` (could not be verified earlier); the Holm adjustment is named without a citation.
- Layer indices (16 / 27 / 21) are not stated in the paper; confirm the indexing convention before adding them.
- Not yet written: Responsible NLP checklist answers (`CHECKLIST_DRAFT.md`), compute budget, licences, per-type
  results, calibration, B1/H1 results, full transfer matrix, short-list reference detail. All are appendix material.
- The plan lives outside the repository.
- Review round 1 is summarized in `reviews/round1_summary.md`; the revised draft has had no second independent round.
- More than twenty frozen specifications were run on the held-out pools; the paper reports four and does not yet list the rest.
- Figure 5 moved to the appendix after the figure review.
- Nothing is committed.
