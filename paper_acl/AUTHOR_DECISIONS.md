# Author decisions and open issues (revision 3, 2026-12-06: blueprint rewrite)

The previous version of this file is in `versions/v1_2026-12-06_six_figures/`.

## Decided by the author on 2026-12-06 (reconciliation report) and applied

1. Attention predictors: one accurate sentence in Evaluation 1 pointing to the full registered family (appendix table).
2. Formal terms "context-averaged" / "context-dependent"; no "direct / indirect" on the figure; the intuition is in prose.
3. Figure 2B uses the held-out original lists with corrected weights (consistent with Figure 3B); the difference from the full
   design and the post-hoc status of the weighting correction are stated in the caption and Appendix C.
4. Scoring-only bootstrap reruns for the rescaled Figure 2B components and the summed context-dependent component of Figure 4B
   (`tools/derive_fig2_components.py`, `tools/derive_fig4_components.py`; outputs in `derived/tables/`; logged in
   `results/k10_paper/prespec/CHANGES.md`). No fit, no change to any frozen file; every previously saved quantity reproduces.
5. Figure 4C compares like with like: the frozen result and its corrected counterpart are both for B2/H2; the bars are B2+T/H2+T.
6. Table 2 is internally coherent: one contrast set per row, the task row is the task-instruction effect. The registered task
   result is stated in the adjacent paragraph and in the registered-results table.
7. Task-specific positional results use the corrected weights; the as-run frozen values are given beside them.

## Traced at the author's request

- **Full-design appending discrepancy.** `pilots/results_page_v2/encompassing.py` builds the appending contrasts with
  `A = A[A.slot < A.k_before]`, i.e. it excludes the instruction that was last before the append; the registered endpoint
  (`src/mife/k10paper/ev/eval2.py: append`) scores every retained instruction. The exclusion also removes the one-to-two
  transition. Hence 1.14 / 0.50 / 0.44 (Table 2, +T) against 0.93 / 0.53 / 0.51 (registered contrasts, +T). Position and
  companion contrast sets are identical in the two. I confirmed the code difference; I did not recompute the registered
  endpoint with the exclusion to reproduce the number.

## Decided by the author later on 2026-12-06 and applied

- Figure 2's three lettered regions (A concept; B behaviour and coverage of the original B2/H2; C advantage before and after T)
  are intentional and approved.
- Predictor pairs: Part I starts from B2/H2 and uses T as a diagnostic; Part II keeps B2+T/H2+T as primary (Figure 4B), with an
  explicit transition paragraph and compatible estimates (task-instruction advantage 2.68 / 2.42 / 3.73 for B2/H2 against
  2.65 / 2.43 / 3.73 with T); the B2/H2 task decomposition is appendix Figure `figA_task_reg`. Table 1 labels both pairs. Table 2
  shows both pairs per effect on the same contrasts.
- Figure sizes are not to be reduced further; space is to come from redundant prose and secondary detail.
- Appendix palette, AI disclosure, frozen-specification list and the Holm citation stay on the finalization checklist
  (`CHECKLIST_DRAFT.md`).
- No further substantial rewrite until the author has reviewed the draft section by section.

## Cross-model control incorporated (2026-12-07; claim C4.9, master version 27)

- Section 6 is written from `pilots/behaviour_factors/tables/other_model_summary_test.csv` (frozen `PRESPEC_other_model`,
  22 held-out pools, original lists, registered trio = primary). Table 3 (`latex/tables/crossmodel.tex`) shows other-minus-text
  and own-minus-other for individual violations, the task-general and task-specific parts of the three list effects, and the
  context-averaged task-instruction effect; bold = supported after Holm. Appendix H has all twelve cells with intervals for the
  primary analysis, the structure-augmented trio and the full design (both secondary).
- Every qualitative statement of Section 6 is asserted in `tables_src/make_tables.py` against the saved table (the build fails
  if one stops holding). Seven prose quantities are new ledger entries (`xm*`).
- Abstract: the author's last sentence was replaced by "A probe on another model's hidden state recovers most of the advantage,
  which is therefore not specific to the generating model.", with five small trims elsewhere to stay under 200 words (197).
  Revert freely.
- Introduction, discussion and limitations updated; Section 7 and its reserved box are unchanged.
- **Page budget: main text is now 9.35 pages** (8.59 before this section, after the figure enlargements of the Codex pass).
  Nothing was shrunk or restructured.

## Substantial revision of 2026-12-07 (author's thirteen-point brief)

Applied: attention removed from the main narrative (scope statement in Section 3.2 and Appendix B; `supplementary/SCOPE_NOTE.md`);
predictor reproducibility table (generated from the fitted-model records); statistical appendix (Appendix C,
`latex/sections/S_statistics.tex`, estimators checked against `explain_l1.py`, `explain_nested.py`, `explain_b2.py`,
`encompassing.py`, `ev/stats.py`, `ev/eval1.py`, `bf_heldout.py`); exact-sample against corrected split on identical weights
(Table `splitcompare`, Appendix D.1); evidence tags [R]/[F]/[P]/[E] with one methods paragraph and an appendix table;
`supplementary/EVIDENCE_LEDGER.md`; Figure 3 rebuilt (behaviour, direct skill, transfer, closure with beyond-quotation markers);
Figure 4 gains the individual-reference panel; the held-out bullet-count figure is in the main text (Figure 5); calibration
table and reliability curves (slope and intercept newly computed from saved predictions, post hoc,
`tools/derive_calibration.py`); real prompt example; reproducibility appendix; discussion rewritten.

Findings the author should know:
- **Two readings of the first decomposition depend on its estimator** (Appendix D.1): the size of the task-specific share
  (half or more corrected; a third to under a half exact) and Llama's position (exact split: a reliable task-averaged advantage
  0.68 [0.19, 1.26] before the table and 0.42 [0.23, 0.63] after it; corrected: 0.32 [-0.10, 0.84] and 0.06 [-0.16, 0.28]).
  The main text states both in one sentence. Everything about the task-specific advantage is identical under both estimators.
- **Human validation of the checkers is not documented anywhere in the repository or the difficulty worktree.** The appendix has a
  visible TODO naming what is needed (sample, selection, criteria, annotators, agreement per type, failure cases).
- **Calibration**: both predictors are close to calibrated (ECE 0.012-0.027; slopes 0.89-1.00); the probe's gain is discrimination.
- **Predictor selection**: penalties sit at or near the top of the tested grid (prompt 1e6-1e7, instruction 1e7); the recipe's
  boundary rule extended the grid once. Worth one sentence in a final version if a reviewer asks whether heads are over-regularised.

## Open decisions for the author

A. (Decided 2026-12-06: cite the rerun.) S2 for Gemma-2B is now 0.34 [0.16, 0.53], from
   `explain_l1_test_reweighted_v2.csv`; the appendix position table reads `explain_pos_spec_summary_test_reweighted_v2.csv`
   (`tools/pos_spec_summary_v2.py`; only that one estimate differs, every Holm decision is identical). The cause of the original
   mismatch is still unidentified, and `explain_p12_test_reweighted.csv` was not re-examined. The research master's claim C2.35
   still points at the original table; updating it belongs to the research-master thread.
B. **Page length.** Main text is 8.15 pages after Table 2 gained four rows and Part II gained its transition paragraph. Figures
   were not touched. Options that recover space without touching Figures 2-4 are listed in the revision report.
C. **Title.** Unchanged working title.

## Scientific points the author should check in the text

- §5.1.1 states the residual positional advantage is "mostly task-specific ... clearly on Llama and Gemma-2B, while on
  Gemma-9B the interval includes zero" (corrected weights). As run, the frozen S1 and S2 held in all three models.
- §5.1.2's ordering-skill sentence (22/18/27% against 84/85/92%) is training pools, B2/H2, fold-respecting estimator; the text
  says quotation targets dominate it on the Gemma models. No held-out or +T version of this share exists.
- §5.2.2 leads with the corrected (post hoc) sequential shares and gives the frozen failure in the same paragraph and on the
  figure.
- Evaluation 1 says the attention predictor "does better than the probe on Llama and Gemma-9B and as well on Gemma-2B"
  (registered NLL; `eval1_contrasts.csv`, comparison #4: 0.008 [0.001, 0.014], 0.001 [-0.008, 0.011], 0.015 [0.006, 0.026]).

## Unresolved or unverified (carried over)

- Holm (1979) has no verified entry in `refs.bib`; cited by name only.
- Several BibTeX entries lack a DOI or URL (`reviews/round1_citations.md`).
- Layer indices are not stated in the paper.
- Responsible NLP checklist, compute budget, licences, per-type results and calibration are not written.
- No independent review round has been run on this revision.
- Nothing is committed.

## Open after revision 5 (2026-12-07T07:14Z)
- Table 2 was made compact (original predictors only; +T rows in appendix Table overviewfull). The author approved the
  figures without choosing explicitly on this; revert by inputting tables/overview_full in the main text if preferred.
- K-Dense scientific-visualization skill (installed at .claude/skills/scientific-visualization) asks to be cited if it
  materially contributed; no citation added. Author's call.
- Independent validation needs about 0.4-0.8 page; 0.32 page is free. Candidates for a further cut: Section 5.2.3 to
  the appendix with one sentence kept; related work.
- Still required from the authors: checker-validation documentation, compute, release plan, acknowledgments; switch
  main.tex to [review] before submission.
- Final independent (subagent) review not run; an inline check of claims against tables and of pages 1-9 was done.
