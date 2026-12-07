# Plan source and reconciliation (2026-12-06)

- **Author's plan:** `~/Downloads/K10_ACL_Paper_Writing_Plan_Refined.md` (second revision, 6 Dec 2026; sha256 4f3673085231e779...). Outside the repository; copy it in if it should be versioned.
- **Result sources:** `research_master/claims.yaml` (pointers to saved tables; working tree at 4f64d79 plus uncommitted edits by the research sessions), resolved through `research_master/build_lib.py`. Read only.
- **Ledger:** `CLAIM_LEDGER.csv`, built by `tools/build_ledger.py`; 771 values, each verified against its table by `make_numbers.py`.

## The argument in five sentences

1. Compliance with every instruction collapses as instructions accumulate, and checking after generation is costly and late.
2. It was not known what a pre-generation probe predicts that a prompt-text predictor misses.
3. A controlled adaptation of ManyIFEval (72 pools, three tasks x ten instructions, four matched interventions) lets each contextual effect be scored separately for both predictors.
4. The probe is better overall and on all four effects; the advantage shared across tasks is partly ordered instruction-instruction relationships, and the task advantage is mostly the average task-instruction effect, which overlaps with natural response tendencies and single-instruction compliance.
5. Pre-generation forecasting is feasible, and part of the probe's advantage can be given to a text predictor explicitly; the explanations are uneven across models and are predictive overlap, not mechanism.

## Reconciliation of the plan against saved results

Every numerical anchor of the plan that the draft uses was resolved from the saved tables. All matched to the plan's rounding except as listed.

| # | Finding | Handling in the draft |
|---|---|---|
| 1 | **Two held-out estimates of the same quantity disagree.** Llama's task-general positional advantage (B2 vs H2, original chain lists, 201,300 triplets) is 0.77 [0.38, 1.21] in `explain_l1_test.csv` (C2.33, the plan's Figure 3) and 0.32 [-0.12, 0.84] in `heldout_summary_test.csv` (C2.29, the closure analysis). Gemma-2B: 1.94 vs 2.89. They agree on training pools. The plan uses both without noting it. | Both reported, each where its analysis is used; footnote and appendix paragraph with a TODO. Cause not identified. **Author decision 1.** |
| 2 | Plan: appending and companions task-general advantage "holds across all three models". With the table, Gemma-2B appending is 0.35 [-0.06, 0.72]. | Text says "in most cells". |
| 3 | Plan abstract: "order-dependent interactions emerge as a major explanation". Primary held-out closure is 22-54% where an advantage exists, absent on Llama position, and 61-94% on quotation targets for the Gemmas. | Abstract and introduction give the range and the unevenness. |
| 4 | Plan abstract: "much of which is explained by natural response tendencies and single-instruction compliance". The frozen joint result failed on Llama; the 56/68/74% values use a post-hoc scaling correction. | Wording is "overlaps with"; frozen and corrected results both reported in the text. |
| 5 | Plan abstract: "findings establish ... preventing failures". No intervention was run. | "A promising basis for anticipating"; Limitations states no intervention. |
| 6 | Plan Table 1: within-type AUROC gain .049 for Gemma-9B (B2 to H2). Saved paired gain is .050 [.033, .068]. | Saved value used. Paired intervals now come from the table's own gain rows. |
| 7 | Strength-ordering held-out threshold label ("45+ pools" is 20 of 22). | Not shown in the main text; appendix table omits that row. |
| 8 | C2.31 corrected training-pool forecast-error analysis and its interval calibration. | Disclosed in Appendix E; no C2.31 number is used in the paper. |
| 9 | Cross-model control: only exploratory training-pool results exist. | Section reserved; no number reported, per the author's instruction. |
| 10 | Difficulty dataset: specification not frozen, held-out groups sealed. | Section reserved; nothing read. |

## What the plan leaves open

Title; whether to post a preprint; AI-assistance disclosure wording; where the pending sections' space comes from (see AUTHOR_DECISIONS).

## Revision 3 (2026-12-06): governing documents

- Narrative: `~/Downloads/K10_ACL_Manuscript_Blueprint (1).md`. Visuals: `~/Downloads/K10_ACL_Visual_Storyboard.html`.
  Scientific reference: `~/Downloads/K10_ACL_Paper_Writing_Plan_Refined.md`. Author's decisions on the reconciliation report,
  2026-12-06 (recorded in `AUTHOR_DECISIONS.md`).
- Dataset counts verified from `mife.k10paper.kdata.prompts`: training 375,000 prompts (50 pools, 150 tasks); held-out 775,500
  prompts (22 pools, 66 tasks), of which 165,000 on the original chain lists.
- Planning anchors that differ from the saved tables and were replaced: task-specific positional advantage and its sensitivity
  part (as-run 1.36 / 0.60 / 0.38 and 0.46 / 0.32 / 0.29 in the plan; corrected weights 1.08 / 0.56 / 0.39 and 0.46 / 0.35 /
  0.25, Gemma-9B intervals include zero); within-type AUROC gain for Gemma-9B (.049 in the plan, .050 saved).
