# Paper status and development strategy

Current status, not a permanent rule. Update it when the evidence or the plan changes. Recorded 2026-12-02.

## Evidence in scope now

- **First dataset: the 10-rule extension of ManyIFEval ("K10").** Three generators (Llama-3.1-8B-Instruct,
  Gemma-2-2B-it, Gemma-2-9B-it); 50 training / 22 held-out test pools; test opened 2026-11-27 under
  `results/k10_paper/prespec/K10_TEST_PRESPEC.md` (Gemma-9B by addendum). Analyses are substantially complete; the
  paper-readiness ledger is `results/k10_paper/PAPER_LEDGER.md` and the placement proposal is
  `pilots/results_page_v2/placement_audit/PLACEMENT_AUDIT.md`. This is the primary and, for now, only evidence for
  the paper.
- Scope inside K10 (owner decision 2026-12-02): comparisons B1 → H1 and B2 → H2 primary, B1 → B1+H and B2 → B2+H
  secondary; attention analyses removed; the prompt-level objective (Objective 2) out.

## Evidence not yet in scope

- **Second dataset: the difficulty-controlled step-task dataset** (worktree `~/Documents/manyifeval_difficulty`).
  Generation and feature extraction are running or complete; its test groups are sealed; a confirmation
  specification for some K10 exploratory claims is frozen (`results/k10_paper/prespec/CONFIRMATION_difficulty_2026-12-02.md`).
  No results exist yet.

## How the paper is developed meanwhile

- Write a coherent, complete paper on the K10 evidence now.
- Do not speculate about the second dataset's results or assume they replicate K10. Do not describe current
  findings as holding across datasets.
- Do not add placeholders or empty sections for the second dataset.
- Avoid narratives that only work if the second dataset comes out a particular way.
- Expect that adding it later may change the narrative, the contributions or the priority of findings, not just add
  a results subsection; revisit the strategy and outline then.
- Open question for the strategy discussion: whether and how to mention the frozen confirmation specification
  (e.g. in Limitations, as a stated plan) before its results exist.

## Planning documents

| Document | State |
|---|---|
| `paper/PAPER_STRATEGY.md` | not written; to be developed together |
| `paper/PAPER_OUTLINE.md` | not written; to be developed together |
| `paper/FIGURE_PLAN.md` | not written; a figure placement proposal exists in the placement audit |

## Decisions waiting for the owner (raised while building the writing skill)

- Venue and page budget (NeurIPS 2026 main track: 9 content pages; the earlier draft followed an 8-page course
  limit) and contribution type.
- Decided 2026-12-02 (Nicky): attention is completely gone from the paper, and so is any language about
  Objective 2. Nicky will hand over the story HTML and a draft abstract; the strategy is redone from those.
- Decided 2026-12-02: the paper says "instruction" / "instruction type" (not "rule"); purpose is a foundation for
  probing in instruction following, not solving the failure (order choice is not a claim). Full list in
  `paper/PAPER_STRATEGY.md` §7.
- Spelling convention (British, as in most project documents, or American).
- Which comparison family (substitution B → H, or addition B → B+H) the paper's central claim rests on, given the
  pre-specified primary/secondary split.
