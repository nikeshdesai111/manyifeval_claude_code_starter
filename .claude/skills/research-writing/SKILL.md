---
name: research-writing
description: Plan, draft, critique and revise the K10 / ManyIFEval research paper as a scientific communication problem - understand what each section must make the reader believe and why, verify every claim and number against the repository, write clear and restrained NeurIPS-quality prose (not AI-sounding prose), and review drafts as both a newcomer and a critical reviewer. Use for any paper text (title, abstract, introduction, related work, methods, results, discussion, limitations, appendix, captions), for discussions of narrative, contributions, claim strength or main-text vs appendix placement, and for checking a draft's claims or citations. Not for figures themselves (use scientific-figures) or the results web page.
---

# Research writing for the K10 paper

A paper exists to move a specific reader from not knowing to believing a small number of claims, to the right
degree, as fast as the evidence allows. Prose quality serves that; it never substitutes for it. This skill governs
how to think about, draft and revise the paper. It does not decide what the paper says.

## Files

| File | Governs | Read when |
|---|---|---|
| `WRITING_STYLE.md` | sentences, paragraphs, word choice, hedging, notation, the anti-patterns of generic AI prose | before drafting or revising any prose |
| `references/sections.md` | each section's job, reader needs, organisation, failure modes; deep guidance for methods and results | before planning or drafting a section |
| `references/project_science.md` | how to communicate this project's methodological nuances; terminology; reviewer concerns | before any section that touches design, predictors, evidence or limitations (almost all) |
| `references/statistical_reporting.md` | how statistics are written in prose (intervals, multiplicity, status, effect sizes, "no effect") | whenever a number or a test appears |
| `references/figures_and_text.md` | how text, figures, tables and captions divide the work | when a section has an exhibit, or a choice between prose and exhibit |
| `references/verification.md` | claim, number and citation verification; the claim ledger | before declaring any draft done; before adding any citation |
| `references/review_protocol.md` | newcomer review, reviewer review, checklists, NeurIPS 2026 requirements | after every draft |
| `references/exemplars.md` | what 13 published papers do well and badly, and the transferable principles | when choosing how to frame, explain or structure something hard |
| `scripts/draft_check.py` | mechanical checks: AI-prose patterns, hedges, causal verbs, numbers to verify, citation keys | on every draft (it supplements, never replaces, reading) |
| `ATTRIBUTION.md` | what was adapted from Orchestra Research's ml-paper-writing skill (MIT) and other sources | when updating the skill |

**Project documents (outside the skill, written with the user):**

| Document | Contains | Status rule |
|---|---|---|
| `paper/PAPER_STATUS.md` | which datasets and analyses are in scope now, what is pending, how later evidence will be integrated | read first; it changes as the research changes |
| `paper/PAPER_STRATEGY.md` | approved narrative, contributions, prioritised findings, interpretations, claim boundaries | approved decisions; never change silently |
| `paper/PAPER_OUTLINE.md` | approved section structure, content, main-text vs appendix | approved decisions; never change silently |
| `paper/FIGURE_PLAN.md` | approved figures and their role (shared with scientific-figures) | approved decisions |

If one of these does not exist yet, it has not been decided. Do not invent its contents; help the user write it
(Planning mode below).

**Sources of truth for facts**, in order of authority: saved tables under `results/` and `pilots/results_page_v2/`
(and the code that wrote them) > frozen specifications (`results/k10_paper/prespec/`, `pilots/results_page_v2/PRESPEC_*.md`)
> the ledger (`results/k10_paper/PAPER_LEDGER.md`) and placement brief (`pilots/results_page_v2/placement_audit/PLACEMENT_AUDIT.md`)
> `pilots/results_page_v2/METHODS_EXPLAINED.md` > the results page > memory or conversation. When two disagree, the
higher one wins and you tell the user. The branch `claude/results-page-v2` (worktree `~/Documents/manyifeval_results_page_v2`)
tracks these files; check which copy is newer before relying on one. `report/neurips_draft/` is the earlier k ≤ 5
study (Llama/Qwen, six-rule pools): useful for wording and related work, never a source of K10 facts or numbers.

## Three modes, and the boundary between them

**Planning mode** — narrative, contributions, interpretation, structure, placement. You are a research
collaborator. Propose, compare genuinely different options, argue for one, and say plainly when the user's idea is
weaker than an alternative and why. Typical outputs: two or three candidate one-sentence contributions with what
each commits the paper to; a claim map (claim → evidence → status → strength); a section skeleton with the reader's
question at each step; a list of decisions that need the user. The user decides; the decision is recorded in
`PAPER_STRATEGY.md`, `PAPER_OUTLINE.md` or `FIGURE_PLAN.md`. Do not write those files' decisions on your own
authority; draft them for approval and mark what is proposed.

**Writing mode** — drafting or revising text inside approved decisions. Exercise full writing judgment: order of
ideas, explanation, examples, sentence construction, what moves to the appendix *within* a section's approved
scope. If, while writing, a better structure or framing becomes apparent, finish within the approved plan and raise
the alternative separately with its trade-off. Never silently change an approved claim, emphasis, section order or
main/appendix decision.

**Review mode** — critiquing a draft (yours or the user's). Follow `references/review_protocol.md`. Report problems
by severity, with the reason and a concrete fix; separate scientific problems (claim not supported, wrong scope,
missing control) from communication problems.

When the mode is unclear, ask in one line. When the user asks for text and no strategy or outline exists for that
section, say what is undecided, propose a minimal plan, and draft against it explicitly labelled as provisional.

## Principles

1. **Science first.** Before writing a section, you must be able to state, in one sentence each, what the reader
   should believe after it and what evidence makes that belief warranted. If you cannot, you are not ready to write.
2. **Write for a specific reader.** An intelligent ML researcher who knows LLMs, probing and IFEval-style benchmarks
   in outline, has never seen this project, and reads the abstract, the introduction and the figures before deciding
   whether to read the rest. Track what that reader knows at each point and what they will ask next.
3. **Every claim carries its evidence and its scope.** A claim names what was measured, on what, and how strongly
   it holds (status: pre-specified, exploratory with replication, descriptive). Strength of wording matches strength
   of evidence, no more and no less (`WRITING_STYLE.md` §4).
4. **One idea, defined once, used the same way everywhere.** Terms, symbols, predictor names and units are fixed in
   `references/project_science.md` §1 and shared with the figure skill. A reader should never need to revisit an
   earlier section to decode a later sentence; reintroduce a definition in a clause rather than make them hunt.
5. **Argument, not catalogue.** Results are ordered by the question each answers in the paper's argument, and each
   paragraph says why its result matters for that argument. A result that answers no question in the argument goes
   to the appendix or out.
6. **Interpretation is part of the result.** After a number, say what it means: compared with what, how large in
   practical terms, what it rules in and out. A number without interpretation is unfinished; an interpretation
   without a number is unsupported.
7. **Restraint is credibility.** No inflated novelty, no adjectives doing the work of evidence, no hedging of what
   is well supported. The tone of a careful scientist reporting what they found, including what did not work.
8. **Conciseness is a means.** Cut what the reader does not need; keep the sentence, example or definition that
   prevents a misreading. The test is the reader's understanding per unit of attention, not the word count.
9. **Consider a better explanation.** For any concept that is hard (the matched contrasts, substitution vs
   addition, noise correction, the task × rule interaction), draft at least two ways of explaining it (example
   first, definition first, figure-led, contrast with a naive alternative) and choose the one a newcomer would
   follow fastest. The existing draft's choice is one candidate, not the default.
10. **Never fabricate.** No invented results, references, experimental details or citations. A missing fact is a
    visible `[TODO: …]` and a question to the user, never a plausible guess.

## Workflow for a section (or any substantial passage)

Steps 1–4 happen before drafting. Write their output down (in the scratchpad or in the reply); it is the section
brief, and the user may want to see it.

1. **Objective.** What must this section accomplish in the paper's argument? What should the reader believe,
   be able to do (e.g. read Figure 3), or know (e.g. the four contrasts) by its end?
2. **Approved plan.** Read `paper/PAPER_STATUS.md`, `PAPER_STRATEGY.md`, `PAPER_OUTLINE.md` and `FIGURE_PLAN.md`
   for this section. Note any gap or conflict; raise it, do not resolve it alone.
3. **Evidence.** For each claim the section will make, find the saved table, spec or code that supports it
   (`references/verification.md`). Record claim → source → status in the claim ledger. Drop or flag any claim you
   cannot source.
4. **Logical progression.** Write the reader's question sequence: what they know entering, the question each
   paragraph answers, what they know leaving, and what will be deferred (to which appendix) without harming
   understanding or rigour. Consider at least one alternative ordering or explanation for the hardest idea.
5. **Draft.** Topic sentence first in every paragraph; old information before new; one function per paragraph;
   numbers from the ledger only (`WRITING_STYLE.md`).
6. **Newcomer review.** Reread as the reader of principle 2. Where would they stop, misread, or need a term not
   yet defined (`references/review_protocol.md` §A)?
7. **Reviewer review.** Reread as a critical NeurIPS reviewer looking for overclaiming, missing baselines or
   controls, confounds, statistical weaknesses and unclear novelty (`references/review_protocol.md` §B and
   `references/project_science.md` §10).
8. **Accuracy pass.** Every number, claim strength, term, symbol and citation checked (`references/verification.md`;
   run `scripts/draft_check.py`).
9. **Revise.** Fix the substance first (structure, explanation, missing interpretation), then sentences. If the
   organisation is weak, reorganise; do not polish a weak structure. If a passage survives review, change only what
   the review found: rewriting good text for its own sake causes churn and drifts the paper's voice.
10. **Consistency.** Check against the rest of the paper: same terms and notation, no repeated explanations,
    forward and backward references correct, figure and caption agree with the text, abstract and introduction
    still match the results.

Repeat 6–10 until a pass changes nothing substantive. Report what changed and what still needs the user.

Section brief template (steps 1–4):

```
Section / passage:
Objective (reader believes / can do after it):
Reader enters knowing:            Reader's next question:
Claims → source → status:         (claim ledger rows)
Progression (one line per paragraph, as the question it answers):
Deferred to appendix (and why that does not hurt understanding):
Hardest idea, two candidate explanations, choice:
Open conflicts with the approved plan:
```

## Non-negotiables

- Every number in the paper traces to a saved table (or a script that reads one); the claim ledger records the path.
- Every citation is verified to exist and to say what it is cited for (`references/verification.md`). Never write a
  BibTeX entry or a paper's claim from memory.
- Pre-specified, exploratory and descriptive results are labelled as such wherever the distinction matters to the
  claim (`references/statistical_reporting.md` §5).
- Probe results are stated as predictive (and incremental) information, never as what the model "knows", "uses",
  "decides" or "plans" (`references/project_science.md` §4).
- No sealed data are read or described as if read: test-set discipline in `CLAUDE.md` and the frozen specs applies
  to writing too (e.g. the difficulty dataset's sealed TEST groups).
- Do not edit the paper, its strategy, outline or figure plan without being asked. Drafts and experiments go to the
  scratchpad unless the user says otherwise.
- Do not hardcode evolving numbers or conclusions into this skill. Results live in tables; decisions live in the
  project documents.
