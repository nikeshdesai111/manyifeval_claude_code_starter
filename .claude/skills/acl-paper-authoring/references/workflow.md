# Authoring workflow

Ten stages after an environment check. Each stage has inputs, outputs written to the paper workspace, and a rule
for when to stop for the author. Stages are resumable: if a stage's outputs exist and its inputs have not changed,
move on.

## Who decides what

| Decision | Who | How it is handled |
|---|---|---|
| Central claim, contributions, which findings lead, interpretation, title | Author | From the plan. Suggest improvements; never substitute |
| Which results enter the paper, main text versus appendix for a *finding* | Author | From the plan. Recommend changes at Gate B |
| Claim strength when the evidence is weaker than the plan's wording | Author, on your recommendation | Draft at the supported strength, flag the difference |
| Reporting of pre-specified versus exploratory analyses, deviations, dropped analyses | Author | Always flagged; never decided silently |
| Venue track, paper type, preprint choice, service contributor, authorship, disclosure wording | Author | Listed in `AUTHOR_DECISIONS.md` |
| Section order within the approved structure, paragraph order, examples, wording, transitions | You | Decide; no approval needed |
| How a finding is shown (encoding, panel layout, figure versus table), caption wording | You | Decide; record the reasoning in `EXHIBIT_PLAN.md` |
| Float placement, table formatting, appendix layout, bibliography hygiene, cuts for length that lose no claim | You | Decide |
| A cut for length that removes a result, a control or a caveat | Author | Flag with the page saving and what is lost |

When in doubt whether something is scientific or editorial: if a reviewer's assessment of *what was shown* could
change, it is scientific.

## Workspace layout (created by `scripts/new_paper.py`)

```
<workspace>/
  PLAN_SOURCE.md          pointer to the author's plan and result sources, with dates and hashes
  CLAIM_LEDGER.csv        every claim and number: source, evidence type, status, verification
  EXHIBIT_PLAN.md         the integrated text / figure / table plan
  AUTHOR_DECISIONS.md     open decisions, decisions made without asking, unresolved issues
  AI_USE_LOG.md           what the assistant did, for the ACL disclosure
  CHECKLIST_DRAFT.md      Responsible NLP checklist answers with section references
  VENUE_CHECK.md          dated re-verification of venue rules
  latex/                  main.tex, acl.sty, acl_natbib.bst, sections/, tables/, figures/, numbers.tex, refs.bib
  figures_src/            one script per figure; reads saved tables only
  tables_src/             one script or command per table
  reviews/                one file per reviewer per round (scientific, editorial, figures, citations, visual) and a summary
  build/                  rendered pages, contact sheets, logs
```

## Stage 0 - verify (always first; the only stage allowed before a plan exists)

1. `python scripts/verify_setup.py`. Fix what it reports or list it under unresolved issues.
2. Re-verify venue rules: follow "Re-verification" in `venue_requirements.md`. Fetch the live pages, compare with
   the snapshot, update the snapshot and write `VENUE_CHECK.md` with the date, the target cycle and deadline, and
   every change. Rules change between cycles; an unverified snapshot is not a basis for formatting decisions.
3. `python scripts/check_upstream.py`. If the official style files changed, tell the author and update the bundle.

## Stage 1 - intake: understand the research and the plan

Read, in full: the author's plan; every result file, specification and analysis note it cites; the project
instructions (`CLAUDE.md`); `paper/PAPER_STATUS.md` and the research master if the plan refers to them.

Write to `PLAN_SOURCE.md`:
- the argument in five sentences: problem, gap, what was done, what was found, what follows;
- each intended contribution, in the author's words, and the evidence the plan cites for it;
- the reader the plan assumes, and what an NLP researcher outside the subfield would not know;
- what the plan leaves open.

Then answer the questions a newcomer would ask ("why would this fail?", "compared with what?", "how do you
know it is not X?"). Where the plan has no answer, that is an intake finding, not something to fill in.

## Stage 2 - contributions against evidence

For every contribution and every number the plan wants in the paper, add a row to `CLAIM_LEDGER.csv`
(`evidence_and_claims.md` gives the columns and the vocabulary). Open the source table and confirm the value.
Classify the evidence type and status. Run `scripts/make_numbers.py --check`.

Outcome per claim: **supported as worded**, **supported at a weaker wording** (give it), **not supported**, or
**cannot verify** (source missing or sealed).

**Gate A (stop).** Report: the argument as understood; the claim table with outcomes; contradictions between the
plan and the saved results; anything sealed or missing. Continue once the author confirms or corrects. If
everything is supported as worded and nothing is open, state that and continue without waiting.

## Stage 3 - organization

Produce the section plan: for each section, its job in the argument, the claims it carries, the reader's question
on entry and exit, and a page budget summing to 8 pages (long) or 4 (short) with about a quarter page of slack.
Keep the author's order of ideas unless it breaks a dependency (a term used before it is defined, a result
before the design that makes it interpretable). Use `research-writing/references/sections.md` for section jobs
and `exemplars.md` for structure options.

Where a different organization would serve the plan's own goals better, write the alternative next to the plan's
version with the trade-off. That is a recommendation for Gate B, not a change.

## Stage 4 - integrated exhibit strategy

Follow `figures_and_tables.md` Part A. For each claim in the main text decide what carries it: a sentence, a
table, a figure, or a combination. Write `EXHIBIT_PLAN.md`: one row per exhibit with the claim it supports, the
comparison the reader must make, the medium and why, single or double column, estimated height, main or appendix,
the source table, and whether it reuses, redesigns or replaces an existing figure. Sum the estimated area against
the page budget.

**Gate B (stop).** Present the section plan and exhibit plan together, with: recommended departures from the
author's plan and why; results proposed for the appendix; anything that does not fit in the page budget and the
options. Continue on approval. Editorial choices inside the approved plan need no further approval.

## Stage 5 - exhibits

Figures: `scientific-figures/SKILL.md` workflow with `scripts/acl_figure.py` for sizes. One script per figure in
`figures_src/`, reading saved tables, asserting the takeaway, exporting vector PDF. Give each main-text exhibit
to a figure-evaluator subagent (`subagent_reviews.md`) for a cold reading before it is accepted. Tables: `scripts/table_from_csv.py`
or a small script in `tables_src/`; output goes to `latex/tables/` and is `\input`. Inspect every exhibit at
printed size before moving on (`render_pages.py` on a test page, or the figure skill's check).

## Stage 6 - draft

1. `scripts/make_numbers.py` writes `latex/numbers.tex`. Prose uses those macros.
2. Draft in argument order, not document order: results and their exhibits first, then method (only what the
   results need), then introduction, then related work, then abstract and title, then Limitations and ethics.
3. For each section write the brief first (`research-writing/SKILL.md`, section brief template), then the prose
   under `writing_principles.md`.
4. Add references only through `citation-management` or `check_citations.py`; never from memory. When related
   work is drafted, run the citation-verifier subagent (`subagent_reviews.md`) so that every citing sentence is
   checked against the cited paper.
5. Compile early and often (`build_paper.py`). Keep the draft within budget as you go; do not write long and cut
   later, because late cuts remove caveats first.
6. Log what you did in `AI_USE_LOG.md` as you go.

## Stage 7 - independent reviews

The author has authorized fresh, independent subagents for this stage (`subagent_reviews.md`); use them by
default and do not ask again. Each round:

1. Build, render pages, run the automated checks, so reviewers see the current PDF and its reports.
2. Start, in parallel and blind to each other: a **scientific reviewer** (Part A of `review_protocol.md`) and an
   **editorial reviewer** (Part B). On the first complete draft and on the final draft also start a **figure
   evaluator** and a **citation verifier**.
3. Do the visual and formatting review yourself from the rendered pages (Part C); it needs the tool reports.
4. When the reports arrive, verify each finding against the PDF, the ledger and the sources. Record accepted and
   rejected findings, with reasons, in `reviews/roundN_summary.md`. A finding is not dismissed because it is
   inconvenient, and not accepted without checking.

Reviewers get the PDF, the ledger, the specifications and the protocol. They do not get the drafting
conversation, the intended message, or earlier reviews of the same kind. If subagents are unavailable, use the
separate-pass fallback in `review_protocol.md` and state in the summary that the round was not independent.

## Stage 8 - revise

Order: blockers, then scientific majors, then structure, then clarity, then sentences, then layout. After
changes, rebuild numbers, recompile, re-run the checks. Repeat stages 7 and 8 until a round reports no blocker
and no major issue, or until the remaining issues all need the author. Do not rewrite text that passed review.

## Stage 9 - finalize

```
python scripts/make_numbers.py --check
python scripts/build_paper.py <workspace>/latex
python scripts/check_tex.py <workspace>/latex
python scripts/check_acl_format.py <workspace>/latex/main.pdf --type long
python scripts/run_pubcheck.py <workspace>/latex --type long
python scripts/check_citations.py <workspace>/latex/refs.bib --used <workspace>/latex
python scripts/render_pages.py <workspace>/latex/main.pdf --out <workspace>/build/pages --gray
```

Then look at every rendered page (`review_protocol.md` Part C). Automated checks do not see a caption that
contradicts its figure, a table that is unreadable in print, or a float three pages from its reference.

Final quality gate, all required before hand-off:
- `check_tex.py` and `check_acl_format.py`: no failures.
- `run_pubcheck.py`: no errors; every warning read and either fixed or explained in `AUTHOR_DECISIONS.md`.
  This is ACL's own checker. It is run on a temporary ruler-free copy because it reports false margin errors
  on the review ruler, and always with its name check off, because that check uploads the PDF to a third party.
  Never run `aclpubcheck` directly on the manuscript.
- `check_citations.py`: no failures, and the citation-verifier report shows every citing sentence supported.
- Anonymity audit by hand (`anonymity_citation_ethics.md` §1).
- Final-round scientific, editorial and figure reports: no blocker, no major the assistant can fix.
- Venue rules re-verified within the last week (`VENUE_CHECK.md`).

## Stage 10 - hand-off

Deliver: the PDF; the review summaries; `AUTHOR_DECISIONS.md` sorted by importance (scientific decisions first,
each with options and a recommendation); the unresolved list; `CHECKLIST_DRAFT.md`; `AI_USE_LOG.md` with a
proposed disclosure sentence; the submission-form items the author must do personally (`venue_requirements.md`,
"Outside the PDF").

Do not submit anything, create accounts, or post a preprint. Those are the author's actions.
