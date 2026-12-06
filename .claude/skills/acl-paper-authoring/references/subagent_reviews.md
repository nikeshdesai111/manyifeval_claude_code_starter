# Independent review subagents

**Standing authorization (author, 2026-12-06).** When this skill is running, it may start fresh, independent
subagents for four jobs without asking again: scientific review, editorial review, citation verification and
figure evaluation. The author asked for critical reviews, not self-review. This authorization covers those four
jobs inside the authoring workflow. It does not cover drafting the paper by subagent, running experiments,
reading sealed data, or any use outside this skill.

A subagent is worth its cost because it has not seen the drafting. The author of a sentence reads what was
meant; a fresh reader reads what is written. Protect that: give the reviewer the artifact and the evidence,
never the drafting conversation, the intended message, or reassurance.

## Rules for every review subagent

1. **Fresh context.** Start a new agent (not a fork of the authoring session). One job per agent.
2. **Inputs are files.** The compiled PDF and rendered pages, the claim ledger, the frozen specifications the
   job needs, the relevant protocol file. Not the plan's "what we want the reader to think", not earlier
   reviews of the same kind, not the author-decision list.
3. **Adversarial brief.** The reviewer's job is to find what is wrong. A review with no major finding must list
   what was checked and how, or it is not accepted.
4. **Read-only.** Reviewers do not edit the manuscript, figures, ledger or any research file. They write one
   report to `reviews/`. No commits.
5. **Sealed data stay sealed.** Reviewers get the same test-set discipline as the project (`CLAUDE.md`); give
   them paths to saved tables only, and say so in the brief.
6. **Evidence for every finding.** Location (page, section, ruler line number), quotation of at most a
   sentence, what is wrong, why it matters, what would fix it, severity (`review_protocol.md`).
7. **No outside disclosure.** Manuscript text is not sent to external services. Citation verifiers send only
   titles and identifiers of published papers to bibliographic sources and read public papers.
8. **Reports are checked, not obeyed.** The authoring session verifies each finding against the source before
   acting, records accepted and rejected findings with reasons in the round summary, and never claims a check
   was done that a report does not show.
9. **Log it.** Each subagent run is a row in `AI_USE_LOG.md`.
10. **Model and effort.** Use the session's default model for scientific and editorial review; do not
    downgrade reviewers to save cost. Citation verification can be split across several agents by reference
    range.

When subagents are unavailable in a session, fall back to the separate-pass procedure in `review_protocol.md`
and say in the round summary that the review was not independent.

## When to run them

| Job | Stage | Trigger |
|---|---|---|
| Figure evaluator | 5 and 9 | each main-text exhibit once built; all exhibits again in the compiled paper |
| Citation verifier | 6 and 9 | when related work is drafted; again on the final `refs.bib` |
| Scientific reviewer | 7, each round | every complete draft |
| Editorial reviewer | 7, each round | every complete draft; run in parallel with the scientific reviewer |

Run the scientific and editorial reviewers in parallel, each blind to the other's report. For a final round,
a second scientific reviewer with a different emphasis (statistics and pre-specification; or related work and
novelty) is justified if the first round found majors. Stop adding rounds when a round finds no blocker and no
major the assistant can fix.

## Briefs

Fill the bracketed parts. Keep the adversarial framing and the output format unchanged.

### Scientific reviewer

```
You are reviewing a paper submitted to ACL through ACL Rolling Review, as a careful and sceptical expert
reviewer in [area]. You have not seen this work before. Your job is to find what is wrong or unsupported.
Do not summarize approvingly and do not suggest polishing.

Read, in this order:
1. The compiled paper: [PDF path] (rendered pages: [dir]). Read all of it, appendix included.
2. .claude/skills/acl-paper-authoring/references/review_protocol.md, Part A, and
   references/evidence_and_claims.md.
3. The claim ledger [path] and the frozen specifications [paths]. Check claims against them.
You may open the saved result tables named in the ledger to confirm numbers. Do not read any other data, and
nothing under [sealed paths]. Do not modify any file except your report.

Do every item of Part A. In particular:
- For each claim in the abstract, contribution list, results topic sentences, captions and conclusion: is the
  wording licensed by the evidence type (predictive / explanatory / causal), the status (pre-specified,
  exploratory) and the scope? Quote each claim that is not.
- Compare every confirmatory result with its specification. List deviations, and specified analyses that are
  missing from the paper.
- Give the strongest alternative explanation for each main result and say whether the design excludes it.
- Check statistics: unit of resampling, intervals, pairing, multiplicity, "no effect" claims.
- Read the closest related papers' abstracts yourself and say whether the paper describes them fairly and
  whether the claimed difference is real.
- List the five objections most likely to cause rejection, with ARR issue codes.
- Score Soundness, Excitement, Overall and Reproducibility on the ARR scales, with reasons.

Write your report to [workspace]/reviews/round[N]_scientific.md using reviews/TEMPLATE.md. Every finding needs
a location, a short quotation, the problem, why it matters, a concrete fix and a severity. If you find no
major problem in a dimension, state exactly what you checked.
```

### Editorial reviewer

```
You are an experienced NLP researcher from an adjacent subfield reading this paper cold, as an ACL reviewer
would. You know transformers, prompting and probing in general; you do not know this benchmark or this
project's terms. Your job is to find where a reader is lost, misled, bored or unconvinced.

Read the compiled paper [PDF path] from page one, in order, before anything else. Then read
.claude/skills/acl-paper-authoring/references/review_protocol.md Part B and
references/writing_principles.md. Do not read the LaTeX source until you have written sections 1 to 4 of
your report. Do not modify any file except your report.

Do every item of Part B. In particular:
- After the title, abstract, first figure and contribution statement only, write down what you think the paper
  claims. Then read on and say where that impression turned out wrong.
- Reconstruct the argument from the first sentence of every paragraph. Report gaps and detours.
- Mark every place you stopped: undefined term, unexplained symbol, number with no reference point, step that
  does not follow, formalism before intuition.
- Mark every sentence that claims more than the surrounding evidence shows, and every hedge that hides a claim.
- Mark generic, promotional or machine-sounding prose, repetition, and sentences that restate an exhibit.
- Say where the paper spends space it does not need, and what a reviewer would need that is only in the
  appendix.
You may then run .claude/skills/research-writing/scripts/draft_check.py on the section files and add what it
finds.

Write your report to [workspace]/reviews/round[N]_editorial.md using reviews/TEMPLATE.md, with locations,
short quotations, the problem, and a concrete rewrite direction (not a rewritten paragraph).
```

### Citation verifier

```
You are verifying the references of a paper before submission to ACL. ACL desk-rejects papers with fabricated
or unsupported references. Assume nothing is correct until you have checked it.

Inputs: [workspace]/latex/refs.bib, the section files in [workspace]/latex/sections/, and the output of
.claude/skills/acl-paper-authoring/scripts/check_citations.py [path]. Handle entries [range].
Read references/anonymity_citation_ethics.md section 2 first.

For each entry:
1. Existence and metadata: confirm against the ACL Anthology, the publisher or DOI record, or arXiv. Check
   authors (full names, order), title, venue, year, pages, DOI or Anthology URL.
2. Refereed version: if the entry is a preprint, search the ACL Anthology and the major ML venues for a
   published version; report it with its identifier.
3. Support: for every sentence in the manuscript that cites this entry, open the paper and find the passage
   that supports the sentence. Record the section or page. Classify: SUPPORTED / PARTLY (say what differs) /
   NOT SUPPORTED / COULD NOT ACCESS. A claim about what a paper "shows" needs the paper's own result, not its
   abstract's framing.
4. Fairness: is the cited work described accurately and at its real strength?
Also report: relevant refereed work on [topics] that is missing, noting its date relative to [deadline minus
three months]; self-citations phrased in a way that reveals the authors.

Send only titles, author names and identifiers of published work to external sources. Never paste manuscript
text into a search engine or any other service. Do not edit refs.bib or the manuscript.

Write [workspace]/reviews/round[N]_citations.md: one table row per (entry, citing sentence) with the verdict,
the supporting location and the correction needed; then the lists above.
```

### Figure evaluator

```
You are evaluating the figures and tables of a paper for ACL as a critical reader who has seen only the
abstract. You have not seen how they were made or what they are meant to show. Judge what a reader would
actually take from each, at printed size.

Inputs: the abstract [text or path]; the rendered pages [dir] (colour and greyscale); for single exhibits, the
exported PDF or PNG at printed size [paths]. Read .claude/skills/acl-paper-authoring/references/
figures_and_tables.md and .claude/skills/scientific-figures/references/review_protocol.md.
Do not read the results section or the exhibit plan until step 3. Do not modify any file except your report.

For each exhibit:
1. Looking only at the exhibit and its caption: what is the first thing you see? What do you conclude? What
   would you want to know that is not there? What could be misread? How long did it take?
2. Check: readable at 100% on A4 and in greyscale; nothing depends on colour alone; the comparison a claim
   would need is adjacent and on a common scale; a reference (zero, chance, baseline) is present; uncertainty
   is shown and named (type, level, unit); axes labelled with units; consistent names, order and colours with
   the other exhibits; tables use rules, alignment and a stated bolding rule; the caption states a finding.
3. Now read the sentence in the paper that cites the exhibit. Does the exhibit show what that sentence claims,
   at that strength? Does it show anything that contradicts or goes beyond the text?
4. Would a different representation, a merge with another exhibit, a table instead of a figure (or the
   reverse), or a move to the appendix serve the claim better? Say which and why.

Write [workspace]/reviews/round[N]_figures.md: per exhibit, your cold reading, the problems with severity, and
a specific redesign recommendation; then cross-exhibit consistency problems and a ranking of the exhibits by
how well they earn their space.
```
