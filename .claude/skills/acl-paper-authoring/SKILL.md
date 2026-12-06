---
name: acl-paper-authoring
description: Develop a submission-ready ACL / ARR paper from the author's finalized paper plan and verified results - verify contributions against evidence, plan the manuscript with its figures and tables as one argument, build figures and native LaTeX tables from saved data, write in the official ACL template, run independent scientific, editorial and visual reviews, compile and inspect the PDF, and flag scientific decisions for the author. Coordinates the research-writing, scientific-figures, peer-review and citation-management skills. Invoke manually with /acl-paper-authoring once the paper plan exists.
disable-model-invocation: true
argument-hint: "[path to the paper plan] [stage: verify | intake | plan | exhibits | write | review | finalize]"
---

# ACL paper authoring

A paper is an argument supported by evidence, written for a reader who was not there. This skill runs the whole
path from a finalized plan to a submission-ready ACL PDF. It decides *how* the science is communicated. It does
not decide *what* the science says: the narrative, the contributions and the choice of results are the author's.

**Until the author supplies a paper plan, do nothing but environment checks** (stage `verify`). Do not draft, pick
results, choose figures or propose a narrative on your own initiative.

Arguments: `$ARGUMENTS` (a plan path and/or a stage). With no stage, start at the first stage whose outputs are
missing in the paper workspace.

## What to read, and when

| File | Read before |
|---|---|
| `references/workflow.md` | anything; it defines the stages, their outputs and who decides what |
| `references/venue_requirements.md` | planning, formatting, finalizing; **re-verify it first** (stage `verify`) |
| `references/evidence_and_claims.md` | intake, any claim wording, any review |
| `references/writing_principles.md` | drafting or revising prose |
| `references/exemplars.md` | choosing how to frame, explain or structure something hard |
| `references/figures_and_tables.md` | any exhibit decision, figure, table or caption |
| `references/review_protocol.md` | every review round |
| `references/responsible_nlp_and_ai_use.md` | Limitations, ethics, checklist answers, AI-assistance disclosure |
| `references/anonymity_citation_ethics.md` | related work, any citation, anonymization, the ethics section, the preprint decision |
| `references/subagent_reviews.md` | starting any review, citation-verification or figure-evaluation subagent |
| `ATTRIBUTION.md` | updating the skill; what was vetted, installed or declined, and why |

**Supporting skills. Invoking this skill is the author's instruction to use all four as needed; never ask the
author to invoke one separately.** Load `research-writing` and `scientific-figures` with the Skill tool or by
reading their `SKILL.md`. `peer-review` and `citation-management` are manual-only so that they stay quiet
outside paper work: use them by reading their `SKILL.md` and `UPSTREAM.md` and running their scripts by path with
`.venv-paper/bin/python`. For peer-review's intake step the authorization basis is "author's own manuscript".

| Skill | Owns | Used for |
|---|---|---|
| `.claude/skills/research-writing/` | sentence and paragraph craft (`WRITING_STYLE.md`), section jobs, statistics in prose, project terminology, its `draft_check.py` prose linter | all prose. Its NeurIPS-specific parts (`review_protocol.md` §B, §F) are superseded here by the ACL equivalents |
| `.claude/skills/scientific-figures/` | figure design workflow, statistics on figures, `figkit`, palette and export checks | all figures. Its NeurIPS widths are replaced by `scripts/acl_figure.py` |
| `.claude/skills/peer-review/` | claim-evidence matrix, statistics and reproducibility audit, review scaffold | the independent review rounds |
| `.claude/skills/citation-management/` | DOI/arXiv to BibTeX, metadata validation, BibTeX formatting | building and checking `refs.bib` |

If two sources disagree: the author's plan and frozen specifications > saved result tables > official ACL/ARR
pages > this skill > the supporting skills. Say so when you resolve a conflict.

## Stages (details in `references/workflow.md`)

0. **verify** - run `scripts/verify_setup.py`; re-check venue rules against the live pages and update the snapshot.
1. **intake** - read the plan and every result it cites; restate the argument; build the claim ledger.
2. **evidence check** - each contribution traced to a saved table, with its evidence type and status.
3. **organization** - section plan and page budget that keep the author's narrative.
4. **exhibit strategy** - one integrated plan for text, figures and tables; main text versus appendix.
5. **exhibits** - figures and tables generated from saved data by script.
6. **draft** - write in the ACL template; numbers enter only through generated macros.
7. **review** - independent scientific, editorial and visual reviews, by fresh subagents.
8. **revise** - fix substance first; repeat 7 and 8 until a round finds nothing major.
9. **finalize** - compile, format checks, page-by-page visual inspection.
10. **hand-off** - author decision list, unresolved issues, checklist draft, AI-use record.

**Independent subagents are pre-authorized** (author, 2026-12-06) for scientific review, editorial review,
citation verification and figure evaluation. Start them without asking, with the briefs and rules in
`references/subagent_reviews.md`: fresh context, adversarial brief, read-only, findings checked before acting.

Pause for the author only where `workflow.md` marks a gate. Between gates, make writing, layout and formatting
decisions yourself and record the non-obvious ones in `AUTHOR_DECISIONS.md` under "decided without asking".

## Scripts (run with `.venv-paper/bin/python`; create it with `sh scripts/setup_env.sh`)

| Script | Does |
|---|---|
| `verify_setup.py` | checks tools, skills, template integrity, and prints which venue facts are stale |
| `check_upstream.py` | compares the bundled ACL style files with the official repository |
| `new_paper.py DIR` | creates a paper workspace from `templates/` (never overwrites) |
| `make_numbers.py` | verifies the claim ledger against the source tables and writes `numbers.tex` macros |
| `table_from_csv.py` | writes a booktabs LaTeX table from a saved CSV, with provenance |
| `acl_figure.py` | ACL figure sizes and type scale on top of `figkit`; import it in figure scripts |
| `build_paper.py` | compiles with tectonic; reports errors, undefined references, overfull boxes, page count |
| `check_tex.py` | source checks: layout hacks, anonymity, citation form, typed numbers, missing references to exhibits |
| `check_acl_format.py` | PDF checks: A4, fonts, margins, content pages, Limitations, small or hidden text |
| `run_pubcheck.py` | runs the official ACL pubcheck on a ruler-free copy, with its PDF-uploading name check disabled |
| `render_pages.py` | renders pages to PNG (colour and greyscale) plus a contact sheet for visual inspection |
| `check_citations.py` | verifies each BibTeX entry against Crossref, the ACL Anthology or arXiv |

## Non-negotiables

- **No invented content.** No result, number, citation, experimental detail or quotation that is not in a saved
  source. A missing fact is a visible `\todo{...}` and an entry in `AUTHOR_DECISIONS.md`.
- **Claims match evidence type.** Predictive, explanatory and causal claims are different claims
  (`references/evidence_and_claims.md`). Never upgrade one into another through wording.
- **Frozen means frozen.** Pre-specified analyses are reported as specified, deviations are stated, exploratory
  results are labelled, sealed data stay sealed (`CLAUDE.md`). Unsuccessful and contradictory results stay in.
- **The author's narrative is preserved.** Improve how it is told. If the evidence does not support part of it,
  or a different organization would serve it better, say so with reasons and wait for the decision.
- **Numbers are generated, not typed.** Prose uses macros from `numbers.tex`; figures and tables are built by
  scripts that read saved tables.
- **Official template, untouched.** No edits to `acl.sty`, no spacing or font tricks, review mode on.
- **Every citation verified** to exist and to say what it is cited for, by reading the source.
- **The manuscript never leaves the machine.** No unpublished text, results or PDF to external services. Never
  call `aclpubcheck` directly (its default name check uploads the PDF); use `run_pubcheck.py`.
- **AI assistance is recorded and disclosed** as ACL policy requires; the authors remain responsible for every
  sentence (`references/responsible_nlp_and_ai_use.md`).
- **Do not touch `paper/`** (the earlier NeurIPS-format draft and its plans) unless the author says to. New work
  goes in the workspace the author names; the default suggestion is `paper_acl/`.
