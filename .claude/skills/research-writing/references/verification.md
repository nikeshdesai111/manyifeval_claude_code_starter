# Verifying claims, numbers and citations

Nothing enters the paper because it sounds right. Every factual statement has a source a reader (or a later
session) can check.

## 1. The claim ledger

Keep one ledger per section while drafting (scratchpad, or `paper/ledger/<section>.md` if the user wants it kept).
One row per factual claim:

| # | Sentence (short) | Claim type | Source (path, table, row/column) | Value as in source | Status | Checked |
|---|---|---|---|---|---|---|
| 1 | Last − middle, pooled k = 3–10 | number | `pilots/results_page_v2/tables/sig_position_last_mid_test.csv`, generator=llama, contrast=last_mid, column pp | 1.7080 (text: 1.71) | exploratory, train-replicated | yes |
| 2 | Matches built before outcomes | method | `src/mife/k10paper/ev/matches.py`; K10_TEST_PRESPEC §6 | — | — | yes |

Claim types: number, method/design fact, status/provenance, interpretation (cite the numbers it rests on),
citation. The row above is illustrative; take values from the table at the time of writing.

Rules:
- A number comes from a saved table, read at writing time (open the CSV; do not copy from the results page,
  PLACEMENT_AUDIT.md or memory without checking the table they cite). If a value exists only on the page or in a
  brief with no saved source, flag it (the placement audit found one such case, the truncation share).
- Rounding: one rule, applied once. Check that the rounded text value agrees with the table.
- Prefer tables written by code over tables parsed from a printout. A `*_SOURCE.txt` that says values were parsed
  from console output (e.g. `pilots/results_page_v2/tables/task_interaction_printed.csv`) marks lower provenance;
  use the computed table when one exists and tell the user when only the printed one does.
- One quantity, one estimate. Never put two estimates of the same quantity from different tables or subsets in one
  passage as if they were different things (the placement brief's task-interaction sentence did this: 22.2 from the
  printed table, all *k*, and 22.0 from `comp_varsplit_test.csv`, *k* ≥ 3). Choose one and state its subset.
- A method fact comes from the code or the frozen spec, not from a description of it.
- An interpretation lists the claims it depends on; if any is exploratory, the interpretation is too.
- When a table and a document disagree, the table wins and the user is told.

## 2. Mechanical checks

`python3 .claude/skills/research-writing/scripts/draft_check.py <file.tex|.md>` reports:
- `numbers`: every number with its line, to tick off against the ledger;
- `cites`: citation keys missing from the bibliography (`--bib report/neurips_draft/refs.bib` or the paper's bib);
- `style`: AI-prose patterns, intensifiers, stacked hedges, causal verbs near probe language, "strong baseline",
  "significant" without a test nearby, undefined internal labels.
It is a checklist generator, not a judge. Read every flag; many are fine in context.

## 3. Citations

**Never write a reference, a BibTeX entry, or a paper's finding from memory.** Hallucinated citations are named in
the NeurIPS 2026 handbook as a conduct violation, and the authors are responsible for every reference.

For each citation:
1. **Find it** by title or authors on arXiv, Semantic Scholar, ACL Anthology or the venue's proceedings (use the
   web-fetch agent or `curl` to public APIs, e.g. `https://api.semanticscholar.org/graph/v1/paper/search?query=…&fields=title,authors,year,venue,externalIds`
   or `http://export.arxiv.org/api/query?search_query=ti:…`). Send only the paper's title or authors, never project
   details.
2. **Confirm identity**: exact title, author list and order, year, venue (published version over preprint when one
   exists; arXiv-only papers stay labelled as preprints). Two sources agree, or one authoritative source.
3. **Get BibTeX programmatically** (DOI content negotiation `https://doi.org/<doi>` with
   `Accept: application/x-bibtex`, the ACL Anthology `.bib`, or the arXiv-generated BibTeX), then normalise the key.
4. **Confirm the cited content**: open the paper and check that it says what the sentence attributes to it, in the
   setting the sentence implies (labels, baselines, models). Paraphrase; never quote more than a short phrase.
5. **Record** in the ledger: key, what it is cited for, where it was checked (section/table of the cited paper).
6. **If any step fails**, write `\cite{TODO_verify_<author><year>}` and tell the user exactly what could not be
   verified. Do not substitute a similar-sounding paper.

Project resources:
- `paper/refs.bib` (built 2026-12-03, every entry verified) and `paper/CITATION_MAP.md` (which paper supports which
  statement, and how it was checked). Add new entries only after the same check, and record them in the map.
- `report/neurips_draft/refs.bib`: entries used in the earlier draft (k ≤ 5 study). Most were checked, but re-verify
  any entry before reuse, especially 2025–2026 preprints whose venues change.
- `~/Documents/NEED.pdf` (19 pages): the team's related-work corrections for the earlier draft. Read the relevant
  part before describing the closest work (Heo et al.; Ashok & May; Lugoloobi et al.; SAT Probe; Hewitt et al.
  2021; Binder et al.; MOSAIC; CSE; Rocchetti & Ferrara). `report/neurips_draft/CRITIQUE_2026-11-24.md` §2 lists
  the mis-descriptions found there.
- Known identity traps: "Lugoloobi et al." — the closest work is *LLMs Encode Their Failures: Predicting Success
  from Pre-Generation Activations* (arXiv 2602.09924, COLM 2026), not the earlier *LLMs Encode How Difficult
  Problems Are* (2510.18147); its abstract wording differs between versions. Ashok & May, *Language Models Can
  Predict Their Own Behavior* (arXiv 2502.13329) lists NeurIPS 2025 in its arXiv comments. Re-check both before
  citing.

## 4. Before a draft is declared done

- [ ] Every number ticked in the ledger against its table.
- [ ] Every method statement checked against code or spec.
- [ ] Every citation verified (steps 1–5) or visibly marked TODO and reported.
- [ ] Status labels present wherever a claim is exploratory or descriptive.
- [ ] Abstract and introduction numbers identical to the results section and tables.
- [ ] Nothing describes sealed data as read; nothing about pending work goes beyond `paper/PAPER_STATUS.md`.
