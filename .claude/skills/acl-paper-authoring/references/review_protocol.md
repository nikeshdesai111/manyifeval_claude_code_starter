# Manuscript review protocol

Three reviews per round, each written to `reviews/roundN_<kind>.md` before any revision. A review held only in
mind approves the draft.

**Independence.** The reviewer must not inherit the drafter's sense of what the text means. The author has
authorized fresh subagents for scientific review, editorial review, citation verification and figure evaluation;
that is the default, with the briefs and rules in `subagent_reviews.md`. Each reviewer gets only the compiled
PDF, the claim ledger, the specifications it needs and this protocol, and is told to find problems. Fallback
when subagents are unavailable: a separate pass that begins from the rendered PDF pages, read in order, before
any source file is opened; say in the round summary that the review was not independent. In both cases findings
are written first and fixes second, and the authoring session checks every finding before acting on it.

**Severity.**
- *Blocker*: a false or unsupported statement; a number that does not match its source; an unverified or
  misattributed citation; sealed data described as known; a pre-specified analysis misreported or silently
  dropped; a desk-rejection risk (length, Limitations, anonymity, template); a silent departure from the author's plan.
- *Major*: a claim stronger than its evidence type or scope; a missing control, baseline or caveat a reviewer
  would raise; an argument out of order; a section a newcomer cannot follow; an exhibit that does not show its claim.
- *Minor*: wording, repetition, length, style, small layout problems.

Each finding: location (page, section, line number from the review ruler), what is wrong, why it matters, a
concrete fix, and whether the fix needs the author.

## Part A - Scientific review

Work from the PDF and the ledger. For each dimension, list findings or write "none found" with what was checked.

1. **Scientific validity.** Does each conclusion follow from the experiment described? Is there a simpler
   explanation the design does not exclude? Are the constructs (what is being called "following an instruction",
   "difficulty", "information") operationalized where they are first used?
2. **Claim-evidence alignment.** Build the claim-evidence matrix for every claim in the abstract, the
   contribution list, each results topic sentence, each caption and the conclusion: claim, location, evidence,
   evidence type, status, scope, support level. The peer-review skill's template and validator can hold it
   (`.claude/skills/peer-review/assets/claim_evidence_matrix_template.csv`,
   `.claude/skills/peer-review/scripts/validate_claim_evidence.py`). Flag: any claim missing from the ledger; any verb that does not fit the
   evidence type (`evidence_and_claims.md` §1); abstract or conclusion stronger than the results section.
3. **Methodological soundness.** What was manipulated, held fixed, randomized, sampled? Leakage between
   training and evaluation data; selection on the outcome; baselines given the same information and tuning;
   choices made after seeing held-out data.
4. **Statistical rigour.** Unit of analysis and of resampling; interval type and level stated; paired
   comparisons analysed as paired; multiplicity family and correction; "no effect" claims backed by an interval;
   power for the smallest effect that would matter; single runs versus aggregates clear. The peer-review skill's
   `statistical_reproducibility_template.json` is a usable checklist.
5. **Pre-specification and status.** Compare every confirmatory result with the frozen specification: same
   estimand, same data, same test. Deviations stated? Exploratory results labelled at the claim and the caption?
   Every pre-specified analysis accounted for, including failed and dropped ones? Contradictory results present
   at full resolution?
6. **Novelty and significance.** Is the difference from the closest prior work stated specifically and
   accurately (read those papers' abstracts and relevant sections; do not rely on the draft's description)? What
   would a researcher do differently after reading this paper? Any "first" claim checked?
7. **Reproducibility.** Could a reader rerun the main result from the paper, appendix and released material:
   models with revisions, data and splits, prompts, decoding settings, seeds, hyperparameters and how they were
   chosen, compute, code availability? Score it on the ARR 1-5 scale.
8. **Limitations and reviewer objections.** List the five objections a sceptical ARR reviewer is most likely to
   raise, using the guideline codes (M1-M5, R1-R5, G1-G5 in `venue_requirements.md`). For each: is it answered
   where the claim is made, acknowledged in Limitations, or unaddressed? Separate real weaknesses from requests
   the claim does not require.
9. **Scores.** Give Soundness, Excitement and Overall on the ARR scales, each justified by findings above, and
   the single change that would most raise each. Low soundness needs a named fault.

## Part B - Editorial review

Read as the ACL reviewer of `writing_principles.md` §1, first page first.

1. **First-page test.** After the title, abstract, Figure 1 and contribution statement only: what is the
   question, what was done, what was found, how strongly? Compare with the plan's intended takeaways.
2. **Narrative coherence.** Write the argument as a chain from the section openings alone. Missing links, links
   out of order, sections that do not advance it, results with no stated consequence.
3. **Fidelity to the author's plan.** Every planned contribution present at the planned prominence? Anything
   added that the plan does not contain? Any change of emphasis? Each difference is either listed in
   `AUTHOR_DECISIONS.md` or a blocker.
4. **Newcomer pass**, per section: restate its point in two sentences; mark each place a reader would stop
   (undefined term, symbol, unexplained step, number with no reference); each likely misreading; what is missing;
   what is excess.
5. **Intuition before formalism.** Does every formal definition come after an example or a plain statement of
   what it is for? Does every number come with what it means?
6. **Writing quality.** Run `research-writing/scripts/draft_check.py all`. Then read for: generic or promotional
   phrasing; stacked hedges; sentences that restate an exhibit; repeated explanations; inconsistent terms;
   paragraphs without a point in the first sentence; machine-drafted patterns (`writing_principles.md` §5).
7. **Consistency.** Terms, symbols, model names and order, units, decimals; the same number the same everywhere
   (guaranteed by macros, so check typed numbers); cross-references; abstract, introduction, results, captions and
   conclusion telling the same story at the same strength.
8. **Citations.** `scripts/check_citations.py` clean, and the citation-verifier report (`subagent_reviews.md`)
   read. For every citation that supports a factual statement, the
   source was opened and says what it is cited for. Refereed versions cited where they exist. Closest work
   described fairly. No self-identifying citations.
9. **Space.** Where is the paper spending pages relative to the budget and to what the argument needs? What is
   repeated? What in the appendix is needed in the main text to judge the claims, and the reverse?

## Part C - Visual and formatting review

Inputs: `render_pages.py` output (colour and greyscale pages, contact sheet), and the `check_acl_format.py`,
`run_pubcheck.py`, `check_tex.py` and `build_paper.py` reports. Look at every page image at full size.

1. **Compliance** (`venue_requirements.md`): A4; content within 8 pages (or 4) up to the end of the conclusion;
   Limitations present, titled exactly, after the conclusion, with no results or exhibits; references then
   appendices; appendices two-column; review mode with ruler and page numbers; anonymous (authors, affiliations,
   acknowledgements, URLs, repository names, file metadata, self-citation phrasing); abstract within 200 words;
   style files unmodified; no spacing or font hacks; fonts embedded, no Type 3; no hidden or tiny text; no
   leftover comments, TODO marks or revision notes.
2. **Each figure and table**, at printed size and in greyscale: readable text; the caption's first sentence
   matches what is seen; the claim's comparison is visible; intervals and references present and named; consistent
   identities across exhibits; nothing relies on colour alone; tables use booktabs, aligned numbers, stated
   bolding rule. Apply the cold-reader critique in `scientific-figures/references/review_protocol.md`.
3. **Layout.** Figure 1 on page one; floats near first reference and in order; no float-only pages in the main
   text; no stranded heading at a column bottom; no single short line ending a paragraph at a column top; columns
   balanced on the last page; overfull boxes; equations and tables inside the column; footnotes not split;
   consistent spacing around floats.
4. **Whole-paper impression** from the contact sheet: is the ratio of text to exhibits sensible; do the exhibits
   look like one family; is any page a wall of text or a wall of floats?

## Round summary

End each round with: counts by severity; blockers and majors in priority order with owner (assistant or author);
what was checked and found clean; what could not be checked and why. Revision proceeds from this list. The
review stage ends when a round has no blocker and no major that the assistant can fix.
