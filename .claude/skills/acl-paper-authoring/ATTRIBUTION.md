# Attribution, vetting record and maintenance

Built 2026-12-06. Nothing in this skill contains results, narrative or figure choices for the project's paper.

## 1. K-Dense scientific-agent-skills: what was vetted and what was done

Source: https://github.com/K-Dense-AI/scientific-agent-skills, commit `4c84072e38c381581b8217a314211d24cc20a4d3`
(2026-11-30), MIT licence, 177 skills. Reviewed in an isolated scratch directory: file lists, SKILL.md structure,
every script's imports, and a search of each tree for network calls, subprocess use, dynamic evaluation,
environment-variable access, install commands and API keys.

| Skill | Decision | Reason |
|---|---|---|
| `peer-review` | **Installed** at `.claude/skills/peer-review/`, content unchanged apart from a manual-only front-matter flag | Standard-library scripts, no network; claim-evidence matrix, statistics and reproducibility audit and review scaffold fit the review stage. Its biomedical reporting-guideline selector is not used |
| `citation-management` | **Installed, trimmed** at `.claude/skills/citation-management/` (manual-only) | DOI and arXiv to BibTeX, metadata validation and BibTeX formatting through public bibliographic APIs. The Google Scholar scraper and its guide were removed. It has no ACL Anthology support, so `scripts/check_citations.py` here covers that |
| `scientific-writing` | Not installed; three ideas adopted | Offline and safe, but built around biomedical reporting guidelines, IMRAD and a hash-bound manifest system that would duplicate and conflict with the project's `research-writing` skill and the claim ledger here. Adopted in our own words: confirmatory / exploratory / descriptive labelling, binding every number to a source, an explicit AI-use and author-approval record |
| `venue-templates` | Not installed; one idea adopted | Bundles journal, grant and poster scaffolds but no ACL template, and its ACL guidance is a pointer to the ARR pages. We bundle the official ACL files directly. Adopted: the rule that venue requirements are re-verified against live pages before use |
| `scientific-visualization` | Not installed | Overlaps and would compete with the project's `scientific-figures` skill, which is already tuned to this project's identities and statistics. Its publisher profiles target journals. Its checks that we lacked (greyscale preview) are provided by `render_pages.py --gray` |
| `scientific-schematics` | Rejected | Generates diagrams with a third-party image model through an API key, sending content to an external service; contrary to the project rule that diagrams are code |
| `literature-review`, `paper-lookup`, `scientific-critical-thinking`, `statistical-analysis` | Not installed | Not needed for authoring from a finalized plan; the first two bundle the same external-API or generated-image paths. Can be revisited if the author wants a literature search stage |

Each installed skill carries an `UPSTREAM.md` with its commit, local changes and security notes. Both are set to
`disable-model-invocation: true`, so they never trigger by themselves or compete with the project's own skills.

## 2. Official ACL material

- Style files: verbatim from https://github.com/acl-org/acl-style-files at commit
  `d5adc823ff0f80f98c80405ca0ab66c68e684409` (see `templates/acl/UPSTREAM.md`, `templates/acl/SHA256SUMS`).
- `references/venue_requirements.md` and `references/responsible_nlp_and_ai_use.md` paraphrase the ACL 2027
  call, the ARR call, author checklist, author guide, dates page, reviewer guidelines, review form and Responsible
  NLP checklist, the ACLPUB formatting guidelines, and the ACL Policy on Publication Ethics, all read 2026-12-06.
  Requirements are paraphrased, not copied; the live pages are the authority.

- **ACL pubcheck**: https://github.com/acl-org/aclpubcheck, commit `fb584f3de4b0c1d68b6e02f961e896c12440644b`
  (2026-11-04), MIT, installed into `.venv-paper` (not vendored) with its pinned dependency `rebiber`. Vetted
  2026-12-06 by reading its source. Finding: its default reference-name check (`name_check.py`) uploads the
  whole PDF to a third-party service (ref.scholarcy.com) through `curl`. `scripts/run_pubcheck.py` therefore
  always passes `--disable_name_check`, and the skill forbids calling `aclpubcheck` directly. Its README says
  it targets camera-ready layout and gives false margin errors on the review ruler, so the wrapper checks a
  temporary copy compiled with the `final` option. `metadatachecker.py` and `googletools.py` (Google Sheets,
  for publication chairs) are not used. Tested: clean on the synthetic paper; reports a margin error when
  text is pushed into the right margin.
- `references/anonymity_citation_ethics.md` paraphrases the ACL Policies for Review and Citation, the ACL
  Anonymity Policy, the ACL Author Guidelines, ACLPUB "Submitting your paper for review", the ARR anonymity
  FAQ, the ACL Policy on Publication Ethics and the ACL Code of Ethics (ACM Code, 2018), read 2026-12-06.

## 3. Papers studied

The eight papers in `references/exemplars.md`, read from arXiv HTML versions (abstract, introduction,
structure, captions, discussion, limitations and conclusion in full; method and results in part). Principles
are stated in our own words; no passage is reproduced.

## 4. Project skills this one depends on

- `.claude/skills/research-writing/` (built 2026-12-02; its own `ATTRIBUTION.md` credits Orchestra Research's
  ml-paper-writing and the writing guides it draws on). Used as is. Its NeurIPS reviewer criteria and
  requirements are superseded here by the ARR equivalents; nothing in it was edited.
- `.claude/skills/scientific-figures/` (built 2026-12-02). Used as is. `scripts/acl_figure.py` overrides its
  NeurIPS widths and type sizes in memory only.

## 5. What is new here

The ten-stage workflow with decision authority and two gates; the predictive / explanatory / causal claim
vocabulary and status table; the claim ledger with machine-verified number macros; the ACL exhibit decision
procedure and geometry; the three-part independent review mapped to the ARR review form and issue codes; the
ACL template workspace; the build, source, PDF, render, citation and upstream checkers; the AI-use log tied to
the ACL policy.

## 6. Author authorizations recorded in this skill (2026-12-06)

- Invoking `/acl-paper-authoring` authorizes use of all four supporting skills without separate invocation.
- Fresh, independent subagents are authorized for scientific review, editorial review, citation verification
  and figure evaluation inside the authoring workflow (`references/subagent_reviews.md`). Nothing else.
- The main skill stays manual-only.

## 7. Maintenance

- Venue rules: re-verify at the start of manuscript work and again in the week before submission
  (`references/venue_requirements.md`, "Re-verification"). `scripts/verify_setup.py` warns when the snapshot is
  more than 30 days old.
- Style files: `scripts/check_upstream.py`; on a change, replace the bundled files and regenerate `SHA256SUMS`.
- K-Dense skills: to update, re-run the vetting in §1 on the new commit before copying anything.
- Do not put results, numbers or narrative decisions for a specific paper into this skill. They belong in the
  paper workspace.
- Tested 2026-12-06 with `scripts/verify_setup.py --smoke` and a synthetic four-page paper: clean build under
  the official style, all checkers passing, and each checker shown to fail on an injected violation (wrong
  ledger value, modified style file, missing review option, spacing hack, shrunken table, exhibit in Limitations,
  missing Limitations, over-length content, white and 4 pt text, undefined citation key, fabricated reference).
