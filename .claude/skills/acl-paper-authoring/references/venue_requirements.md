# ACL / ARR requirements (snapshot: 2026-12-06)

This is a dated snapshot, paraphrased from the official pages. **It goes stale.** Before any formatting or
submission decision, run the re-verification below and record it in the workspace's `VENUE_CHECK.md`.

## Sources (the authority, in this order)

| Page | URL | Read on |
|---|---|---|
| Target conference call | https://2027.aclweb.org/calls/main/ | 2026-12-06 |
| ARR call for papers | https://aclrollingreview.org/cfp | 2026-12-06 |
| ARR dates and venues | https://aclrollingreview.org/dates | 2026-12-06 |
| ARR author checklist | https://aclrollingreview.org/authorchecklist | 2026-12-06 |
| ARR author guide | https://aclrollingreview.org/authors | 2026-12-06 |
| Responsible NLP checklist | https://aclrollingreview.org/responsibleNLPresearch | 2026-12-06 |
| ARR reviewer guidelines | https://aclrollingreview.org/reviewerguidelines | 2026-12-06 |
| ARR review form | https://aclrollingreview.org/reviewform | 2026-12-06 |
| ACLPUB formatting guidelines | https://acl-org.github.io/ACLPUB/formatting.html | 2026-12-06 |
| Official style files | https://github.com/acl-org/acl-style-files (commit `d5adc82`, 2026-06-29) | 2026-12-06 |
| ACL Policy on Publication Ethics | https://www.aclweb.org/adminwiki/index.php/ACL_Policy_on_Publication_Ethics (approved through 2025-09-26) | 2026-12-06 |

Anonymity, citation and ethics policies (ACL Policies for Review and Citation, Anonymity Policy, Author
Guidelines, Code of Ethics, ACLPUB "Submitting your paper for review") are covered in
`anonymity_citation_ethics.md`, with their own source table. Still not read (read them at re-verification):
the sustainable reviewing announcement, the 2023 anonymity working-group report, ACLPUB "Submitting the final
version", the ARR submission form fields.

## Re-verification (stage 0, and again in the week before submission)

1. Confirm the target venue and cycle with the author. Fetch the conference call and the ARR dates page; record
   the ARR submission deadline, the commitment deadline and any theme track.
2. Fetch each page in the table. For each section below, compare and edit this file; change the "Read on" date.
   The aclweb.org admin wiki refuses plain scripted requests; open it in the browser.
3. Run `scripts/check_upstream.py` for the style files.
4. Write `VENUE_CHECK.md` in the workspace: date, pages read, what changed, what could not be read.
5. Anything that conflicts with this file: the live page wins.

## Target venue as of this snapshot

- ACL 2027, Kyoto, 17-22 August 2027 (main conference 20-22 August). Submission is through ARR on OpenReview.
- **ARR submission deadline for ACL 2027: 4 January 2027, 23:59 UTC-12.** Commitment and notification dates: TBA.
- Papers not selected for the main conference are considered for Findings automatically.
- Special theme: homogenization and knowledge collapse in LLMs. Area list includes "Interpretability and Analysis
  of Models for NLP" and "Language Modeling"; ARR contribution types include "Model analysis & interpretability".
  Area and contribution type are author decisions.

## Length and required sections

- Long paper: up to 8 pages of content at review; 9 at camera-ready. Short paper: 4, then 5.
- All main-text figures and tables count toward the limit.
- **Limitations**: required, titled exactly "Limitations", after the conclusion and before the references, no page
  break before it, does not count toward the limit. It may not contain new experiments, figures, methods, analysis
  or results. Missing it is a desk rejection; using it for extra content can be one.
- **Ethical considerations**: optional, recommended title "Ethical considerations", same placement and same
  content restriction, does not count.
- References: unlimited. Appendices: after the references, unlimited, **two-column** except math-heavy sections.
- Limitations, ethics, references and appendices are in the same PDF as the paper.
- Reviewers are not required to read appendices. Anything needed to assess novelty, claims or soundness (related
  work, key method details, core discussion) belongs in the main text. Related work only in the appendix, extra
  results in Limitations, or squeezed vertical space are named as length abuse and grounds for desk rejection.
- Abstract: at most 200 words.

## Format (official style files, unmodified)

- A4. Margins 2.5 cm all round. Two columns of 7.7 cm with a 0.6 cm gap (text width 16.0 cm, column height 24.7 cm).
- Times Roman 11 pt body; abstract, captions, bibliography 10 pt; footnotes 9 pt; section titles 12 pt bold.
- Review version: `\usepackage[review]{acl}` (line-number ruler, page numbers, anonymous). No acknowledgements of
  people or funding. Keep the space for author names.
- Figures and tables: near first mention; at least one column wide, no text wrapped around them; wide ones may
  span both columns and combine subfigures. Prefer vector graphics. **Text and numbers in figures and tables
  should use the document text size whenever possible and must be clearly readable on printed A4**; abusing font
  size or spacing in figures or tables, or using text that is not visible to humans, can be desk rejected.
- Captions below figures and tables, 10 pt.
- Colour is allowed, but nothing may rely on colour alone; greyscale readability is strongly encouraged.
- Hyperlinks dark blue (#000099), not boxed (the style file does this).
- Citations: `\citet` when the citation is a sentence constituent, `\citep` otherwise; never "(Smith, 2020)
  showed". Cite the refereed version when one exists, in addition to or instead of the preprint. References should
  carry DOIs where they exist, or ACL Anthology links. Full author names.
- Sections numbered with Arabic numerals; Limitations, ethics and acknowledgements unnumbered.
- Title in title case. Title and abstract metadata entered on OpenReview must be plain Unicode, no LaTeX.
- The style files and the standard vertical spacing may not be modified. No `\vspace` hacks, font changes,
  margin changes, or templates from other venues.

## Anonymity, originality, citation (summary; detail in `anonymity_citation_ethics.md`)

- Two-way anonymized. No author names, affiliations, identifying URLs or self-references of the form "we
  previously showed". Cite own work in the third person. Do not point reviewers to material they cannot access.
- Supplementary material and repository links must be anonymized; no Dropbox or Drive links (they track access).
- Non-anonymous preprints are permitted at any time; the preprint status on the form is binding if the
  no-preprint option is chosen.
- Text overlap with other work, including the authors' own published papers, at most 10% of tokens (own preprints
  excluded). Concurrent related submissions by the same authors must cite each other, discuss the difference, and
  be uploaded anonymized.
- Work published less than 3 months before the deadline is contemporaneous: cite it if known, no obligation to
  compare in depth. Refereed work older than that is expected to be cited where relevant.
- Fabricated or unsupported references ("hallucitations") are listed as a desk-rejection cause. The author
  checklist asks that references be checked and that they support the claims they are cited for.
- No dual submission to any archival venue while under ARR review.

## AI assistance, authorship, checklist

See `responsible_nlp_and_ai_use.md` for the detail. In brief: generative tools cannot be authors; use beyond
proofreading must be disclosed in the Responsible NLP checklist and the Acknowledgements; in the review version
the Acknowledgements section contains only that disclosure; all text must be addressed to and visible to human
readers (prompt injections are desk rejected); the authors are responsible for everything.

## Outside the PDF (author actions; list them at hand-off)

- Every author: a complete OpenReview profile (affiliation and education history, ORCID, emails, conflicts,
  DBLP and Anthology links where relevant). Email-only co-authors are no longer accepted. Profiles can take
  time to be approved. Deadline for non-submitting authors: one week after the submission deadline.
- Author list and order are fixed at submission.
- **Sustainable reviewing policy (from October 2026):** a submission is guaranteed review only if it nominates a
  qualified service contributor (reviewer, area chair or senior role) who vouches that the paper is ready for a
  top-tier venue and registers within 48 hours of the deadline. One person can cover at most two submissions.
  Without one, the paper enters a lottery and may be desk rejected.
- Responsible NLP checklist: a separate form, due within 48 hours of the submission deadline.
- Area, contribution types, preprint status, concurrent-submission upload, resubmission link if any.
- Software and data as separate anonymized archives.

## How reviewers will judge the paper

ARR review form: paper summary; strengths; weaknesses; comments. Scores: **Soundness** (1-5: does the study
support its claims; 3 = main claims supported, 4 = all claims supported), **Excitement** (1-5), **Overall**
(4 = conference, 3 = Findings, 2 = resubmit next cycle), plus reproducibility (1-5), datasets, software, ethics,
and a limitations and societal impact question. Findings acceptance turns mainly on soundness and
reproducibility; the main conference also weighs novelty and impact.

Reviewers are told to check for these problems in papers (codes from the reviewer guidelines; use them in our own
reviews):

- M1 LLM-only evaluation without validation. M2 reproducibility gaps (hyperparameter selection, availability of
  code and data). M3 undisclosed data quality issues. M4 unmotivated selection of models or benchmarks relative to
  the claim's scope. M5 incomplete assumptions or proofs.
- T2 unclear licence or release terms for artifacts.
- R1 misleading statistics or presentation, best-of-unknown-N results, baselines not tuned fairly. R2 claims wider
  than the sample (a few benchmarks are not "reasoning"; models of one size are not "LLMs"). R3 speculation
  presented as conclusion. R4 overclaiming or misleading framing (for example "understand" without validating the
  construct). R5 missing or inappropriate significance assessment; effect sizes welcome.
- G1 unclear research question or contribution. G3 missing or misrepresented related work. G4 key terms undefined.
  G5 citations that do not say what they are cited for.

Reviewers are told *not* to treat these as weaknesses: results that are unsurprising, negative, not
state-of-the-art, from a simple method, on a narrow topic; a requested extra experiment the claim does not need;
no comparison to a closed model unless the claim requires it; an honest limitation. Write for that reviewer:
make the claim's scope explicit so that what is not needed is visibly not needed.
