# ACL policies on anonymity, citation and ethics (snapshot: 2026-12-06)

Paraphrased from the official pages below, all read on 2026-12-06. This completes `venue_requirements.md`
(length, format, review criteria) and `responsible_nlp_and_ai_use.md` (checklist, integrity, AI assistance).

**This is a snapshot. Re-verify every page at stage 0 and in the week before submission, and record the check
in `VENUE_CHECK.md`.** Where a page and this file disagree, the page wins.

| Page | URL |
|---|---|
| ACL Policies for Review and Citation | https://www.aclweb.org/adminwiki/index.php/ACL_Policies_for_Review_and_Citation |
| ACL Anonymity Policy | https://www.aclweb.org/adminwiki/index.php/ACL_Anonymity_Policy |
| ACL Author Guidelines | https://www.aclweb.org/adminwiki/index.php/ACL_Author_Guidelines |
| ACLPUB: Submitting your paper for review | https://acl-org.github.io/ACLPUB/review-version.html |
| ARR call for papers; author guide (anonymity FAQ); author checklist | https://aclrollingreview.org/cfp, /authors, /authorchecklist |
| ACL Policy on Publication Ethics (approved through 2025-09-26) | https://www.aclweb.org/adminwiki/index.php/ACL_Policy_on_Publication_Ethics |
| ACL Code of Ethics (adopts the ACM Code of Ethics, 2018 version) | https://www.aclweb.org/portal/content/acl-code-ethics, https://www.acm.org/code-of-ethics |

The aclweb.org pages refuse scripted requests; open them in the browser. Not read: the 2023 working-group
report that the anonymity policy points to for its full rationale and its effect on awards; the reviewer-side
sections of the ethics policy beyond their headings. Read the report if the preprint decision is close.

## 1. Anonymity

### What the policy is now

- Submissions must be anonymized. That did not change.
- The anonymity *period* was abolished for deadlines after 12 January 2024 (ARR: from 15 February 2024).
  Authors may post, update and discuss a non-anonymous preprint at any time, including during review. The
  older rules (no preprint from one month before the deadline; no updates; no publicity) apply only to papers
  submitted before that date. The policy pages still carry the old text, marked as historical; do not apply it.
- Authors are "still cautioned against extensive advertising".
- Incentives remain for staying anonymous: ARR states that anonymous submissions get priority in borderline
  acceptance decisions and are eligible for special awards. The preprint status chosen on the ARR form matters:
  the "no non-anonymous preprint" option is **binding** until meta-reviews are released, on penalty of desk
  rejection. If unsure, choose the "considering" option.
- For ARR, "preprint" means anything public that reveals the authors' names for this work, not only arXiv
  (a withdrawn paper from another venue counts).
- Reviewers are asked to disclose outside knowledge of a paper and not to search for author identity.

Whether and when to post a preprint is the author's decision. List it in `AUTHOR_DECISIONS.md` with the
trade-off (visibility now versus borderline priority and award eligibility).

### What the manuscript must do

- No author names, affiliations or identifying URLs. Compile with `\usepackage[review]{acl}`; keep the title
  block space.
- Self-citation in the third person: "Gusfield (1997) showed", never "we previously showed (Gusfield, 1997)".
  Do not replace own work with "(Anonymous, 1997)" either; anonymous citations are also to be avoided. The one
  exception is a concurrent submission by the same authors, cited as anonymous and under review (§2).
- Do not send reviewers to material they cannot access, or to anything that names the authors: the project's
  repository, a project page, a personal site, a named dataset card or model card.
- Acknowledgements: no people, funding or institutions in the review version. ARR's checklist says the section
  then holds only the generative-AI disclosure; with nothing to disclose it is omitted.
- Supplementary material, code and data are anonymized too: file names, paths in logs and configs, user names,
  licence headers, notebook outputs, commit history, document metadata.
- Links: an anonymized repository service is fine; Dropbox, Google Drive and similar are not, because they
  track who opens the link.
- Prior non-archival versions (a workshop poster, a talk) are declared on the submission form, not in the paper.
- OpenReview confidential comments are visible to chairs, who do not know the authors: no names there either.
- If a previous ARR version was desk rejected for anonymity, the resubmission notes must say how it was fixed.

### Project-specific anonymity audit (run at stage 9)

`check_tex.py` and `check_acl_format.py` catch the common textual cases and PDF author metadata. They cannot
see everything. Check by hand:

- figure PDFs: author, title and producer metadata; file paths or user names inside text or tick labels;
- the repository name, cluster or machine names, institution-specific storage paths, job IDs;
- named internal artifacts that could be searched (dataset or split names coined by the project);
- hardware descriptions specific enough to identify a lab (state the class of hardware, not the asset);
- any existing public artifact of this project (a preprint, a repository, a results page): do not cite or link
  it in a way that says it is the authors';
- the earlier draft in another venue's format: reused text counts toward the 10% overlap limit only if that
  draft was published or submitted elsewhere; ask the author about its status.

## 2. Citation and comparison

- **Cite all relevant refereed work.** Authors "may be excused" for missing unpublished work, especially recent
  or little-cited preprints, but should cite sound, relevant work they know of even when it is not refereed,
  and must credit work that influenced theirs.
- **Refereed version first.** When a preprint has a refereed version, cite that, in addition to or instead of
  the preprint. `check_citations.py` marks arXiv-only entries so each can be looked up in the ACL Anthology.
  Cite the version actually used when versions differ in content.
- **Three-month rule.** Work appearing less than three months before the submission deadline is
  contemporaneous: cite and discuss it "to the degree feasible", with no obligation for comparisons that need
  new experiments or in-depth analysis. For the 4 January 2027 deadline the cut-off is about 4 October 2026;
  for a resubmission the reference point is the original deadline.
- **Comparison.** Failure to compare with non-contemporaneous empirical results can count against a paper
  however that work was published. Reviewers are told to be lenient about uncited recent preprints, not about
  uncited refereed work.
- **Accuracy.** References must be checked and must support the statements they are cited for (author
  checklist). Fabricated or unsupported references are a named desk-rejection cause, and reviewers are asked to
  flag citations that do not say what is claimed (issue G5). Do not rely on citation indices or on summaries.
- **Form.** Full author names; DOI where one exists, otherwise an ACL Anthology link; `\citet` when the
  citation is part of the sentence, `\citep` otherwise; one parenthesis for several citations.
- **Artifacts are cited too**: datasets, benchmarks, models, code and software, with version and licence
  (checklist B1, B2, C4).
- **Concurrent related submissions by the same authors** must cite each other, state the difference in
  related work, and be uploaded anonymized; cite as "Anonymous (year). Title. Under review." Stated contributions
  may not overlap. Thinly sliced papers can be desk rejected.
- **Overlap.** At most 10% of tokens shared with other published or submitted work, the authors' own included;
  the authors' own preprints are excluded from the limit. Two ACL submissions by the same authors must not
  overlap by more than 25% in content or results (ACLPUB).
- **Prior versions.** Earlier publications of the same line of work are disclosed and cited (anonymously where
  needed), with a clear statement of what is new.
- **No dual submission** to any archival venue during ARR review; no commitment and ARR resubmission at once.

Working rule for this skill: every entry in `refs.bib` is verified to exist (`check_citations.py`), and every
citation that supports a factual statement is verified by reading the cited passage, with the result recorded
(`subagent_reviews.md`, citation verifier). A citation that cannot be verified is removed or flagged, never kept
on trust.

## 3. Ethics

### The code

ACL adopts the ACM Code of Ethics (2018). The principles that bear on a research paper:

| Principle | What it asks of the paper |
|---|---|
| 1.1 Contribute to society; all people are stakeholders | say who could be affected by the work and its uses |
| 1.2 Avoid harm | consider misuse and unintended effects; mitigate or disclose |
| 1.3 Be honest and trustworthy | no misrepresentation of results, capabilities, limitations or data |
| 1.4 Be fair, do not discriminate | consider who is under-served or disadvantaged by the method or data |
| 1.5 Respect the work behind ideas and artifacts | credit, citation, licences |
| 1.6 Respect privacy; 1.7 Honour confidentiality | personal data in datasets and model outputs; unpublished material |
| 2.1 High quality of process and product; 2.2 competence | sound methods, honest reporting |
| 2.3 Know and respect the rules | licences, terms of use, venue policies |
| 2.4 Accept and provide professional review | engage with criticism; state limitations |
| 2.5 Thorough evaluation, including risks | evaluate impacts, not only performance |

### Ethics in ARR review

- Authors must follow the code. Reviewers answer whether limitations and societal impact are adequately
  discussed, whether there are ethical concerns, and whether the paper needs ethics review; flagged papers go
  to an ethics committee. ARR reserves the right to reject on ethical grounds.
- An "Ethical considerations" section is optional, encouraged, outside the page limit, placed after the
  conclusion, and may not contain new results.
- The Responsible NLP checklist is mandatory and reviewed (`responsible_nlp_and_ai_use.md` §1).

### What the ethics policy adds for authors

- Scientific integrity breaches: fabrication, falsification, selective reporting, flawed evaluation used
  without acknowledgement, failing to release promised artifacts, ignoring licences, inappropriate AI use
  (`responsible_nlp_and_ai_use.md` §3).
- Societal impact discussion must be relevant to the work, tied to a specific research problem, and hedged;
  views counter to the authors' conclusions must be made clear.
- Harmful content (hate speech, misinformation, depictions of violence and similar) may appear only when
  relevant and necessary, with a prior warning and a way to avoid it.
- **Coordinated disclosure**: a paper that presents a new adversarial technique for making models behave in
  harmful ways may be published only after the developers were notified with at least 30 days' notice, and the
  disclosure is documented. A model that simply behaves badly without an adversarial technique is not covered.
- Conflicts of interest are disclosed in OpenReview profiles.
- Authorship follows the four criteria; the first author and the author list are fixed at submission.
- Non-technical content must be essential to the technical content.

### For a paper that analyses instruction following in open models

Likely to need a sentence or a paragraph each, decided with the author: intended use and limits of a
compliance-prediction method (it predicts, it does not guarantee); what a false "will comply" forecast could
cost if someone relied on it; licences and terms of the benchmark and models; compute and its footprint;
the scope of models and languages studied. Coordinated disclosure applies only if the paper introduces a new
adversarial technique; an analysis of ordinary non-compliance does not. Human-subject items are usually not
applicable; say so.

## 4. AI-assisted writing

The full treatment, including the permitted kinds of assistance, the disclosure rule and how this skill keeps
the record, is in `responsible_nlp_and_ai_use.md` §4. Points added from the pages read for this file:

- The policy sentence is that use of generative tools to create content "should be fully disclosed in the
  Acknowledgements section"; ARR adds the Responsible NLP checklist item and, for code, the README.
- Disclosure applies to rebuttals and author responses as well as the paper.
- Authors are "encouraged to use ethically-sourced and open models" where they use LLMs in support of research.
- Any use outside the listed kinds is treated as inappropriate, and a generative model cannot be credited with
  new ideas plus new text in place of an author.
- Hidden or obscured text meant to steer automated processing is unallowable content and a desk-rejection or
  retraction ground.
- Review subagents used by this skill are part of the same assistance and are logged in `AI_USE_LOG.md`.
  Their reports are internal working material, not text for the paper.
