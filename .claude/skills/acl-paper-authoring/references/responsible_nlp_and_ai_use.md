# Responsible NLP checklist, publication ethics and AI assistance

Paraphrased from the ARR Responsible NLP Research page, the ARR call, and the ACL Policy on Publication Ethics
(read 2026-12-06). Re-read the live pages at stage 0; the checklist is revised between cycles.

Anonymity, citation policy, the code of ethics and further points on AI-assisted writing are in
`anonymity_citation_ethics.md`. Review subagents (`subagent_reviews.md`) count as AI assistance and are logged.

## 1. The Responsible NLP checklist

It is a form submitted with the paper (due within 48 hours of the deadline), used by reviewers, and published
with accepted papers. Incorrect, incomplete or misleading answers can cause desk rejection. The common failure is
answering "yes" to everything without section references.

Rules for answering: "yes" names the section where the information is; "no" gives a justification or the missing
information; a justified "no" is acceptable and is not grounds for rejection. Draft the answers in
`CHECKLIST_DRAFT.md` while writing, so that each "yes" points to text that exists.

| Item | Asks whether the paper | Where it usually lives |
|---|---|---|
| A1 | describes its limitations: assumptions, robustness to their violation, scope of claims (datasets, languages, runs), factors that affect performance | Limitations |
| A2 | discusses potential risks: misuse, unintended harm, fairness, privacy, security, environmental cost, dual use | Ethical considerations |
| B (gate) | used or created scientific artifacts (code, data, models). Almost always yes | - |
| B1 | cites the creators of every artifact used, with version and URL | Setup / appendix |
| B2 | states the licence or terms of each artifact used or released | Setup / appendix |
| B3 | discusses whether use matched the artifacts' intended use, and states intended use of new artifacts | Setup / ethics |
| B4 | describes checks for personal or offensive content in data collected or used, and anonymization | Data section / appendix |
| B5 | documents artifacts: domains, languages, phenomena; states the language of the data even for standard benchmarks | Data section |
| B6 | reports data statistics: number of examples, split details | Setup |
| C (gate) | ran computational experiments | - |
| C1 | reports parameter counts, total compute budget (including experiments not in the final paper) and infrastructure | Appendix |
| C2 | describes the experimental setup, the hyperparameter search and the chosen values, and which data were used to choose them | Method / appendix |
| C3 | reports descriptive statistics (error bars, intervals) and makes clear whether a number is a single run, a mean or a maximum | Results / captions |
| C4 | reports implementation, version and settings of existing packages used | Appendix |
| D1-D5 | human annotators or participants: instructions, recruitment and pay, consent, ethics board, demographics | Usually not applicable; say so and why |
| E1 | used AI assistants in research, coding or writing, and reports how | Acknowledgements and this answer |

For a controlled-experiment paper on open-weight models and a public benchmark, the items that need real text
are A1, A2, B1-B6, C1-C4 and E1. Collect the facts for B and C from the repository's own records (model
revisions, licences, seeds, hardware, run times) during intake; they are verified facts like any other and go in
the claim ledger.

## 2. Limitations and ethics sections

- Limitations is required and is read by reviewers as a signal of rigour. Reviewers are instructed not to
  penalize honesty and not to recycle stated limitations as weaknesses.
- It discusses limits of the work in the main text only. No new results, figures or analyses.
- Write each limitation as: what was not done or cannot be concluded; why it matters for which claim; what
  direction the bias or uncertainty runs if known. A generic list ("more models, more languages") says nothing.
- The ethics policy asks that inferences be "appropriately hedged" and that perspectives counter to the authors'
  conclusions be made clear when they are not self-evident.

## 3. Scientific integrity (what the ethics policy names as breaches)

Relevant to writing: fabrication; falsification or manipulation of results or figures; **selective reporting**
(omitting data or results so that the picture misleads, or statistics chosen to inflate importance); continued use
of evaluation measures known to be flawed without saying so; promising code or data and not releasing them;
ignoring licences; inappropriate use of AI; plagiarism, including paraphrase by tool and reuse of one's own text
or figures without citation (overlap limit 10% of tokens).

Consequences for this skill: unsuccessful, null and contradictory results stay in the paper or its appendix with
their status; a figure never crops, smooths or re-scales in a way that changes the reading; a release statement
is written only if the author confirms the release.

## 4. AI assistance: what ACL allows and what must be disclosed

The policy lists the permitted kinds of generative assistance and states that any use not listed is inappropriate:

| Kind | Disclosure |
|---|---|
| (a) Language help: paraphrasing or polishing the authors' own content | Proofreading-level use need not be disclosed |
| (b) Short-form input assistance (predictive typing) | Not required |
| (c) Literature search | Normal citation accuracy applies |
| (d) Low-novelty text: generated text about pre-existing ideas | State where it was used; show it was checked and is properly cited |
| (e) New ideas from a model (framing, topics) that the authors then develop | Disclose |
| (f) New ideas plus new text | A model cannot meet the criteria for authorship |

Also: generative tools cannot be listed as authors; use to create content is disclosed in the Acknowledgements
and in checklist item E1 (the review version's Acknowledgements holds only this disclosure); coding assistance
may be described in the README as well; the authors are fully responsible for the correctness of methods,
results and writing, and for checking plagiarism; text must be addressed to human readers and visible to them.

Authorship itself requires all four of: substantial contribution to the work; drafting or critically revising
it; approving the final version; accepting accountability for all of it.

### What this means when this skill writes the manuscript

Drafting a manuscript from an author's plan is more than polishing. Treat it as follows and tell the author so
at intake, because how much the assistant drafts is their decision:

1. **The science comes from the author.** Claims, contributions, interpretation and the choice of results come
   from the plan and the saved results. Where the assistant proposes a framing, an interpretation or a new
   analysis, it is marked as a proposal, the author accepts or rejects it, and an accepted one is logged as
   kind (e).
2. **Keep `AI_USE_LOG.md`.** For each session: which sections were drafted or revised by the assistant, from
   what author material; which figures, tables or code it produced; which ideas originated with it; what the
   author reviewed. The log makes the disclosure accurate instead of reconstructed.
3. **Author review is real.** The hand-off lists every section for author reading. A section is "author
   approved" only when the author says so. The four authorship criteria apply to the human authors for the
   whole paper, including text they did not type.
4. **Every citation and number is checked against its source** by reading it. This is where generated text most
   often fails, and it is a named desk-rejection cause.
5. **Draft the disclosure** for the author to edit: a specific sentence for the Acknowledgements and the E1
   answer, naming the tool and the scope (for example drafting and revision of text from author-written plans,
   figure and table code, literature search), and stating that the authors reviewed and take responsibility for
   all content. Do not understate the scope.
6. **No hidden text**, no instructions aimed at automated reviewers, nothing invisible in the PDF.
   `check_acl_format.py` looks for white or tiny text.
7. **Confidentiality.** Unpublished manuscript text, results and reviews are not sent to third-party services.
   Citation checks send only titles and identifiers of published work.

Whether the planned degree of assistance is acceptable under kinds (a) to (f) is the author's judgement to make
with the policy in front of them. Raise it as an author decision at Gate A; do not decide it.
