# Review protocol and checklists

Run A and B on every substantial draft, then C. Write the findings down before revising; a review held only in
mind tends to approve the draft.

## A. Newcomer read

Adopt a reader who knows ML and LLMs, has never seen this project, and has read only what precedes this passage.
1. **Restate** the passage's main point in two sentences as they would. Does it match the intended claim?
2. **Stops:** where would they pause — an undefined term, a symbol, a project label, a jump in logic, a number
   without a reference point?
3. **Misreadings:** what could they wrongly conclude? (A small pooled effect read as "position barely matters";
   "the probe knows"; train read as test; pointwise read as corrected; a substitution loss read as "no
   information".)
4. **Missing:** what would they need to follow or trust it (an example, the fixed/varied list, the unit, the
   baseline, the status)?
5. **Excess:** what could go without loss (repeated definitions, detail better in the appendix, numbers the claim
   does not need)?
6. **Next question:** what will they want to know next, and does the next paragraph answer it?

## B. Critical NeurIPS reviewer read

Use the 2026 criteria: quality (technically sound, claims supported, honest about weaknesses), clarity
(well organised, enough to reproduce), significance (others would use or build on it; advances understanding
demonstrably), originality (new insights or deeper understanding; a new method is not required).
1. **Claims vs evidence:** list each claim with its strength; is any stronger than its evidence or status? Any
   causal or mentalistic wording about probes?
2. **Baselines and controls:** would a reviewer say the gain is type identity, base rates, calibration, capacity,
   the layer search, or text-visible information? Is that answered where the claim is made?
3. **Statistics:** unit of resampling, interval type, multiplicity, small subgroups, exploratory status —
   stated? Any "no effect" without an equivalence test?
4. **Confounds and design:** anything held fixed that a reviewer would think varies (or vice versa)?
5. **Novelty and related work:** is the closest work described accurately? Is the claimed difference real and
   specific? Any "first" without checking?
6. **Scope:** generalisation stated beyond these rule types, tasks, models, decoding?
7. **Clarity:** could an expert reproduce the step from main text plus appendix?
8. **Score it** (1–4 on each criterion) with the single change that would most raise each score.

## C. Accuracy and consistency pass

- `references/verification.md` §4 checklist.
- `scripts/draft_check.py` flags read and resolved.
- Terms and notation as in `project_science.md` §1–2; model order fixed; units present.
- Cross-references and exhibit references correct; figure/caption/text agree.
- Abstract, introduction, contributions, results topic sentences, captions and conclusion tell the same story at
  the same strength.

## D. Severity for reporting a review

- **Blocker:** a false or unsupported claim, an unverified citation, a number that does not match its table, sealed
  data described as read, a silent change to an approved decision.
- **Major:** a claim stronger than its evidence, a missing control or caveat a reviewer would cite, a passage a
  newcomer cannot follow, an argument out of order.
- **Minor:** wording, repetition, length, style.
Fix blockers and majors by changing the substance; do not paper over them with hedges.

## E. Drafting checklist (per section)

- [ ] Section brief written (objective, reader state, claims and evidence, progression, deferrals).
- [ ] Approved plan consulted; conflicts raised.
- [ ] First sentences alone carry the argument.
- [ ] Every claim has evidence, scope and status; interpretation after every number.
- [ ] Hardest concept explained the best of at least two candidate ways.
- [ ] No term used before definition; no re-definition of earlier terms.
- [ ] No generic AI-prose patterns (`WRITING_STYLE.md` §5); no intensifiers doing the work of evidence.
- [ ] Exhibits referenced at the claim, with what to see.
- [ ] Ledger complete; citations verified.

## F. NeurIPS 2026 requirements (checked 2026-12-02 against the official pages; re-check for the actual submission)

Mandatory (desk rejection risk):
- Main text at most 9 content pages including figures and tables (camera-ready: one extra page); references,
  appendices and the checklist do not count. NeurIPS 2026 LaTeX style only, no margin or font changes.
- The NeurIPS paper checklist included (in the style file, after references and appendices). Answers yes / no / NA
  with a short justification pointing to sections; "no" is generally not grounds for rejection.
- Full anonymity, including supplementary material and code links; no acknowledgements at submission;
  self-citation in the third person.
- Supplementary ZIP ≤ 100 MB, anonymised; PDF ≤ 50 MB.
- A contribution type chosen at submission (General, Theory, Use-Inspired, Concept & Feasibility, Negative
  Results); reviewers assess the paper against it. Which type fits is a user decision.
- Authors are responsible for all text, figures and references; LLMs cannot be authors; hallucinated citations
  violate the code of conduct; prompt injection aimed at LLM reviewers is prohibited. LLM use for writing or editing
  needs no declaration; LLM use that is an important or non-standard part of the method does (checklist item 16).
Checklist items that shape the writing (all 16 must be answered):
- Claims (abstract and introduction match results and scope; aspirational goals labelled), Limitations (separate
  section encouraged), Theory (NA here unless the paper adds any), Reproducibility, Open access to data and code,
  Experimental details (splits, hyperparameters, how chosen; key details in the main text), Statistical
  significance (state the source of variability, the method, assumptions, and whether bars are SD, SE or CI),
  Compute (per run and total, including preliminary experiments), Code of ethics, Broader impacts (within the page
  limit), Safeguards, Licenses (ManyIFEval, IFEval verifiers, models, BGE-M3: creator, version, license, URL), New
  assets (the dataset and code, documented), Human subjects / IRB (likely NA), LLM usage declaration.
Camera-ready additions: lay summary, funding and competing-interests statement.
Reviewer-side context: reviewers are told to reward candour about limitations, to treat evaluation and analysis
work as potentially original, and that negative results need deeper analysis to be significant.
