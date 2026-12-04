# Section-by-section guidance

Flexible principles, not a fixed outline. The approved structure lives in `paper/PAPER_OUTLINE.md`. For each
component: its job, what the reader needs, ways to organise it, how it fails, and how it connects to the rest.

## The narrative first

Before any section, the paper needs (Planning mode, approved in `PAPER_STRATEGY.md`):
- **The question** in one sentence a newcomer understands.
- **The answer** in one sentence, at the strength the evidence supports.
- **Two to four claims** that together make the answer believable, each with its evidence and status.
- **Why a reader should care**: the decision or understanding the answer enables.
- **The boundary**: what the paper does not show.

Every section then serves those claims. A test of coherence: the abstract, the contribution list, the first
sentences of the results paragraphs, the figure captions' lead sentences and the conclusion should tell the same
story in the same terms, at the same strength.

When several narratives are possible (e.g. "a controlled measurement study with a predictive component" vs "a
predictor paper with a controlled evaluation"), lay them side by side for the user: what each puts first, which
findings it promotes or demotes, what a reviewer would attack in each. Do not pick silently.

## Title

- Job: tell the right reader this paper is for them and what it found or asks.
- Prefer a title that states the object and the finding or question in plain words. A question title is fine if
  the paper answers it. Avoid hooks that overclaim ("know", "understand", "predict their own behaviour" for a
  separately trained probe).
- Check: every content word in the title is defended by the paper; it matches the abstract's first sentences.

## Abstract

- Job: the whole argument in about 150–220 words, for the reader who reads nothing else.
- A working shape (adapt it): the problem and why it matters (1–2 sentences, specific, no universal opener) → what
  was done, with the design idea that makes it possible (1–2) → the main findings with their key numbers and the
  baseline they beat, named exactly (2–3) → the boundary or most important qualification, if it changes how the
  findings should be read (0–1) → the takeaway (1).
- Name the baseline exactly as it is (e.g. "a frozen text embedding of the prompt and rule"), not "strong
  baselines". Report a typical or pre-specified number, not a cherry-picked maximum.
- Fails by: generic opening; listing what was done without what was found; numbers without a reference; ending on
  future work or "results are pending"; claims stronger than the results section.

## Introduction

- Job: by the end the reader knows the problem, why existing answers are insufficient, the question, the approach
  in one idea, what was found, and why it matters. Methods should start by page 2–3.
- Organisation that works for this paper's kind of argument:
  1. The phenomenon and its cost, concretely (a prompt with several rules, some silently broken; checking after
     generation is costly).
  2. What is known, credited accurately (compliance falls with *k*; probes can predict single-instruction
     compliance or expected success; prompt-only predictors exist), and the precise open question that remains.
     The gap is a question, not a claim that others failed.
  3. Why answering it is hard: factors confounded in ordinary prompts; text alone may explain the prediction. This
     motivates the controlled design and the matched text baselines.
  4. What was done, in one paragraph built around the design idea.
  5. What was found, with two or three numbers.
  6. Contributions (bullets, 2–4, each specific and checkable; no "extensive experiments").
- A design figure (or the first result figure) on page 1–2 can carry much of 3–4.
- Fails by: background tour; gap stated as other papers' deficiency (and stated wrongly — check `NEED.pdf`
  corrections and `report/neurips_draft/CRITIQUE_2026-11-24.md` M1–M2); contributions that are activities ("we
  study"); novelty claims for ingredients that have precedents. The defensible novelty is usually the setting and
  the evidence, not a component.

## Related work

- Job: place the paper precisely, credit what it builds on, and make the difference specific.
- Organise by idea, not by paper: multi-instruction compliance benchmarks; predicting behaviour from internal
  states; prompt-only prediction and conditional probing; controlled studies of order and context effects;
  uncertainty and calibration. End each paragraph with the specific difference in one sentence.
- Describe each cited result as the paper reports it (setting, labels, baselines). Mis-description of the closest
  work is the fastest way to lose an expert reviewer.
- Placement (after introduction vs before conclusion) is an outline decision.

## Background and problem formulation

- Job: define the target and the setting with the minimum notation (`project_science.md` §2), so later sections
  can refer to it without redefining.
- Include: what a prompt is, what is predicted (p_i(x)) and from what (prompt and pre-generation state only), what
  the labels are (n sampled responses, official verifiers), what "before generation" means.
- Fails by: notation never used again; defining the target as binary; hiding the sampling.

## Dataset and experimental design

- Job: make the reader understand what was manipulated and what each matched contrast holds fixed, well enough to
  read every later figure without returning here.
- Lead with the purpose (separate four factors that co-vary in ordinary prompts), then the construction in the
  order a newcomer can follow: rule pools shared by three tasks → subsets (chains) → balanced orders → all subsets
  in test → responses and verification → split by pool. One running example (rules A, B, C …) and the design figure
  carry it. Then the four contrasts as a compact fixed/varies list (`project_science.md` §6).
- Keep in the main text: what each step guarantees; scale in one sentence (pools, prompts, responses); the split
  and why the pool is the unit. Defer: COA construction, Williams orders, compatibility rules, witness responses,
  parameter sampling, task-family rubric, counts per *k*.
- Fails by: chronological narration of how the dataset was built; numbers before purpose; "we carefully construct".

## Methodology (predictors and evaluation)

The hardest section to make readable. Aims: no forward references to undefined terms; each design choice tied to
the confound or question it addresses; every predictor and comparison definable from one table.

- **Order:** what is predicted and from what → the feature blocks (one line each, with what information each
  could carry) → predictors as block combinations (a table: name, blocks, role) → shared head and fitting
  (per-type ridge logistic, grouped CV on training pools, frozen refit applied once to test) → comparisons
  (comparator → candidate, sign convention, primary vs secondary, substitution vs addition) → evaluation metrics
  for both evaluations → statistics in one paragraph.
- Explain each choice by the alternative it rules out: per-type heads (vs one shared head: types fail for
  different reasons; vs exact-rule heads: test rules are new); frozen encoder baseline (any information visible in
  the text is available); the same heads and grid (differences come from the features, within the stated limits).
- Define each evaluation quantity once, in words first: per-outcome NLL; Δ-MSE on matched changes and why noise
  cancels in it; noise-adjusted RMS for effect sizes. Formulas the reader must check go in the main text; the rest
  in the appendix.
- Put a compact table where the reader will need to look things up repeatedly (predictors; contrasts).
- Fails by: implementation detail in the main text (grids, seeds, layer lists) while the purpose of a comparison is
  missing; claims that predictors differ only in representation; undefined status labels.

## Evaluation protocol (if separate from methods)

- Job: what was fixed before the test set was opened, how intervals are computed, what counts as a finding.
- State the frozen specification and its date once; define pre-specified / exploratory / descriptive once; give the
  interval method, the resampling unit and the multiplicity policy once (`statistical_reporting.md`). Later
  sections refer back with a word ("pre-specified", "exploratory"), not a re-explanation.

## Results

The results should read as an argument: each subsection answers a question the previous one raised, and the
reader always knows why they are looking at a number.

- **Organise by the paper's questions, not by analysis or by the order things were run.** One possible spine for
  this project (the approved one is in the outline): violations grow with *k* and why the strict all-followed
  metric collapses → which factors move a rule's risk, and how heterogeneous they are → whether the pre-generation
  state forecasts per-rule risk beyond text → whether it forecasts how risk changes under each factor, and where →
  what that enables.
- **Subsection opening:** the question and why it follows. Headings may state the finding (a claim heading) if the
  finding is robust; otherwise name the question.
- **Paragraph pattern:** claim with key number → interval and status → heterogeneity or exception that qualifies it
  → interpretation → bridge. Point to the exhibit at the claim, telling the reader what to see ("the last slot sits
  above the middle at every *k*, Figure 4B").
- **Numbers in text:** the ones the argument needs (usually one or two per claim, with interval). Exact values for
  all cells go in tables. Do not repeat in prose what a table shows, except the number the claim rests on.
- **Pre-specified results first** within each topic, then exploratory analyses that explain or qualify them,
  labelled. Training-pool replication stated where the claim depends on it.
- **Negative, modest and model-specific results** are reported in the same register as positive ones, with the
  reason if known (`project_science.md` §9). Where a pre-specified comparison fails in one model, say so in the
  paragraph that reports the comparison, not in a footnote.
- **Observation before explanation.** Report what was found; then, labelled, a candidate explanation and whether
  the data test it.
- Fails by: catalogue of experiments; "Table 3 shows the results" with no claim; numbers without interpretation;
  burying a failed prediction; explaining mechanisms the data do not test.

## Discussion

- Job: what the findings mean together, what they imply for practice and for understanding, and what they do not
  establish. Not a second results section and not a summary.
- Good content: the relation between the descriptive and predictive findings (e.g. the factor that moves risk most
  is where the probe helps most, or not); alternative interpretations and which evidence bears on them; concrete
  implications with their scope.

## Limitations

- Required in substance by the NeurIPS checklist (a separate section is encouraged). Organise by scope, inference
  and interpretation (`project_science.md` §11). Each item: limitation → affected claim → magnitude → remedy.
- Reviewers are instructed not to penalise honest limitations; vagueness is what hurts.

## Conclusion

- One short paragraph: the answer to the question, at the right strength, and the most important implication. No
  new results, no list of contributions repeated verbatim, no generic future work.

## Appendix

- Job: make the paper verifiable and reproducible without burdening the main text. Organise in the order of the
  main text, with each appendix section named for what it supports, and refer to it from the exact sentence that
  needs it.
- Belongs here: construction details, full tables behind main-text numbers, per-type and per-*k* breakdowns,
  robustness and sensitivity analyses, the analysis registry (claim, test, multiplicity, status), compute,
  reproducibility details, the NeurIPS checklist.
- Each appendix section still has a topic sentence saying what it shows; an appendix is not a dump.

## Figure and table captions

- See `figures_and_text.md` and the figure skill's caption template (`FIGURE_STATISTICS.md` §4): lead sentence
  states what is shown (or the finding), then encoding, statistics (estimand, interval, unit, pools, multiplicity,
  status), then the takeaway with its number.
- The caption must let a reader who skipped the text interpret the figure correctly; the text must tell the reader
  why the figure matters for the argument. Neither repeats the other in full.
