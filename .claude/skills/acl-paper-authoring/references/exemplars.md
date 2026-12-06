# Lessons from eight *CL papers

Read 2026-12-06 from their arXiv versions: abstract, introduction, section structure, figure and table captions,
discussion, limitations and conclusion in full; method and results sections in part. Venues were confirmed from
the arXiv records or the ACL Anthology. Chosen for clarity of exposition on problems close to ours, not for
agreement with every claim they make. Each is a source of techniques and of cautions. Nothing here is a template:
take the reason behind a choice, never the wording or the structure.

`research-writing/references/exemplars.md` covers fourteen further papers (mostly ICLR and NeurIPS, plus Hewitt
& Liang, EMNLP 2019; Hewitt et al., EMNLP 2021; Liu et al., TACL 2024). The two files are complementary.

| Paper | Venue | Topic |
|---|---|---|
| Webson & Pavlick, *Do Prompt-Based Models Really Understand the Meaning of Their Prompts?* (arXiv 2109.01247) | NAACL 2022 | instruction following, controlled comparison |
| McCoy, Pavlick & Linzen, *Right for the Wrong Reasons* (1902.01007) | ACL 2019 | diagnostic evaluation design |
| Min et al., *Rethinking the Role of Demonstrations* (2202.12837) | EMNLP 2022 | model behaviour, ablation by decomposition |
| Voita & Titov, *Information-Theoretic Probing with Minimum Description Length* (2003.12298) | EMNLP 2020 | probing methodology |
| Tenney, Das & Pavlick, *BERT Rediscovers the Classical NLP Pipeline* (1905.05950) | ACL 2019 (short) | probing, internal representations |
| Geva et al., *Dissecting Recall of Factual Associations in Auto-Regressive Language Models* (2304.14767) | EMNLP 2023 | interpretability by intervention |
| Jain & Wallace, *Attention is not Explanation* (1902.10186) | NAACL 2019 | testing an assumed interpretation |
| Card et al., *With Little Power Comes Great Responsibility* (2010.06595) | EMNLP 2020 | statistical communication |

## 1. Motivation and gap

- **Start from a case the reader can picture.** Webson & Pavlick open with a person asked to label two sentences
  with no instruction, then with one. In four lines the reader holds the hypothesis under test. McCoy et al. give
  a two-sentence pair and its minimally different twin; the whole paper's logic is visible before any model is
  named. Card et al. start with a comparison of two dialogue systems and ask "how many raters?".
- **State the assumption under test as other people's reasonable belief, with sources**, then test it. Jain &
  Wallace quote the common view, cite those who hold it, and add in a footnote that one of the authors has held
  it too. The gap is "this has been assumed and not checked", which needs no claim of others' failure.
- **Turn the belief into predictions.** Jain & Wallace: if attention explains predictions, two properties should
  hold; the experiments test each. The reader knows in advance what result would count for or against.
- **Name the failure of the existing tool concretely.** Voita & Titov's abstract gives two specific ways probe
  accuracy misleads before proposing anything.
- **Reach the question fast.** In all eight, the research question or main finding is on the first page, usually
  by the third paragraph, and usually next to a figure or table.

For us: open with one prompt and what happens to one instruction in it; state what a reader would expect; say
what has not been measured.

## 2. A coherent narrative

- **Section titles and paragraph heads that state findings.** Min et al.: "Ground Truth Matters Little". Voita
  & Titov head result paragraphs with the result. A reader who reads only headings gets the argument.
- **Sub-questions in the reader's voice.** McCoy et al.'s discussion is organized as the objections a reader
  would raise (is the test set too hard? is it the architecture or the data?). Min et al. title ablations as
  questions. Each objection is met with evidence in place.
- **A roadmap that links experiments to questions.** Geva et al. spend one short section saying which experiment
  answers which question and what was found, before the detail. In a multi-experiment paper this costs six lines
  and removes most "why are they doing this?" moments.
- **Aggregate, then the exception.** Tenney et al. show the pattern holds on average and then show individual
  sentences where it does not. Webson & Pavlick report the one setting where their negative result fails as a
  positive result with a caveat. The exception is given space, and the claim becomes "on average" rather than
  "always".
- **One decomposition carried through.** Min et al. split a demonstration into four aspects in one diagram and
  remove one aspect per subsection. The diagram is the table of contents of the analysis.

## 3. Contributions

- Two or three, each a finding or an artifact, each with a section pointer (McCoy et al.; Tenney et al. state two
  in two sentences).
- The abstract carries the main qualification: Webson & Pavlick's abstract says "often" and "many", names the
  models covered, and ends on a claim about *degree*. Jain & Wallace restrict the claim to the encoders tested in
  the introduction itself.
- Prevalence instead of universals: Geva et al. report the share of predictions that follow the mechanism they
  describe.
- Cautions. Titles and abstracts in this set regularly promise more than the method supports, and the papers'
  own caveats say so: "rediscovers" and "regions responsible" against a limitations paragraph that says probing
  cannot show use (Tenney et al.); "really understand" for a construct that is only operationalized (Webson &
  Pavlick); an absolute title that drew a published rebuttal (Jain & Wallace; Wiegreffe & Pinter, EMNLP 2019);
  "does not rely on", "key drivers", "unveil", "comprehensive view" for evidence that is narrower (Min et al.;
  Geva et al.). A memorable title is not worth a claim the body has to retract. Use the verb the evidence licenses.

## 4. Explaining a complex method

- **Definition table on page one.** McCoy et al.'s first table gives each heuristic a name, a one-line
  definition and an example. Every later reference to a heuristic is decodable from it.
- **Categories defined by intent, with an example each.** Webson & Pavlick define five template categories by
  what a human would take them to mean and show one of each in a table; the full list is in the appendix.
- **Intuition, flagged as informal, then formalized.** Voita & Titov introduce "amount of effort" in words,
  call it vague so far, illustrate it in a figure, and only then define codelength. The reader is told that
  rigour is coming and where.
- **Controls listed as a list.** Webson & Pavlick state what is held fixed (target words, punctuation, order,
  sentence type) in one place. McCoy et al. have a "dataset controls" subsection. The reader can check the design
  against their own objections quickly.
- **Method, experiment, result as labelled paragraphs** inside each section (Geva et al.), so the reader always
  knows which of the three they are reading.
- **Motivate the sample.** McCoy et al. say why these four models (one per way of representing sentence
  structure, plus the then strongest). The choice is tied to the claim, which is what reviewers are asked to check.
- **A diagnostic design beats an average.** McCoy et al. build the test so that a model using the heuristic must
  fail on identifiable subsets, not merely score lower. The design itself distinguishes the hypotheses.

For us: one table or figure that defines the manipulated factors with an example of each; the fixed-and-varied
list in one place; the contrast logic shown on a real prompt before any notation.

## 5. Controlled experiments and statistics

- **Reference points on every result.** Chance as a dashed line (McCoy et al.); the no-demonstration baseline
  in each panel (Min et al.); what accuracy would be if the model followed the misleading instruction literally
  (Webson & Pavlick). A number is read against its reference.
- **Distributions, not only means.** Webson & Pavlick plot every prompt and seed as a point under a box, and use
  the first figure's caption to teach how to read the rest.
- **Convergent measures.** Two estimators that agree (Voita & Titov), two metrics that give the same ordering
  (Tenney et al.), two tests that agree (Webson & Pavlick). Say that they agree; show one in the main text.
- **A compact significance summary.** Webson & Pavlick collapse many pairwise comparisons into one table of
  marks by model and condition, with the tests named in the caption.
- **Stability shown directly**: across seeds and hyperparameters (Voita & Titov), across models (Min et al.).
- **Statistics explained by simulation and example.** Card et al. define power in a parenthesis in the first
  sentence, draw it as a cartoon of repeated samples, and translate it into quantities a practitioner can use
  (a test-set size and the difference it can detect).
- **Observational and interventional evidence kept apart.** Geva et al. use knock-outs for what matters to the
  prediction and vocabulary projections for what a representation contains, and say which supports which claim.
- Caution: "strongly suggests" after a single manipulation; "no practical difference" without saying what
  difference would be practical. State the smallest difference that would matter.

## 6. Figures and tables in the argument

- **Figure 1 is the paper.** Min et al. put the headline comparison on page one; Geva et al. a schematic of the
  findings with labels (A, B, C) reused in the text; Jain & Wallace a single counterexample; Voita & Titov the
  idea of the method; Card et al. the concept. In each, a reader who sees only that figure knows what the paper
  claims.
- **Captions that state the finding** and how to read the encoding (Webson & Pavlick's captions give the
  conclusion of each panel; Min et al. end captions with the takeaway).
- **Paired values in one cell or adjacent bars** for the comparison that matters (Voita & Titov print the real
  task and the control side by side in every cell).
- **One exhibit, two kinds of information.** Tenney et al.'s first figure aligns task scores with the layer
  statistics, so performance and localization are read together.
- **Examples as exhibits.** McCoy et al.'s example table does more for comprehension than a paragraph could.
- **Full grids in the appendix**, with the main text carrying the representative slice and a pointer.

## 7. Limited space

- Tenney et al. make a complete argument in a short paper: one question, two metrics, two figures, one
  qualitative analysis, a limitations paragraph. Scope is what made it fit.
- Background is folded into the point of use; no paper here has a standalone "preliminaries" beyond what the
  notation needs.
- Related work is positioned by what each line of work established, in clauses, not paper-by-paper summaries.
- Method detail needed for trust stays in the text; template lists, per-dataset results and derivations go to
  appendices with explicit pointers.
- Recommendations as a short list where the paper's purpose is to change practice (Card et al.).

## 8. Limitations and qualified conclusions

- **Limit named, consequence stated, residual argument given.** Geva et al. say that vocabulary projection only
  approximates what a vector encodes, explain how that could have produced their trend, and say why they think
  it did not. Jain & Wallace concede that their comparison measures are not ground truth, that the threshold for
  "enough" correlation is subjective, and that noise could depress their metric, and then give the observation
  that argues against noise alone.
- **The method's standing caveat, said early.** Tenney et al. state before the results that the work is
  exploratory, covers one encoder, and that a probe finding a pattern does not show how it is used, nor does a
  miss show absence.
- **Alternative interpretations as a section.** Webson & Pavlick set out two readings of their own result
  (the models cannot, or do not, follow the instruction) and what would separate them.
- **Conclusions restate scope**: which models, which setting, where the evidence was mixed.

## What to take into our paper (as questions to answer during planning)

1. What single prompt and outcome can open the paper?
2. What would a reader predict, and which result shows otherwise or confirms it with a size?
3. What is the one figure or table that defines the manipulations by example?
4. For each main claim: the reference point, the interval, the exception, the alternative explanation and its test.
5. Which finding can each section title state?
6. Which verb does each claim's evidence license (`evidence_and_claims.md` §1)?
7. What goes in the standing caveat for probe results, and where is it said first?
