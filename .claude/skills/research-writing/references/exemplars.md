# Lessons from published papers (read 2026-12-02)

Fourteen papers, read from their arXiv versions (abstract, introduction, method, main results, limitations; some
later sections only in summary, marked where it matters). Chosen for closeness to this project (probing,
instruction following, predicting behaviour, controlled context effects, statistical communication), not for
prestige alone. Each entry gives what to learn and what not to copy. These are reasons, not templates.

| Paper | Why read |
|---|---|
| Heo et al., *Do LLMs "know" internally when they follow instructions?* (ICLR 2025; arXiv 2410.14516) | closest probing setting |
| Yuksekgonul et al., *Attention Satisfies* (SAT Probe; ICLR 2024; 2309.15098) | constraint-level prediction |
| Ashok & May, *Language Models Can Predict Their Own Behavior* (arXiv 2502.13329; NeurIPS 2025 per arXiv comments) | pre-generation prediction with a text baseline |
| Lugoloobi et al., *LLMs Encode Their Failures* (COLM 2026; 2602.09924) | sampled per-prompt success targets |
| Gurnee & Tegmark, *Language Models Represent Space and Time* (arXiv 2310.02207; venue not confirmed on the pages read) | controls and hedging for representational claims |
| Burns et al., *Discovering Latent Knowledge* (CCS; ICLR 2023; 2212.03827) | claim headings, baselines, limitations |
| Orgad et al., *LLMs Know More Than They Show* (ICLR 2025; 2410.02707) | gain beyond the cheap baseline; negative result as finding |
| Hewitt & Liang, *Control Tasks* (EMNLP 2019; 1909.03368) | what probe accuracy means |
| Hewitt et al., *Conditional Probing* (EMNLP 2021; 2109.09234) | information beyond a baseline; claim scoping |
| Belinkov, *Probing Classifiers* (Computational Linguistics 2022; 2102.12452) | correlation vs use; baselines |
| Liu et al., *Lost in the Middle* (TACL 2024; 2307.03172) | position effects, running example |
| Sclar et al., *FormatSpread* (ICLR 2024; 2310.11324) | prompt sensitivity, manipulations made visible |
| Agarwal et al., *Statistical Precipice* (NeurIPS 2021 Outstanding Paper; 2108.13264) | explaining uncertainty to ML readers |
| Schaeffer et al., *Are Emergent Abilities a Mirage?* (NeurIPS 2023; 2304.15004; any award not shown on the arXiv page) | measurement artifact vs substantive effect |

## 1. Introducing the problem and the gap

- **State the success criterion before the data.** Liu et al. say what a robust model would look like (barely
  affected by where the relevant information sits) before showing results, so every result reads as a test.
  → For us: say what a useful pre-generation forecast must do (rank risky rules, track changes under edits, beat
  what the text alone gives) before the predictor results.
- **The gap as an open question, not as others' failure.** SAT Probe states it in one clean sentence (mechanisms of
  errors, as opposed to correct answers, were little studied) and positions prior work as complementary. Hewitt et
  al. (2021) critique a practice through a concrete counterexample without naming targets.
  → Our earlier draft's gap paragraph was wrong on three counts (critique M1). Gaps must be checked against the
  closest papers' actual settings.
- **Pace.** Sclar et al. give the phenomenon and a number in the first paragraph; Schaeffer et al. state the thesis
  in paragraph four and the test plan in five; Heo et al. ask their question in paragraph three. Two or three
  paragraphs to the question is a good target.
- **Not to copy:** CCS and Heo open with broad agent or alignment framing; Liu opens with deployment context and
  citation strings. Our opening should be the specific failure.

## 2. Framing contributions without inflation

- Heo puts its main negative boundary (no transfer across instruction types) in the abstract; this makes the
  positive claims more credible. → Put our most important qualification where the claim is.
- SAT Probe says its probe performs comparably to the model's confidence, rather than claiming superiority.
- Inflation to avoid: Heo's contribution bullet says an intervention "effectively converts" failures when gains are
  a few points; CCS's abstract compares to "zero-shot" while the table's comparison is to the weaker calibrated
  variant only implicitly; Sclar's abstract leads with a 76-point maximum over formats while the typical spread is
  about a tenth of that; titles with "know" (Heo, Orgad), "encode their failures" (Lugoloobi) or "predict their own
  behavior" (Ashok & May) promise more than decodability. → Our title and abstract use the verb the evidence
  supports and name the baseline exactly.

## 3. From intuition to formalism

- Hewitt & Liang give the intuition in prose and a figure, then sparse notation reused throughout. Hewitt et al.
  write each formula followed by a one-line interpretation, and push the full formalism to the appendix with an
  explicit pointer.
- Schaeffer et al. explain their whole mechanism with a six-panel toy model, each step one short formula
  (per-token loss → probability → exact-match accuracy decaying geometrically with length). One small model makes
  the artifact predictable before it is measured.
- SAT Probe spends two pages on transformer equations never used again; its one useful definition (a factual query
  as a constraint-satisfaction problem) is reused in every later section. → One definition that later sections
  reuse; no decorative notation.
- Heo's "first token" label for the prompt-final state is ambiguous. → Define positions by what they are.

## 4. Explaining a controlled design

- Liu et al. run one example through three figures, varying one thing per figure, with captions that say what does
  not change. Sclar et al.'s first figure attaches the actual format text to its accuracy point.
  → One running example (rules A, B, C …) and a design figure that shows, for each contrast, what is fixed and what
  varies; reuse the example's letters in result figures.
- Heo's simplified dataset pairs the same tasks with each instruction type "to isolate" instruction effects and says
  so. → Every construction step is introduced by the confound it removes.
- Sclar's grammar section is notation-heavy and readable only because of its figure. → If a construction needs
  notation, the figure carries the intuition.

## 5. Motivating and reporting each experiment

- SAT Probe opens its analysis by listing the factors it will study and the question each answers; it names the
  rival direction a correlation could have taken before reporting it. → Each results subsection starts with the
  question; for signed effects, say what the other sign would have meant.
- Claim headings (CCS §3, Agarwal's bolded lead-ins, Heo §2.3) let a skimmer get the argument; Agarwal's results
  are a sequence of tested claims. Schaeffer et al. state numbered predictions before testing them, so a failure
  would be visible. → Use claim headings where findings are robust; frame exploratory analyses as questions.
- Liu anchors each magnitude to a reference (closed-book and oracle accuracy). Lugoloobi reports the base rate next
  to AUROC. Ashok & May define their cost metric as a formula. → Every magnitude has a reference row or condition
  (structure-only predictor, random order, oracle, k = 1).

## 6. Baselines and what a gain means

- Orgad et al. run every baseline at the same token as their probe and show the probe's generalisation *minus* the
  logit baseline in the same figure as the raw result; most apparent transfer disappears. → Show the gain over the
  matched text baseline, not just levels; give baselines every advantage the probe gets.
- Yuksekgonul's "combined" predictor (attention + confidence) is the addition test. Hewitt et al. (2021) formalise
  it as information usable beyond a baseline; a substitution comparison can look negative when the baseline holds
  information the representation lacks. → Distinguish substitution and addition results in wording.
- Heo has no instruction-type-only predictor, though success rates vary widely by type; a reviewer's first
  question. → Our structure-only reference and within-type metrics answer it; say so.
- Gurnee & Tegmark test linearity (MLP adds little), capacity (low-dimensional probes) and memorisation (block
  hold-outs). → Name our analogues (shared per-type heads, held-out pools, new exact rules in test).

## 7. Evidence vs hypothesis, and causal language

- Belinkov: probe accuracy shows that information is present and extractable, not that the model uses it; relative
  claims ("more extractable than X") are better supported than absolute ones. Gurnee & Tegmark state that decodability
  does not imply use, in the method and again in the robustness section, though their introduction then overreaches
  ("truly using"). Orgad states scope at the point of claim ("a diagnostic tool, not a mitigation").
- Heo's "explains why LLMs fail" (from a 20-prompt similarity analysis) and SAT Probe's causal-sounding headings
  over correlational data are the failure. Liu labels mechanisms "we hypothesize" and keeps them in a "preliminary"
  section.
  → Probes predict; interventions explain. Mechanism talk is labelled and tested or left out.

## 8. Negative, modest and unexpected results

- Orgad's cross-task result changes the paper's recommendation instead of hiding in a caveat; Heo's negative
  generalisation gets its own headed paragraph and an expanded test. Liu reports that a fix helps one task and not
  the other, and that retrieval saturates. Lugoloobi keeps the row where a length baseline beats the probe.
  → Report the Gemma-2B rows where a comparison goes the wrong way in the paragraph that reports the comparison.
- Hewitt et al. (2021) report where their method changes nothing. → Null cases set the scope and buy trust.

## 9. Statistics for ML readers

- Agarwal et al. frame uncertainty as a question the reader would ask ("would we conclude the same with different
  runs?"), show the sampling distribution against the reported point, run a null experiment to show the noise floor,
  and justify intervals over p-values by citing the consensus and naming the misreadings.
  → "Would the result hold on a different set of pools?" introduces the pool bootstrap in one sentence.
- Schaeffer et al. hold outputs fixed and change only the scoring, isolating the measurement. → Our all-followed
  vs per-rule observation is the same logic: report both on the same outputs, and the independence check.
- Neither paper handles multiplicity or pre-specification well (Agarwal's bands are pointwise; Schaeffer's
  multiplicity argument is informal; Liu and Sclar give no intervals for headline effects; Heo reports ±0.00 over
  three runs). Our pre-specification, pool-level intervals and status labels exceed these; present them compactly,
  not defensively.

## 10. Main text, appendix, captions

- Captions that state the reading and the takeaway (Liu, Orgad, SAT Probe) let figures stand alone. Table captions
  that assert a conclusion (Heo Table 4) must match the text.
- Robustness and full breakdowns go to the appendix with a pointer from the exact sentence (CCS, Orgad, Hewitt et
  al.). Important disclosures do not hide there: SAT Probe's use of GPT-3.5 in its verification, and Heo's training
  of the intervention direction on the evaluation data, appear only in an appendix or footnote. → Anything that
  changes how a main claim is read is stated in the main text.
- Internal inconsistencies (Heo: 25 vs 23 instruction types; Lugoloobi: text vs table cost figures; Sclar:
  cross-reference errors) damage credibility cheaply. → The consistency pass is not optional.

## Recurring principles (the short list)

1. A stated yardstick before results; every number against a reference.
2. One running example and one design figure carry the method.
3. Each experiment opens with its question; results read as tested claims.
4. The gain is shown over the matched baseline, and baselines get every advantage the probe gets.
5. The verb matches the evidence; mechanism and use need interventions.
6. Negative and modest results appear where the claim is and change conclusions when they should.
7. Status, scope and the decisive caveat sit at the claim, not in a late section.
8. Small inconsistencies cost more trust than they save effort.
