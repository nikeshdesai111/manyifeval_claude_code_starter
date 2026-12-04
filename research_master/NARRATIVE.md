# Paper narrative and outline proposal (K10)

Created 2026-12-03. A proposal built on `CLAIMS.md` and `METHODOLOGY.md`. It does not edit `paper/PAPER_STRATEGY.md`
or `paper/PAPER_OUTLINE.md`; where it departs from them it says so. Claim ids in brackets.

## 1. Central contribution

**A model's hidden state, read before generation, predicts which instructions it will violate better than the prompt
text does, and the advantage is concentrated in a specific, characterisable place: the stable, instruction-specific
effect of the task.**

The current strategy stops at "the probe captures the instruction-specific task effect". The new evidence lets the
paper go one step further and say where inside the task effect the advantage sits and how much of it corresponds to
things one can measure. That step is exploratory. It was replicated on the held-out pools on 2026-12-03 under a frozen specification [C3.0]:
where the advantage sits replicates in all three models; what overlaps with it replicates in two of three.

## 2. The argument, as a chain of questions

1. **The failure.** Following every instruction collapses with the count [C0.1]; failures are near-independent
   within a response [C0.2]. So the object to predict is per-instruction risk.
2. **Can it be predicted before generation, beyond the text?** Yes, in every model [C1.1], and not through
   instruction type alone [C1.2]. -> But "predicts better on average" could be base rates.
3. **Does the probe track how risk changes under controlled changes?** Yes, for all four factors [C2.1]; and inside
   the same type and risk band [C2.5]. The gap is widest for task and position. -> Task is also the largest factor and
   mostly instruction-specific [C2.4]. So the question becomes: what about the task does the probe see?
4. **Is the task effect a fixed property of the task-instruction pair, or does it depend on the list?** About half
   and half [C3.1]. The probe's edge is mostly in the fixed half [C3.2]; the list-dependent half is nearly invisible
   to text and mostly unpredicted by anyone [C3.3, C3.10].
5. **What in the context-averaged half corresponds to the edge?** Four properties in two groups (framework fixed by
   the owner on 2026-12-04). *Natural generation tendencies* (length, organisation, propensity) describe behaviour
   without the instruction; *instruction-conditioned behaviour* (single-instruction compliance) describes behaviour
   when the instruction is the only explicit constraint. Order of presentation: each alone [C3.4]; the three natural
   tendencies jointly; single-instruction compliance beyond them; all four [C3.15], always with each predictor's own
   gain. The natural tendencies jointly overlap with a quarter to a half of the advantage and single-instruction
   compliance adds a further tenth to a third, above zero in all three models on held-out pools. The takeaway: the
   hidden state appears to carry more than the text about what the model is inclined to write for the task, and
   about how well it accommodates a specific instruction while doing the task.
   Adaptability is a supporting investigation of what single-instruction compliance reflects, not a fifth property
   and not a general explanation: it is not a restatement of the natural tendencies [C3.16]; it stays informative
   where the natural answer almost never complies, with an increment beyond the natural properties that is clear on
   Llama only [C3.17]; by type the evidence is bullet lists on Llama and all-capitals on Gemma-2B [C3.18]; and the
   probe's advantage is not concentrated in successful, partial or failed adaptation once the size of the task
   effect is accounted for [C3.19]. All four are TRAIN-only and exploratory.
   Some instruction types are not explained at all [C3.12]; quotation and title cannot be tested with five
   single-instruction responses.
6. **Is this information in the representation?** The task-only state anticipates the natural answer better than the
   task text [C4.1]; but decodable is not the same as responsible [C4.2].
7. **What remains.** Roughly 40% of the context-averaged edge and most of the context-dependent effect are unexplained.

Each step motivates the next by removing one dull explanation of the previous result.

## 3. Placement

| Material | Where | Why |
|---|---|---|
| Failure, Evaluation 1, Evaluation 2, factor sizes, task instruction-specificity [C0.1, C1.1, C1.2, C2.1, C2.4, C2.5] | Main | Pre-specified or frozen-spec with held-out replication; the spine |
| Two-stage split (context-averaged effect, then context-dependent modulation): behaviour vs edge [C3.0, C3.1, C3.2, C3.3] | Main, one two-panel figure (coarse split, then drill-down); five-part figure in the appendix | The new organising result; replicated on held-out pools in all three models |
| Context-averaged component: four properties alone, natural tendencies jointly, single-instruction increment, all four [C3.4, C3.15] | Main, one paragraph + one panel (seven rows with intervals) and one sentence on each predictor's own gain | The "what might account for it" answer; single-instruction clearly labelled as a behavioural reference |
| Task-by-factor interactions [C3.10] | Main, one or two sentences; table in appendix | Connects the four factors to the task analysis |
| Load-dependent part [C3.7, C3.8] | Appendix, one sentence in main | Small share; one model shows nothing |
| Leave-one-out increments and other combinations [C3.5] | Appendix table | Shows the overlap between properties |
| Decoding [C4.1, C4.2] | Appendix, two sentences in the discussion | Supporting; the tension with C3.5 is the interesting part |
| Per-type results, quotation-title [C3.12, C3.13], failure-mode audit | Appendix | Concrete illustration of what is not explained |
| Ceiling test and reconciliation [C3.9] | Appendix (methods) | Shows the split is not an artefact of one definition |
| Position, appending, companion details [C2.2, C2.3, C2.6] | Appendix (as already decided) | Lean treatment stays |
| Awkwardness [C3.11], decoding awkwardness [C4.3] | Archive; at most an appendix footnote | Earlier formulation of propensity (owner decision 2026-12-03) |
| Task-only vs full [C4.4], cross-model agreement [C2.7], order choice | Not in the paper | Fragile, unresolved, or cut by decision |

Placement of the adaptability analyses (proposal). Main text: one sentence that single-instruction compliance is
not predicted by the natural tendencies and remains informative where the natural answer does not comply [C3.16,
C3.17], worded as training-pool evidence. Appendix: the restricted-subset figure and table [C3.17], the by-type table
[C3.18], the adaptation-level result [C3.19], the leave-one-out and full tables [C3.5, C3.6], the registered-pair and
as-frozen values. Not in the paper: a residualised adaptability feature (considered and dropped).

## 4. What not to emphasise

- Any percentage of "the edge explained" as a headline number. Intervals are wide, Gemma-2B is weak, and blocks
  overlap. Say "about half of the stable part overlaps with two measurable properties".
- "Emergence under load". The wording is "becomes visible", and it is a tenth of the effect.
- Single-instruction compliance as an explanation. It is a reference point.
- Anything about what the model "knows" or "uses". No intervention was done.

## 5. Figures and tables

Keeps the decided main-text set (design, failure, predictor table, sizes + predictability, task) and proposes one
change and one addition:

1. **Change to the task figure (or a new Figure 5b), three panels (owner's redesign, 2026-12-03):**
   A. what the real task effect consists of (five parts); B. how much of each part the probe and the text baseline
   capture, on the same denominator as A, so the uncaptured remainder is visible; C. where the probe's additional
   captured effect sits. Order of reading: what exists, what each predictor captures, where the probe gains. Panel C
   is derived from A and B and must not be shown alone: on its own it hides that the probe captures only about a
   fifth of the effect. "Captured" is defined by noise-corrected prediction error, never by the variance of the
   predictions.
2. **Addition, small panel:** share of the context-averaged edge removed by each of the four properties alone and by all
   four jointly, with intervals; single-instruction compliance visually marked as generation-assisted.

Appendix: captured share per part (text vs probe); task-by-factor table; per-type table; reconciliation table;
decoding figure; correlation of the task pattern with the single-instruction pattern by count.

Page budget: the main-text addition is about 0.4 page (one figure of 5.5 x 1.8 in, one paragraph). It replaces the
current Section 5.4 paragraph on awkwardness.

## 6. Claims by section

- **Abstract.** Keep the current abstract's claims. Add at most one clause (supported on held-out pools, exploratory):
  "the advantage is concentrated in the part of the task effect that is stable across instruction lists".
- **Introduction.** Contribution 4 becomes: "The task effect is instruction-specific; the probe's advantage lies
  mainly in its list-independent part (exploratory, replicated on held-out pools). Part of that advantage overlaps
  with the model's natural and single-instruction behaviour, consistently for two of the three models."
- **Results 5.4.** Split; where the edge is; what overlaps with it; what does not.
- **Discussion.** Decodable vs responsible; the unexplained remainder; the context-dependent half as open problem;
  no mechanism claimed.
- **Limitations.** Exploratory status; probability scale; three small models; overlap is not cause.
- **Conclusion.** A foundation: where pre-generation information about instruction failure sits, and what is known
  and unknown about its content.

## 7. K10 and the difficulty dataset

`paper/PAPER_STATUS.md` currently says: write the paper on K10 alone, no placeholders for the second dataset. This
proposal keeps that rule for the paper text. The role planned for the difficulty dataset, once its specification is
approved and its held-out groups are opened:

- **Confirmation** of the K10 exploratory claims named in the frozen specification.
- **A controlled test of one candidate explanation K10 cannot isolate:** reasoning complexity varied within a
  scenario. If the probe's advantage tracks designed difficulty, that is the first manipulated (not merely observed)
  source of the task effect.
- It cannot stand in for K10's broad task variation, and K10 analyses that need within-pool variation in natural
  style should not be forced onto it.

This is a departure only in that it names the dataset's intended role; whether the paper mentions the frozen
confirmation plan is still the owner's open decision.

## 8. Open decisions for the owner

1. Whether Section 5.4 is rebuilt around the two-stage split (context-averaged effect, context-dependent modulation) (this proposal) or stays as decided on 3 December.
2. Whether single-instruction compliance appears in the main text at all, given that it is generation-assisted.
3. How to word the four-property result. As frozen, its joint overlap replicated on held-out pools for the two Gemma
   models and not for Llama; a post-hoc correction of a scaling fault (hashed addendum) makes it positive in all
   three. Proposal: report the corrected values in the main text, state in the same sentence that the correction was
   made after the first held-out run and why, and give the frozen values in the appendix table beside them. Do not
   present the corrected result as a pre-specified replication.
4. Baseline for the paper [C1.0, C2.8]. DECIDED by the owner on 2026-12-04: the table-augmented pair is the baseline
   throughout. Every headline result holds against it on held-out pools. Consequences for the text, proposed: the
   methods section defines the table as part of both predictors; the results report the table-augmented numbers; one
   sentence in the methods or limitations states that this baseline was adopted after the held-out pools had been
   seen and that the registered comparison (appendix table, side by side) gives larger gaps on position, appending
   and companions. The paper must not describe the table-augmented comparison as pre-specified.
