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
3a. **What could account for the advantage on position, appending and companions?** (TRAIN only, exploratory.)
   The structure table's knowledge is type-level behavioural knowledge: how instruction types behave alone and in
   pairs predicts shifts in lists of three to ten about as well as the table does [C2.10]. Which structural facts
   matter is model-specific: boundary placement on Llama, neighbours and companion order on the Gemma models [C2.9].
   Six instruction-specific behavioural properties (placement, order, load, addition-specific interference,
   disruptiveness, compatibility) do not account for the probe's remaining advantage [C2.11]; the probe's advantage
   over text + table is weak at two instructions and shows in longer lists [C2.12]. Proposed placement: one
   sentence and the transfer panel in the main text (structural versus behavioural knowledge); the block
   decomposition, the six-property null and the two-instruction strata in the appendix. Do not claim a positive
   behavioural explanation for these factors.
3b. **Where does the advantage on these factors sit?** (TRAIN only, exploratory.) The structure table closes only
   the task-averaged part of the probe's advantage; the task-dependent part is untouched [C2.13]. After the table,
   most of the remaining positional advantage is task-dependent (Llama, Gemma-9B), and about half of the remaining
   appending and companion advantage on Llama; on the Gemma models those two are mostly task-averaged. This links
   Question 2 to Question 3: a large part of what is left on position is the task-by-context interaction, the same
   object as the context-dependent modulation of the task effect. Proposed placement: main text, one small figure
   (advantage before and after the table, split in two).
3c. **What does the remainder consist of?** (TRAIN only, exploratory.) With three tasks per pool the three-task
   average still holds a third of the task-specific variation; corrected, the positional remainder is task-specific
   on Llama and Gemma-9B and mostly so on Gemma-2B [C2.14]. About half of it is inherited from the probe knowing
   each task-instruction pair's risk level (Question 3's subject); the other half is task-specific sensitivity to
   placement, present in all three models and mostly recurring across lists [C2.14]. For companions the probe has no
   advantage at the level of instruction-type relations; the task-general advantage sits in exact swaps (uncertain
   per model) and on four format targets: quotation, title, bullets, no comma [C2.15]. Proposed placement: one
   sentence and the three-part bar in the main text if the corrected split replicates on held-out pools; the
   companion levels in the appendix. Decision needed: whether the paper reports the three-task split, the corrected
   split, or both.
3d. **Why is the probe better at task-specific positional effects?** (TRAIN only, exploratory.) Three partial
   answers. It knows the pair's risk level (about half of the advantage on Llama) [C2.17]. It knows something that
   overlaps with how the task's natural response is organised: for bullet-list and paragraph instructions, placement
   matters more or less depending on how list-like the task's natural answer is, and giving that to both predictors
   closes part of the gap in every model [C2.17]. And part of it is a placement vulnerability of the pair that
   recurs from short to long lists [C2.16]. Length, natural propensity and single-instruction compliance do not
   moderate placement. Proposed placement: one paragraph and the forest plot in the main text if the organisation
   result replicates on held-out pools; otherwise appendix.
3e. **What is the behaviour behind the organisation result?** (TRAIN only, exploratory.) For the bullet-list
   instruction the effect of placement reverses with the task's natural format: prose-like tasks fail when the
   instruction comes first (no bullets), list-like tasks fail more the later it comes (too many bullets), in all
   three models and after the risk control [C2.18]. A compatible natural format is a competing default, not a
   protection. This is the most concrete behavioural statement in the positional analysis; proposed placement: main
   text with the slot-profile figure, if the direction replicates on held-out pools (statement S5 of the frozen
   specification).
3f. **Do the positional findings hold on held-out pools?** (Frozen specification, run 2026-12-05; level B.) The
   task-specific positional advantage after the table and its sensitivity part replicate in all three models. The
   organisation moderator replicates on Llama and Gemma-2B, the bullet-list direction on Gemma-2B and Gemma-9B, the
   short-list placement reference on Llama only [C2.19]. What the paper can say: the remaining positional advantage
   is task-specific and partly about placement itself (three models); it overlaps with how the task's natural
   answer is organised (two models); for bullet lists the natural format reverses the effect of placement (two
   models, with the failure types from training pools). What it should not say: that the short-list reference
   explains the advantage in general, or that the bullet-list reversal holds for Llama.
3g. **Behaviour first: what do position, appending and companions actually do, task-generally?** (TRAIN only,
   exploratory.) One property recurs in every controlled target: what a companion type does to a target depends on
   whether it precedes or follows it [C2.20-C2.23]. The slot number as a line, unordered type compatibility and general
   burden are effects both predictors already have; first/last position is a smaller property on which the probe is
   ahead; adjacency, proximity and count modifiers contribute nothing reliable.
3h. **Does that property account for the probe's task-general advantage?** On the registered contrasts the
   ordered-companion block of the existing table alone closes about half (position), a third to a half (appending) and a
   quarter to a third (companions) of the task-general advantage, through the text baseline's gain; verified against
   full refits [C2.24-C2.26].
3i. **Is it one property?** Yes on the evidence: the table learned from appends predicts after-side swaps as well as
   the swap experiment itself and fails on before-side swaps, and the order learned from position moves predicts swaps
   [C2.27]; slot-fixed examples [C2.28].
3j. **Held-out validation (frozen specification, level B).** Replicates for appending and companions in all three
   models, for position in the two Gemma models, and both shared-property tests in all three [C2.29]. Llama has no
   task-general positional advantage on held-out pools.
3k. **How general is it?** On the Gemma models it is concentrated on the quotation instruction, almost entirely on
   Gemma-9B [C2.30]. Strongly interacting pairs are in general more order-sensitive, also without quotation, but mostly
   as a between-target relationship [C2.31]. On ordering effects the probe captures most of the effect and the text
   about a fifth to a quarter, in strongly and weakly order-sensitive pairs alike: the probe's ABSOLUTE advantage grows
   with ordering sensitivity, its RELATIVE skill does not measurably (corrected estimator, 2026-12-06; METHODOLOGY
   2.18a). Wording for the paper: "the advantage is concentrated where ordering matters", never "the probe is
   relatively better on order-sensitive pairs".
   **Proposal for the paper (owner's question of 2026-12-05).** The task-general results for position, appending and
   companions can be organised around the ordered type relationship as one finding, with the three experiments as
   complementary evidence: behaviour (3g), predictive advantage and closure (3h), shared property (3i), held-out
   validation (3j). The paper must then say, in the same place, that (a) on Gemma-9B this is essentially the quotation
   instruction; (b) position on Llama has no task-general advantage to explain; (c) on position the ordered-companion
   block cannot be separated from neighbours and slot; (d) a task-general advantage remains after the whole table on
   appending and companions and is unexplained; (e) the evidence is predictive overlap. Proposed placement: one main-text
   figure (behaviour share and advantage share by property) and one example panel; block tables, verification,
   specificity, the quotation breakdown and strength-versus-ordering in the appendix.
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
5. **Other-model state: scored on training pools, 2026-12-06 [C4.6-C4.8].** Another model's hidden state for the same
   prompt recovers most of the probe's advantage: 84 to 100 percent of the pooled likelihood gain, and on the
   context-averaged task-instruction effect (the paper's main locus) it does as well as the own state on Llama and
   better on Gemma-2B. A model-specific part exists: the own state is ahead on position in all three models, on Llama's
   task-specific contextual effects, and on Gemma-9B's task effect.
   **Consequence for the central claim.** The defensible headline is that a language model's hidden state for the prompt,
   read before generation, predicts violations better than a sentence-encoder baseline with explicit structure; the
   generating model's own state adds a further, smaller, factor-dependent part, clearest for position. Title, abstract and
   contributions must not say that the advantage is specific to the generating model's own representations. This also
   changes how Question 3 is read: the context-averaged task-instruction advantage is, for two of three models, about
   what a capable language model infers from the prompt, not about self-knowledge.
   **Held-out validation, 2026-12-06 [C4.9], frozen specification.** Confirmed in substance and sharpened. Another
   model's state beats text in all three models on individual violations, position and the context-averaged
   task-instruction effect, recovering about four-fifths or more of the own-state advantage on individual violations.
   No own-state advantage holds in all three models: on Llama it is individual violations and the task-specific parts
   of position, appending and companions (also with the structure table); on the Gemma models it is position only, and
   mostly not once all predictors have the table. The training-pool statement "own state ahead on position in all three
   models" becomes "in the two Gemma models; on Llama only under the full design". Wording for the paper: the own state
   adds a model-dependent part (task-specific contextual effects on Llama, position on the Gemma models); do not
   generalise either across models.
   **Still open:** training pools only; held-out validation needs a hashed specification and six all-training fits
   (owner's decision); "other" is confounded with model size and family.
6. **Deferred by the owner on 2026-12-05:** nonlinear heads, explicit task-embedding interactions, a stronger text
   encoder. The limitation section should state that the text baseline is a linear head on a frozen sentence encoder
   plus the structure table.
