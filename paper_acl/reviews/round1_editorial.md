# Review round 1: editorial

Reviewed: `paper_acl/latex/main.pdf` via rendered pages `paper_acl/build/pages/page_01..14.png` (6 Dec 2026, 18:12; the PDF timestamp is 18:14, two minutes newer than the page images, and `page_15.png` is a stale image from an earlier build: `main.log` reports 14 pages). Reviewer context: fresh agent, PDF read first and in order, protocol and brief opened afterwards. Protocol: `review_protocol.md` Part B.

Reader stance: NLP researcher, not a probing or instruction-following specialist. Line numbers are the review-ruler numbers. Model order in number triplets is Llama / Gemma-2B / Gemma-9B unless stated.

Counts: 3 blockers, 14 majors, 20 minors.

---

## Findings

### Blockers

**B1. The same quantity has two (in places three) different values, and the paper says so in red.**
Location: p.5 §6.3 l.373-377 and footnote 1; p.5 Fig. 3 caption; p.4 §5.2 l.298-303; p.9 Limitations l.608-609; p.11 App. D l.842-848; Tables 3 and 4.
Quote: "[TODO: The two analyses report the same component on the same triplets; the source of the difference is not yet identified (see AUTHOR_DECISIONS).]"
What is wrong: (a) Llama's task-general positional advantage is 0.77 [0.38, 1.21] in §5.2/Table 3, where it is a registered result that excludes zero, and 0.32 [-0.12, 0.84] in §6.3/Table 4, where the text says "there is nothing to close" and the Fig. 3 caption says "On Llama there is no positional advantage to close". The paper asserts both a positive registered effect and its absence. (b) The footnote and Limitations call this "one cell", but the two tables disagree elsewhere on what is labelled as the same row ("Task-general advantage (B2 vs. H2)"): position Gemma-2B 1.94 [1.52, 2.41] vs 2.89 [2.06, 3.86]; appending Gemma-2B 0.83 vs 1.56; companions Gemma-2B 3.00 vs 3.42, Gemma-9B 2.30 vs 1.96. (c) There is a third value for "what is left after the whole table": §5.2 gives 0.05 / 0.44 / 0.19 and §6.3 l.380-381 gives 0.06 / 0.41 / 0.01. (d) `AUTHOR_DECISIONS.md`, which the footnote cites, is an empty template.
Why it matters: a reader who cross-checks the two appendix tables stops trusting every number in §5-§6. Limitations must not carry an unresolved numerical discrepancy, and red TODO text in the PDF is a compliance problem.
Fix: find the cause before any further editing (the weighting, contrast set or correction almost certainly differs between the two runs; if so they are not "the same component" and the row labels must differ). Until then: say in §6.3 in one sentence how its contrast set and estimator differ from §5.2; replace "nothing to close" and "no positional advantage" with "the advantage is not detected on these contrasts (interval -0.12 to 0.84)"; list every cell that differs, not one; remove the TODO from the PDF and record it in `AUTHOR_DECISIONS.md` §E. Needs author: yes.

**B2. Departures from the brief are not recorded; `AUTHOR_DECISIONS.md` is empty.**
Location: whole paper; protocol B3 ("Each difference is either listed in AUTHOR_DECISIONS.md or a blocker").
Departures found (each needs an entry or a reversal):
1. The interpretive qualification (the advantage may not need the generator's *own* state) is absent from the abstract, introduction, contribution list and conclusion. The brief (§13) says it "should shape the abstract and discussion". It appears only in the §8 placeholder. See M1.
2. "Boundary and neighbor effects add explanatory value" (brief pillar 1) is reduced to one clause (p.5-6 l.384-386) that points to Appendix D, and Appendix D contains no boundary or neighbour result. Dangling pointer; an analysis is cited but not shown.
3. Figure 1 shows only the four interventions; the brief asked for pools, shared tasks and orderings. No behavioural-magnitude panel and no normalized skill in Fig. 2 (brief §4); magnitudes are in prose only, and skill is unnormalized (see M5).
4. Table 1 has no absolute performance (brief: "add absolute performance ... where space permits").
5. Strength/ordering correlations (priority C, appendix) take a main-text paragraph (p.6 l.402-412).
6. The held-out prompt count (brief: 775,500) is omitted (p.2 l.162-165).
7. The brief requires that the task-specific part of a contextual shift and context-dependent modulation be presented as "complementary perspectives ..., not identical quantities". §7.3 l.493-496 equates them (see M3).
8. Title and framing proposals that originate with the drafter ("Beyond the Prompt Text", "structure table", "closure", "behavioural reference") are not listed in section C.
Fix: fill sections B-E of `AUTHOR_DECISIONS.md`; fix items 2 and 7 in the text. Needs author: yes for 1, 3, 5.

**B3. Visible TODO and proposal text in the compiled PDF.**
Location: p.5 footnote 1; p.9 Acknowledgments l.640-641; p.11 l.848.
Quote: "[TODO: Identify the cause before submission.]"
What is wrong: three red TODO blocks, plus two "Reserved" boxes (§8, §9, p.8) that describe internal state ("The specification is not yet frozen", "held-out groups are sealed"). The reserved boxes are intentional per the brief, but they use "groups" where the paper says "pools" and speak to the authors, not a reader.
Why it matters: desk-rejection risk if this build is ever submitted; for review rounds it is acceptable only if tracked.
Fix: keep the TODOs in a tracked list outside the PDF or behind a draft switch; rewrite the boxes as neutral placeholders. Needs author: no.

### Majors

**M1. The paper never tells the reader that "hidden state vs. text encoder" is not "the model's own knowledge vs. the text".**
Location: title; p.1 abstract l.008-011, l.027-029; p.1 §1 l.051-063; p.8 §10 l.543-547.
Quote: "What Hidden-State Probes Predict Beyond the Prompt Text"
What is wrong: both predictors read only the prompt. The contrast is an 8B-parameter LLM's representation against a small frozen sentence encoder. The title and the sentence "what the probe predicts that the text baseline misses" invite the reading that the generator knows something about itself. §8 says this cannot be concluded, but a reader meets that on page 8, in a placeholder.
Why it matters: this is the first objection a reviewer will raise, and the brief makes it a main-text qualification.
Fix: add one sentence to the introduction after l.063: "The comparison is between two representations of the same prompt; it does not by itself show that the advantage needs the generating model's own state, which we test in §8." Add a clause to the abstract's last sentence when §8 has a result, and until then end the abstract on the scope statement, not on "promising basis". Consider the title "... What Hidden-State Probes Predict That a Text Encoder Does Not". Needs author: yes (title).

**M2. The abstract mixes two baselines and uses undefined terms.**
Location: p.1 l.011-029.
Quote: "Order-dependent relationships between instructions account for 22-54% of the shared advantage where one exists, though unevenly across models."
What is wrong: (a) The AUROC gain (3.2-5.2 points) is against the baseline *with* list structure. The 22-54% is a share of the advantage over the baseline *without* it, and the structure given to the stronger baseline already contains the ordered-companion features. Read in sequence, the abstract seems to say that order explains part of an advantage from which order has already been removed. (b) "within-type AUROC", "companions" and "shared advantage" are undefined; the brief requires the first two to be defined. (c) "3.2-5.2 points" has no base level. (d) "unevenly across models" hides that the unevenness is by instruction type (quotation). (e) "the number of instructions" here is "count" at l.098 and "appending" everywhere else. (f) The last sentence is generic.
Fix (sketch): "... A linear probe on the hidden state at the last prompt token predicts violations better than a text-embedding baseline, also when the baseline is told the list's structure explicitly: AUROC among instructions of the same type rises from about 0.69-0.71 to 0.73-0.75. The probe also better predicts how an instruction's violation risk changes when it is moved, when another instruction is appended, when one of the other instructions is replaced, and when the task changes. For the first three, ... Telling the text baseline which instructions precede and follow the target removes 22-54% of the part of the advantage that is common to tasks, on two models mostly for one instruction type. ..." Needs author: yes (abstract was author-approved text).

**M3. The two decompositions can be confused, and §7.3 equates them.**
Location: p.4 §5.2 l.283-296; p.6 §7.1 l.416-432; p.7 §7.3 l.493-496.
Quote: "the task-specific part of a positional shift is the task changing the effect of the slot."
What is wrong: both splits are "an average plus a remainder", both involve tasks, and both names have the form X-general/X-specific or X-averaged/X-dependent. §5.2 has a numeric example; §7.1 has none and opens with a definition by subtraction ("we remove what the task does to all instructions ... and what the list does to the instruction under every task") that I had to read three times. Nowhere does the paper put the two side by side. §7.3 then says one "is" the other and reuses the §5.2 number (1.36 / 0.60 / 0.38), so a reader concludes that task-specific = context-dependent.
Can a new reader explain both without the appendix? The first, yes (the +20/+15/-5 example works). The second, only loosely: I could say "average over lists vs. what changes with the list", but not what object is being averaged or how it differs from the first split.
Fix: (i) open §7.1 with the object and a numeric example parallel to §5.2: "Take one instruction and one list, and compare its violation rate under the pool's three tasks: 40%, 20%, 15%. After subtracting how much harder each task makes the whole list, what remains is how much this task hurts this instruction. Now repeat for every list containing the instruction. If the excess is +12 points in every list, it is context-averaged; if it is +25 when the instruction is last and 0 when it is first, the difference is context-dependent." (label hypothetical). (ii) Add a two-row contrast sentence or small table: "§5.2 splits the effect of *changing the list*, by whether it is the same under all tasks. §7 splits the effect of *changing the task*, by whether it is the same in all lists." (iii) In §7.3 replace "is" with "is the same interaction seen from the other side; the two quantities are estimated differently and are not equal". Needs author: no.

**M4. Results paragraphs are strings of number triplets that cannot be read at speed.**
Location: p.4 §5.2 l.297-303; p.4-5 §6.1 l.321-334; p.5 §6.3 l.368-383; p.6 §6.4 l.391-394, l.404-410; p.7 §7.2 l.466-477; p.7-8 §7.3 l.496-512.
Quote: "Against B2 the probe has a task-general advantage of 0.77 / 1.94 / 0.78×10⁻³ and a task-specific advantage of 1.36 / 0.61 / 0.34×10⁻³."
What is wrong: I count about 45 triplets in the main text; §6.1 has six in fourteen lines. All are already in Figs. 2-4 or Tables 2-6. `WRITING_STYLE.md` §2 and §5 name this failure. Three further hazards: "a / b / c×10⁻³" leaves it unclear that the multiplier applies to all three; the model order is stated once (p.3 l.171) and never again; and at l.391-394 the triplet is over *factors*, not models ("61 / 67 / 61% of the closure for position, appending and companions on Gemma-2B and 71 / 94 / 94% on Gemma-9B"), which a reader conditioned by forty model-triplets will misread. Llama's quotation share (0.27-0.42 in Table 4) is omitted there.
Fix: per paragraph keep one number that carries the claim, as a range or the worst case, and point to the exhibit. Example for l.297-306: "For position the two parts behave differently (Figure 2B). The structure table removes at least three-quarters of the task-general advantage in every model and leaves the task-specific advantage unchanged." For l.391-394: "Quotation targets account for about two-thirds of the closure on Gemma-2B and 71-94% on Gemma-9B, against 27-42% on Llama (Table 4)." Needs author: no.

**M5. The main outcome unit has no reference point.**
Location: p.3 §3.3 l.220-224; all of §5-§7; Figs. 2-3 axes.
Quote: "We score a predictor by its squared error on the shift and report the difference between the two predictors' errors"
What is wrong: every result from §5 on is a difference in squared error "×10⁻³". The reader is never told how large the text baseline's error is, or how large the shifts are in the same units, so cannot tell whether 1.49×10⁻³ is a 5% or a 50% improvement. Only the task row gets a normalized reading ("captures 14 / 11 / 12% ... and the probe 28 / 20 / 28%", l.280-282), and "captures" and "real" are undefined there. §6.2 then reports gains of 7-16×10⁻³, several times the probe's whole advantage, with no explanation of why this scale differs. The brief asked for normalized skill in Fig. 2.
Fix: in §3.3 add the reference: "For scale, the noise-adjusted mean squared shift for a position move is X×10⁻³; a predictor that forecasts no change has that error." Report, per factor, the share of the real shift variance each predictor captures (as already done for task), in Fig. 2A or a compact table. Define "real effect" once ("the variance of the shift after removing sampling noise"). Needs author: no (numbers must come from saved tables).

**M6. No real prompt, no list of the instruction types.**
Location: p.2 Fig. 1 and §3.1; App. A.
Quote: "the lists are illustrations, not dataset rows."
What is wrong: the paper never shows a prompt as the model sees it, and neither main text nor appendix lists the 15 instruction types or gives example tasks. The reader meets "quotation", "title", "bullet-count" and "all-capitals" instructions only when a result depends on them (l.335-341, l.390, l.514, l.894). The quotation concentration is the paper's main qualification and the reader does not know what a quotation instruction says until l.390-392.
Why it matters: `writing_principles.md` §3 step 1; also needed to judge scope ("formatting and length instructions" appears first in the Ethics section, l.632).
Fix: add to Fig. 1 or §3.1 one real held-out prompt with three instructions (task sentence plus list), and use the title-before-quotation pair of l.335-341 as the running example from the introduction on. Add an appendix table of the 15 types with one instantiated example each and the ten-of-fifteen sampling rule. Needs author: no.

**M7. §6.1 cannot be followed by a newcomer.**
Location: p.4-5 l.318-334.
Quote: "Which pair of types is involved, regardless of order, explains much of the behaviour (61 / 51 / 29% together with a general term) and almost none of the advantage (6 / 4 / 5%), whereas the dependence on which side of the target the companion sits carries 32 / 52 / 36% of it."
What is wrong: the method is not stated (a variance decomposition of the task-general shift onto feature groups? of what, fitted how?). "accounts for", "carries", "explains", "sits" and "drive" are used for what seems to be one operation; "drive" is causal. "a general term" is unexplained. It is unclear that l.321-327 concern position contrasts until "For companion replacement" at l.327. The subsection heading states the finding as fact ("What the text baseline misses is ordered") while the body says the analysis is exploratory and on training pools.
Fix: open with the concrete case (move the -55-point title/quotation example to the top, say whether it is from training or held-out pools, and add one clause on why order matters for this pair). Then one sentence of method: "We regress the task-general shift, and separately the probe's error reduction, on three descriptions of the change: the slot moved to, which types end up before and after the target, and which unordered pair is involved." Then one verb throughout ("accounts for"). Soften the heading to "The text baseline misses order" only if §6.3 is cited as its support. Also report what the probe *with* the structure table forecasts in the example; as written, the text baseline with the table (-56) beats the probe (-48) and the reader wonders why that is evidence for the probe. Needs author: no.

**M8. §6.2 states a prediction that the data contradict on Llama, and does not say what the result means for the probe.**
Location: p.5 l.349-358; Fig. 3A caption; Table 4 transfer rows.
Quote: "should forecast replacements on the after side and not on the before side. On held-out pools it does"
What is wrong: Llama's before-side gain is 3.05 [1.62, 4.66], clearly positive. The frozen test is evidently after-minus-before, which passes, but the prose prediction is "not on the before side". "Gain" is undefined (error reduction of which forecast relative to which?). The subsection is about model behaviour only: no sentence connects it to the probe/text comparison, so in the argument chain it is a result without a consequence.
Fix: "should forecast replacements after the target better than replacements before it. It does in all three models (difference 4.0 / 15.4 / 13.4×10⁻³, Table 4); on Llama the before-side forecast also gains." Define gain once. Close with the consequence: "The relationships are therefore a stable property of type pairs that a predictor could learn from one intervention and use in another; §6.3 asks whether that is what the probe has that the text baseline lacks." Needs author: no.

**M9. "Without them, Gemma-9B has no reliable task-general advantage left on any factor" is not what the exhibit shows.**
Location: p.6 §6.4 l.394-397; Table 4 "Closure without quotation"; Fig. 3C.
What is wrong: the table and Fig. 3C report *closure* without quotation targets (0.12 [0.00, 0.25], 0.07 [0.00, 0.14], 0.04 [-0.04, 0.12]), not the *advantage* without them. The sentence claims the advantage vanishes; no exhibit gives that. It is also a "no effect" claim that needs an interval.
Fix: either "Without them, the closure on Gemma-9B is not reliably above zero on any factor (Table 4)", or add the advantage-without-quotation row. Needs author: no, unless the stronger sentence is intended.

**M10. The quotation qualification is stated at three different strengths.**
Location: p.2 §1 l.084-086 ("on one model the result rests almost entirely on a single instruction type"); p.8 §10 l.558-560 ("depends heavily on one instruction type on two of three models"); p.9 l.604-606 ("is concentrated on quotation instructions and is essentially a quotation result on Gemma-2-9B"); abstract l.022 ("unevenly across models").
Why it matters: this is the priority-B qualification of pillar 1; a reader comparing the introduction with the conclusion sees two different claims.
Fix: one sentence, reused: "Quotation targets account for about two-thirds of this closure on Gemma-2B and nearly all of it on Gemma-9B; on Llama the closure is spread across types." Needs author: no.

**M11. "Structure table" is a confusing name and collides with three other tables.**
Location: p.3 l.199-212 and about thirty later uses.
Quote: "we also give both predictors a structure table T of type-level facts"
What is wrong: it is a block of features, not a table. The text then abbreviates to "the table" ("With the table", "after the table", "the whole table") next to references to Table 1-7, and §6.2 introduces unrelated "a table of append effects" and "a before/after table estimated from position moves". "T" is also the task in Fig. 1 ("T1", "T2"). "Type-level facts" is opaque.
Fix: "structure features" (S), described as "explicit indicators of where the target sits and which instruction types surround it". Rename the §6.2 objects "append-effect estimates". Rename B2/H2, which are internal labels with no mnemonic value (`WRITING_STYLE.md` §3), to Text / Probe and Text+S / Probe+S in text, tables and legends. Needs author: yes (terminology).

**M12. One concept, several words.**
Location: throughout.
- position / slot / placement / arrangement (e.g. l.185 "slot", l.264 "last slot", l.426 "placing", l.505 "sensitivity", l.509 "placement", Table 7 "placement slope"); "slot" is never defined.
- companions (factor) / replacement (l.327) / "Swap" (Fig. 3A, Table 4) / "replace one in place" (Fig. 1).
- appending / count / "the number of instructions" (l.016, l.098, l.122, Fig. 1).
- share of advantage "lies in" (l.023), "sits" (l.319), "carries" (l.326, l.391), "holds" (l.434), "is in" (l.090).
- behavioural reference (Fig. 4B, l.463, Limitations) / property (l.442) / natural properties.
- pools / groups (p.8 §9 box) / triplets (footnote 1, App. D, undefined).
- "head" (l.141, l.546, l.589, App. D) is never defined.
- Statement labels: S1, S3, S4 in Table 4 mean different things from S1-S5 in Table 7; P1-P3 (Table 6) and R1-R6 (Table 5) are undefined internal labels.
Why it matters: `WRITING_STYLE.md` §3, "Variation signals a different thing." I twice went looking for a definition of a term that was a synonym.
Fix: a term sheet, applied once: slot; replacement; appending; "accounts for"; "behavioural property"; pool; remove or define statement labels with a distinct prefix per table. Needs author: no.

**M13. "Matched" overstates the baseline comparison in the main text.**
Location: p.1 l.060 ("a matched text baseline"); p.2 l.141; p.8 l.546 ("with matched heads"); caveat only at p.9 l.588-590 ("the heads of the two predictors differ in input dimension").
What is wrong: the main text never gives the input dimensions, the chosen layer per model, or what "matched" means (same head family, same shared features, same tuning). The reader learns in Limitations that they differ. The encoder's size relative to the generators is not mentioned either.
Fix: in §3.2: "The heads are the same family with the same shared features and tuning procedure; their inputs differ in dimension (1,024 for the text embedding; d for the hidden state at layer L, per model)." Use "the same kind of head" in place of "matched". Needs author: no.

**M14. Space: the draft is full at eight pages with two sections still empty.**
Location: p.8.
What is wrong: content ends at the foot of p.8 with §8 and §9 as boxes of about 0.25 page together; the brief budgets 0.95 page for them. The filled paper will be about 0.7 page over. Current allocation against the brief: introduction and related work about 1.6 pages (budget 1.4); §7 about 1.7 (budget 1.5).
Where to cut, in order: (1) §6.4 second paragraph on correlations (l.402-412) to Appendix E with one sentence left; (2) the scaling-failure paragraph (l.478-488) to two sentences; (3) status bookkeeping repeated in body text (see m1); (4) triplet strings (M4); (5) Fig. 5 to one model or to the appendix, since it is a training-pool illustration whose most striking panel (Llama) is the one that fails on held-out pools; (6) merge Fig. 3B and 3C.
Needs to move *into* the main text: instruction types and one real prompt (M6), absolute performance (m3), a reference scale (M5), predictor dimensions (M13). Needs author: yes for (5).

### Minors

- **m1.** Six status words (registered, frozen, post hoc, secondary, exploratory, primary/unadjusted) recur in body sentences, e.g. p.4 l.310-312 "These rows come from the same frozen run as the position rows but were not among its registered statements." Keep status in captions and in one appendix table of all pre-specified statements with pass/fail; in the text mark only post hoc and exploratory results. "Registered" needs one clause saying where (time-stamped specification, to be released).
- **m2.** p.5 l.377 "the remaining 22 of 24 tests pass": the eight tests per model are not enumerated anywhere; Table 4 shows three Holm p-values per model. List them.
- **m3.** Table 1 gives only differences. Add absolute AUROC, within-type AUROC and NLL for the text baseline, so "0.027" has a base. Text l.248-249: 0.709 to 0.740 is 0.031, the table says .032; state that gains are paired estimates or reconcile.
- **m4.** p.1 Fig. 1 is on page 2; the protocol and `writing_principles.md` §7 want it on page 1.
- **m5.** p.1 l.038-040 and abstract: the fall to 0.1-3.8% is mostly compounding of ten per-instruction rates. Give the per-instruction rise (16 / 26 / 13% to 30 / 46 / 26%, now at l.172) alongside it so the reader does not take the collapse as evidence of interference.
- **m6.** p.2 l.155-158 "each in a set of orderings balanced so that every ordered pair of positions occurs equally often": unclear what occupies the positions. Suggest "so that every pair of instructions appears equally often in every pair of slots".
- **m7.** p.3 l.176-179: say what AUROC and NLL are computed against (each sampled outcome, or the five-sample rate).
- **m8.** p.3 l.224-226 "weighted hierarchically": say over what (pool, then list length, then target?).
- **m9.** p.3 l.191-194: "final prompt token" under a chat template is the last token of the assistant header; say so, and name the layer.
- **m10.** p.4 l.263-272: three of four behavioural magnitudes are given; the companion-replacement magnitude is missing. Mean effects of 1.3-2.4 points look negligible next to the -55-point example; give the spread across targets as well as the mean.
- **m11.** p.4 Table 2/3 and §5.2: task-general plus task-specific does not equal the total in Table 2 (Gemma-2B position: 1.94 + 0.61 vs 4.56). Say why (different contrast subset or weights), or readers will add them.
- **m12.** p.5 Fig. 3B plots absolute closure; the text cites shares (40 / 26 / 54%). Plot advantage before and after (as Fig. 2 does) so the share is visible. Axis "Closed (×0.001)" vs text "×10⁻³"; Fig. 2 task panel axis "Same; own scale" is cryptic.
- **m13.** p.6 l.398, p.4 l.309: "clearly positive", "clear on Llama": say "interval excludes zero".
- **m14.** p.7-8 l.509-514: "in lists of five or more" is unexplained; the slope at l.521-522 has no unit in the text.
- **m15.** p.8 Fig. 5 caption "Later placement helps prose-like tasks and hurts list-like ones": on Gemma-2B the list-like line goes 21 to 25 with overlapping intervals. Scope the sentence to the models where it is visible and say the held-out slope is not supported on Llama.
- **m16.** p.8 l.569-571 "A cheap pre-generation forecast is therefore feasible": cost is never measured, "therefore" follows a paragraph of limitations, and a within-type AUROC near 0.73 does not establish usefulness. Suggest: "A forecast that needs one forward pass over the prompt is possible, and part of its accuracy is available from the prompt text once order is represented explicitly."
- **m17.** Minus signs: hyphens in running text ("-55 points", "-9", "-48", "[-0.12, 0.84]" broken across l.373-374, "0.5 / -5.9") but true minus signs in tables.
- **m18.** App. E l.874-882 (the corrected training-pool estimator) is project history that does not affect any reported number; cut. App. D "Quotation head" likewise to one sentence. Not every appendix opens by naming the main-text claim it supports (A, B do not).
- **m19.** p.13: four orphan lines of Appendix G under Table 4; p.14 is a float-only page. `page_15.png` in `build/pages` is stale and shows an older Table 7; delete or re-render so later reviewers do not read it.
- **m20.** Spelling is consistently British with -ize (behaviour, favour, neighbouring, centred, organization, standardized). The brief is written in American spelling ("behavioral"); confirm the convention with the author. "Acknowledgments" is the template's heading.

---

## First-page notes (written after page 1 only, before reading on)

- Question: can each instruction's violation be predicted from the prompt before generation, and what does a hidden-state probe predict that a text baseline does not?
- Method: an adaptation of ManyIFEval with controlled changes (position, number, "companions", task); a linear probe on the hidden state against a text-embedding baseline that is also given "explicit list structure"; some decomposition into effects shared across tasks and effects that vary by task.
- Finding: probe better by 3.2-5.2 "within-type AUROC" points; order-dependent relationships account for 22-54% of "the shared advantage"; for the task, 60-80% of the advantage is in an average effect that overlaps with the model's natural tendencies and single-instruction compliance.
- Strength: three open models; I could not tell from page 1 what was held out, what was pre-specified, or how big 3.2-5.2 points is against the base. The closing sentence ("promising basis") told me nothing.
- Where I stopped on page 1: "within-type AUROC"; "its companions"; "shared advantage where one exists"; which baseline the 22-54% refers to; "on average across lists".
- Against the brief's intended takeaways: findings 1-3 are present. The interpretive qualification (own state vs. any LLM state) is absent, and I came away assuming the probe reads something specific to the generating model.

## Argument chain from section openings

1. §1: Models fail lists of instructions; checking afterwards is costly; so forecast per-instruction violation from the prompt. Probes beat text; the question is what they predict that text misses.
2. §3: To answer, build prompts that differ in one respect (pools of three tasks and ten instructions); two predictors with shared features; score forecasts of shifts.
3. §4: "We first establish that there is an advantage to explain." Holds within type and with structure features. Link to next is stated (l.255-259). Good.
4. §5.1: All four changes move behaviour; the probe forecasts each better. Good.
5. §5.2: Split list-factor shifts into shared and task-specific; structure features remove most of the shared positional advantage. "Two questions follow." Good link, but the second question ("what about a task does the probe anticipate") silently switches from the task-specific part of list factors to the task factor itself. **Blurred link.**
6. §6.1: Which list properties account for the shared advantage: order. Exploratory. **Method unstated (M7).**
7. §6.2: Order relationships transfer across interventions. **No stated consequence for the probe question (M8).**
8. §6.3: Giving order to both closes part of the gap. Good; should say explicitly that this isolates one block of the structure features already used in §5.
9. §6.4: Mostly quotation. Second paragraph (correlations) does not advance the chain.
10. §7.1: **Missing opening link.** It starts with a definition. It should start from Fig. 2A: the task change has the largest advantage and structure features leave it untouched. It should also say why a text baseline cannot simply memorise task-instruction difficulty (held-out tasks are unseen).
11. §7.2: What overlaps with the context-averaged advantage. Motivated; clear.
12. §7.3: Context-dependent part, tied back to §5.2. Motivated, but equates the two splits (M3).
13. §8: Is it the generator's own state? Well motivated; arrives too late to shape the reader's interpretation (M1).
14. §9: Reserved.
15. §10: Summary consistent with results except "cheap ... therefore feasible" (m16) and the quotation wording (M10).

Motivation before analysis: yes for §4 within-type, structure features, §5.2, §6.2, §6.3, §7.2, §7.3 risk-level control. No for §6.1 and §7.1.
Intuition before formalism: yes for §5.2 and §7.2 (hypothetical examples, labelled). No for §7.1, §3.3 (no scale), §6.1, "closure" (defined in words, adequate, but the "residual augmentation" behind it is appendix-only and unexplained).

## Read well enough to leave alone

- Introduction paragraphs 1-3 (l.031-063): concrete opening, cost of checking, the turn to "what" the probe predicts.
- l.104-108 and Limitations "Interpretation": the predictive-overlap statement is exact and appropriately placed.
- §3.2 "A stronger baseline" (l.199-212): honest about what was registered and what was adopted afterwards.
- §4 (l.239-259): question, number with base levels, meaning, qualification, link.
- §5.2 hypothetical example and "A predictor could be good at either part" (l.283-296); the closing sentence at l.303-306.
- §6.2 opening motivation (l.344-348) and §6.3 opening prediction (l.361-364).
- §7.2 definitions of the four properties and the bullet-points example (l.442-465); "diagnostic tools, not features of a deployable predictor".
- §7.3 "Part of such an advantage could be trivial ..." (l.500-504) and "we found no comparably consistent account" (l.526-527).
- §8 opening paragraph (l.530-538).
- Limitations as a whole apart from the discrepancy sentence; Ethics.
- Fig. 1 as a diagram of the four changes; Fig. 4.

## Could not be checked, and why

- `draft_check.py all paper_acl/latex/sections` fails with `IsADirectoryError` (the script takes a single file). Under the instruction to run nothing else, it was not run per file; item B6's mechanical pass is outstanding. Sentence-level findings above are from reading.
- Whether the title/quotation example (l.335-341) and other typed numbers match saved tables: outside Part B and not checked.
- Citations (Part B item 8): left to the citation verifier.
- The PDF itself could not be rasterised here (no poppler); the review used the page images, which predate the PDF by two minutes.

## Summary

Blockers 3, majors 14, minors 20. Priority order: B1 (resolve or correctly describe the conflicting estimates, all cells), B2 (record departures; fix dangling Appendix D pointer), B3 (TODO text), M1 (own-state qualification on page 1), M2 (abstract), M3 (two decompositions), M5 (reference scale), M6 (real prompt and instruction types), M4 (triplets), M7-M9 (§6 clarity and accuracy), M10-M13 (consistency and terms), M14 (space before §8-§9 are filled).
