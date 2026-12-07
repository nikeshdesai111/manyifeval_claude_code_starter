# Narrative outline, revision 2 (2026-12-07): main-paper subsections mapped to the refined plan

Governing document: `K10_ACL_Paper_Writing_Plan_Refined.md` (second revision). Two principal evaluations; everything
after Evaluation 1 is a stage of Evaluation 2. Status: Sections 4 and 5 of the manuscript are rewritten on this
outline and compile with the redesigned figures; the draft is about 9.8 pages against a limit of 8 (see the end).

| Paper section | Plan | Scientific question | Why it follows | Principal result | Exhibit | Transition |
|---|---|---|---|---|---|---|
| 4 Evaluation 1 | 3 | Is there a predictive advantage worth explaining? | Starting point | Text baseline is already capable (AUROC about 0.85); the probe improves NLL and AUROC in all three models; the gain is larger within instruction type and survives the structure table | Table 1; absolute levels in text | Aggregate accuracy cannot say what is predicted better |
| 5 Evaluation 2, opening | 1, 4 | What accounts for the advantage? | Evaluation 1 | Road map of the stages | - | - |
| 5.1 Four contextual effects | 4 | How large is each effect, how much does each predictor capture, how large is the advantage, and what does explicit structure do to it? | Need to know what is there to predict before comparing errors | Effects of 14-22 points; both predictors capture a minority; probe ahead on all four (registered); the table halves the list-factor advantage and leaves the task advantage (an empirical finding) | Fig. 2A, 2B; Table 2 (appendix) | For the list factors: is the advantage about instructions in general or about the task? |
| 5.2 First decomposition | 5 | Is the advantage on position, appending and companions shared across tasks or specific to a task? | The two call for different explanations; the shared-task design separates them | Position: table removes the task-general part, task-specific part stays. Appending, companions: mostly task-general, remains after the table. Task-specific clear for position (Llama, Gemma-2B) and for appending and companions on Llama only | Fig. 2C; hypothetical +20/+15/-5 example | Task-general side leads to 5.3; task-specific side to 5.5; the task factor itself to 5.4, explicitly not as the remainder of this split |
| 5.3 Instruction-instruction relationships | 6.1-6.6 | Which structural relationships does the probe anticipate better? | A task-general advantage that structure can partly remove | (A, B) properties compared on behaviour and on advantage: slot number is behaviourally large and carries no advantage; ordered companions carry it. (C) concrete ordering effects. (D) text captures about a fifth of ordering effects, probe over four-fifths. (E) transfer across interventions. (F) closure by ordered companions, 22-54% where an advantage exists. (G) scope: Llama position, quotation concentration, boundary and neighbour effects, remainder | Fig. 3A-E | Structure explains part of the task-general advantage and none of the task advantage |
| 5.4 Task-instruction relationships | 7.1-7.4 | What does a task do to an instruction beyond overall difficulty, and where is the probe ahead? | Largest advantage, untouched by structure | Second decomposition: half of the behaviour is context-averaged, 60-80% of the advantage is. Natural tendencies and single-instruction compliance are complementary and jointly overlap with 56-74% of the context-averaged advantage (post-hoc corrected scaling; frozen result failed on Llama) | Fig. 4, Fig. 5 | The remaining, context-dependent part |
| 5.5 Task changes the effect of the list | 8 | How can a task change contextual sensitivity? | Task-specific side of 5.2 and context-dependent part of 5.4 | Task-specific positional advantage beyond structure and beyond starting risk; natural organization moderates it; bullet-count example | Fig. 6 | Interpretation controls |
| 6 Cross-model control | 9 | Does the advantage need the generator's own state? | Qualifies the reading of both pillars | Reserved | Reserved table | - |
| 7 Independent validation | 9.5 | Do the findings hold on a separate dataset? | Generality | Reserved | Reserved table | - |
| 8 Discussion | 13 | - | - | Three findings, one qualification, limits | - | - |

## Elements of the plan not in the main text, with reasons

| Plan element | Where it is | Reason |
|---|---|---|
| Strength-ordering rank correlations and R1-R6 (6.2) | One sentence in 5.3; Table 5, Appendix E | The plan itself ranks them as supporting; small correlations; they need the calibration caveat, which costs space |
| Text and probe error by strength third (Figure 4B of the plan) | Replaced in the main text by the overall captured share of ordering effects (Fig. 3B); thirds not shown | The overall share makes the point with one comparison; relative skill does not rise with sensitivity, which is stated |
| Adaptability analysis (7.5) | Appendix F, one paragraph | Training pools only; clear on one model |
| Short-list placement reference (S4), natural-organization closure numbers (S3) | Appendix G | Model-dependent; S3 and S4 are being recomputed with the corrected weights |
| Failure-mode panel (8.3) | Appendix G, numbers only | No response snippets retrieved yet; space |
| Full five-part advantage by count, companions for appending (plan 8 last paragraph) | One sentence: no consistent account | Negative or inconsistent results, stated plainly |
| Cross-model TRAIN numbers (9.1) | Not reported | Your instruction: reserve until held-out results are final |
| B1/H1 | Appendix B table of the registered family | Your decision |

## Page budget (current 9.8 pages; limit 8)

Figures and captions now take about 3.6 pages (Fig. 1 0.30, Fig. 2 0.52, Fig. 3 0.60, Fig. 4 0.42, Fig. 5 0.30,
Fig. 6 0.25, Table 1 0.20, captions about 1.0). Prose is about 6.2 pages. To reach 8 pages with 0.6 page reserved for
the two pending sections, prose must fall to about 3.8 pages. Proposed, in order: (1) move Related Work's second
paragraph and the method's predictor detail to the appendix (0.5); (2) shorten the introduction's summary of results,
which the figures now carry (0.4); (3) shorten captions by moving statistical detail to the appendix (0.3); (4) cut
the bulleted and numeric sentences in 5.1 and 5.3 that repeat the figures (0.4); (5) make Figure 6 a single-column
figure with held-out curves and move the training curves to the appendix (0.15), or keep both and drop Figure 5A to
the appendix (0.15). These are editorial; none removes a finding or a caveat. I have not made them yet.
