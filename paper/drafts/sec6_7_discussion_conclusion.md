# Sections 6–7 — draft v1 (2026-12-03)

Writing mode, against `paper/PAPER_OUTLINE.md` v2 (§6 ≈ 0.7 page, §7 ≈ 0.2 page) and `PAPER_STRATEGY.md` v3 §6
(claim boundaries). Citation keys from `paper/refs.bib`.

---

## 6 Discussion and limitations

**What the results show together.** The hidden state adds most where the prompt text reveals least about how risk
will change: position and task, whose shifts the text baseline barely explains.
When an instruction is added or a companion swapped, much of the change follows from which instructions are
involved, which the text already encodes. Because most of the task effect is specific to the instruction, a
forecast that gives each task a single shift shared by all its instructions would miss most of it; the hidden state carries information that depends on the
particular combination of task and instructions, not only on their identities.

These results are predictive: they do not show that the model uses this information or that the features cause
violations, which would need interventions such as activation steering \citep{li2023iti,stolfo2025steering}. Uses
of the forecasts (reordering or restating instructions, routing, targeted checking) are left to future work.

**Limitations.** *Scope.* We study three open-weight models up to 9B parameters under one decoding setting
(temperature 0.6, top-p 0.9), with five responses per prompt, on ManyIFEval's fifteen instruction types and its
tasks; differences between models are differences under these settings. All instructions in a prompt are
compatible and of equal priority, unlike conflicting instructions of different privilege
\citep{wallace2024hierarchy}; prompts are single-turn, unlike multi-turn evaluations
\citep{deshpande2025multichallenge}; and we forecast violations of instructions present in the prompt, not of
constraints lost before it is assembled \citep{wang2026compaction}. *Inference.* All intervals rest on 22
independent test pools, and some instruction types occur in only six to eight of them, so per-type estimates are
uncertain. Several analyses, including the last-slot contrast, the task decomposition and the breakdowns of where
the probe gains, were chosen after the test set was opened. Each was specified before it was run and replicated on
the training pools, and a confirmation specification for them has been frozen for a separate dataset whose test
groups remain sealed. *Interpretation.* The text baselines use a frozen general-purpose encoder with linear heads; a
prompt reader fine-tuned for the task \citep{ashok2025predict} could narrow the gap. The predictors share heads,
structural features and tuning, but only the hidden state receives a layer search. Finally, because the tasks and
instructions were not chosen to vary in difficulty, these data do not identify why a task affects one instruction
more than another.

## 7 Conclusion

Given several simple instructions, a model's hidden state at the end of the prompt forecasts which of them it
will break better than matched text embeddings, in each of three models. It also better predicts how an instruction's
risk shifts when one factor of the prompt changes, most where the text reveals least. Pre-generation
representations thus carry usable, context-dependent information about instruction failure, and the controlled
design provides a setting in which methods that act on such forecasts can be developed and tested.

---

## Section brief

- **§6 objective.** Interpret the results together (one idea: the hidden state adds most where the text reveals
  least), state the claim boundary once and plainly, put uses in future work, and give limitations by kind, each tied
  to the claim it affects.
- **§7 objective.** The answer at the right strength and what it enables; no new results, no repeated contribution
  list.

## Claim check

| Statement | Source |
|---|---|
| Text explains almost none of position shifts and little of task shifts; probe gain largest there; append/companion: text explains more, probe adds less | `pilots/results_page_v2/tables/encompassing_test.csv` (type_risk): R²_true gains position +11.2–12.8, task +10.5–18.5, append +4.5–10.2, companion +6.5–8.4 points |
| Most of the task effect is instruction-specific; probe predicts that part | `comp_varsplit_test.csv`; `pilots/k10_task_extras/tables/partB_task_edge_test.csv` |
| Interventions: ITI, activation steering | li2023iti, stolfo2025steering (abstracts) |
| Decoding settings; five responses; three models ≤ 9B; 15 types | `pilots/high_k/PRESPEC.md` |
| Instruction hierarchy; multi-turn; compaction | wallace2024hierarchy, deshpande2025multichallenge, wang2026compaction (abstracts) |
| 22 test pools; types in 6–8 pools | `results/k10_paper/PAPER_LEDGER.md` (known limits) |
| Exploratory analyses specified before running, replicated on training pools | PAPER_LEDGER status column; `results/k10_paper/prespec/CHANGES.md` |
| Frozen confirmation specification, separate dataset with sealed test groups | `results/k10_paper/prespec/CONFIRMATION_difficulty_2026-12-02.md` |
| Fine-tuned prompt reader | ashok2025predict (body) |
| Only H gets a layer search | `src/mife/k10paper/recipe_k10.yaml` (layer_selection) |
| Tasks/instructions not chosen to vary in difficulty | story page B151 |

## Review notes

- Newcomer pass: the discussion's first sentence states its one idea; limitations are grouped so a reader can find
  the one relevant to a claim.
- Reviewer pass: no "knows" or causal wording; uses are explicitly not claimed; the confirmation sentence states
  only that a specification is frozen and the data sealed, with no outcome; the fine-tuned-reader and layer-search
  asymmetries are disclosed.
- The discussion's pattern ("adds most where the text reveals least") is an interpretation of exploratory shares;
  it is worded as what the results show together, not as a tested claim. Flag if you want it marked exploratory
  explicitly.
- Not included: the Gemma-9B end-of-turn handling and truncation (footnote in Section 3), the near-balanced orders at
  k = 6 and 10 (appendix).
- draft_check: one flag left, by design ("cause" in the sentence saying the features are not shown to cause violations); 6 citation keys, all in refs.bib; §6 ≈ 490 words, §7 ≈ 130 words. Conclusion says "show", not "establish".
