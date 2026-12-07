# Narrative outline, revision 3 (2026-12-06): blueprint structure

| Section | Question | Why it follows | Finding | Exhibit | Transition |
|---|---|---|---|---|---|
| 4 Evaluation 1 | Is there a predictive advantage? | starting point | probe ahead on NLL, AUROC, within-type AUROC in three models; survives type difficulty and the structure table; attention predictor acknowledged | Table 1 | accuracy does not say which changes are anticipated better |
| 5 overview | How large are the four effects and how well are they forecast? | need the behaviour before the comparison | 14-22 points RMS; neither predictor captures most; table shrinks list advantages, not the task advantage | Table 2 | the three list factors are studied together |
| 5.1.1 | Is a list effect shared across tasks or task-specific, and which part is predictable? | repeated contrasts under three tasks | half or more of each effect is task-specific and poorly forecast by both; structure makes task-general position predictable from text; residual positional advantage is task-specific (Llama, Gemma-2B clear); appending, companions keep a task-general advantage | Fig 2 | what does text miss on the task-general side; task-specific side deferred |
| 5.1.2 | Which list property carries the advantage? | task-general advantage that structure removes | slot matters for behaviour and carries no advantage; ordered companion types carry it; relative order isolated by fixed-slot reorderings | prose | if it is one relationship it should transfer |
| 5.1.3 | Does it transfer, and does supplying it close the gap? | hypothesis of 5.1.2 | S3, S4 pass in three models; closure 22-54% where an advantage exists; quotation concentration; Llama position inconclusive | Fig 3 | structure explains none of the task advantage |
| 5.2.1 | What does a task do to an instruction, and where is the advantage? | largest advantage, untouched by structure | half of behaviour, 60-80% of advantage context-averaged | Fig 4A, B | why can a hidden state anticipate average compatibility? |
| 5.2.2 | What overlaps with the context-averaged advantage? | 5.2.1 | natural tendencies + single-instruction compliance: 56-74% (post hoc); frozen run failed on Llama | Fig 4C | the other component |
| 5.2.3 | How does a task change contextual sensitivity? | violet branches of both figures | task-specific positional advantage beyond structure and risk (Llama, Gemma-2B); bullet-count case | prose, appendix figures | interpretation controls |
| 6 | Own state or any LLM state? | qualifies both parts | pending | reserved | - |
| 7 | Second dataset | generality | pending | reserved | - |
| 8 | - | - | what is explained, what remains, what cannot be inferred | - | - |
