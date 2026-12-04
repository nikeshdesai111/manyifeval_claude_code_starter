# Citation map (2026-12-03)

Which paper supports which statement, and how well that was checked. Bibliography: `paper/refs.bib` (71 entries,
all verified to exist with the metadata given). "Content" says how the *cited-for* statement was checked:
**abstract** = matches the abstract; **body** = checked in the paper's text (by this project's full reads on
2026-12-02 or by NEED.pdf's PDF checks of 2026-11-23); **partly** = abstract supports part of it, see note.
Sources reconciled: the friend's / NEED.pdf related-work draft, the earlier draft's `refs.bib`, and new searches.

## Introduction: problem and motivation

| Statement | Keys | Content |
|---|---|---|
| Programmatically verifiable instructions | zhou2023ifeval | abstract |
| Compliance falls as instructions accumulate (up to ten; ManyIFEval) | harada2025instructions | abstract |
| ...and continues to fall at hundreds of instructions | jaroslawicz2025many | abstract |
| Failures accumulate multiplicatively, weak pairwise co-failure | vasileva2026cse | abstract |
| Cost of failing to keep user constraints in deployed / long-context systems | robinette2026repeatedly, wang2026compaction | body (NEED); wang abstract partly: constraints dropped *during compaction* |
| Failing agent episodes can be flagged early from internal states (agentic motivation) | ruan2026doomed | abstract |
| Strict all-correct metrics decay with the number of components (our all-followed collapse) | schaeffer2023mirage | body (Sec. 2 toy model; full read) |

## Related work: multi-instruction compliance and its factors

| Statement | Keys | Content |
|---|---|---|
| Benchmarks varying difficulty, decomposition, composition, turns, count | jiang2024followbench, qin2024infobench, wen2024complexbench, he2024multiif, jaroslawicz2025many | abstract |
| New verifiable constraint types | pyatkin2025ifbench | abstract |
| Constraint order / position bias | zeng2025order, chen2024sifo | abstract |
| Type, count and position of up to 20 constraints | purpura2026mosaic | abstract |
| Position of relevant information in context (general precedent) | liu2024lost | abstract |
| Sensitivity to meaning-preserving prompt changes | sclar2024quantifying | abstract |
| Scope: constraints of different privilege; multi-turn | wallace2024hierarchy, deshpande2025multichallenge | abstract |

## Related work: predicting behaviour from internal states

| Statement | Keys | Content |
|---|---|---|
| Linear probes on intermediate layers | alain2016probes | partly (abstract: linear separability per layer) |
| What probing does and does not show (correlation, not use) | belinkov2022probing | body (full read) |
| Probe capacity; control tasks | hewitt2019control | abstract |
| Information beyond a baseline (conditional probing) | hewitt2021conditional | body (full read) |
| Hidden states encode later tokens / truthfulness / knowledge / entity knowledge before generation | pal2023future; azaria2023internal, burns2023discovering, marks2024geometry, orgad2025llms; kadavath2022know; gottesman2024estimating | abstract |
| Representations of space and time (controls for representational claims) | gurnee2024space | abstract partly (no controls in abstract; body read 2026-12-02) |
| **Closest:** probes on the post-prompt state predict single-instruction compliance of a greedy response; no transfer to new instruction types | heo2025know | body (greedy decoding and post-prompt state are in the body, not the abstract) |
| Probes on input tokens predict behaviours incl. instruction-format failures; fine-tuned BERT-large prompt reader | ashok2025predict | body (BERT-large comparison not in abstract) |
| Pre-generation probes predict policy-specific success from rollouts | lugoloobi2026encode (precursor lugoloobi2025difficult) | body (rollouts in body); cite the version used, wording differs across versions |
| Question-only probes predict answer correctness | cencerrado2025noanswer | abstract (workshop paper) |
| Prompt-final state predicts code correctness | dicicco2026code | abstract |
| Per-constraint satisfaction predicted from internal signals | yuksekgonul2024attention | abstract (reads attention; cite as constraint-level prediction, not for our method) |
| General vs task-specific probes for instruction following | rocchetti2026follow | abstract |
| Steering instruction compliance through activations | stolfo2025steering | body (NEED) |
| Interventions as the causal test our probes do not run | li2023iti, stolfo2025steering, zou2023repe | abstract |
| Self- vs other-prediction | binder2025looking | abstract (optional; no cross-generator analysis in this paper) |

## Related work: prompt-only prediction, routing, uncertainty

| Statement | Keys | Content |
|---|---|---|
| Routers choose a model from the prompt | ding2024hybrid, ong2025routellm | partly (abstracts: predicted query difficulty / preference data) |
| A frozen prompt embedding predicts a model's expected reward over samples | hasanaliyev2026expected | body (NEED: ridge on frozen gte-large embedding); abstract alone does not say "frozen embedding"; workshop paper |
| Calibration | guo2017calibration | abstract |
| Verbalised confidence; elicitation | lin2022teaching, tian2023just, xiong2024express | abstract |
| Semantic uncertainty; single-pass probes of it | kuhn2023semantic, farquhar2024detecting; kossen2024sep | abstract |
| Uncertainty estimation for instruction following | heo2025uncertainty | body (NEED) |
| Conformal guarantees (future work only) | quach2024conformal | abstract |

## Methods and statistics

| Statement | Keys |
|---|---|
| Models | grattafiori2024llama3, gemmateam2024gemma2 |
| Text encoder (BGE-M3) | chen2024bge |
| Generation engine | kwon2023vllm |
| Component orthogonal arrays for orders | yang2021coa |
| Williams squares (k = 6, 10; test orders) | williams1949designs |
| Ridge-penalised logistic regression | lecessie1992ridge |
| Selection bias in model selection (why selection is nested in training CV) | cawley2010overfitting |
| Bootstrap; cluster bootstrap with few clusters | efron1979bootstrap, cameron2008bootstrap |
| Benjamini–Hochberg | benjamini1995fdr |
| Forecast encompassing regression | chong1986encompassing, harvey1998encompassing |
| Interval estimates over point estimates | agarwal2021precipice |
| Task-family rubric agreement (if reported) | landis1977kappa |

## Not in refs.bib

| Entry | Why |
|---|---|
| Holm (1979), Scand. J. Stat. | needed for Holm adjustments; volume/pages could not be verified (JSTOR blocks automated reads, not in Crossref). Add after a manual check. |
| Lookback Lens, PASTA, attention sinks, Jain & Wallace, Wiegreffe & Pinter | attention-specific; attention is out of the paper |
| Qwen3 report; Papke & Wooldridge (fractional logit) | belonged to the earlier study (Qwen; Objective 2) |
| Conformal factuality, conformal prediction survey, Ghost in the Context, Compaction Cliff | optional in NEED.pdf; not needed by the current outline |

## Corrections found while verifying

- "Zeng et al., 2024" in the draft abstract is **Zeng et al. 2025** (Order Matters, Findings of ACL 2025).
- MultiChallenge: the ACL Anthology record lists **Deshpande** first (arXiv lists Sirdeshmukh first); key renamed
  `deshpande2025multichallenge`.
- ManyIFEval is **Findings** of EMNLP 2025 (arXiv says only "EMNLP2025").
- RouteLLM's title is "... *with* Preference Data", not "from".
- Expected Reward Prediction and No Answer Needed are **workshop** papers.
- Lost in the Middle is TACL **2024** (vol. 12); Belinkov is Computational Linguistics **2022** (48(1)).
- BGE-M3's first author is spelled "Jianlyu" in the Anthology record.
- Pages known only as a first page (Crossref): Chong & Hendry, Landis & Koch, le Cessie & van Houwelingen.
