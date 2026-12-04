# Section 2 — draft v1 (2026-12-03)

Writing mode, against `paper/PAPER_OUTLINE.md` v2 (§2, ≈ 0.6 page, after the introduction) and
`paper/CITATION_MAP.md`. Citations are LaTeX commands with keys from `paper/refs.bib`, so the section can be
pasted into the paper. Brief and review notes at the end.

---

## 2 Related work

**Following many instructions at once.** IFEval made instruction following measurable with instructions that a
program can check \citep{zhou2023ifeval}. ManyIFEval combines up to ten of them in one prompt and shows compliance
falling as they are added \citep{harada2025instructions}; the decline continues to hundreds of instructions
\citep{jaroslawicz2025many}, with failures accumulating almost multiplicatively \citep{vasileva2026cse}. Other
benchmarks vary constraint difficulty, composition and turns
\citep{jiang2024followbench,qin2024infobench,wen2024complexbench,he2024multiif} or test unseen constraint types
\citep{pyatkin2025ifbench}, and compliance depends on constraint order, type, count and position
\citep{zeng2025order,chen2024sifo,purpura2026mosaic}, as model behaviour depends on where information sits in a
long context \citep{liu2024lost}. These studies measure compliance after generation, as rates over prompts or
levels of a factor. We use the same factors as controlled design variables and ask whether each instruction's
violation probability in a given prompt, and its change under one factor, can be forecast before generation.

**Predicting behaviour from internal states.** Probe accuracy shows that information is present in a
representation, not that the model uses it \citep{alain2016probes,belinkov2022probing}, and representations should
be compared with probes of fixed capacity \citep{hewitt2019control}. Hidden states carry information about later
tokens \citep{pal2023future}, the truth of statements \citep{azaria2023internal,burns2023discovering,orgad2025llms}
and whether a model knows an answer before generating \citep{kadavath2022know,gottesman2024estimating}. Closest to
our work, \citet{heo2025know} pair five instruction types with the same tasks and show that a linear probe on the
state after the full prompt predicts whether a greedy response follows a single instruction, but does not transfer
to unseen instruction types. \citet{ashok2025predict} predict behaviours, including instruction-format failures,
from input-token activations and compare the probes with a fine-tuned reader of the prompt. Pre-generation probes
also predict success rates estimated from rollouts \citep{lugoloobi2026encode}, answer and code correctness
\citep{cencerrado2025noanswer,dicicco2026code} and agent failure \citep{ruan2026doomed}, and attention patterns
predict which constraints of a factual query will be satisfied \citep{yuksekgonul2024attention}. These studies
forecast one outcome per prompt or a single instruction; we forecast a separate violation probability for each of
up to ten instructions and test the forecasts under controlled changes to the prompt.

**What internal states add to the prompt text.** Outcomes can also be forecast without a model's internals: routers
choose a model from the query alone \citep{ding2024hybrid,ong2025routellm}, and a regression on a frozen prompt
embedding predicts a model's expected reward \citep{hasanaliyev2026expected}. A probe's accuracy therefore does not
show that internal states add to the prompt text. Conditional probing frames this as the gain from adding a
representation to a baseline \citep{hewitt2021conditional}; we both replace the prompt embedding with the hidden
state and add the hidden state to a matched text predictor. Uncertainty and calibration methods
\citep{guo2017calibration,kuhn2023semantic,farquhar2024detecting,heo2025uncertainty} mostly score a response that
has already been generated; our forecasts are made before any response exists and for each instruction.

---

## Section brief

- **Objective.** Place the paper precisely: credit what it builds on, describe the closest work as it is, and make
  the difference specific in one sentence per strand.
- **Reader enters** knowing the problem and our approach in outline (introduction); **next question**: "hasn't this
  been done?" (Heo et al.; Ashok & May; prompt-only predictors).
- **Progression.** (1) compliance studies measure after generation, we forecast before and per instruction;
  (2) internal-state prediction exists, but one outcome per prompt or one instruction; (3) text can predict too, so
  the question is what internals add, which our matched baselines and the replace/add comparisons answer.
- **Deferred.** Calibration and conformal methods beyond one sentence; scope papers (instruction hierarchy,
  multi-turn, compaction) go to Limitations; intervention methods to Discussion.

## Claim check (every statement against `paper/CITATION_MAP.md`)

| Statement | Keys | Check |
|---|---|---|
| IFEval: program-checkable instructions | zhou2023ifeval | abstract |
| ManyIFEval: up to ten; compliance falls | harada2025instructions | abstract |
| Hundreds of instructions | jaroslawicz2025many | abstract |
| Near-multiplicative accumulation, weak pairwise coupling | vasileva2026cse | abstract ("nearly independent", "multiplicative"; residual coupling not pairwise interference) |
| Benchmarks: difficulty, decomposition, composition, turns | jiang2024followbench, qin2024infobench, wen2024complexbench, he2024multiif | abstracts |
| Unseen constraint types | pyatkin2025ifbench | abstract |
| Order effects | zeng2025order, chen2024sifo | abstracts |
| Type, count, position | purpura2026mosaic | abstract |
| Long-context position; prompt-format sensitivity | liu2024lost, sclar2024quantifying | abstracts |
| Probes; correlation not use; fixed capacity | alain2016probes, belinkov2022probing, hewitt2019control | abstract (partly for Alain), body, abstract |
| Later tokens; truthfulness; knowing before generating | pal2023future; azaria…orgad; kadavath2022know, gottesman2024estimating | abstracts |
| Heo et al.: five types × same tasks; post-prompt state; greedy; no transfer to unseen types | heo2025know | body (greedy and post-prompt state not in abstract) |
| Ashok & May: instruction-format failures; fine-tuned prompt reader | ashok2025predict | body |
| Success rate from rollouts; answers; code; agent episodes; constraint satisfaction from attention | lugoloobi2026encode, cencerrado2025noanswer, dicicco2026code, ruan2026doomed, yuksekgonul2024attention | body; abstracts |
| Routers from the query | ding2024hybrid, ong2025routellm | partly (abstracts: predicted query difficulty; routing between models at inference) |
| Frozen prompt embedding predicts expected reward | hasanaliyev2026expected | body (NEED.pdf) |
| Conditional probing | hewitt2021conditional | body |
| Uncertainty methods score existing responses | guo2017calibration, kuhn2023semantic, farquhar2024detecting, heo2025uncertainty | abstracts; "mostly" kept because some estimate before generation (Kadavath et al.) |

## Review notes

- Newcomer read: the three paragraphs answer, in order, "is this a compliance benchmark?", "hasn't probing done
  this?", "couldn't the text alone do it?". Each ends on the specific difference.
- Reviewer read: no "first" or "novel"; the closest papers are described with what they actually did (greedy
  labels, one instruction, a fine-tuned prompt reader). The draft does not say prior baselines were weak. "Same
  heads, structural features and tuning" (not "identical"), as in Section 4.
- Not cited, deliberately: Rocchetti & Ferrara (needs a careful caveat about fixed responses that costs space; add
  if a reviewer is likely to raise it), Binder et al. (no cross-generator analysis in this paper), conformal work,
  scope papers (to Limitations).
- Length ≈ 550 words, about 0.6 page. draft_check: 39 citation keys, all in refs.bib; no style flags after splitting two long sentences.
