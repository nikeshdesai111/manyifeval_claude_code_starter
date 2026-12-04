# Appendix — draft v1 (2026-12-03)

Writing mode, against `paper/PAPER_OUTLINE.md` v2 (Appendix A–H). Tables are generated from saved tables by
`paper/latex/appendix_tables.py` and included with `\input`; prose numbers not in a table are listed in the ledger at
the end. Items marked **[TODO]** could not be verified from the repository.

---

## A Design details

**Departures from the released ManyIFEval prompts.** ManyIFEval gives each task one fixed list of ten exact
instructions and builds its prompts as nested prefixes of that list, so the $k$-th instruction is always appended
last \citep{harada2025instructions}. Position, count and identity are therefore confounded, every task has its own
exact instructions (so the same instructions cannot be compared across tasks), and one prompt per task and $k$
gives no matched pairs. We keep ManyIFEval's 15 instruction types, their wording, its 216 tasks, its official
verifiers inherited from IFEval \citep{zhou2023ifeval} and the maximum of ten instructions; our prompt builder
reproduces all 2,160 released prompts exactly. We change how instructions are sampled, grouped, ordered and
answered, as described below.

**Instruction types and compatibility.** Some types exclude one another (for example all-lowercase and
all-capitals). The largest compatible set has ten types: seven that combine with any other, one of the two
keyword-count types, one of the three case types and one of the three length types. Each pool draws one such set.
Parameters (for example the required number of placeholders) are drawn from the released code's default
generators with fixed seeds. Across pools there are 291 distinct exact instructions: 213 occur in training pools,
103 in test pools and 25 (the parameter-free ones) in both.

**Pools and task families.** The 216 tasks are grouped into 72 pools of three tasks from different families
(creative, informational, persuasive, practical, analytical, transformation). The families are our own grouping,
assigned by hand with a written rubric; a scripted version of the rubric, fixed before it was compared with the hand
labels, agrees on 88.0\% of tasks (Cohen's $\kappa = 0.850$; \citealp{landis1977kappa}). For every pool, a constructed
response passes all ten verifiers for each of its tasks, which proves that every subset is satisfiable; pools that
fail this check are redrawn.

**Subsets and orders.** With the pool's instructions in a random cyclic order A–J, the prefixes of the ten chains
give subsets of size $k \le 9$ and the full set gives $k = 10$; at every $k$ each instruction appears in exactly $k$ of
the ten subsets. Each subset is shown in the $k(k-1)$ orders of a component orthogonal array \citep{yang2021coa}:
every instruction occupies every slot equally often and every ordered pair occupies every ordered pair of slots
once. No such array exists at $k = 6$ and $10$; there we stack Williams squares \citep{williams1949designs}, which keep
slot and neighbour balance exact but pairwise slot balance only approximate. This gives 2,500 ordered lists per pool,
each shown with all three tasks (7,500 prompts per pool). Test pools also contain the remaining subsets of their ten
instructions (1,023 in all), each in $2k$ orders built from a Williams square and its mirror (odd $k$) or its
relabelled twin (even $k$), so each instruction occupies each slot twice. Table~\ref{tab:apx-counts} gives the counts.

\input{sections/apx_tables/A1_counts.tex}

## B Predictors and fitting

**Features.** For each prompt and model, one forward pass over the prompt (Hugging Face Transformers, eager attention,
bfloat16, on CUDA) gives the hidden state at the final prompt token for five candidate rows; generation used vLLM in
bfloat16 \citep{kwon2023vllm} with the models' pinned revisions \citep{grattafiori2024llama3,gemmateam2024gemma2}.
The structure block S contains $k$, the target's slot, indicators for the types of its companions, the prompt length,
and the target's length and distance from the final token, all in the model's tokens. P and R are frozen BGE-M3
embeddings \citep{chen2024bge} of the prompt and of the target instruction's text.

**Heads and loss.** Each predictor has one head per instruction type, a logistic regression with ridge penalties
\citep{lecessie1992ridge} fitted to the summed binomial log-likelihood of each prompt–instruction pair's
(violated, followed) counts. Blocks are standardised per head on the fitting rows. The structure block has a fixed
weak penalty; the prompt-representation block (P or H) and the instruction embedding R have penalties tuned over the
same grid ($10^2$ to $10^7$ in factors of ten, extended once by a factor of ten when a selected value lay on the
edge). Ties in cross-validated loss go to the stronger penalty. A type whose training rows contain fewer than 50
violations, fewer than 50 followed outcomes or violations in fewer than 5 pools is predicted by its smoothed training
rate, identically for every predictor.

**Selection.** Penalties and the hidden-state row are chosen by pooled held-out log loss over five folds of ten
training pools each, so selection never sees the test pools \citep{cawley2010overfitting}. The row is chosen by H1's
loss and reused by every predictor containing H (Table~\ref{tab:apx-layers}); for Gemma-2-2B it is the last
candidate, the state before the final normalisation, so its layer is the best among the depths tried. For the added
comparisons (B1+H, B2+H), the baseline keeps its selected penalties and only the added block's penalty is tuned, with
the option of switching it off. The recipe, grids and tie rules were recorded with a hash before any selection; the
selected settings were refitted on all 50 training pools and their hashes frozen before any test feature was read.

\input{sections/apx_tables/B1_layers.tex}

## C Statistics

**Weights.** Estimates for matched contrasts are hierarchical means: equal weight per $k$ (or appended step), then per
pool, then per task, context and pair, so that strata with many orders do not dominate and pools count equally.

**Intervals.** All intervals resample the pool, the unit held out, with 10,000 paired bootstrap draws (fixed seed)
and percentile limits \citep{efron1979bootstrap}; within an analysis every quantity uses the same draws. With 22
clusters the percentile bootstrap can under-cover \citep{cameron2008bootstrap}, so per-type and other small-subgroup
estimates use delete-one-pool jackknife-$t$ intervals (pools $-$ 1 degrees of freedom), and the jackknife-$t$ is a
sensitivity check for the primary results (Appendix G).

**Noise correction.** With $n = 5$ responses, an observed difference $d = \hat p_b - \hat p_a$ between two prompts
satisfies $E[d^2] = \Delta^2 + \mathrm{Var}(\hat p_a) + \mathrm{Var}(\hat p_b)$, and $\hat p(1-\hat p)/(n-1)$ is unbiased
for $\mathrm{Var}(\hat p)$. Subtracting it gives an unbiased estimate of $\Delta^2$; a factor's size is
$100\sqrt{\max(\bar{c}, 0)}$ points, where $\bar c$ is the weighted mean of the corrected squares, square-rooted once.
For position, the variance between orders that put the target in the same slot is also subtracted. $R^2_{\text{true}} =
1 - (\mathrm{MSE} - \bar v)/(\mathrm{Var} - \bar v)$ uses the mean binomial variance $\bar v$ of the observed shifts.

**Controls for "beyond type and risk".** The controlled $R^2_{\text{true}}$ and the weight of one predictor's shift given
the other's come from a weighted least-squares regression of observed shifts on both predicted shifts, with fixed
effects for the cell (instruction type, $k$ and slots, or appended step) crossed with tenths of the B2-predicted risk
of the two prompts, re-estimated in every bootstrap draw. This is a forecast-encompassing test
\citep{chong1986encompassing,harvey1998encompassing}; the risk control uses predictions, not outcomes.

**Task decomposition.** For each pool and instruction list, the $3 \times k$ table of violation rates is double-centred
(rate $-$ task mean $-$ instruction mean $+$ grand mean). The residuals measure the task $\times$ instruction
interaction; their expected sum of squares under pure noise is $(1 - 1/3)(1 - 1/k)\sum\sigma^2$, which is subtracted
before the variance is divided by its $2(k-1)$ degrees of freedom. The shared part is each task's mean over the list
minus the list mean, corrected in the same way.

**Multiplicity and status.** The pre-specified results are read pointwise, as specified; Holm adjustment over the six
reported primary contrasts leaves all of them significant (Table~\ref{tab:apx-holm}). Per-type tables use
Benjamini–Hochberg across their 45 type $\times$ model tests \citep{benjamini1995fdr}. Claims of no effect use two
one-sided tests with a stated margin (for example $\pm 1$ point). Pre-specified analyses: Evaluation 1, the Evaluation
2 skill table and the per-factor sizes. Everything else is exploratory: chosen after the test set was opened, with a
hashed specification written before it was run, and reported with its training-pool replication.

\input{sections/apx_tables/C1_holm.tex}

## D Full predictor results

Tables~\ref{tab:apx-eval1}–\ref{tab:apx-r2} give every reported comparison. Two Gemma-2-2B cells of B1 $\rightarrow$
H1 (and of B1 $\rightarrow$ B1+H) are negative in Evaluation 2, for adding an instruction and for companions; with
the instruction embedding on both sides (B2 $\rightarrow$ H2, B2 $\rightarrow$ B2+H) every cell is positive. Figure~\ref{fig:apx-where} shows where within each contrast H2's gain over B2 is concentrated.

\input{sections/apx_tables/D1_eval1.tex}
\input{sections/apx_tables/D2_eval1_extra.tex}
\input{sections/apx_tables/D3_eval2.tex}
\input{sections/apx_tables/D4_r2true.tex}

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{where_probe_wins.pdf}
\caption{\textbf{Where H2 beats B2.} (A) Share of B2's noise-free error removed by H2 within subsets of each contrast; (B) paired difference between subsets. Strong companion pairs and high-interaction task types were chosen on the training pools. 95\% pool-bootstrap intervals, pointwise; exploratory.}
\label{fig:apx-where}
\end{figure}


## E Factors in depth

**Instruction types alone and among ten.** Figure~\ref{fig:apx-k10k1} gives each type's change from $k = 1$ to
$k = 10$ (the per-type panel moved from Figure 1). Quotation and number placeholders become riskier in all three
models; no type becomes significantly safer.


\begin{figure}[H]
\centering
\includegraphics[width=0.745\linewidth]{apx_k10_k1.pdf}
\caption{\textbf{Per instruction type, alone versus among ten.} Change in violation rate from $k=1$ to $k=10$, same exact instructions. Filled: significant after Benjamini--Hochberg across 45 type $\times$ model tests; open: interval includes zero after correction (some types have 6--8 pools), not ``no change''. Thin lines: median over types. Delete-one-pool jackknife-$t$ 95\% intervals; exploratory, replicated on the training pools.}
\label{fig:apx-k10k1}
\end{figure}

**Factor sizes per type.** Figure~\ref{fig:apx-sizes} gives the per-type sizes behind the medians of Section 5.3, with the types whose size is detectably above zero marked.

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{factor_sizes.pdf}
\caption{\textbf{How much each controlled change moves an instruction's risk, per type.} Noise-adjusted RMS change when only the slot changes (A), one companion is swapped (B), or the task changes (C); vertical lines: median over types. Filled: detectably above zero (jackknife-$t$, Benjamini--Hochberg across 45 tests). Sizes pre-specified; the ordering correction and per-type tests exploratory.}
\label{fig:apx-sizes}
\end{figure}


**Position.** We report last minus middle (middle = slots 2 to $k-1$) because each alternative mixes in something
model-specific: ends minus middle includes the first slot, which is riskier than the middle for Llama and Gemma-2-9B
but not for Gemma-2-2B. The contrast was chosen after the test set was opened and replicates on the training pools
(Table~\ref{tab:apx-position}). Because a slot's risk averages orders that also move the other instructions, we
checked prompt pairs in which only the target moves and the others keep their order ($k = 3$–$7$): the observed
last-minus-first shift matches the order-averaged estimate within 0.1 points in every model. Reordering the other
instructions with the target's slot fixed also moves its risk substantially (last row).

\input{sections/apx_tables/E2_position.tex}
\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{position.pdf}
\caption{\textbf{The last instruction is the riskiest.} (A) Risk at each slot minus the context mean, $k=10$. (B) Last minus middle by $k$ and pooled over $k=3$--$10$. (C) Last minus middle per type; filled = significant after Benjamini--Hochberg across 45 tests. A, B: 95\% pool-bootstrap intervals; C: jackknife-$t$. Exploratory, replicated on the training pools.}
\label{fig:apx-position}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{last_mid_type_k.pdf}
\caption{\textbf{Last minus middle by instruction type and $k$} (points). Dot: pointwise 95\% pool-bootstrap interval excludes zero (not adjusted). Types with 6--8 pools are noisy.}
\label{fig:apx-lastmid}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{slot_profiles.pdf}
\caption{\textbf{Slot profiles at every $k$.} Risk at each slot minus the mean over slots, test pools, 95\% pool-bootstrap bands. The last-slot rise appears at every $k$.}
\label{fig:apx-slots}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{ordering_beyond_slot.pdf}
\caption{\textbf{Order matters beyond the instruction's own slot.} (A) Noise-adjusted RMS change when only the instruction's slot changes and when only the other instructions' order changes with its slot fixed ($k\ge3$); comparable magnitudes, not a formal test. (B) Noise-free variance explained by B2 (open) and H2 (filled) within cells of the same type, $k$, slot and B2-predicted risk. Exploratory.}
\label{fig:apx-arrangement}
\end{figure}


**Adding an instruction.** The position-balanced measure compares each set of instructions with the same set plus
one, averaging each instruction's risk over orders that keep it in a middle slot, so the end-of-list effect does not
enter and every step from 3 $\rightarrow$ 4 to 9 $\rightarrow$ 10 exists in both splits (Table~\ref{tab:apx-adding}).
The cost per added instruction grows with $k$ for Llama and shrinks for Gemma-2-2B on both splits; the curvature is
not replicated on the training pools.

\input{sections/apx_tables/E3_adding.tex}
\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{strict_curve.pdf}
\caption{\textbf{Strict-prefix append curve.} Change in risk when one instruction is appended at the end: the other instructions already there (solid, 95\% band), the instruction that was last (dashed), all of them (dotted). Descriptive; it mixes in the end-of-list effect, which the position-balanced measure removes.}
\label{fig:apx-strict}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{increasing_k.pdf}
\caption{\textbf{Every added instruction raises the others' risk.} Position-balanced change in an instruction's risk when one instruction is added, test (solid, 95\% band) and training pools (dashed), with the tested mean and trend. Exploratory.}
\label{fig:apx-adding}
\end{figure}


**Companions.** The probe's gain over the text baseline on companion swaps comes from pairs of instructions that
interact (Table~\ref{tab:apx-companion}); the strongly interacting pairs were chosen on the training pools, and the
training-pool rows are cross-fitted.

\input{sections/apx_tables/E4_companion.tex}
\begin{figure}[H]
\centering
\includegraphics[width=0.745\linewidth]{companions.pdf}
\caption{\textbf{Companions that matter in every model.} The ten target--companion cells significant with the same sign in all three models (additive model, effect against the median companion; Benjamini--Hochberg within model over cells with at least 6 pools). Filled: also significant in all three on the training pools. Exploratory.}
\label{fig:apx-companions}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{companion_heatmaps.pdf}
\caption{\textbf{Companion effects, every cell.} Effect of each companion on each target instruction against the median companion (points; colour capped at $\pm$20). Dot: Benjamini--Hochberg $q<0.05$ within model; dark grey: not tested (fewer than 6 pools, same type, or never together). Exploratory.}
\label{fig:apx-heatmaps}
\end{figure}


## F Task in depth

Table~\ref{tab:apx-task} gives the decomposition behind Figure 4B and the probe's gains on each part. Task families
explain little of the task effect and are confounded with the particular task texts, so we treat family differences
as descriptive.

\input{sections/apx_tables/F1_task.tex}
\begin{figure}[H]
\centering
\includegraphics[width=0.745\linewidth]{task_families.pdf}
\caption{\textbf{Task families.} Each family's task minus the pool's other two tasks on the same instruction lists (points). Filled: pointwise 95\% pool-bootstrap interval excludes zero. Grey band: $\pm$2-point equivalence margin, which no family is shown to meet. Families are confounded with the particular task texts, so this is descriptive.}
\label{fig:apx-families}
\end{figure}


**Awkwardness.** An instruction's awkwardness for a task is how far responses written for that task without any
instructions (20 per task and model) are from satisfying it, measured by its verifier and a continuous distance to
compliance, standardised within type on training cells and double-centred like the violation rates, so that task
and instruction difficulty play no part. Adding it to both B2 and H2 (stacked on the predictors, coefficients fitted
on training pools) gives the overlap share $1 - [\mathrm{MSE}(\text{B2+A}) - \mathrm{MSE}(\text{H2+A})] /
[\mathrm{MSE}(\text{B2}) - \mathrm{MSE}(\text{H2})]$ in Table~\ref{tab:apx-awk}. Quotation is not covered: responses
written without instructions almost never wrap the text in quotation marks.

\input{sections/apx_tables/F2_awkwardness.tex}

## G Robustness and generation details

**Truncation.** Few responses reach the 2,048-token limit (Table~\ref{tab:apx-trunc}), more often at high $k$.
Treating them as missing moves the per-instruction violation rate at $k = 10$ by at most 0.14 points and leaves last
minus middle unchanged to two decimals for Gemma-2-2B and Gemma-2-9B (Llama 1.70 vs 1.71 points).

\input{sections/apx_tables/G1_truncation.tex}

**Gemma-2-9B end-of-turn handling.** Under our generation settings Gemma-2-9B did not stop at its end-of-turn token,
and 99.9\% of its training responses contain the marker; every response is scored on the text before the first
marker, which is the response that stopping at that token would have produced. This was declared in a dated addendum
before its test features or predictions existed.

**Interval method.** A $t_{21}$ jackknife gives the same significance as the percentile bootstrap for all Evaluation 1
comparisons; in Evaluation 2 only two borderline secondary cells change.

**Decoding.** All three models were sampled with temperature 0.6 and top-p 0.9, Llama's recommended values (Gemma
publishes none); differences between models are differences under these settings.

## H Compute, reproducibility and use of AI tools

**Compute.** Generation and feature extraction ran on single NVIDIA B200 GPUs in array jobs; the pre-registered
projection was about 72 GPU-hours for generation and 19 for features across the three models. Predictor fitting and
all analyses ran on CPU and Apple-silicon GPU on one workstation. **[TODO: actual GPU-hours from the cluster logs.]**

**Reproducibility.** Code for the design, generation, verification, features, fitting, evaluation, figures and
tables, the frozen specifications with their hashes, and the per-prompt labels and predictions will be released.
**[TODO: release location and licence.]**

**Licences.** ManyIFEval and IFEval code and data, Llama-3.1-8B-Instruct, Gemma-2-2B-it, Gemma-2-9B-it and BGE-M3
are used under their published licences. **[TODO: name and verify each licence and version.]**

**Use of AI tools.** Language models are the object of study. AI coding and writing assistants were used for
implementation and editing; all code, analyses, text and references were checked by the authors.
**[TODO: confirm wording.]**

---

## Ledger (prose numbers not in a generated table)

| Statement | Source |
|---|---|
| 2,160 released prompts reproduced exactly | `pilots/results_page_v2/METHODS_EXPLAINED.md` §0.5 |
| Compatibility: 7 universal + 1 keyword-count + 1 case + 1 length = 10 | METHODS_EXPLAINED §1.1 |
| 291 exact instructions (213 train, 103 test, 25 both) | METHODS_EXPLAINED §1.1 |
| Family rubric agreement 88.0%, κ = 0.850 | `docs/task_family_rules_agreement.md` |
| Witness response; redraw on failure | `pilots/high_k/PRESPEC.md` l.36 |
| Williams squares and mirror / relabelled twin, 2k orders | PRESPEC l.60–63 |
| Feature backend (HF eager BF16, CUDA), vLLM BF16 | PRESPEC l.71, l.90 |
| Loss, standardisation, penalty grids, one boundary expansion, tie rule, fallback 50/50/5 | `src/mife/k10paper/recipe_k10.yaml` |
| Recipe hashed before selection; refits hashed before test | `results/k10_paper/prespec/K10_TEST_PRESPEC.md` §1 |
| Noise correction; between-order correction; double-centring formula | METHODS_EXPLAINED §3.9; story page B049, B130 |
| Encompassing regression specification | story page B059 |
| Matched vs averaged last − first within 0.1 pts | `pilots/results_page_v2/tables/matched_position_compare_test.csv` (differences 0.05 / 0.06 / 0.09) |
| Truncation sensitivity (≤ 0.14 pts at k = 10; last − middle 1.70 vs 1.71 for Llama) | `comp_trunc_test.csv` |
| Gemma-2-9B: 99.9% of training responses contain the end-of-turn marker | `pilots/high_k/data/verification/gemma9b_train_eot_scan.json` (1,873,194 / 1,875,000) |
| t(21) jackknife: same significance for Evaluation 1; two borderline Evaluation 2 secondary cells change | story page B204r02 |
| Compute projection (~72 GPU-h generation, ~19 GPU-h features, B200) | PRESPEC "Cost" table |
| Awkwardness method (20 instruction-free responses, continuous distance, within-type standardisation, stacking, overlap formula) | story page B141–B143 |
