# HANDOFF: K10 ManyIFEval probing project (as of 2026-11-29, 19:40 UTC)

Paste this file into a new Claude session to pick the project up. It is written for a Claude that has never seen the
project. Owner: **Nicky** (GitHub `nikeshdesai111`). Repo: `nikeshdesai111/manyifeval_claude_code_starter`.
**Deadline: December 7, 2026.**

---

## 1. Read these first (in this order)

1. This file.
2. `CLAUDE.md` / `AGENTS.md`: the repo's standing rules (frozen inputs, TEST-set discipline, naming).
3. `pilots/high_k/PRESPEC.md` and `pilots/high_k/DATASET_DESIGN.md`: the K10 dataset design (the main dataset now).
4. `results/k10_paper/prespec/K10_TEST_PRESPEC.md` (+ `_ADDENDUM_gemma9b.md`, `CHANGES.md`): the frozen TEST analysis plan.
5. `project_files/high_k/K10_TEST_RESULTS.md`: one-page summary of the final TEST predictor results.
6. `artifacts_export/results_page/index.html`: the observed-effects results page (open in a browser; figures are beside it).
7. `artifacts_export/explainer/index.html`: motivation + dataset design explainer (no results), slide-ready.
8. `docs/handoff/claude_memory/*.md`: the previous Claude's project memory notes (status logs, job IDs, gotchas).

## 2. The project in one paragraph

LLMs given many simultaneous formatting rules break more of them as the rule count grows. Post-hoc checkers only find
out after paying for a full generation. **Goal: predict, before generation, the probability that each individual rule
in a prompt will be violated**, using the model's own pre-generation internals (last-prompt-token hidden states and
attention from the last token to each rule's tokens), and show that this beats text-only baselines (frozen BGE-M3
embeddings of prompt and rule plus structure). Longer-term motivation: knowing *when, where and why* a rule breaks is
the precondition for steering. Framing Nicky wants ("failure first"): show where models break rules first, then ask
whether probes beat baselines.

**Hard rule from Nicky (2026-11-27): only the 10-rule (K10) version matters.** Never compare to the old k <= 5 paper
results (Llama/Qwen, V1/V2/S3). All deliverables (tables, figures, pages, paper) show K10 results only.

## 3. Dataset design (K10)

- **Source:** ManyIFEval (216 tasks, 15 rule types, official IFEval/ManyIFEval verifiers; parameters from the released
  code's default generators, fixed seeds).
- **15 rule types**, 7 universal (forbidden words, letter frequency, placeholders, bullet count, title, quotation
  wrap, no comma) + exclusive families keywords {existence, frequency}, case {all caps, all lowercase, capital-word
  count}, length {words, sentences, paragraphs}. Max compatible = **10 types per prompt** (7 + 1 + 1 + 1).
- **72 groups of 3 tasks**; each group has one fixed pool of 10 exact rules (the 6 frozen original rules + 4 new),
  feasibility-checked with a witness response that passes all 10 verifiers for each task.
- **Chains:** seeded random ring order of the 10 rules -> 10 cyclic chains with nested prefixes k = 1..9, plus the
  full pool at k = 10. Each rule appears in exactly k of the 10 size-k subsets (rule mix balanced at every k).
- **COA orderings:** each subset gets k(k-1) orderings (1, 2, 6, 12, 20, 30, 42, 56, 72, 90). Exact strength-2 COA
  for k = 1..5, 7, 8, 9 (affine maps over GF(q)); k = 6 and 10 are stacked Williams squares (near-COA,
  `pilots/high_k/code/orderings_k6_k10.json`). Code: `pilots/high_k/code/coa.py`, `build.py`.
- **Split S3:** 50 TRAIN groups (150 tasks, 375,000 prompts/model; 5-fold GroupKFold, `results/cv_s3/folds.json`) /
  22 TEST groups (66 tasks). TEST = chain configs (165,000) + every other subset of each pool, all 1,023 subsets
  (610,500 extra prompts with 2k Williams orderings). Total 1,150,500 prompts and 5,752,500 responses per model.
- **Models (3):** `google/gemma-2-2b-it`, `meta-llama/Llama-3.1-8B-Instruct` (rev 0e9e39f2...), `google/gemma-2-9b-it`.
  Qwen was dropped for K10. 5 completions/prompt, T = 0.6, top-p 0.9, max 2,048 new tokens, BF16 vLLM on Betty B200s.
- **Gemma-9B bug (handled):** generated with stop token 1 only, so responses end in a literal `<end_of_turn>`;
  verification cuts at the first marker (gemma9b only; logged in PRESPEC and CHANGES.md).
- **Features:** one pre-generation forward pass per prompt on Betty CUDA; hidden state at 5 depths (.25/.375/.5/.75/1.0:
  gemma2b layers 7/10/13/20/27, llama 8/12/16/24/33, gemma9b 11/16/21/32/43) + max attention from last token to each
  rule span (A1max) per layer/head, plus sums over the 10 slots.
- **Labels:** official verifier result for every rule in every response (violated in x of 5).

## 4. Predictors and evaluations

- Feature blocks: **S** structure (k, position, companion types, lengths), **P** prompt embedding, **R** rule embedding
  (frozen BGE-M3), **H** hidden states, **A** attention. **B1 = S+P**, **B2 = S+P+R**; **H1 = S+P+H**, **H2 = S+P+R+H**;
  **A2 = S+R+A** (called `RCAP` in code). Type-specific ridge/logistic heads for Objective 1 (per-rule violation).
- **Comparisons 1-8:** 1 B1->H1, 2 B2->H2, 3 B2->A2, 4 H2->A2, 5 B1->B1+H, 6 B2->B2+H, 7 B2->B2+A, 8 B2+H->B2+H+A.
- **Evaluation 1:** TEST NLL reduction (and AUROC) per response-rule, 22-pool cluster bootstrap (B = 10,000, seed 20261203).
- **Evaluation 2:** Delta-MSE skill on matched contrasts (position, strict append, companion replacement, task).
- Code: `src/mife/k10paper/` (cv.py, extra.py, run_cv.py, unitfit.py, recipe_k10.yaml; evaluation in `ev/`). Run order
  per model: `cv.run(m,1)` -> `extra.run(m,1)` -> `cv.freeze(m)`, then TEST scoring (`ev/run_all.py`,
  `pilots/high_k/code/mac_loops/test_scoring.sh`). Guard test: `tests/test_k10_test_guard.py`.

## 5. Status

- **Generation, verification, features:** done for all 3 models (TRAIN + TEST).
- **Observed effects (TEST, all 3 models):** done. Per-rule violation k = 1 -> 10: Llama 16% -> 30%, Gemma-2B
  26% -> 46%, Gemma-9B 13% -> 26%; all-rules-followed 84% -> 1.5%, 74% -> 0.1%, 87% -> 3.8%. Task is the largest factor,
  then companions, then position (ends riskier than middle in all models; which end dominates is model-specific).
  Tables: `results/k10_paper/test/tables/`; figures `results/k10_paper/test/figures/`; PDF
  `results/k10_paper/test/paper/K10_results_TEST*.pdf`.
- **Predictor fits:** frozen for all 3 models (gemma2b 2026-11-28, gemma9b 2026-11-29 08:38 UTC, llama after).
- **TEST predictor scoring:** done for all 3 models (2026-11-29 ~19:08 UTC). Headline: probes beat embeddings everywhere
  (comparisons 1-3, 5-8 CIs above 0); attention on top of hidden states (4) adds little; in Evaluation 2, H2 beats B2 on
  every contrast in every model. See `project_files/high_k/K10_TEST_RESULTS.md`.
- **TEST is unsealed** (Nicky approved 2026-11-27). TEST prespec sha256 a42cbbd9...; gemma9b addendum 0cd859e4...

## 6. Live pages (owned by the OLD Claude account)

These links belong to the old account and may stop being editable or visible from the new one. Their HTML is
exported into this repo so they can be republished from the new account:

| Page | Old URL | Exported copy |
|---|---|---|
| 10-Rule ManyIFEval Effects (results page) | https://claude.ai/artifact/F1gtwsDNM7J1ovQTJ2Gwx8 | `artifacts_export/results_page/` (index.html + figures/, live version as of 19:13 UTC 11/29) |
| Before the Rule Breaks (explainer) | https://claude.ai/artifact/GmU2GcdL4AGJQDaQga8RcT | `artifacts_export/explainer/index.html` |

To republish in the new account: ask Claude to publish `artifacts_export/results_page/index.html` as an artifact
with the `figures/*.png` files as supporting files (published paths `figures/<name>.png`).

Claude Docs from the old account (not exported as files; open each and use its Export menu -> Markdown, or share the
link, before the old account goes away):
- Failure first: ranking every direction tried — https://claude.ai/artifact/CCsWqqei2yd6R4JbBWMBo8
- Difficulty-controlled K10 dataset plan — https://claude.ai/artifact/U8q7sqgwaqP2Bp8i86GgVj
- ManyIFEval revised seven-comparison methodology — https://claude.ai/artifact/NkybQSo1weJgmSDQ7f5gJu
- Pilot plan: finding a stronger probe signal — https://claude.ai/artifact/QSv3UW1oSgRXCYLaXspCse
- Project Proposal v2 — https://claude.ai/artifact/PrS51zKHCHWQ7gdkcHECLb
- Other older pages: ManyIFEval Dataset Construction (9dB848Hni6bdW8ZnAd9qHS), ManyIFEval Evaluations
  (C3gW72sWEj7Wp3hEXhRqyD), Probe vs Baseline by Rule (VSfeduuaFjEpKDiw6QziB5; copy in
  `pilots/slice_search/probe_vs_baseline_by_rule.html`).

## 7. Where things run and where data lives

- **Mac (MacBook Pro M4 Max, 64 GB, ~1 TB free):** the working checkout is
  `~/Documents/manyifeval_claude_code_starter` (NOT `~/manyifeval_claude_code_starter`, which is a stale clone).
  Holds all large data: `data/`, `pilots/high_k/data/{generations,features,verification}` (parquet/npy),
  `results/k10_paper/v2/models/` (frozen heads), predictions, `.venv`. TEST scoring and fits ran here.
- **Betty (Penn PARCC cluster):** home directory only, ~50 GB cap; no project/group storage is possible. Code under
  `~/mife/`, env `~/mife/envs/mife`, HF weights `~/mife/hf` (token at `~/mife/hf/token`, keep it there, never commit).
  Outputs are streamed back to the Mac (`pilots/high_k/code/stage.sh sync`) and deleted on Betty after md5 checks.
  Partitions: GPU `dgx-b200`; CPU `genoa-std-mem`, `genoa-lrg-mem`. Login is Kerberos + Duo:
  `/usr/bin/kinit <pennkey>@UPENN.EDU`, then
  `/usr/bin/ssh -fN -o ControlMaster=yes -o ControlPersist=yes -o GSSAPIAuthentication=yes -o GSSAPIDelegateCredentials=yes <pennkey>@login.betty.parcc.upenn.edu`.
- **Not in git (too large; regenerate or copy from the Mac):** all `*.parquet`, `*.npy`, model heads, features,
  generations, pilot `data/*.parquet` (botched_execution, forgotten_vs_attempted, label_cleanup, letter_freq_check;
  these also sit in the old project's shared folder). The `.gitignore` excludes them on purpose.

## 8. Working rules Nicky has set

- Exploratory work goes in its own folder `pilots/<topic>/`; never modify existing frozen files, results or code.
- **Pre-specify and lock before TEST:** write `PRESPEC.md` / `prespec_test_*.md`, record its sha256, then score TEST.
  Any change after the freeze goes in a dated `CHANGES.md` entry saying it was not prompted by a TEST result.
- **Ask Nicky before using Betty** (submitting jobs, moving data).
- Analyse within each model; don't frame findings as model A vs model B. A claim is general only if it holds in all.
- Every number in a report must come from a saved table. Synthetic data only for tests.
- The Mac device VM (if a Claude session uses folder access) has no pyarrow and ~3 GB RAM: stage files to a cloud
  container for analysis; per-file stage limit 400 MB.
- Replies to Nicky: plain, outcome first, short.

## 9. Open items (as of 2026-11-29 19:40 UTC)

1. **Results page edits:** Nicky has been revising the results page section by section (position card done, append
   significance + rise-then-plateau test done). **Nicky's notes on the companion section (factor C) were cut off** at
   "for companion effect, effect C:" and have not been received yet. Do those next.
2. **Add the predictor results (Evaluations 1 and 2, all 3 models) to the results page** when Nicky asks; tables are in
   `results/k10_paper/test/tables/` and summarised in `project_files/high_k/K10_TEST_RESULTS.md`.
3. Suggested but not yet done: FDR (Benjamini-Hochberg) list of significant target x companion pairs; prespecified
   Eval 2 subsets (shared-direction position types, model-specific sign-flip types, FDR companion pairs,
   high/low task-sensitivity types) written into the TEST CHANGES.md as exploratory.
4. Paper/write-up for the professor and a friend's slide deck (explainer is the source for slides).
5. Side datasets designed but not central now: rule x task grid (`pilots/rule_task_grid/`), distractors, small models,
   difficulty-controlled dataset (branch `claude/project-thread-sg1u0u`, separate worktree
   `~/Documents/manyifeval_difficulty`).

## 10. Git layout

- `main`: up to PR #13 (old V2/S3 paper; historical).
- `claude/project-thread-qq295r` (this handoff branch): main + K10 branch `claude/project-thread-sb613c` + every
  uncommitted file from the Mac checkout (K10 code, `results/k10_paper/` tables/figures/PDFs/logs, all `pilots/`) +
  the old project shared folder (`project_files/`) + artifact exports. **Start from this branch.**
- Other unmerged branches on GitHub (kept, not merged here): `m0y0et` (Mac batch-size hedge), `sg1u0u` (difficulty
  dataset, 44 commits), `tuf0tb` (old paper PDF), `we2kwj` (IFBench adaptation).
- The Mac working copy is still on branch `claude/project-thread-rmtsb3-wip` with these files untracked; after merging
  the handoff PR, run `git fetch && git checkout main && git pull` there (untracked files that now exist in git may
  need moving aside first; they are identical copies).
