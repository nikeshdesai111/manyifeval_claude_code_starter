# Session log: new Claude account (K10 ManyIFEval)

A running record of every request Nicky makes in the new Claude account and what was done about it. It exists so that
another Claude session or account can pick up the context. Newest entries go at the bottom. Times are US Eastern.

Context source: `HANDOFF.md`, uploaded 2026-11-29. Key repo files: `CLAUDE.md`, `pilots/high_k/PRESPEC.md`,
`results/k10_paper/prespec/`, `project_files/high_k/K10_TEST_RESULTS.md` and `docs/handoff/claude_memory/`.

---

## 2026-11-29

### 14:38: Connect the GitHub repo
- **Asked:** connect `nikeshdesai111/manyifeval_claude_code_starter`.
- **Done:** the first attempt failed because GitHub wasn't linked yet. Nicky linked it, then I attached the repo and
  cloned it to `/home/claude/manyifeval_claude_code_starter` in the cloud workspace.

### 14:43: Pull the latest from the repo
- **Done:** updated to `main` @ `4ec3016` (PR #15, the handoff branch `claude/project-thread-qq295r`, merged
  14:42 ET). It adds the K10 code (`src/mife/k10paper/`), `results/k10_paper/` (tables, figures, PDFs), `pilots/`,
  `project_files/`, `artifacts_export/` and `docs/handoff/claude_memory/`. `CLAUDE.md` and `AGENTS.md` are unchanged.
- **Note:** large data (parquet, npy, frozen heads, features) is not in git. It lives only on the Mac at
  `~/Documents/manyifeval_claude_code_starter`. The cloud workspace has the saved tables, figures and code only.

### 14:46: Read the handoff in depth; keep this log
- **Asked:** read HANDOFF.md thoroughly (presenting the TEST results and some investigation come next), and keep
  a document that records every instruction, for use as context in the other account.
- **Read:**
  - HANDOFF.md
  - `CLAUDE.md`
  - `pilots/high_k/PRESPEC.md`
  - `K10_TEST_PRESPEC.md`, its Gemma-9B addendum and `CHANGES.md`
  - `K10_TEST_RESULTS.md`
  - the memory notes: MEMORY, high-k-pilot, failure-first-narrative, pilot-working-rules, project-explainer,
    k10-fit-on-betty
  - the section outline of the results page (`artifacts_export/results_page/index.html`)
- **Created:** this log (`docs/handoff/SESSION_LOG_new_account.md`).
- **State understood (as of handoff):**
  - Only K10 matters. Never compare with the old k ≤ 5 results.
  - TEST is unsealed and scored for all 3 models (Gemma-2-2B, Llama-3.1-8B, Gemma-2-9B).
  - Probes beat the embedding baselines in every model (comparisons 1–3 and 5–8 have CIs above 0). Attention on top of
    hidden states (comparison 4) adds little.
  - In Evaluation 2, H2 beats B2 on every contrast in every model.
  - Observed effects: violation rises with k in every model. Task is the largest factor, then companions, then
    position (ends riskier than the middle).
- **Open items from the handoff:**
  1. Nicky's notes on the results-page companion section (factor C) were cut off. Waiting for them.
  2. Add the Evaluation 1/2 predictor results to the results page (the "pending" section) when asked.
  3. Suggested: a BH-FDR list of target × companion pairs; exploratory Evaluation 2 subsets logged in `CHANGES.md`.
  4. A paper or write-up for the professor, and slides (the explainer is their source).
  5. The live pages belong to the old account. Republish from `artifacts_export/` if needed.
- **Standing rules to follow:**
  - Put exploration in `pilots/<topic>/` and don't modify frozen files.
  - Every number must come from a saved table.
  - Analyse within each model; a claim is general only if it holds in all three.
  - Ask before using Betty.
  - Replies are plain, outcome first and short.

### 15:00: Revise the results page (cards A–D) to Nicky's notes
- **Asked:** make the HTML results page contain only the analysis Nicky wants for the paper.
  - **A Position:** bring "the image above" back. Keep the per-type sensitivity panel with significance. Keep the 3
    per-model ends − middle tables, plus last − all others and last − second-to-last. Keep the permutation table. Drop
    the other graphs. Can the end effects be proven significant?
  - **B Append:** is each k → k+1 step significant? Is rise-then-plateau real? Add any other important analysis.
  - **C Companion:** add significance to panel A. Move the matrices to an appendix. List the pairs that are
    significant and agree in direction in all models.
  - **D Task:** drop the many-lines strip and the heatmaps. Keep the sensitivity panel with significance and the
    family panel. Add the distribution of violation by rule type.
- **Done:**
  - New folder `pilots/results_page_v2/` (`build_v2.py`, `README.md`, `figures/`, `tables/`, `page/`). No frozen files
    were changed.
  - Published at https://claude.ai/artifact/3ivGJVSs7uo7u9SKV6v5rH (new account; the old page is untouched).
  - Assumed "the image above" = `pos2_ends.png` (ends − middle by k). Asked Nicky to confirm.
  - **Bug fixed:** the old position-sensitivity panel was missing Gemma-9B (`MIFE_K10_GENS` defaulted to two models).
- **Key answers:**
  - **Position:** all three end contrasts are significant in all 3 models (sign-flip permutation on the 22 pools, Holm
    p < 0.001, except Gemma-9B last − all others p = 0.012).
  - **Append:** significant from 3 → 4 onward in all models; 1 → 2 is not significant (and 2 → 3 not for Llama).
    Rise-then-plateau is significant only for Gemma-2B. Llama keeps rising and Gemma-9B is flat.
  - **New append finding:** the rule pushed out of last place does not rise; for Gemma-9B it gets safer.
  - **Companion:** 13 target × companion pairs are significant and same-signed in all 3 models (exploratory).
  - **Task:** significant for every type by the bootstrap test. Letter frequency is decided by the exact rule, not
    the task.
- **Caveat:** the C/D significance uses the bootstrap test of the noise-corrected squared effect, which is less strict
  than a permutation test. A strict permutation test needs the raw TEST data on the Mac.

### 15:15: Which position contrast best consolidates the finding? (discussion only, no files changed)
- **Asked:** of ends − middle, last − all others and last − second-to-last, which is the most substantive and
  consolidating effect, and which should guide the probe-vs-baseline sub-analysis? Nicky's own view: last −
  second-to-last is significant but not the true finding.
- **My answer:**
  - Agreed on last − second-to-last. It is inflated by a dip just before the last slot. At k = 10, Gemma-9B's slot 9
    sits at −2.4 pts against +0.8 for slot 10 (`pos2_slot_deviation.csv`).
  - Last − all others is diluted by the first slot, which is high for Llama and Gemma-9B. That is why Gemma-9B is weak
    (7/9 k significant, 16/22 pools).
  - Of the three, ends − middle is the best (8/8 k significant in every model). But it mixes a shared part (the last
    slot) with a model-specific part (the first slot: Gemma-2B −0.77, Gemma-9B +1.94, Llama +1.08).
  - Recommended headline: **last − middle**. It is the one end effect that is positive at every k in all 3 models
    (24/24 intervals above 0; mean +1.71 / +2.07 / +1.30). The first slot should be reported as model-specific.
  - For probes: baselines already include position in S, so a uniform 1–2 pt end effect is learnable without
    internals. The probe test should target last-vs-middle shifts by rule type (large and sign-flipping across
    models: quotation, title, no comma), as an Evaluation 2 subset.
  - Process: the contrast is being chosen after seeing TEST. Confirm the choice on TRAIN observed effects and log it
    as exploratory in `CHANGES.md` before scoring probes on it.

### 15:17: Can we prove last > middle is significant?
- **Answer:** yes, three ways.
  1. **Every k, every model (from saved tables):** all 24 per-k 95% intervals are above 0. For the joint claim "last >
     middle at every k in every model", requiring each test to pass at 5% is a valid test on its own (an
     intersection–union test); no multiplicity correction is needed.
  2. **Holm across all 24 per-k tests** (p approximated from each interval): largest adjusted p = 0.021 (Gemma-9B,
     k = 8 and 10). Every other cell is ≤ 0.002, most < 0.001. Saved to
     `pilots/results_page_v2/tables/A_last_mid_by_k_holm.csv`.
  3. **Pooled over k, the same test as the other three contrasts** (sign-flip on the 22 pool values, 100,000 flips,
     Holm across models): needs the Mac. Script: `pilots/results_page_v2/sig_last_mid.py`. Run with
     `MIFE_K10_SPLIT=train`, then `=test`. The TRAIN run confirms the contrast wasn't chosen because of TEST.

### 15:19: Use the most powerful explainable test
- **Nicky:** use whichever method is the most statistically powerful, as long as it is explainable.
- **Decision:** the headline test for last > middle is #3, the pooled sign-flip permutation test on the 22 pool-level
  values (one test per model, Holm across the 3 models). It is the same test used for the other position contrasts,
  makes no distributional assumption, and pooling over k makes it the most powerful of the three. #1 and #2 (per-k
  intervals, Holm across 24) go in as supporting evidence. Pending: Nicky runs `sig_last_mid.py` on the Mac (TRAIN,
  then TEST) after the script is pushed.

### 15:20–15:27: Run the last − middle test and put it in the HTML
- **Branch:** pushed `claude/results-page-v2` (v2 page, script, log), with Nicky's go-ahead. `main` is untouched.
- **Mac:** computer use can't type into Terminal (terminals are click-only), so Nicky ran the script himself (read via
  `git show` into /tmp; working copy untouched).
- **Results** (pooled over k = 3–10; sign-flip, Holm across models), saved to
  `pilots/results_page_v2/tables/sig_position_last_mid_{train,test}.csv` (transcribed from his printout):
  - **last − middle, TEST:** Llama +1.71 [1.18, 2.22] p < 0.001 (20/22 pools); Gemma-2B +2.07 [1.52, 2.61] p < 0.001
    (21/22); Gemma-9B +1.30 [0.64, 1.97] p = 0.001 (17/22).
  - **last − middle, TRAIN:** Llama +1.23 p < 0.001 (39/50); Gemma-2B +1.93 p < 0.001 (46/50); Gemma-9B +0.70
    p = 0.0005 (37/50). This confirms the contrast was not chosen because of TEST.
  - **first − middle is model-specific:** Llama + (TEST p = 0.006, TRAIN p = 0.022); Gemma-9B + (p < 0.001 both);
    Gemma-2B −0.77 on TEST (p = 0.025), not significant on TRAIN.
- **Page:** card A now leads with last − middle (TEST + TRAIN pooled table, how-the-test-works box, by-k tables with a
  last − middle column). The other three contrasts sit in a smaller "other end contrasts" table with the reason
  each is weaker. Republished: https://claude.ai/artifact/3ivGJVSs7uo7u9SKV6v5rH

### 15:36: Red box around the main position finding; what is "middle"?
- **Answer:** middle = the average of slots 2 to k−1. It excludes both the first and the last slot, so the first
  slot plays no part in last − middle (code: `position2.contrasts`, `slot > 1 & slot < k`; needs k ≥ 3).
- **Done:** card A's main-finding text and the pooled last − middle table (TEST + TRAIN) now sit in a red "Main
  finding" box with a definitions line (last = slot k, middle = slots 2..k−1, first = slot 1). The TEST row is
  tinted. Republished.

### 15:41: Put the slot-curves figure back, at the start of position, in red
- **Asked:** add back the "violation risk at every slot, k = 2–10, with the paired last − first difference" figure
  (`e2_posA_slot_curves.png`; this was "the image above" from 15:00, not `pos2_ends.png` as I had guessed), at the
  beginning of the position card, in red.
- **Done:** the figure now opens the red Main finding box (copied to `figures/A_slot_curves.png`). Its caption notes
  that the panels show last − first, while the main test is last − middle. `pos2_ends.png` stays further down.
  Republished.

### 15:43: Red box around the per-type position sensitivity figure
- **Done:** "Which rule types does position move?" now has the figure and its permutation-test note (significant
  13 / 13 / 11 of 15 types) in a second red Main finding box. The full permutation table sits below the box.
  Republished.
- **Card A's main findings are now:** (1) the slot curves and last − middle; (2) per-type position sensitivity.

### 15:56: Heatmaps of last − middle by rule type × k
- **Asked:** heatmaps like the old ends − middle ones (types × k, per model), but for last − middle, to see whether
  the effect comes from specific rule types.
- **Done:** new figure `A_last_mid_type_k_heat.png` (from `pos2_ends_type_k.csv`, TEST): bold = interval excludes 0,
  plus a mean-over-k column. Summary table: `pilots/results_page_v2/tables/A_last_mid_by_type_summary.csv`. It sits in
  card A right after the first red box, under "Is last − middle driven by a few rule types?". Republished.
- **Answer:** it is broad, not one type.
  - "Riskier last" (significantly positive at 5+ of 8 k): Llama 9, Gemma-2B 8, Gemma-9B 8 of 15 types. The mean over
    k is positive for 10 / 13 / 12 types.
  - Riskier last in all 3 models: english capital, capital word frequency (largest, +12 to +20), number
    placeholders.
  - Safer last: Llama title (−6.1), no comma (−0.8), forbidden words (−0.2); Gemma-2B and Gemma-9B quotation (−11.8,
    −18.3).
  - Robustness (types weighted equally): still positive after dropping capital word frequency (+1.4 / +2.3 / +1.4)
    and after dropping the two largest types (+0.9 / +1.4 / +0.8).
  - Quotation is the clearest model-specific type: riskier last for Llama, much safer last for both Gemmas.

### 16:28: Does rule-type heterogeneity invalidate last − middle? What position sub-analysis for probes? (discussion)
- **My answer:**
  - It does not invalidate it. Last − middle is a real average effect (pooled test significant in all 3 models on
    TEST and TRAIN, at every k, positive for most types, survives dropping the top types). It is an average over very
    different rule-level effects, like an average treatment effect with heterogeneity.
  - The paper should say both: a small, general last-slot penalty (1–2 pts), and much larger rule-specific position
    effects (5–30 pts) that can flip sign between models. Not "every rule is riskier last".
  - The heterogeneity is the motivation for a per-rule, per-prompt, pre-generation predictor.
- **Proposed probe sub-analysis ("last-slot shift"):**
  - For each context (task, subset, target rule), take the observed shift = risk when last − mean risk in the middle
    slots, and the same shift from each predictor's predictions.
  - Score with the Evaluation 2 Δ-MSE skill (B2 → H2, B2 → A2, H2 → A2) and the 22-pool bootstrap, at three levels:
    (a) all contexts; (b) the deviation from each type × k average, which is the real test, since baselines carry
    position and type and can learn the average; (c) the sign-flip and large-effect types (quotation, title, number
    paragraphs, no comma).
  - Pre-specify on TRAIN out-of-fold predictions, freeze, then score TEST; log as exploratory in `CHANGES.md`.
  - Caution: in the existing Evaluation 2, A2 tracked position shifts worse than H2. The hypothesis that attention
    helps most here is not supported yet.

### 16:34: The position sub-analysis is a single thing
- **Nicky:** the sub-analysis is just one quantity: risk when the target is last minus its average risk in the middle
  slots.
- **Agreed definition (one analysis, no strata):**
  - Per context (pool, task, rule subset, target rule, k ≥ 3): observed shift = mean observed violation rate over the
    orders that put the target last − mean over its middle slots (2..k−1).
  - Predicted shift = the same, computed from a predictor's predicted probabilities.
  - Metric: Δ-MSE skill between predicted and observed shifts (as in Evaluation 2). Weights: equal per k, then pool,
    task and context. Positive = the candidate tracks the shift better. 22-pool bootstrap (B = 10,000, seed 20261203).
  - Comparisons 1–4 (B1 → H1, B2 → H2, B2 → A2, H2 → A2).
  - Fixed on TRAIN out-of-fold predictions first, then TEST; logged as exploratory.
- **Next, on Nicky's go:** write the prespec, the script and the run commands.

### 16:36: Fill in the Evaluation 1 and 2 tables on the page (before the last-slot shift analysis)
- **Done:** the "Can a probe tell which rules will break?" section is no longer pending (heading and nav updated).
  Republished. All numbers come from the saved TEST tables (`eval1_contrasts.csv`, `eval1_a1_metrics.csv`,
  `eval2_{position,append,companion,task}_skill.csv`, macro rows).
  - **Evaluation 1:** comparisons #1–#8 × 3 models. Each cell shows the NLL reduction [95% CI], the AUROC gain and
    the number of types where the candidate wins. Also a per-predictor NLL/AUROC table (structure only, B1, B2, H1,
    H2, A2, B2+H+A).
  - **Evaluation 2:** #1–#8 × position / append / companion / task, Δ-MSE ×10⁻³, one line per model.
  - Green = candidate significantly better; red = significantly worse.
  - The header line that said the predictor results were coming later is updated.
- **Summary text on the page:**
  - **Evaluation 1:** internals beat embeddings on all 7 comparisons that add them (#1–3, #5–8) in every model; #4
    (attention over hidden state) is small: Llama +0.008, Gemma-2B +0.001 (n.s.), Gemma-9B +0.015. Best AUROC
    0.886 / 0.879 / 0.890 vs B1 0.814 / 0.794 / 0.814.
  - **Evaluation 2:** H2 beats B2 on all four factors in all three models. A2 is worse than H2 for position, append
    and companion in all three. A2 vs B2: better on task (Llama, Gemma-9B), worse on append (Gemma-2B, Gemma-9B) and
    companion (Gemma-2B).

### 16:44: Run the last-slot shift test; put it at the bottom of the position card
- **Done so far:**
  - Prespec `pilots/results_page_v2/PRESPEC_last_slot_shift.md`, written before any run (sha256 e5328b03771c...,
    in `PRESPEC_last_slot_shift.sha256`).
  - Script `pilots/results_page_v2/last_slot_shift.py`. It reuses `mife.k10paper.ev` (data, matches, eval2.skill,
    stats) unchanged and passed a smoke test on synthetic data (test only).
  - Dated entry appended to `results/k10_paper/prespec/CHANGES.md` (exploratory; contrast chosen after TEST observed
    effects and confirmed on TRAIN).
  - Pushed to `claude/results-page-v2`.
- **Pending:** Nicky runs it on the Mac (TRAIN, then TEST) and pastes the output; then I add the result to the bottom
  of card A.

### 17:17: Last-slot shift results: add to the position card and explain
- **Run:** Nicky ran it on the Mac. Output parsed into `pilots/results_page_v2/tables/last_slot_shift_{train,test}.csv`
  (source note in `last_slot_shift_SOURCE.txt`).
- **Results (Δ-MSE ×10⁻³, test [95% CI]; train agrees):**
  - **#2 B2 → H2:** Llama +1.14 [0.86, 1.45]; Gemma-2B +2.23 [1.74, 2.67]; Gemma-9B +1.36 [0.88, 1.91]. Significant
    on train too in all 3.
  - **#1 B1 → H1 and #6 B2 → B2+H:** positive in all 3 models on both splits.
  - **#3 B2 → A2:** only Gemma-9B +1.02 [0.25, 1.85] (train +1.34). Llama and Gemma-2B are n.s. on test (Gemma-2B
    train +0.42, the only split disagreement out of 24).
  - **#4 H2 → A2:** worse for Llama (−1.18) and Gemma-2B (−2.53) on both splits; n.s. for Gemma-9B.
  - **#7 B2 → B2+A:** Gemma-2B +0.76 and Gemma-9B +2.30; Llama n.s.
  - **#8:** Llama −0.99, Gemma-2B n.s., Gemma-9B +1.48.
  - **Observed shift** (should match card A): test +1.71 / +2.08 / +1.30; train +1.23 / +1.93 / +0.70. It matches.
- **Page:** new section at the bottom of card A, "Do the probes predict the last-slot shift better than the
  baselines?", with a summary, a table (#1–#8 × models, test with train beneath) and a method note. Republished.
- **Reading:** the hidden-state probe tracks the last-slot shift better than the embedding baselines in every model,
  on both splits. Attention helps only for Gemma-9B and is worse than the hidden state for Llama and Gemma-2B. Same
  pattern as Evaluation 2 for position overall.

### 17:21: Is the last-slot shift the reason the probe is better for position? (discussion)
- **My answer: not yet.**
  - We showed two separate facts: H2 beats B2 on all slot-pair position contrasts (Evaluation 2), and H2 beats B2 on
    the last-slot shift.
  - Neither shows the second explains the first. The overall position score includes many pairs that don't involve
    the last slot (first vs middle, middle vs middle).
  - The two scores are on different scales (pairwise differences vs last minus the middle mean), so their sizes
    can't be compared directly.
  - Probes are correlational, so "the reason" in a causal sense needs an intervention (steering), not more scoring.
- **Proposed test that could support it (decomposition):**
  - Split the existing Evaluation 2 position pairs into pairs that involve the last slot (j = k) and pairs that don't
    (j < k). Score the Δ-MSE skill separately on each set, with the same weights and bootstrap.
  - If the gain sits mainly in last-slot pairs and is near zero elsewhere, the paper can say the probe's position
    advantage is concentrated at the last slot.
  - If it is similar in both sets, the probe's position advantage is broader than the last slot.
  - Needs a short Mac run; prespec it before running, as before.

### 17:36: Would the decomposition show the last slot drives the probe gain? If not, what does? (discussion)
- **My expectation: probably not "near zero elsewhere"; most likely a gain in both groups.**
  - **Card A shows position effects run along the whole list, not only at the end:** a first-slot effect for Llama
    and Gemma-9B, a steady fall down the list for Gemma-9B, and type-specific trends that grow gradually with slot
    and k (title and paragraphs for Llama, quotation for the Gemmas).
  - **Last-slot pairs are only part of the pairs:** k − 1 of k(k−1)/2 per context, about 43% of the macro weight
    over k = 2–10.
  - **The shared last-slot penalty is small:** 1–2 pts, against 5–30 pts per type.
- **Candidate drivers of the probe's position gain:**
  1. **Rule- and context-specific position sensitivity.** The hidden state encodes how this rule in this prompt
     responds to its slot, at every slot, not just the last.
  2. **Better risk levels.** H2 predicts each prompt's risk level better (Evaluation 1). Shift sizes scale with risk
     level (shifts are larger where risk is mid-range), so better levels alone could improve predicted shifts without
     the probe knowing anything about position.
- **Tests to tell them apart (one Mac run, prespec first):**
  - (a) Where: score last-slot pairs vs other pairs separately.
  - (b) Level vs direction: score shifts after removing each type × k average, and check whether the probe gets the
    direction of each shift right (sign agreement or within-type correlation), not just its size.
  - If (b) shows the probe gets directions right beyond the type average, the probe knows something about position
    itself. If not, the gain mostly comes from better risk levels.

### 17:39: Run tests (a) where and (b) size vs direction
- **Done:**
  - Prespec `pilots/results_page_v2/PRESPEC_position_decomposition.md` (sha256 in `.sha256`, written before any run;
    interpretation rules fixed in advance).
  - Script `pilots/results_page_v2/position_decomposition.py`. It uses the Evaluation 2 position pairs at k ≥ 3 and
    covers subsets all / last-slot (j = k) / other (j < k) × versions raw / demeaned within (type, k, i, j).
    Metrics: Δ-MSE ×10⁻³, % error reduction, and on demeaned shifts the correlation of predicted vs observed (with
    candidate − comparator).
  - The synthetic smoke test (test only) recovered a planted last-slot, context-specific signal.
  - `CHANGES.md` entry appended. Pushed.
- **Pending:** Nicky runs it on the Mac (TRAIN, then TEST) and pastes the output.

### 17:49: Results of tests (a) and (b): what was found
- **Saved:** parsed into `pilots/results_page_v2/tables/position_decomposition_{train,test}_printed.csv` (the
  printed subset: #2–#4; the full CSV is on the Mac in /tmp/tables).
- **(a) Where (#2 B2 → H2, raw, TEST; % error reduction):** last-slot pairs vs other pairs: Llama 9.0% vs 9.6%,
  Gemma-2B 12.4% vs 11.8%, Gemma-9B 9.0% vs 11.0%. All significant on both splits. By the prespec rule this is
  "broader than the last slot"; the gain is not concentrated at the end.
- **(b) Direction (#2, demeaned, all pairs):**
  - Correlation gain: TEST Llama +0.118 [0.096, 0.142], Gemma-2B +0.166 [0.145, 0.187], Gemma-9B +0.121
    [0.096, 0.146]; TRAIN +0.127 / +0.170 / +0.128.
  - Error reduction on demeaned shifts: 8.6 / 10.3 / 9.3%.
  - By the prespec rule, the probe predicts the direction of prompt-specific position shifts beyond the rule-type
    average, in all three models, on last-slot and other pairs alike.
- **Attention:** #4 (H2 → A2) is worse for Llama and Gemma-2B in every cell. For Gemma-9B it is about equal to H2 on
  direction (correlation difference ≈ 0). #3 (B2 → A2) shows a small positive correlation gain in all models (+0.04 to
  +0.15) but mixed error results.
- **Caveat I raised:** demeaning removes the type × k × slot-pair average but not scaling by each prompt's risk
  level. A shift is near 0 where risk is near 0, so a predictor that only knows risk levels can still correlate with
  demeaned shifts. Proposed follow-up: control for the predicted risk level (for example a partial correlation, or
  demeaning within risk-level bins).

### 17:55–18:01: What does "prompt-specific" mean, and how do we frame position for the paper? (discussion)
- **"Prompt-specific":** the leftover after subtracting the type × k × slot-pair average mixes task, exact rule
  (pool), companions and their combination. Test (b) doesn't say which one the probe uses. It could be split
  further by also subtracting per exact rule, then per task.
- **Nicky:** doesn't want to go deep on position. He wants a clear explanation of why probes beat baselines on
  position for the paper: report ruling out the last slot, and run (b) with a risk-level control.
- **Proposed paper story for position:** (1) observed: last slot riskiest everywhere, but mostly rule-specific
  effects; (2) H2 beats B2 on position shifts in every model; (3) not because of the last slot (gain equal across
  slot pairs); (4) how: (b) with the risk control decides between "encodes rule × prompt position sensitivity" and
  "better risk levels, which scale the shifts".
- **Proposed risk control:** repeat (b) but compare only contexts with similar risk. Demean within (type, k, i, j,
  risk decile), where the risk decile comes from the context's observed mean risk over all its slots. This is the
  same variable for every predictor, so neither is favoured.

### 18:02: Set up the risk-controlled position test
- **Done:**
  - Prespec `pilots/results_page_v2/PRESPEC_position_risk_control.md` (hashed before any run). Primary quantity:
    #2 correlation difference in the `type_risk` version. The size of the drop from `type` is also reported.
  - Script `pilots/results_page_v2/position_risk_control.py`. Versions: `type` (as test b) and `type_risk`
    (demeaned within type × k × slot pair × context risk decile; decile from the context's observed mean slot risk).
  - Synthetic check (test only): a levels-only probe went +0.23 → +0.11 (n.s.); a position-aware probe went
    +0.25 → +0.23. The control separates the two, but deciles are coarse, so the size of the drop matters.
  - `CHANGES.md` entry appended; pushed.
- **Pending:** Nicky's Mac run.

### 18:09: Risk-control results
- **Saved:** `pilots/results_page_v2/tables/position_risk_control_{train,test}_printed.csv` (printed subset; risk
  bins test 7/8/6, train 8/8/7 after ties at 0).
- **Primary result (prespec rule), #2 B2 → H2 correlation gain with risk control, TEST:**
  - Llama +0.166 [0.139, 0.192]; Gemma-2B +0.171 [0.151, 0.191]; Gemma-9B +0.155 [0.124, 0.186]. TRAIN +0.172 /
    +0.160 / +0.153.
  - It does not drop compared with the type-only version (+0.118 / +0.166 / +0.121). A levels-only probe in the
    synthetic check lost half.
  - Conclusion: the probe predicts position shifts beyond rule type and beyond risk level, in all three models.
- **Telling detail:** under the risk control the baseline's own correlation nearly vanishes (TEST 0.27 → 0.03,
  0.20 → 0.09, 0.27 → 0.12). What B2 knew about position was mostly risk level. H2 keeps 0.20 / 0.26 / 0.27.
- **Error reduction (#2) with risk control:** 5.1 / 6.1 / 6.4% (all > 0), down from 8.6 / 10.3 / 9.3%.
- **Attention under risk control:**
  - #3 B2 → A2: correlation gain +0.15 / +0.09 / +0.18, but % error is worse than B2 (it misjudges sizes).
  - #4 H2 → A2: Llama −0.019, Gemma-2B −0.079, Gemma-9B +0.025 (barely > 0).
- **Page:** a new red "Main finding" box at the bottom of card A, "Why do probes beat baselines on position?", with
  (a) last vs other pairs, (b) type-only and risk-controlled correlation gains, and the baseline vs probe
  correlations. Republished.
- **Paper sentence:** "Before generating, the model's hidden state carries information about how a specific rule in
  a specific prompt will react to its placement, beyond the rule's type and its risk level; text-embedding baselines
  capture position mostly through risk level."

### 18:17: Explain the "why probes beat baselines on position" box plainly (discussion)
- Walked through it with a toy example (illustrative numbers, not data). A shift is one rule in one prompt moved
  between two slots. The score is how well predicted shifts line up with observed shifts (correlation). The controls
  compare prompts only within groups of the same rule type, k, slot pair and risk level. Inside such a group the
  baseline predicts nearly the same shift for everyone (correlation ≈ 0); the probe ranks which prompts go up or
  down (≈ 0.2–0.27). Also explained rows (a) and the bottom table.

### 20:19: Card B (append): is rise-then-plateau real, is it the right trend, and where do probes win? (discussion)
- **Key finding (rough, from saved `eval2_append_by_slot.csv`; simple means of per-slot effects, no CIs):** the
  current append curve mixes two things.
  - When a rule is appended, the previously last rule loses the last-slot penalty, so its change is ≈ 0 or negative.
    It is 1 of the k retained rules (all of them at 1 → 2), so its weight shrinks as 1/k.
  - That alone produces a rise-then-flatten shape even if the load effect is constant.
  - Excluding it, the other retained rules give: Gemma-2B flat (2.77, 2.81, 2.83, 2.76, 2.69, 2.47, 2.10 for 2 → 3 …
    8 → 9; no early rise, slight late decline); Gemma-9B flat (~1.7–1.9); Llama rising steadily (0.75 → 2.36).
  - So Gemma-2B's "significant rise then plateau" is mostly this dilution artifact. The 1 → 2 step contains only the
    former-last rule.
- **Recommended:** report the load effect on the retained rules other than the former-last (from 2 → 3), with a
  proper pooled slope test; report the former-last rule separately (load + loss of last-slot penalty).
- **Probe vs baseline on append (existing):** H2 beats B2 in all models. Δ-MSE by transition isn't comparable across
  k, so use % error reduction.
- **Proposed one Mac run (prespec first):**
  - (1) Observed: clean load curve with CIs and early/late slopes; former-last curve.
  - (2) Probe: % error cut on former-last vs other retained rules, early vs late.
  - (3) Direction test beyond type × transition × slot and risk decile.
  - (4) The same, also beyond the appended rule's type (interference hypothesis: the damage depends on what is
    added; card C found strong pairs).

### 20:30: Set up the append decomposition
- **Done:**
  - Prespec `pilots/results_page_v2/PRESPEC_append_decomposition.md` (hashed before any run).
  - Script `pilots/results_page_v2/append_decomposition.py`.
    - Part 1: curves for all / rest / former_last with CIs, plus rest-curve slopes (overall 2 → 3 … 8 → 9, early,
      late, early − late).
    - Part 2: probe % error cut on all / former_last / rest / rest_early / rest_late.
    - Part 3: correlation gain on rest, demeaned within type × transition × slot (`type`), + risk decile
      (`type_risk`), + appended type (`type_added_risk`).
  - The noise-free synthetic check (test only) reproduces the artifact exactly.
  - `CHANGES.md` entry; pushed.
- **Pending:** Nicky's Mac run.

### 20:42–20:44: Append results in; why are TRAIN 5 → 6 and 6 → 7 missing?
- **Results parsed:** `pilots/results_page_v2/tables/append_{curve,slopes}_{train,test}.csv` and
  `append_probe_{train,test}_printed.csv`. I started rebuilding card B; Nicky interrupted to ask about the missing
  steps.
- **Cause (checked in `results/k10_paper/tables/match_coverage.json` and `DATASET_DESIGN.md`):** it is design, not a
  bug.
  - A strict append needs a k+1 prompt whose first k rules are exactly a k prompt's order.
  - k = 6 uses stacked Williams squares (no exact COA exists at 6), and their orders never extend a k = 5 COA order or
    get extended by a k = 7 one.
  - So TRAIN has 0 pairs at 5 → 6 and 6 → 7. TRAIN append pairs by step: 3000 / 6000 / 9000 / 6000 / 0 / 0 / 3000 /
    3000.
  - TEST has them only because of the expansion subsets' Williams orderings: 157,740 and 100,320 pairs. Test 8 → 9
    has just 1,320.
- **They can't be added under the strict definition without new prompts** (frozen data; generation would need Betty).
- **Option offered:** a "subset append" that works in TRAIN at every step. For each chain, compare a retained rule's
  average risk over all orders of the k-rule prefix with its average over all orders of the k+1 prefix. The orders
  are balanced on both sides, so position is averaged out and the former-last issue does not arise. It would be a new
  exploratory analysis (prespec first). Waiting for Nicky's choice.

### 20:50: "Do what you think is best": subset append check, plus rebuild card B now
- **Decision:** set up the subset-append robustness check (TRAIN at every step), and meanwhile rebuild card B with
  the strict results already in hand. The check gets added when it comes back.
- **Done:**
  - Prespec `pilots/results_page_v2/PRESPEC_subset_append.md` (hashed) and script
    `pilots/results_page_v2/subset_append.py`.
  - Two versions: `all_slots` (set-level risk over all balanced orders; end effects diluted by 1/k, so a small
    artificial early rise) and `middle_slots` (only orders with the rule in slots 2..k−1; no end effects; from 3 → 4;
    primary for shape).
  - Synthetic check (test only): `middle_slots` gives exactly flat 2.5 with slopes 0; `all_slots` shows the predicted
    artificial early rise.
  - `CHANGES.md` entry; pushed.
- **Pending:** Nicky's Mac run.
- **Card B rebuilt and republished (same session):**
  - Red box 1: new figure `B_load_curve.png` (clean curve, former-last, old curve) with the slope table (test; train
    beneath).
  - Then a per-step table, the former-last text and red box 2 "Where and why do probes beat baselines on append?".
  - The old curve and old shape test moved to an appendix with a note on why they're confounded.
- **Key results (TEST):**
  - Clean curve: 21/21 step × model intervals above 0.
  - Gemma-2B ≈ +2.8 pts per rule, flat with a slight late decline (late slope −0.22, p = 0.001).
  - Gemma-9B ≈ +1.9, constant (overall slope −0.01, p = 0.81).
  - Llama grows +0.8 → +2.4 (overall +0.26/step, p < 0.001; train +0.18, p = 0.004).
  - No general rise-then-plateau; the old Gemma-2B plateau came from the former-last mix.
  - Former-last rule: Llama ≈ 0; Gemma-2B +0.6 → −0.9; Gemma-9B significantly safer at 5 → 6 … 7 → 8 (to −1.6).
- **Probes on append (#2, TEST):**
  - Error cut on the other rules 4.5 / 2.6 / 6.1% (position was 9–12%), similar for the former-last rule and for
    early vs late steps.
  - Correlation gain beyond type, step, slot and risk: +0.05 / +0.03 / +0.07, but the baseline keeps 0.29 / 0.25 /
    0.28 (text reveals a lot).
  - Holding the appended type fixed: both correlations ≈ 0; the probe keeps +0.06 / +0.07 / +0.07 ranking, but its
    error is slightly worse (−0.7 / −1.2 / −1.4%).
  - Reading: append damage is mostly about which rule type is added to which; the probe's advantage is real but modest.

### 20:59: Subset-append results (every step, TRAIN and TEST)
- **Saved:** `pilots/results_page_v2/tables/subset_append_{curve,slopes}.csv` (parsed; source note in
  `subset_append_SOURCE.txt`).
- **Primary version `middle_slots`:** all 42 step × model × split intervals are above 0 (3 → 4 … 9 → 10).
  - **Llama** grows: test +1.0 → +2.3 pts; overall slope +0.20 (train +0.17), both p < 0.001. It rises faster early
    than late (early − late +0.17 test, +0.24 train, both significant) but is still rising late.
  - **Gemma-2B** shrinks: test +2.7 → +1.8; slope −0.14 (p = 0.001), train −0.25 (p < 0.001).
  - **Gemma-9B:** test roughly constant (−0.05, n.s.); train slight decline (−0.13, p < 0.001), mostly late.
- **Verdict (prespec rule):** consistent with the strict clean curve: a growing cost for Llama, constant-to-shrinking
  for the Gemmas, and no early-rise-then-plateau in any model. Train now covers every step.
- **Page:** card B gains "Robustness: every step, train and test" (figure `B_subset_curve.png` and a slope table),
  right after the main-finding box. Republished.

### 21:02: Explain the append (card B) findings plainly (discussion)
- Gave a plain-language walkthrough of card B: what "append" measures, the former-last mix-up, the per-model cost
  shapes, the robustness check, and the probe results (modest; mostly about which rule type is added).

### 21:08: Which table shows "holding the appended type fixed, neither predictor can say much more"?
- **Answer:** card B, second red box. Row (c) of the top table (correlation gain +0.06 / +0.07 / +0.07) and the bottom
  correlation table (e.g. Llama: baseline 0.33 → 0.29 → 0.02, probe 0.39 → 0.34 → 0.08).
- **Fix:** the "doesn't reduce error" number (−0.7 / −1.2 / −1.4%) was only in the text, so I added a row "(c) Error cut
  under that same control" to the table. Republished.

### 21:22: Card B questions: why no 9 → 10, what do the tables test, train or test curves?
- **9 → 10:** no strict append pairs exist in either split. The k = 10 orderings are stacked Williams squares (no exact
  COA exists at 10), which never extend a k = 9 ordering, the same reason as 5 → 6 / 6 → 7 in TRAIN. The subset-append
  robustness curve does include 9 → 10.
- **Tables:** the slope table tests whether the per-rule cost changes across steps (grows or shrinks), not whether it
  is above 0. "Above 0" is shown by the bands in the figure and the per-step table (all 21 intervals above 0).
- **Curves:** the main figure shows TEST only (as its caption says). TRAIN appears only as the dashed lines in the
  robustness figure and as the "train" lines in the tables.

### 21:28: "What is the robustness figure? Do what's best"
- **Explained:** it is card B's second chart (subset append: whole rule sets, rule in a middle slot), covering every
  step including 9 → 10, test and train.
- **Decision:** keep the strict curve as the main figure (it shows the former-last line that explains the old
  pattern). The main caption now says why 9 → 10 is missing and points below. The second section is renamed "Second
  measure: every step including 9 → 10, test and train", and the main text mentions that it agrees. Republished.

### 21:50: Move on to companion rules?
- **Before moving on:** the verdict table at the top still had old summaries. I updated the "More rules (k)" row (clean
  load curve per model, no general plateau) and the "Position" row (last > middle in every model, +1.7 / +2.1 / +1.3,
  same on train; first slot model-specific). Republished.
- **Recommendation:** yes, move to companion (card C). Plan:
  - (1) Effect side: the per-type companion sensitivity uses the more liberal bootstrap test. Optionally add a strict
    permutation test like position's (one Mac run), and check the 13 cross-model agreeing pairs (p values currently
    approximated from intervals).
  - (2) Probe side, like card B: where and why the probe beats the baseline on companion swaps, controlling for target
    type × the swapped companion types and for risk. The append result suggests rule-type pairs dominate, so expect a
    modest probe edge. Waiting for Nicky.

### 22:05: Card C: full companion heatmaps in the appendix; how to do "where/why" for companion?
- **Done:**
  - Card C's appendix now holds three full target × companion heatmaps (`C_heat_{llama,gemma2b,gemma9b}.png`, from
    `C_companion_pairs_fdr.csv`; bold = BH q < 0.05, grey = < 5 pools, blank = never co-occur). They replace the old
    combined panel.
  - The 13 cross-model pairs got a train replication note: 9 / 13 are also significant with the same sign in train for
    Llama and Gemma-2B. The saved train table (`results/k10_paper/tables/eval2_companion_signed_matrix.csv`) has no
    Gemma-9B. Non-replicating pairs: quotation←paragraphs, placeholders←bullet lists, capital-word-frequency←quotation,
    letter-frequency←bullet lists.
  - Republished.
- **Proposed companion plan (one Mac script, prespec first):**
  - A: a strict permutation test for per-type companion sensitivity, plus exact pool sign-flip p-values for every
    target × companion pair (BH) and agreement across models.
  - B (where, the analogue of last vs other slots): probe gain on swaps that involve "strong" pairs vs "weak" pairs,
    with strong pairs chosen on TRAIN for all 3 models so TEST does not pick them.
  - C (beyond): correlation gain after removing the average for the same swap type (target type, slot, k, removed and
    added companion types) and risk decile. Expected: a modest probe edge, like append.
  - Waiting for Nicky's go.

### 22:08: Set up the companion decomposition
- **Done:**
  - Prespec `pilots/results_page_v2/PRESPEC_companion_decomposition.md` (hashed) and script
    `pilots/results_page_v2/companion_decomposition.py`.
  - A1: a response-level permutation test per type. The position test's slot-label shuffle does nothing here because
    each companion appears once per context, so the context's responses are reshuffled across its prompts.
  - A2: exact sign-flip p per pair, BH, agreement across all 3 models.
  - B: strong vs weak swaps, with strong pairs from TRAIN per model; TRAIN must run first.
  - C: demeaned within type × slots (`type`), + companion types (`type_swap`), + risk decile (`type_swap_risk`).
  - Synthetic check (test only): null p = 0.85; planted effect p = 0.005 with exactly the planted pairs significant.
  - `CHANGES.md` entry; pushed.
- **Pending:** Nicky's Mac run (likely longer: permutations plus about 12M swaps).

### 22:20: Only four tested effects on the page; drop rule-type difficulty
- **Nicky:** the effects to test and show are position, increasing k, companion and task. The rule type / difficulty
  card is not needed.
- **Done (build step `four_effects` in `build_v2.py`):**
  - Removed card E (rule type and difficulty) and its nav link.
  - Renamed card B "Increasing k: add one more rule at the end" (nav "B Increasing k"); the overview nav reads
    "Failure vs k".
  - Verdict table: removed the "Rule type" row; rows reordered A–D (Position, Increasing k, Companion rules, Task);
    heading "Verdict: the four tested effects".
  - Removed the rule-difficulty sentence from the Pattern box.
  - Republished.

### 22:32: What to do for task (card D)? Rule type / difficulty? Motivating the next (difficulty-controlled) dataset
- **Nicky's questions:**
  - Is task sensitivity significance done properly?
  - The family panel and the rule-type distributions are OK.
  - How do we show task's effect in a visibly sensible way?
  - Can we do probe subtests (task-dependent vs not)?
  - How do we motivate task × rule interaction and harder rules / tasks for the next dataset?
  - Is a separate rule-type / difficulty analysis needed?
- **My answer:**
  - Card D's task effect is already the most controlled of the four: same exact ordered rules, only the task text
    changes.
  - The significance uses the liberal bootstrap test; the strict version is the same response-level permutation as
    companion A1, within each (config, rule) across its 3 tasks.
  - The key move is to split task's effect into (i) a task main effect ("this task is hard for every rule") and
    (ii) a task × rule interaction ("this task is hard for this rule"), via a two-way decomposition per (pool, config)
    of the 3 tasks × k rules rate matrix, noise-corrected.
  - Rule difficulty comes out of the same decomposition as the rule main effect, so no separate card is needed.
  - Probe tests:
    - (a) task-sensitive vs task-insensitive rule types (defined on TRAIN);
    - (b) the interaction component: can the probe predict the part of a task-swap shift that neither the task's
      overall difficulty nor the rule's explains? This is the cleanest task × rule test and mirrors
      `pilots/rule_task_grid/` (2026-11-26).
  - If the interaction share is large and probes win there, that motivates the difficulty-controlled dataset.
  - Waiting for Nicky's go to set up the script.

### 22:36: Task card: no difficulty decomposition in this dataset; set up the narrative instead
- **Nicky:** the "task difficulty vs task × rule vs rule difficulty" decomposition belongs to the second
  (difficulty-controlled) dataset, since hard tasks and rules were not defined in advance here. This dataset should
  establish that task matters and that probes beat baselines on it, and set up the open question.
- **Proposed card D:**
  - (1) Main finding: the task effect is real and the largest, with per-type significance from a strict permutation
    test (same method as companion).
  - (2) A visibly sensible, controlled picture: for each exact rule, its violation rate under each of its pool's 3
    tasks. These are controlled because every configuration appears with all 3 tasks; checked in
    `task_rule_rates.csv`, 660/660 rules have 3 tasks.
  - (3) Probes: where (high vs low task-sensitivity types, split on TRAIN) and beyond rule type, slot and risk.
  - (4) A limitation box framing the open question for dataset 2.
  - Family panel kept; rule-type distribution kept.

### 22:39: Difference-in-differences for task × rule interaction? (discussion)
- **My answer:** yes, it fits the "set up the question" narrative.
  - DiD = (rule 1 under task B − rule 1 under task A) − (rule 2 under task B − rule 2 under task A), within the same
    pool and configuration. Overall task hardness and overall rule difficulty both cancel, so a non-zero DiD means the
    task affects rules differently: an interaction exists. It does not explain why, which is left to dataset 2.
- **Caveats:**
  - Noise (5 responses each): report a noise-corrected size with a bootstrap interval.
  - Floor and ceiling: a rule near 0% or 100% cannot move much, which creates "interaction" on the probability
    scale. Report it on the logit scale too, and restrict to cells away from the floor as a check.
- **Probe:** score the predicted DiD against the observed DiD (Δ-MSE, correlation). This is the cleanest
  task × rule test.
- **Proposal:** add it to the task Mac script (strict per-type significance + DiD + probe where/beyond). Waiting for
  go.

### 22:41: "If this is right for this dataset, go ahead": task script set up
- **Done:**
  - Prespec `pilots/results_page_v2/PRESPEC_task_decomposition.md` (hashed) and script
    `pilots/results_page_v2/task_decomposition.py`.
  - A1: strict per-type permutation (3 tasks per pool × config × rule).
  - A2: task × rule interaction. A difference in differences over all task and rule pairs equals the double-centred
    residual of the 3 × k table, with an exact noise correction (2/3)(1−1/k)Σσ². Reported on the probability scale,
    the logit scale (binomial-exact variance) and 10–90% rules only, with task RMS for scale (not attribution).
  - B: high vs low task-sensitivity types (TRAIN median split of the A1 excess).
  - C: beyond type / family / risk, and the interaction residuals (probe DiD vs observed).
- **Synthetic checks (test only):**
  - The probability-scale interaction recovers a planted 10-pt interaction (10.6) and gives 0 under the null.
  - The textbook logit noise formulas over-corrected to 0, so I switched to binomial-exact variance, which detects a
    planted logit interaction (0.50 vs 0.6 planted, attenuated) and gives a null interval including 0.
  - Permutation and probe checks are OK.
- **Next:** build the task-dots chart for card D; then Nicky runs the script after companion finishes.
- **Card D updated (same request):**
  - Red "Main finding" box with the new task-dots chart `D_task_dots.png` (one row per exact rule, its 3 tasks' rates
    joined by a line; controlled because every configuration has all 3 tasks).
  - Summary (`tables/D_task_dots_summary.csv`): median best-to-worst-task gap 12 / 15 / 10 pts; 12 / 21 / 19% of rules
    move ≥ 40 pts; 25 / 24 / 35 rules go from < 20% to > 50%.
  - Added the "What this dataset cannot tell us yet" box (task hard overall vs hard for this rule vs fragile rule →
    next dataset).
  - The sensitivity panel still uses the bootstrap significance until the task script's strict test comes back.
  - Republished.

### 22:50: Companion results in; add to card C and discuss
- **Saved:** `pilots/results_page_v2/tables/companion_{perm,pairs_agree,probe,pair_counts}_printed.csv` (parsed; source note
  in `companion_decomposition_SOURCE.txt`; full CSVs with pair CIs are on the Mac in /tmp/tables).
- **A1, strict permutation:** all 15 types companion-sensitive in all 3 models on test and train (p = 0.001, the
  minimum with 1,000 shuffles).
- **A2, exact pair p:**
  - Significant pairs: test 39 / 36 / 17 of 158; train 46 / 56 / 36 of 188.
  - Same sign in all three models: 6 on test (5 of them also on the train list of 12). Largest: quotation ← title
    (+52 / +53 / +29).
  - The approximate list (13) was too generous.
- **B, where:** #2 error cut on swaps involving TRAIN-defined strong pairs is 7.0 / 8.1 / 10.5% (test); on weak-only
  swaps −0.7 / −0.8 / −0.4%, n.s. Prespec reading: concentrated in strong pairs. Attention (#3) on strong pairs for
  Gemma-9B is +11.2%.
- **C, beyond:**
  - #2 correlation gain: type 0.044 / 0.058 / 0.093 → + swap types 0.084 / 0.117 / 0.117 → + risk 0.053 / 0.096 /
    0.076, all > 0 on test and train.
  - The baseline's correlation collapses (+ swap types 0.13 / 0.04 / 0.04; + risk ≈ 0); the probe keeps 0.08 / 0.10 /
    0.08.
  - Error cut under the strictest control is slightly negative (−2.5 / −2.0 / −2.3%): the probe ranks better but
    misjudges sizes.
- **Card C rebuilt and republished:**
  - Red box 1: per-type sensitivity with permutation significance.
  - The exact pair table (with an "also in all 3 on train" column).
  - Red box 2: "Where and why do probes beat baselines on companion swaps?".
  - Appendix heatmaps kept; their note says bold is the approximate test.

### 23:02: Task run crashed on the Mac; fixed
- **Error:** `R["cell"] = R.task_key + "|" + R.rule_id` failed because task_key is an integer in the real data; my
  synthetic test used strings. TRAIN stopped after Llama part A, and TEST refused to start (no TRAIN split file),
  as designed.
- **Fix:** cast both columns to str. This is a code bug fix only; the analysis and prespec are unchanged (the prespec
  hash still applies). Re-tested the full pipeline end to end with integer task keys. Pushed. Nicky needs to rerun
  the same commands.

### 23:11: Methods guide for the Tuesday slides
- **Request:** go through the whole chat and the HTML and write one Markdown file that explains every experiment,
  calculation, figure, panel, confidence interval and test, understandably, missing nothing.
- **Done:** `pilots/results_page_v2/METHODS_EXPLAINED.md`. It has seven parts:
  1. data design;
  2. predictors and the eight comparisons;
  3. the statistical toolkit (hierarchical weights, paired pool bootstrap, bootstrap p, sign-flip, permutation tests,
     Holm / BH, noise-adjusted RMS, Δ-MSE, demeaning and correlation gain, Evaluation 1 metrics, frozen vs
     exploratory);
  4. every page section and figure in order;
  5. caveats;
  6. likely questions;
  7. a file map.
- Written from the code (`src/mife/k10paper/ev/`, the pilot scripts and the prespecs), not from memory.
- **Found:** the page and HANDOFF.md label H1 = S+P+H and H2 = S+P+R+H. The code (`k10paper/cv.py make_specs`)
  has H1 = S+H and H2 = S+R+H: the hidden state replaces the prompt embedding. B1+H = S+P+H and B2+H = S+P+R+H.
  Flagged at the top of the guide; the page label is not yet changed (asked Nicky).
- **Also flagged** the three places where significance is approximate:
  - per-k Holm p from bootstrap intervals;
  - bold cells in the companion heatmaps;
  - card D panel A, pending the task permutation run.

### 23:43: Task decomposition results; card D updated
- **Request:** Nicky attached the TRAIN + TEST output of `task_decomposition.py`.
- **Parsed into** `pilots/results_page_v2/tables/task_{perm,interaction,probe}_printed.csv` (+ SOURCE note).
- **Results:**
  - A1: all 15 types are task-sensitive in every model (TEST and TRAIN; permutation p = 0.001, BH).
  - A2: task × rule interaction (noise-corrected RMS, TEST) is 18.9 / 22.2 / 20.8 pts. Every interval is above 0 on the
    probability scale, on the logit scale and on 10–90% rules, on TEST and TRAIN. It is about equal to the task effect
    on a single rule (19.1 / 22.3 / 20.7), so the task effect is mostly rule-specific.
  - B: H2 vs B2 error cut is 14.8 / 8.5 / 13.0% overall, 16.5 / 13.3 / 19.5% on high task-sensitivity types and
    11.9 / 3.7 / 2.4% on low (significant only Llama TEST, Gemma-2B TRAIN).
  - C: correlation gain beyond type + families + risk is +0.16 / +0.10 / +0.14. On the interaction residuals it is
    +0.18 / +0.16 / +0.19 (error cut 14.7 / 10.0 / 14.1%); all above 0, TRAIN the same. The prespec's primary rule is
    met.
  - Attention ≈ hidden state on task for Llama and Gemma-9B; worse for Gemma-2B.
- **Card D:**
  - panel A now uses permutation significance;
  - new red box: task × rule interaction (DiD);
  - new red box: where and why probes beat baselines on task;
  - the limitation box points to the interaction;
  - the verdict task row is updated.
- **METHODS_EXPLAINED.md** updated (4.8.2, 4.8.5, 4.8.6, caveats).
- **Republish blocked:** the live artifact is public and network access is off, so this session can't edit a public
  page. Asked Nicky to make it not public or turn on network access, then I republish.

### 23:49: Republished the page
- Nicky made the artifact private; republished card D (version 1796014158-d2af). The page is now private: share it
  again if others need it.

### 23:52: Red boxes = everything for the main paper
- **Request:** the task sensitivity / family figure should be red too; everything meant for the main paper should be
  in a red box.
- **Done:** 16 red boxes now mark main-paper items:
  - **Verdict table** and **failure figure** (with its by-k table).
  - **A:** slot curves + last − middle test; per-type sensitivity; why probes win.
  - **B:** clean load curve + slopes; where/why probes win.
  - **C:** per-type sensitivity; pairs significant in all three models; where/why probes win.
  - **D:** task dots; sensitivity + family figure (new); interaction; where/why probes win.
  - **Evaluation 1** and **Evaluation 2** tables (new).
- **Left unboxed** (supporting or appendix): by-k end-contrast tables, the last-slot shift probe table, subset-append
  robustness, the former-last details, the rule-type distribution, the companion heatmaps.
- Republished (version 1796014412-c277).

### 2026-11-30 15:43: Why we changed the original ManyIFEval (slides)
- **Request:** clear bullets on the exact problems with the original ManyIFEval that motivated our design (chains,
  orderings, sampling), plus why we use per-rule-type probes.
- **Done:** answered in chat, and added Part 0.5 to `pilots/results_page_v2/METHODS_EXPLAINED.md` (a problem → why it
  matters → what we did table, plus the per-type probe rationale).
- **Sources:** `docs/audit_findings.md` (M1–M3), `research_plan.md`, `docs/decision_tracker.md`, the V2 amendment.

### 15:55: Step-by-step dataset construction for the slides
- **Request:** walk through building pools → rules → chains → orderings → tasks, step by step, with what each step
  ensures, for a first-time audience.
- **Done:** answered in chat; added Part 0.6 to `METHODS_EXPLAINED.md` (9 steps + a "how each factor is isolated"
  table). Facts from `pilots/high_k/DATASET_DESIGN.md`.

### 2026-12-01 12:46-12:50: Where did the difficulty dataset / Betty run stop? Distractors dropped?
- **Answered from the project's RUNNING_LOG / RUNNING_LOG_part2** (other chat) and the `difficulty-dataset` branch:
  - The main build (480k prompts) was frozen, then PAUSED on 2026-11-30 ~13:50 and never submitted.
  - The step-strength pilot ran on Betty (jobs 11405028/29/30, submitted 14:20 Nov 30) and was never fetched or
    analysed.
  - Gave the `sacct` + fetch/analyze commands.
- **Distractors:** yes, Nicky dropped them on Nov 30 (13:48 and 13:57) after the pre-registered test failed
  (−2.2 pp; Gemma-2B −5.0, the wrong direction; longer responses a confound). Groups become 3 reasoning tasks
  (easy/medium/hard), like K10. The frozen 32 × 6 main build still contains distractor tasks, so it needs
  rebuilding once the new reasoning tasks pass the pilot.

### 12:53: Add distractors back now that Claude writes the tasks?
- **Advice only, nothing changed:** focus on reasoning.
  - The distractor failure looks like the mechanism, not the writing: 0/4/8 distractors is easy to verify, and the
    effect reversed (Gemma-2B −5.0, Gemma-9B −4.8).
  - The reasoning failure was a writing/fidelity problem (0% of hard tasks were real 5-step), which Claude + code
    control fixes.
  - Distractors would double prompts, need a new writing round + pilot, and threaten the Dec 3–4 deadline.
- Revisit only if the step-strength pilot also fails, or as a later separate pilot of a different, stronger
  manipulation.

### 12:54-12:58: Betty login fix; step-strength pilot results
- **Login:** ssh was denied. Advised GlobalProtect + `/usr/bin/kinit desai7@UPENN.EDU` (the conda kinit writes a
  cache macOS ssh can't read). Worked.
- **Jobs:** 11405028/29/30 all COMPLETED (5–8 min). Fetched and analysed on the Mac with stepstrength_pilot.sh.
- **Pre-registered result:**
  - primary AME s20 vs s02 = **+3.26 pp, 90% CI [1.58, 4.67]**; without the token covariate +2.57 [0.97, 4.19].
    **FAILS** the ≥ 5 pp rule (the CI is above 0, but the effect is below 5).
  - Per model: Llama +6.71 [3.08, 10.52] passes; Gemma-9B +3.82 [1.23, 5.34]; Gemma-2B −1.27 [−5.0, 2.46].
  - Level selection: s20 (final levels s02/s06/s20).
  - Manipulation check: Gemma-2B accuracy 1–5% at every level (floor); Gemma-9B 68/45/38/48 and Llama 60/43/48/50,
    not monotone (s20 is easier than s12 for both). Response tokens are flat.
  - Raw violations by rule level, s02 → s20: easy 33.4 → 34.3, medium 45.5 → 49.2, hard 49.9 → 55.0 (the effect
    grows with rule difficulty).
- **Advice:** the decision is Nicky's. The pre-registered gate is not met. If going ahead, record it as a dated
  deviation with the numbers above.

### 13:00: Would wider step gaps give an effect?
- **Advice only:** probably only a little.
  - Accuracy plateaus at ~45–50% from 6 to 20 steps (Llama, Gemma-9B) and response length is flat, so models do
    not treat 20 steps as more work. Gemma-2B is at the floor at every level.
  - Linear extrapolation (+3.3 pp over 18 steps) needs ~30+ steps for 5 pp. Beyond 20 steps the generator needs
    more items, so prompts get longer (a length confound unless the short levels are padded) and truncation risk
    rises.
- **Offered:** a cheap code-only check (s02 vs s40, length-matched, ~10 min GPU per model) if Nicky wants
  evidence rather than a guess.

### 13:03: Build the main dataset with wider, untested step levels and submit without a pilot?
- **Advice only:** not beyond 20 steps.
  - As built, each scenario has 20 items, so more steps means writing more items per scenario, a new length match
    and new truncation risk, all untested, with the full compute budget riding on it.
  - The pilot also suggests little gain past 6 steps.
- **If more separation is wanted, stay inside the tested range:** s02 / s12 / s20 instead of s02 / s06 / s20 (s06 ≈
  s02 in violations: 43.0 vs 42.9). Record it as a dated deviation from the pilot's level rule before generating.
  Still run the usual 200-record smoke test per model, including Gemma-9B, which was never smoke-tested on the main
  build.

### 13:07-13:40: Step-task rebuild of the difficulty main dataset (branch difficulty-dataset)
- **Request:** "sure go ahead with this". Rebuild with 3 reasoning tasks per group at 2 / 12 / 20 steps, distractors
  removed, same chains, orderings and test expansion, plus a deviation note and stage/smoke commands.
- **Done** (commits c0d18bf, 64035ae on `difficulty-dataset`):
  - `mainbuild.py --steps`: own input sets `inputs_steps` (240,000 prompts, 16 chunks) and `inputs_steps_testexp`
    (333,000, 23 chunks), own run names and sample seeds; the frozen pools are reused (`--reuse-pools`).
  - `steptasks.py --specs-dir`.
  - 32 main-seed templates in `configs/difficulty/step_tasks_main/` (written by Claude via
    `scripts/difficulty/make_step_specs_main.py`). All pass the generator checks; tasks are 248–447 words.
  - Tests added; `scripts/mac/build_steps_main.sh`; `docs/amendment_main_build_steps_2026-12-01.md` (deviation:
    levels 2/12/20 instead of the pre-registered 2/6/20; pilot failed its 5 pp gate; compat judge not re-run).
- **Verified here** with the real tasks and the frozen pools.jsonl staged from the Mac (sha256 matches): same split,
  pools and chain orders; 240,000 + 333,000 prompts. Tokenization and check run on the Mac.
- Mac folder access granted to `~/Documents/manyifeval_difficulty` at Nicky's request (the first request was blocked
  by the classifier).

### 13:54-14:10: Deterministic rule checkers; main-build verify script
- **Answered:** rules are checked by the frozen deterministic checkers `difficulty-checkers-v1` (checkers.py + text.py
  definitions, pinned NLTK punkt and emoji), with 27 unit tests. The main build had no verify step yet, only the
  pilot's.
- **Built (commit on `difficulty-dataset`):** `src/mife/difficulty/verifymain.py`.
  - One row per response × rule (K10 schema adapted); Gemma `<end_of_turn>` cut flagged; empty and cap-hit
    responses flagged; duplicates reported.
  - TRAIN only by default; TEST needs `--split test` (after the prespec and "go"); the expansion set is TEST-only.
  - Tests in `tests/difficulty/test_verifymain.py` (4 pass).
  - End-to-end check on the real step inputs with synthetic responses: test prompts skipped, rows = Σk.
  - Commands added to the amendment.

### 14:22: Mac build passed; staged to Betty; next = smoke tests
- `build_steps_main.sh`: ALL CHECKS PASS. Local commit 7e858d9 ("Step rebuild inputs frozen").
- The push failed: the Mac branch tracks `claude/project-thread-sg1u0u`. Advised
  `git pull --rebase origin difficulty-dataset && git push origin HEAD:difficulty-dataset`.
- Both stage pushes succeeded (code sha OK; the inputs check is quiet on success, and set -e would have stopped on a
  mismatch).
- Gave the Betty smoke-test commands (3 models, MAXREC=200, chunk 0).

### 16:45: Is the full difficulty dataset ready for Betty?
- **Checked the inputs** (commit f2e3f92 on `difficulty-dataset`, pushed from the Mac): check.json all_pass for both
  sets.
  - 240,000 / 333,000 prompts; 2,500 / 9,250 configurations per task.
  - 1.2M / 1.665M records per model, 16 / 23 chunks, TRAIN before TEST.
  - All prompts tokenized; max input + 2,048 = 3,005 < 4,096.
  - Pinned revisions; Gemma stops at token 107.
- Staging to Betty was sha-verified earlier.
- **Not visible from here:** the smoke outputs (jobs 11441096–8 ran; nothing fetched to the Mac). Gave a Betty command
  block (sacct, log tails, per-model records / empty / cap / EOT / throughput, projected minutes per 75k chunk vs
  the 1 h limit, disk use).

### 16:49: Smoke results → ready, with 2 adjustments
- **Smoke jobs:** 11441096/97/98 COMPLETED (~5–6 min). 200 records each, 0 empty, no `<end_of_turn>` in the text;
  llama hit the cap 1/200. Mean output 727–799 tokens (longer than the pilot).
- **Speed:** 18.8k / 12.7k / 9.9k tok/s at 200 concurrent requests, so the projection is 54 / 79 / 93 min per 75k
  chunk (pessimistic, since full chunks fill 512 concurrent requests), against a 1 h `#SBATCH --time`.
  - Advised `--time=02:00:00` on the sbatch command line (the 2 h limit already worked for the pilot jobs).
- **Disk:** ~2.0–2.3 GB per model for the main set (~6.4 GB), ~8.9 GB for the expansion.
  - The space guard caps in-flight output per output dir (env/max_gb; the runbook default is 1.5 GB), so set
    betty_steps/env/max_gb = 8 before submitting.
  - Home quota 50 GB (36.5 GB used on 11-30), so run the main set, fetch + clear, then the expansion.
  - `quota` is not on Betty: use `df -h ~` / `du -sh ~/mife`.

### 16:52: Handoff file for Claude Code
- **Request:** all context in one md file for a Claude Code session.
- **Done:** `docs/handoff/HANDOFF_difficulty_steps_2026-12-01.md` on `difficulty-dataset`. Covers status, design, build
  check, smoke results, the 2 required settings (time limit, max_gb), rules (ask before Betty, TEST sealed, frozen
  inputs, logging), ordered commands (submit, monitor, check, fetch/clear, verify, expansion, features), gotchas,
  caveats and a file map. Sent to Nicky.
