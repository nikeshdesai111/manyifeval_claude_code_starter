# Rule × task grid: pre-specification (written 2026-11-26, before any generation)

**Status.** Approved by Nicky on 2026-11-26 with the load arm (04:31 UTC); no-rule arm and mechanism analysis added 05:30 UTC; secondary 3 × 3 difficulty analysis added 15:35 UTC; all before any generation. Nothing in
`data/`, `results/`, `src/`, `configs/` or other pilots is changed: every input and output lives in `pilots/rule_task_grid/`.
No frozen S3 TEST label, TEST feature or TEST prediction is read at any stage.

## Question

The current data have 3 tasks per rule configuration, so "which task makes this rule fail" is barely measurable. The
Llama rule × task result held up on a pre-registered TEST check (ΔNLL B2 → H2 +1.05 [+0.20, +2.08]), but the AUROC gaps
were small (about +0.03), and Qwen's states predicted Llama's task-level failures as well as Llama's own. This pilot asks:

1. **Interaction.** Do LLM prompt representations predict which *specific* task makes which *specific* rule fail, beyond
   what you would predict from how hard the rule is and how hard the task is separately, and beyond the strongest
   task-aware text baseline?
2. **Where.** Is the probe's lead concentrated at medium rule × task difficulty, *after* correcting for the fact that
   cells near 0% or 100% violation leave nothing for any method to win?

Point 2's correction is the key design choice. A raw "probes win in the middle" result is close to guaranteed: outcomes
with no variance cannot be predicted better by anyone. The non-trivial claim is that the probe captures a larger *share*
of the reducible error in the middle band.

All claims are within each model. Llama and Qwen are each analysed on their own, and a result counts as general only if
it holds in both. The other model's states are reported as a control, so the claim is "LLM representations versus text
embeddings", not self-knowledge.

## Design (fixed before generation)

**Single-rule prompts (k = 1).** One task + one exact rule, serialised exactly as ManyIFEval prompts
(`mife.source.serialize_prompt`). With one rule there are no companion or position effects, so every cell is a clean
rule × task pair.

**Rule instances: 45, spanning difficulty by parameter.** Twelve instruction types that show violation variance in at
least one model on frozen S3 TRAIN (`pilots/slice_search/tables/viol_summary.csv`). For types with a parameter, the
instances are a ladder from easy to hard. Every value is inside the released IFEval generator's range
(`instructions.py`: bullets ≤ 5, paragraphs ≤ 5, placeholders ≤ 4, sentences ≤ 20, words 100–500, capital words ≤ 20,
letter frequency ≤ 10, keyword frequency ≤ 3). Exact values and keywords are frozen in `code/build.py` with seed
20261126.

| Type | Instances | Tasks allowed by ManyIFEval | Cells |
|---|---|---|---|
| number_bullet_lists | exactly 1, 2, 3, 4, 5 | 216 | 1,080 |
| number_placeholders | at least 1, 2, 3, 4 | 216 | 864 |
| letter_frequency | 6 (3 letters × less than / at least, low to high counts) | 216 | 1,296 |
| quotation | 1 | 216 | 216 |
| no_comma | 1 | 216 | 216 |
| keywords:frequency | 4 (at least 1, 2, 3; less than 2) | 120 | 480 |
| keywords:existence | 3 keyword draws | 96 | 288 |
| number_words | less than 100, 300; at least 200, 400, 500 | 85 | 425 |
| capital_word_frequency | at least 5, 10, 20; less than 3, 10 | 80 | 400 |
| number_sentences | less than 3, 8; at least 5, 12, 20 | 74 | 370 |
| english_capital | 1 | 59 | 59 |
| number_paragraphs | exactly 1, 2, 3, 4, 5 | 57 | 285 |
| **Total** | **45** | | **5,979** |

Each rule is crossed with *every* task whose released `not_conflict_rules_list` allows its type, so each rule instance
is seen with 57 to 216 tasks instead of 3. Title, english_lowercase and forbidden_words are left out (≥ 85% of
prompt × rule pairs never violated in both models).

**Load arm (optional, see the decision).** The same 5,979 cells with two near-zero-violation companion rules
(`detectable_format:title` and one `keywords:forbidden_words` instance, fixed per task and checked for keyword overlap
and D1 conflicts) placed before the target, target in position 3. Because the companions are the same for every cell of
a task, their effect is a task-level shift that the additive model absorbs. Purpose: insurance against k = 1 being too
easy (Qwen never violates 76% of pairs in the main data), and a third difficulty axis. Doubles the prompt count.

**No-rule arm (added 2026-11-26 05:30 UTC, before any generation, approved by Nicky).** Each of the 216 tasks as its bare
task text with no rule header and no rule, 40 completions, same settings. It measures each task's *default* output, so
that a rule × task **conflict** score can be computed without using any grid outcome (see "Mechanism analysis").

**Generation.** Same models, revisions, chat templates, decoding settings and vLLM backend as the S3 expansion
(`settings_hash` per record), **40 completions per prompt** with per-sample seeds (two halves of 20; each half matches
run main). Run name `pilot_rule_task_grid_20261126`. Official ManyIFEval verifier on every rule, no outcome-based
exclusions, token-limit hits kept and flagged.

**Features.** One pre-generation forward pass per prompt on the original backend (HF eager, BF16, Apple MPS): final-token
hidden states for every layer, attention to the rule span, as in run main.

## Splits (fixed by seed before generation)

- **Seen tasks** = the 150 tasks of the 50 S3 TRAIN groups. **Unseen tasks** = the 66 tasks of the 22 S3 TEST groups.
  Using the TEST task *texts* to make new prompts reads no frozen TEST output.
- **T-cell (held-out pairs).** Among seen-task cells, 20% are held out, balanced so that every rule instance and every
  seen task keeps about 80% of its cells in training (seeded Latin-style assignment). Both the rule and the task are
  seen in training, only the pairing is new. About 830 cells.
- **T-task (held-out tasks).** All unseen-task cells, about 1,830. Neither the task nor any of its cells is seen in
  training.
- **Train cells** = the remaining seen-task cells (about 3,320). Every choice (layers, penalties, which text baseline is
  "best", difficulty bands) is made by 5-fold cross-validation on train cells, folds grouped by task (the S3 CV folds
  restricted to the seen tasks).
- T-cell and T-task labels stay sealed until the TRAIN-side write-up is done and Nicky says go, T-cell first.

## Models (all fitted on train cells only)

- **ADD (main effects).** Logistic regression with a rule-instance effect and a task effect. This is "how hard is the
  rule, how hard is the task, nothing else". It defines the difficulty axes.
- **Task-aware text baselines** (all include the ADD offset on T-cell):
  - **TXT-INT**: frozen BGE-M3 embeddings of the task text and rule text, their concatenation and elementwise product,
    ridge logistic and gradient-boosted trees (a stronger version of round-2 TEXTX).
  - **TXT-CE**: BGE-M3 fine-tuned as a cross-encoder on (task text, rule text) pairs to predict the cell violation rate
    (soft-label cross-entropy), trained on Betty. This is the strongest text model we can run, since it reads task and
    rule jointly.
  - **B2** (S + P + R, V2 recipe) for continuity with the main results.
  - **TXT-BEST** = whichever of these has the lowest CV NLL on train cells. Chosen before any held-out label is read.
- **Probe H**: logistic on the final-token hidden state (layer and penalty by CV), plus the same ADD offset and a
  rule-type-specific weight, as in Objective 1's type-specific heads. Also reported: H fused with TXT-BEST, attention
  (A1), and the *other* model's hidden states on this model's labels.
- On T-task there is no task effect to borrow, so every model reads the task through its own features (ADD keeps the
  rule effect only).

## Difficulty definitions (no held-out labels)

- **Rule difficulty** = the ADD rule-instance effect; **task difficulty** = the ADD task effect (both from train cells).
  For unseen tasks, task difficulty = TXT-BEST's predicted task effect.
- **Bands** by ADD's predicted violation rate for the cell: low < 0.2, medium 0.2–0.8, high > 0.8. Also a 3 × 3 map of
  rule-difficulty tertile × task-difficulty tertile.
- **Independence from the compared predictors.** Difficulty is never sliced by H's or any text baseline's own predicted
  probability: that narrows the slicing predictor's spread inside each band and creates a spurious medium-band peak
  for the other one (found in `pilots/difficulty_band/`). ADD is not one of the compared models, uses no text or
  hidden-state feature, and is fitted on train cells only, so no held-out label enters it. It enters H and every text
  baseline identically as an offset. Robustness check (reported with H2): the same contrasts with bands from the
  rule-tertile × task-tertile grid instead of ADD's predicted rate.
- **Reducible error** of a cell = NLL(TXT-BEST) − NLL(oracle), where the oracle is the cell's empirical violation rate
  from the *other* 20 completions (cross-fitted between halves, shrunk toward ADD by 1 pseudo-count). It is what a
  perfect cell-level predictor could still gain.

## Hypotheses and pass criteria (fixed before generation)

Metrics over response × rule outcomes: NLL (primary), AUROC (pooled and within-rule, i.e. ranking the tasks of each
rule instance, averaged over instances), Brier, ECE (10 equal-mass bins). Uncertainty: two-way cluster bootstrap over
tasks and rule instances (2,000 draws, seed 20261203). Each criterion is judged per model.

- **M1, manipulation check (train cells).** (a) Interaction exists: cross-half correlation of ADD residuals (cell logit
  residual in half A vs half B) has a 95% CI above 0. (b) At least 20% of train cells have an empirical rate in 0.2–0.8.
  If (a) fails, there is no rule × task interaction beyond main effects to find, and H1 to H3 are reported as
  uninformative for that model.
- **H1, interaction (T-cell, primary).** ΔNLL = NLL(TXT-BEST) − NLL(H) per outcome, 95% CI above 0, with within-rule
  AUROC and Brier pointing the same way.
- **H2, where (T-cell).** Both: (a) ΔNLL in the medium band minus ΔNLL in the outer bands, CI above 0; and
  (b) the share of reducible error H recovers, ΔNLL ÷ reducible error, is higher in the medium band than in the outer
  bands, CI above 0. (b) is the part that rules out the "only the middle has variance" explanation. Supported only if
  (a) and (b) both hold. **Alternative shape, tested alongside:** on current data the Llama probe lead grows with
  difficulty (easy +0.018, medium +0.050, hard +0.065 AUROC) and Qwen is flat, so a monotone trend is the likelier
  pattern. H2-trend: the slope of ΔNLL ÷ reducible error across the low, medium and high bands has a CI above 0. A
  peak (H2) and a trend (H2-trend) are reported as separate results; neither is chosen after seeing held-out labels.
- **H3, new tasks (T-task).** ΔNLL(TXT-BEST → H) 95% CI above 0.
- **Overall.** *Pass* if H1 holds in both models; *Partial* if in one. H2 and H3 are reported per model with the same
  rule. The 3 × 3 map, per-type results, ECE, the load arm, attention and the other-model control are descriptive.

## Mechanism analysis: rule × task conflict (pre-registered, fixed before generation)

**Conflict score.** For each rule instance r and task t, **default violation** v0(r, t) = the share of t's 40 no-rule
completions that the official verifier for r marks as violated (shrunk toward the rule instance's mean over training
tasks by 1 pseudo-count). It asks: "if the model writes what it would write anyway, does it already break the rule?".
Secondary, for count rules: **signed distance** = log((target + 1) / (default median + 1)), where the default median is
the task's median count in its no-rule completions, counted with the verifier's own counting function (bullets,
placeholders, sentences, words, all-caps words, letter and keyword counts). For paragraphs, where defaults never use the
`***` divider, the natural count (blank-line-separated blocks) is used. For quotation, no_comma and english_capital only
v0 is defined. The no-rule arm is not a grid outcome, so conflict is a neutral difficulty axis in the sense above
(independent of H and of every text baseline). For unseen tasks it uses their own no-rule completions, which are new
generations, not frozen TEST outputs.

- **C1, conflict explains interaction (train cells, CV).** Adding logit(v0) (and, for count rules, the distance with a
  per-type slope) to ADD lowers CV NLL, and the logit(v0) slope has a 95% CI above 0. Reported as the share of ADD's
  residual deviance explained.
- **C2, probe tracks conflict (T-cell).** (a) H's cell logit minus ADD's correlates with logit(v0) minus its ADD
  prediction (partial correlation, CI above 0). (b) H1 is re-run with conflict added to both H and TXT-BEST: the share
  of H's ΔNLL that remains says whether the probe's interaction advantage *is* conflict (share near 0) or goes beyond it
  (share clearly above 0). Both are reported; no pass/fail on (b).
- **C3, dose-response along ladders (train cells).** Within each parameter ladder, the cell violation rate rises with
  the absolute signed distance (per-type logistic slope, CI above 0 in at least half the ladder types). The probe gain
  over TXT-BEST is then plotted against distance per type (descriptive).
- **Context.** H2 is also reported with bands by v0 (< 0.2, 0.2–0.8, > 0.8) as a second neutral difficulty measure,
  and a probe trained to predict v0 from the *rule* prompt's hidden state is reported (does the model "know" its own
  default before writing?).

## Secondary analysis: 3 × 3 rule difficulty × task difficulty (added 2026-11-26 15:35 UTC, before any generation)

Requested by Nicky. **Secondary** to H1 (rule × task interaction) and C1–C3 (conflict): it is reported in full but does
not change the Pass / Partial verdict.

- **Rule difficulty** of rule instance r = its marginal violation rate over its train cells. **Task difficulty** of task
  t = its mean violation rate over its train cells, each cell centred on its rule instance's mean (so a task is not called
  hard only because ManyIFEval allows it harder rule types). Both are cross-fitted: for a train cell scored out of fold,
  they are computed from the train cells of the other 4 task-grouped folds; for a T-cell cell they come from all train
  cells, which never include that cell. No cell's own outcome, and no output of H or a text baseline, enters either
  measure. Cross-check for rules: the instance's rank within its type's ladder (table above), reported side by side.
- **Bins.** Equal-count terciles (easy / medium / hard) of rule instances and of seen tasks, cut points fixed on train
  cells, giving a 3 × 3 grid.
- **Per grid cell and per model:** H − TXT-BEST within-rule AUROC (instances with both outcomes only), ΔNLL, Brier,
  the share of reducible error H recovers (as in H2), the number of outcomes, the Bernoulli variance and the share of
  cells at 0% or 100%.
- **S1, centre peak.** The medium × medium cell minus the mean of the other 8 cells, for AUROC and for the share of
  reducible error, two-way cluster bootstrap CI above 0.
- **S2, monotone rise (alternative).** Slope of the same two quantities over a combined difficulty score (rule tercile +
  task tercile, 0 to 4), CI above 0.
- **Ceiling correction.** S1 or S2 counts as supported only if it holds for the share of reducible error as well as for
  raw AUROC or ΔNLL, so a centre peak produced only by the extremes having little to predict does not count.
- **Order.** Out-of-fold on train cells first; on T-cell only after the TRAIN write-up and Nicky's go, as for H1.

**Honest prior.** The earlier TEST gains were small, and the interaction may be mostly absorbed by ADD plus a
cross-encoder. A null H1 is still a result: it says the probe's advantage lives in main effects, not in rule × task
interaction. With about 830 T-cell cells × 40 completions, a ΔNLL of the size seen before should be detectable; the
CI half-width on within-rule AUROC is a rough guess of ±0.02 to 0.03.

## Size and compute

| | k = 1 only | k = 1 + load arm |
|---|---|---|
| Prompts per model (+ 216 no-rule prompts in both) | 5,979 | 11,958 |
| Completions per model (× 40, incl. 8,640 no-rule) | 247,800 | 486,960 |
| Betty generation (B200, pilot rates ≈ 24k tok/s Llama, 19k Qwen) | ≈ 1 GPU-h per model | ≈ 2 GPU-h per model |
| Cross-encoder fine-tuning (Betty) | ≤ 3 GPU-h | ≤ 3 GPU-h |
| Mac MPS features (0.19 s/prompt) | ≈ 20 min, ≈ 2 GB per model | ≈ 40 min, ≈ 4 GB per model |
| Disk on Betty (responses, ~1 KB each) | ≈ 0.5 GB | ≈ 1 GB |

Total about 5 to 7 GPU-h. Generation length is extrapolated from run main's pilot (~350 tokens Llama, ~270 Qwen); single-rule
responses may be shorter. Wall time is dominated by the Betty queue (the distractor jobs were estimated to start about
a day after submission) and one Mac feature pass.
