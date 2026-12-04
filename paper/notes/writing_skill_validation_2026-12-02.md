# Validation of the research-writing skill (2026-12-02)

Four exercises on scratch copies. Nothing in `report/` or any paper file was changed. Exercises 1–3 use passages
from the earlier k ≤ 5 draft (`report/neurips_draft/paper.tex`), so their facts are that study's; the point is the
writing. Exercise 4 drafts a new K10 results paragraph from saved tables. Revisions are test outputs, not proposed
paper text: the narrative, outline and terminology are not yet decided.

---

## Exercise 1 — Abstract (paper.tex lines 47–62)

**Original (≈ 250 words).** Opens with the problem and the question (good, specific). Then: benchmark construction
in one long sentence; models and sampling; predictors; "All choices are made by grouped cross-validation on 50
training groups; 22 held-out groups carry every rule subset of their pools (30,096 prompts per generator)"; the two
findings with numbers; a contrast ending.

**Section brief.** Reader: ML researcher who reads only the abstract. Must leave with: the question, the design
idea and why it is needed, what is compared with what (baseline named exactly), the two findings with numbers, and
the boundary (absolute vs change forecasting differ).

**Newcomer / reviewer review of the original.**
- Strong: names the baseline exactly ("a text predictor that also embeds the exact rule"); gives numbers with units;
  ends on a finding, not on future work.
- Weak: the design sentence lists components (72 groups, pools of six, subsets, orders) without saying what they
  are for; process details (grouped CV, prompt counts) take a sentence the reader does not need here; 250 words.

**Revision (≈ 190 words).**
> Language models given several instructions at once often break some of them, and a user finds out only after the
> response is written. We ask whether the probability that a model violates each instruction can be forecast before
> generation, and whether the model's own state at the end of the prompt is more useful for this than a text
> encoder reading the same prompt. From ManyIFEval we build prompts in which tasks share rule pools and rules appear
> in balanced subsets and orders, so that each rule's violation probability can be estimated from 20 sampled
> responses and compared across prompts that differ in one controlled way. Predictors that read the generator's
> hidden state or its attention to a rule are compared with predictors that read a frozen text embedding of the
> prompt and the rule, with the same heads, structural features and tuning procedure, selected on training groups
> and evaluated once on 22 held-out groups. Attention to the rule forecasts per-rule risk better than the text
> predictor for both Llama 3.1 8B and Qwen3 8B (0.043 and 0.024 nats per outcome), and the hidden state does so
> for Llama. Forecasting how risk changes when a rule is moved or added is a different ability: the attention
> predictor, the most accurate for absolute risk, forecasts these changes worse than both alternatives.

**Assessment.** Better: the design sentence now says what the construction makes possible; process detail cut;
same findings and numbers. Lost: scale (groups, responses) and "official verifiers" — acceptable in an abstract,
arguable. **Skill lesson:** my first revision said "identical heads, features and tuning", the same overclaim the
2026-11-24 critique (M4) removed. The reviewer pass using `project_science.md` §4 caught it; `draft_check.py` did
not, because it only looked for "differ only". → Added "identical" to the script and to `project_science.md` §4.

---

## Exercise 2 — Introduction, the gap and question (paper.tex lines 83–92)

**Original.** Credits prompt-only prediction (Hasanaliyev et al.), notes that rule identity is visible to any
reader of the prompt, then asks one 52-word italicised question that contains both the substitution and the
addition comparison.

**Review.** The paragraph already works: the gap is a question, prior work is credited accurately, the reason for
text baselines is given. One problem: the question carries two different comparisons in one sentence, which hides
the substitution/addition distinction that later sections depend on.

**Revision (only the question).**
> We therefore ask two questions about prompts with several rules. Does the generator's state at the end of the
> prompt forecast each rule's violation probability better than a text representation of the same prompt, read by
> the same model with the same tuning? And does it add information to that text representation?

**Assessment.** Small, targeted improvement; the rest of the paragraph should not be rewritten. **Skill lesson:**
the workflow should say explicitly that a passage which survives review is changed only where the review found a
problem, to avoid churn and voice drift. → Added to SKILL.md step 9.

---

## Exercise 3 — Methods, "Rule subsets and orders" (paper.tex lines 195–205)

**Original.** One dense paragraph: chains, subsets, COA with its counts, 246 configurations, the test expansion to
456, and the prompt format. The purpose appears once, late ("this supplies the matched pairs that the controlled
analyses need").

**Section brief.** Reader must leave knowing: why balance is needed (position and companions would otherwise be
confounded with rule identity), what a chain and a balanced order guarantee, and that matched pairs exist. The COA
construction and counts can be deferred.

**Revision.**
> Two requirements shape the prompts. Every rule must appear in every position and with different companions
> equally often, so that position and companion effects are not confounded with which rule is involved; and some
> pairs of prompts must differ in exactly one rule or one position. Take a pool with rules A–F. We place them in a
> random cyclic order and read off six chains (A, AB, ABC, …; B, BC, BCD, …; and so on). The first k rules of each
> chain give six subsets of each size k ≤ 5, every rule appears equally often at every k, and moving along a chain
> appends one rule. Each subset is shown in a balanced set of orders (1, 2, 6, 12 and 20 for k = 1, …, 5) in
> which every rule occupies every position equally often and every ordered pair of rules occupies every pair of
> positions exactly once (a component orthogonal array; Appendix C). A pool thus yields 246 ordered rule lists, each
> shown with all three of the group's tasks. Test groups also receive every other subset of size 2–4, which supplies
> the matched pairs analysed in Section 6.

**Assessment.** Clear improvement for a newcomer: purpose first, a running example (A–F) that later figures can
reuse, guarantees stated, construction deferred. Length similar. The prompt-format sentence moved out (it belongs
with the example prompt). **Skill lesson:** the methods guidance (purpose → example → guarantee → pointer) worked as
written.

---

## Exercise 4 — New K10 results paragraph: the task × rule interaction

**Section brief.** Question: does a task change every rule's risk by a shared amount (a task difficulty) or hurt
some rules and not others? Evidence: `pilots/results_page_v2/tables/comp_varsplit_test.csv` and `_train.csv`,
part `varsplit_k3plus`, column `sd_pp` (noise-corrected SDs across tasks, pts). Status: exploratory
(PRESPEC_completion F2), replicated on training pools. Reader already knows the four contrasts and that task is the
largest factor.

**Verification finding.** The placement brief (block B128) quotes the interaction as 18.9 / 22.2 / 20.8 pts and, in
the same sentence, the rule-specific part as 18.9 / 22.0 / 21.1 pts, as if these were different quantities. They
are two estimates of the same quantity: the first from `task_interaction_printed.csv` (values transcribed from a
console printout of `task_decomposition.py`, all k; its full CSVs were never saved to the repository), the second
from the computed `comp_varsplit_test.csv` (k ≥ 3). A paper sentence must use one, and the computed table has better
provenance. Reported to the user; the brief was not edited.

**Draft.**
> Is the task effect a difficulty shared by all of a prompt's rules, or does a task hurt some rules and not others?
> We split each configuration's task effect into a part shared by its rules and a rule-specific part, after removing
> each task's and each rule's average risk and the sampling noise of five responses. The rule-specific part
> dominates: across tasks it varies with a standard deviation of 18.9, 22.0 and 21.1 pts (Llama, Gemma-2B, Gemma-9B;
> k ≥ 3), against 8.2, 9.8 and 8.2 pts for the shared part, and it is nearly as large as the task effect on a
> single rule (19.1, 22.1 and 20.9 pts). A single difficulty score per task therefore cannot describe how tasks
> change rule risk; which rules a task endangers has to be forecast rule by rule. This analysis is exploratory (its
> specification was fixed before it was run) and the training pools show the same pattern (Appendix X). These
> standard deviations across tasks are about √2 smaller than the RMS change between two tasks in Table 1.

**Assessment.** The paragraph follows question → method in words → claim with numbers → interpretation → status.
Every number was ticked against the table. Open choices for the user: whether intervals appear in the text (they are
narrow: e.g. Llama interaction 17.7–20.2), and whether the √2 note belongs in the text or in Table 1's caption.
**Skill lessons:** (a) a provenance rule was missing for "printed" or parsed tables → added to `verification.md`
§1; (b) the brief and the placement audit are useful as maps, not as number sources — already stated, now with this
example.

---

## What the exercises showed about the skill

- Worked: the section brief before drafting; the methods ordering; the claim ladder and the matched-comparison
  wording; verification against tables (it found a real inconsistency on its first use).
- Fixed in the skill after the exercises: "identical" overclaim now flagged; minimal-change rule for passages that
  already work; provenance rule for parsed/printed tables and for mixing estimates of one quantity; a short section
  brief template in SKILL.md.
- Not yet tested: whole-section drafting against an approved outline (none exists yet), related-work verification
  end to end, and the Planning-mode discussion itself. These will be exercised when strategy and outline work
  starts.
