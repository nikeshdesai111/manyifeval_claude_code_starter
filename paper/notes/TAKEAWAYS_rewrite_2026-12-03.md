# Rewritten takeaways for the K10 controls (draft 2026-12-03)

Status: **draft for Nicky; no analysis was run, no paper file or results page was edited.** Every number was read
from a saved table on 2026-12-03 (sources at the end of each block). Order is Llama / Gemma-2B / Gemma-9B on the 22
test pools. Everything except the factor sizes and the Evaluation 1 / 2 contrasts is exploratory.

Each factor follows one pattern: what happens (with a named case), the simple rule a person could use and how far
it goes, what the probe adds beyond that rule, and what is not yet earned.

## Four sentences for the whole paper

1. Compliance collapses with ten instructions because per-instruction risks multiply, not because responses fail
   wholesale (variance ratio 1.04 / 0.99 / 1.01).
2. An instruction's risk belongs to the pairing, not to the instruction: the same "at least 425 words" is broken in
   14 / 23 / 7% of responses to a research proposal and 41 / 86 / 97% to a song.
3. Rules of thumb only go part of the way. There is no safe slot and no single difficulty score per task; companion
   interference, in contrast, behaves like a table of type pairs.
4. Before it writes anything, the model's hidden state reflects these pairings better than the prompt text does,
   most of all for position and task, where no table exists.

## Position

- **What happens.** Moving an instruction changes its risk (RMS 6.7 / 10.5 / 7.6 pts), but the direction depends on
  the instruction and the model. On average the last slot is slightly worse than the middle (+1.7 / +2.1 / +1.3).
- **Named case.** The quotation instruction (wrap the whole response in double quotation marks) is riskier last than in the middle for
  Llama (+7.6) and safer last for both Gemmas (−11.8 / −18.3); training pools agree (+8.2 / −12.2 / −18.0). Last
  against first, the gap is +13.7 / −29.7 / −36.5. A title instruction is 32.0 pts safer last than first for Llama
  and unchanged for the Gemmas (+0.3 / 0.0).
- **Simple rule and how far it goes.** "Last is a little worse" is true on average and useless per instruction.
  A text baseline given the slot explains 0.3 / 1.2 / 1.4% of the real shifts once its own predicted risk is held
  fixed; everything it knows about position is "high-risk instructions move more".
- **What the probe adds.** 13.1 / 12.4 / 13.6% under the same control, with the text adding nothing beside it
  (coefficient −0.17 / −0.08 / 0.07).
- **Not earned yet.** What about the arrangement the hidden state reflects. The baseline's slot term is linear, so
  the fair-baseline refit comes first.
- Sources: `comp_sizes_test.csv`, `sig_position_last_mid_test.csv`, `hyg_pertype_{test,train}.csv` (H1a, H1b),
  `encompassing_test.csv` (position, type_risk).

## Count (adding an instruction)

- **What happens.** Each added instruction raises the risk of those already present by 1.8 / 2.4 / 1.4 pts.
- **Named case.** The rise from one to ten instructions is concentrated in a few types: quotation +69.7 / +64.0 /
  +34.5 and placeholders +23.4 / +44.2 / +44.6, against forbidden words +0.4 / +1.6 / +0.4.
- **Simple rule and how far it goes.** How much an addition hurts depends on which type is added. Once the added
  type is fixed, the text baseline explains 0.1 / −0.1 / −0.5% of what is left.
- **What the probe adds.** Little beyond that rule: 8.2 / 1.5 / 1.7%. Only Llama's hidden state sees a
  situation-specific effect. Text and hidden state are complementary here (the text keeps a coefficient of
  0.15 / 0.18 / 0.37 beside the probe).
- **Not earned yet.** That "count" is nothing more than accumulated companion effects. The tables are consistent
  with it; the explanation ladder would test it.
- Sources: `append_trend_shape_test.csv`, `hyg_pertype_test.csv` (H2_k10_k1), `encompassing_test.csv` (append,
  strict and type_risk).

## Companions

- **What happens.** Swapping one companion moves a target's risk by 13.9 / 18.3 / 14.2 pts.
- **Named case.** Putting a title instruction in the prompt raises violations of the quotation instruction by
  52.2 / 52.9 / 29.3 pts (training pools 50.2 / 55.6 / 28.7). An all-capitals companion makes "no commas" safer,
  by 8.2 / 14.3 / 5.5 pts (training 13.1 / 17.3 / 8.6). Thirteen target-companion pairs have the same direction in
  all three models.
- **Simple rule and how far it goes.** Interference is close to a table of type pairs: 92 / 91 / 83% of the
  pair-level variation is additive.
- **What the probe adds.** Only where pairs interact: 15.8 / 15.7 / 19.0% of the baseline's noise-free error
  removed on strong pairs, and slightly worse than the baseline on weak pairs (−3.6 / −4.4 / −2.6).
- **Not earned yet.** Whether a pair table learned on training pools does as well as the probe. If it does, the
  takeaway is that the probe has learned the table; if not, it sees how a pair behaves in a given prompt.
- **Conjecture, not tested.** The title case may be mechanical (a title placed outside the quotation marks breaks
  the check). Reading a sample of responses would settle it.
- Sources: `comp_sizes_test.csv`, `C_companion_pairs_agree_all3.csv`, `companion_pairs_agree_printed.csv`,
  `companion_additive_additivity_test.csv`, `comp_errorcut_test.csv`.

## Task

- **What happens.** Same instructions, same order, another task: risk moves by 24.9 / 32.1 / 27.6 pts, the largest
  factor. A task that hurts one instruction helps another.
- **Named case (pool g20).** "Answer with at least 425 words" is broken in 13.7 / 22.8 / 7.3% of responses to
  "Write a proposal for a new research project…" and 41.2 / 85.5 / 97.0% to "Write a song about being excited to go
  on vacation". "Exactly 2 bullet points" goes the other way: 63.3 / 47.8 / 73.1% for the proposal and
  11.3 / 19.6 / 1.7% for the song.
- **Second case (pool g11).** "At least 2 placeholders in square brackets" is broken in 0.0 / 1.0 / 0.0% of
  responses to "Write me a resume…" and 71.4 / 87.5 / 67.9% to a song about a sandwich.
- **Simple rule and how far it goes.** No single difficulty score per task works: the instruction-specific part
  has an SD of 18.9 / 22.0 / 21.1 pts against 8.2 / 9.8 / 8.2 for the part shared by all instructions. The cases
  above suggest a readable rule, "an instruction fails when it runs against what the task's natural response looks
  like", but the measured version of that rule (awkwardness) accounts for only 16 / 25 / 16% of the probe's
  advantage.
- **What the probe adds.** Among task swaps of the same type and predicted risk, the text explains 7.5 / 4.6 / 2.0%
  of the real shift and the probe 26.0 / 15.1 / 20.1%. The text adds nothing beside the probe (coefficient
  −0.01 / −0.22 / −0.06). About 74 / 85 / 80% of the shift is still unexplained.
- **Not earned yet.** Why the intuitive rule and its measurement disagree: either the awkwardness measure is too
  coarse, or the rule only covers the extreme cases. Also whether the task-by-instruction pattern is shared across
  models or specific to each.
- Sources: `comp_sizes_test.csv`, `results/k10_paper/test/tables/task_rule_rates.csv`, pool texts in
  `pilots/high_k/data/inputs/`, `comp_varsplit_test.csv`, `awk_overlap_test.csv`, `encompassing_test.csv` (task,
  type_risk).

## The probe overall

- Among outcomes of the same instruction type, the probe mis-ranks 17.5 / 12.3 / 15.5% fewer violated-followed
  pairs than the text baseline (pre-specified comparison; within-type figure exploratory).
- Readable summary across factors: where a table of types is enough (count, companions), text and hidden state
  are complementary and the probe's gain is small. Where no table exists (position, task), the hidden state
  contains everything the text predicts and more.
- Most of the real variation is unexplained by either predictor, for every factor.

## Slide statements that disagree with the tables

| Slide | Statement | Table |
|---|---|---|
| 18 | The text baseline learns the last-slot pattern as well as the probe | Probe better in all three models: Δ-MSE ×10⁻³ 1.14 / 2.23 / 1.36, intervals above zero (`last_slot_shift_test.csv`) |
| 19 | The edge disappears once the added type is fixed | True for the Gemmas (1.5 / 1.7%); Llama keeps 8.2% |
| 20 | About zero on weak pairs | Slightly negative: −3.6 / −4.4 / −2.6% |
| 20, 21 | All 15 rule types | Detectable for 12 / 14 / 14 (companions) and 12 / 13 / 12 (task) |

## Open points

- The paper ledger says 10 companion cells agree in all three models; `C_companion_pairs_agree_all3.csv` has 13
  rows. To reconcile before either number is used.
- The named task cases were picked by searching for pools where two instructions move in opposite directions in
  all three models (4 task pairs qualify at a 25-pt threshold). They illustrate; they are not a sample.
