# Scope: why does the probe beat the text baseline on position? (K10, draft 2026-12-03)

Status: **scoping draft, nothing run.** Prompted by the professor's question (2026-12-03): we show that H2 predicts
position shifts better than B2, but not what about position the hidden state captures.

## What is already established (K10 results page, exploratory, TRAIN-replicated)
- Beyond type and risk: within cells of the same instruction type, k, slot pair and B2-predicted risk, B2 explains
  0 / 1 / 1% of the noise-free variation in position shifts and H2 13 / 12 / 14% (β H2 over B2 0.96 / 1.03 / 0.89).
- Not the last slot: H2's error cut on slot pairs without the last slot (17.5 / 19.5 / 18.9%) is as large as with it.
- Not arrangement confounding: on matched pairs (only the target moves), β = 1.01 / 1.06 / 0.94.
- Arrangement of the *other* instructions moves a fixed-slot target by 13-16 pts; H2 explains 17 / 27 / 34% of it, B2
  3 / 3 / 8%.

Reading so far: the hidden state tracks how a given instruction's risk changes **in a given arrangement**, not a generic
slot rule. What it encodes, and whether a better text baseline would see the same thing, is untested.

## A caveat to settle first
B2's structure block (`k10paper/features.py`, `S1_COLS`) gives position as **one linear number** (`position`) plus
linear token distance to the final token, inside a per-type logistic head. It cannot draw the observed slot shape (last
riskier, first riskier for two models, middle lower). The encompassing regressions absorb the mean shift per cell
(type x k x slot pair), so their within-cell gap is not this misspecification; but the pre-specified Evaluation 2
Δ-MSE (no cell effects) partly is. A reviewer will ask; Phase 0 answers it.

## Phases

| Phase | Question | Method | Data | Cost |
|---|---|---|---|---|
| 0. Fair baseline | How much of the position gap is B2's linear slot term? | Add slot one-hots x k (and first / last indicators) to S for both B2 and H2; keep the selected penalties (no re-tuning); refit per fold on TRAIN; rerun Eval-2 position and the encompassing test | S1, EP, ER, H rows (all cached) | ~2 x 5 folds x 3 models fits; hours on the Mac, less on Betty |
| 1. Where the gain lives | Which instructions and moves carry H2's advantage? | Noise-free error cut and β by instruction type, slot distance, k, token distance, whether the last instruction changes, neighbour types, task | saved OOF / TEST predictions + design metadata | < 1 h, no fitting |
| 2. What the probe's shifts encode | Are H2's predicted shifts explained by explicit structure? | Regress H2-predicted shifts on interpretable design features (target type x slot x neighbour types x which instruction is last x task id); then add those interactions to B2 ("B2+X") and see whether the H2 gap closes | as above | moderate: a few fits per model |
| 3. Attention (owner decision) | Does final-token attention to the target's span follow the slot and track H2's shift? | Descriptive: A1R max attention by slot; does it explain H2's predicted shift within cells? | A1R (cached, TRAIN + TEST) | < 1 h; but attention was removed from the paper on 2026-12-02 |
| 4. Causal (out of scope before Dec 7) | Does the order-dependent component cause the violation change? | Activation patching between two orders of the same list | new forward passes and generation on Betty | days |

How to read the outcomes:
- Phase 0 closes most of the gap: the "position" advantage was largely a misspecified baseline; report it plainly and
  restate the claim on the within-cell (encompassing) evidence.
- Phase 2's B2+X closes the gap: the text contains the information and H2 represents the relevant interactions
  (instruction x neighbours x slot x task) that a pooled frozen embedding does not; that is the answer to "what does
  the probe capture".
- B2+X does not close it: the hidden state carries order-dependent information beyond the explicit design structure
  (model-specific processing); Phase 1 says where.

## Discipline
K10 TEST is already open, so these are exploratory: develop on TRAIN out-of-fold only, write a short spec with the
decision rules and hash it before running TEST, then report TEST with the TRAIN replication beside it (as for the
other exploratory boxes). Paper: at most one paragraph in 5.3 plus an appendix table, labelled exploratory.

## Decisions for Nicky
1. Which phases (proposal: 0, 1 and 2 now; 3 only if attention is allowed back as an explanatory analysis; 4 later).
2. Compute: Phase 0 / 2 refits on the Mac (competes with the difficulty CV re-run after wave 2) or on Betty.
3. Placement: main-text sentence in 5.3 or appendix only.
