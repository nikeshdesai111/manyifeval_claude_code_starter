# K10 task extras: results (2026-12-02)

Spec `PRESPEC_task_extras.md` (sha256 f29b7e97…, recorded before any run) and one deviation for part A
(`DEVIATION_partA_grid_2026-12-02.md`, recorded before part A's TEST run). Code `code/extras.py` (B, C) and
`code/decode_awk.py` (A); every number below is from `tables/`. Triplets: Llama-3.1-8B / Gemma-2-2B / Gemma-2-9B;
brackets are 95% pool-bootstrap intervals (22 TEST / 50 TRAIN pools, 10,000 draws). A and B are exploratory (K10's
TEST set was already open); C ran on TRAIN only and supports no K10 claim.

## B. Is the probe's task edge in the part shared by all rules, or the rule-specific part?

Noise-free error removed by H2 relative to B2, k ≥ 3:

| Part of the task effect | TEST | TRAIN |
|---|---|---|
| Shared by all rules (how much harder one task is than the configuration's other tasks, for every rule) | 21.2% [14.6, 27.1] / 10.8% [0.2, 20.9] / 15.4% [3.0, 27.0] | 17.7% / 12.5% / 15.0% |
| Rule-specific (task × rule interaction) | 21.6% / 13.8% / 18.9% | 16.7% / 14.0% / 16.4% |
| Raw task effect (both parts) | 21.5% / 13.2% / 18.3% | 16.9% / 13.7% / 16.2% |

- The rule-specific row reproduces the task card exactly (the run checks this), so the new rows use the same
  machinery as the page.
- Reading (spec): the probe's task edge **includes the shared part** in all three models (TEST interval above 0,
  TRAIN positive); for Gemma-2B the lower bound is just above 0 (0.2). The edge is about as large on the shared part
  as on the rule-specific part.
- So K10's "the probe predicts which tasks hurt which rules" is only half of it: the probe also predicts how much
  harder a task is for every rule. In K10 that shared part is measured from outcomes, not designed, so this is not a
  claim about difficulty; testing designed difficulty is the difficulty dataset's job (draft spec D5).

## A. Can awkwardness be read off the hidden state? ("test c")

Ridge per rule type on a seeded 20% of configurations; out-of-fold R² on TRAIN, TRAIN fit applied to TEST.

| | TEST | TRAIN (out of fold) |
|---|---|---|
| Text features (prompt + rule embeddings) | 0.03 [−0.04, 0.11] / 0.07 [−0.001, 0.14] / 0.03 [−0.02, 0.09] | 0.06 / 0.06 / 0.06 |
| Hidden state (H2's layer) + rule embedding | 0.11 [0.04, 0.19] / 0.11 [0.04, 0.18] / 0.09 [0.01, 0.18] | 0.10 / 0.09 / 0.11 |
| **Hidden − text** | **+0.08 [0.02, 0.14] / +0.04 [0.00, 0.08] / +0.06 [−0.01, 0.13]** | +0.04 / +0.04 / +0.05 (all intervals above 0) |

- Reading (spec): "the hidden state carries awkwardness beyond the text" holds for Llama, and for Gemma-2B only
  just (lower bound 0.0002); not shown for Gemma-9B on TEST (interval includes 0), although it holds on TRAIN.
- Both feature sets decode little of the rule-specific awkwardness (R² ≈ 0.03–0.11); the hidden state decodes more
  than the text in every model (about 1.6 to 3.9 times as much on TEST, 1.6 to 1.8 times on TRAIN). Read as: the model's state carries a modest, extra trace of how awkward a rule is for the
  task, consistent with the probe sharing part of its edge with awkwardness (16–25%, `pilots/awkwardness/RESULTS_overlap.md`).
- **Deviation:** the pre-specified penalty grid (up to 10⁵) was too narrow: 86 of 90 TRAIN fits chose its top and the
  text R² was negative. The grid was widened to 10⁹ before part A's TEST run (logged in CHANGES.md); the first attempt
  is kept in `tables/partA_*_attempt1_grid1e5.csv`. With the wider grid 16 of 90 fits chose 10⁹ (rule types with
  essentially nothing to decode, where the best model is the mean).
- Caveats: features are a 20% sample of configurations and a 1,024-dimension random projection of the hidden state,
  so these R² values are lower bounds on what a full model could decode.

## C. Pilot for the difficulty pre-specification: empirical difficulty (TRAIN only)

Overlap share of empirical difficulty (each task's and rule's violation rate in its other configurations) in the
probe's edge, TRAIN out of fold:

| Target | Overlap share | Probe's edge (MSE ×10⁻³) |
|---|---|---|
| Shared part of the task effect (task difficulty) | 0.48 [0.34, 0.59] / 0.74 [0.51, 0.87] / 0.57 [0.33, 0.69] | 0.80 / 0.58 / 0.53 |
| Within-configuration level (who breaks which rule) | 0.27 [0.13, 0.38] / 0.33 [0.25, 0.39] / 0.35 [0.24, 0.44] | 8.0 / 9.5 / 10.3 |

What this tells the difficulty pre-specification (no K10 claim):
- The code works end to end and the overlap share is well defined on both targets.
- Expect difficulty, measured from outcomes, to share a substantial part of the probe's edge: about half or more of
  its edge on the part of the task effect shared by all rules, about a third of its edge on who breaks which rule.
  Designed difficulty (draft D6) should share less than this, since outcome-based difficulty also absorbs everything
  else that makes a task or rule hard.
- The probe's edge on the shared part is small in absolute terms (about 0.5–0.8 ×10⁻³), so D5a and D6 on the step
  shifts will need the full TEST expansion and may be underpowered with 12 pools; this supports keeping D5a's reading
  per model.
